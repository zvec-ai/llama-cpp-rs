#!/usr/bin/env python3
"""Run a downloaded external-mode consumer against real, pinned GGUF weights."""
import argparse
from collections import Counter
import json
import math
import os
from pathlib import Path
import re
import shutil
import subprocess
import sys
import tempfile
import urllib.request

from runtime import digest, verify

MODEL = "embeddinggemma-300M-Q8_0.gguf"
MODEL_SHA256 = "b5ce9d77a3fc4b3b39ccb5643c36777911cc4eb46a66962eadfa3f5f60490d63"
MODEL_URL = "https://huggingface.co/ggml-org/embeddinggemma-300M-GGUF/resolve/0f741b5a6585bd53aeb15cd1372c56f2a0f65e12/" + MODEL


MODELS = {
    "embeddinggemma": (MODEL, MODEL_SHA256, MODEL_URL),
    "embeddinggemma2": (
        "embeddinggemma-2-Q8_0.gguf",
        "2188ac1deca4b77dffefd603c2776a9d76d9d74ec01841392982ebb840b09135",
        "https://huggingface.co/ggml-org/embeddinggemma-2-GGUF/resolve/6ea3e3a309d12a4779cfda98b8c19800d2d5da71/embeddinggemma-2-Q8_0.gguf",
    ),
}

# These arithmetic/reduction ops encode Metal compute kernels. Device discovery,
# model placement, view/noop nodes and copies alone do not prove GPU computation.
METAL_COMPUTE_OPS = frozenset({
    "ADD", "ADD1", "SUB", "MUL", "DIV", "SCALE", "MUL_MAT", "MUL_MAT_ID",
    "RMS_NORM", "NORM", "GROUP_NORM", "L2_NORM", "SOFT_MAX", "FLASH_ATTN_EXT",
    "ROPE", "UNARY", "GLU", "SUM", "SUM_ROWS", "MEAN",
})


def metal_compute_evidence(stderr):
    # This diagnostic is emitted inside ggml_metal_op_encode_impl only after
    # checking device support and GGML_TENSOR_FLAG_COMPUTE. infer() calls this
    # after the probe succeeds and retrieves its synchronized embedding.
    nodes = re.finditer(
        r"^ggml_metal_op_encode_impl: node\[\s*\d+\] -\s+([A-Z0-9_]+)\s+([^\n]*)$",
        stderr, re.MULTILINE)
    counts = Counter(match[1] for match in nodes
                     if match[1] in METAL_COMPUTE_OPS and "(noop)" not in match[2])
    if not counts:
        raise RuntimeError("Metal test did not encode any verified compute operation")
    return {"diagnostic": "GGML_METAL_GRAPH_DEBUG=1",
            "encoded_compute_nodes": sum(counts.values()), "operations": dict(sorted(counts.items()))}


def model_file(cache, kind="embeddinggemma"):
    name, expected, url = MODELS[kind]
    cache.mkdir(parents=True, exist_ok=True)
    model = cache / name
    if not model.exists():
        with tempfile.NamedTemporaryFile(dir=cache, delete=False) as stream:
            temporary = Path(stream.name)
        try:
            subprocess.run(["curl.exe" if os.name == "nt" else "curl", "--fail", "--location", "--retry", "3",
                            "--max-time", "900", "--output", str(temporary), url], check=True)
            if digest(temporary) != expected:
                raise RuntimeError("Model checksum mismatch")
            temporary.replace(model)
        finally:
            temporary.unlink(missing_ok=True)
    if digest(model) != expected:
        raise RuntimeError("Cached model checksum mismatch")
    return model


def infer(probe, bundle, model, mode, logs):
    env = os.environ.copy()
    if mode == "metal":
        # Log real encoded graph nodes without changing scheduling or enabling
        # expensive GPU capture. Unsupported ops may still run on the CPU.
        env["GGML_METAL_GRAPH_DEBUG"] = "1"
    if os.name == "nt":
        env["PATH"] = str(bundle / "lib") + os.pathsep + env["PATH"]
        if mode == "cpu-file":
            # A registered CPU backend must keep core initialization from
            # scanning this GPU override during an explicit CPU-only test.
            env["GGML_BACKEND_PATH"] = str(bundle / "lib/ggml-cuda.dll")
    elif "linux" in os.sys.platform:
        env["LD_LIBRARY_PATH"] = str(bundle / "lib") + os.pathsep + env.get("LD_LIBRARY_PATH", "")
    result = subprocess.run([str(probe), str(bundle), str(model), mode], env=env,
                            stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True,
                            encoding="utf-8", errors="replace", timeout=600)
    logs.mkdir(parents=True, exist_ok=True)
    (logs / f"{mode}.stderr.log").write_text(result.stderr, encoding="utf-8")
    (logs / f"{mode}.stdout.log").write_text(result.stdout, encoding="utf-8")
    if result.returncode:
        print(result.stderr, end="", flush=True)
    else:
        print("\n".join(line for line in result.stderr.splitlines()
                        if re.search(r"available device|offloaded|loaded CUDA backend", line)), flush=True)
    result.check_returncode()
    output = json.loads(result.stdout.strip().splitlines()[-1])
    if output["dimension"] != 768 or output["norm"] <= 0 or not all(math.isfinite(v) for v in output["embedding"]):
        raise RuntimeError("Invalid real embedding")
    offloaded = re.search(r"offloaded ([1-9]\d*)/\d+ layers to GPU", result.stderr)
    cpu_only = mode in ("cpu", "cpu-file")
    if cpu_only and offloaded:
        raise RuntimeError("CPU test unexpectedly offloaded layers")
    if not cpu_only and not offloaded:
        raise RuntimeError("GPU selection without actual layer offload is not sufficient")
    if mode == "metal":
        output["metal_compute"] = metal_compute_evidence(result.stderr)
    if mode.startswith("cuda"):
        paths = re.findall(r"loaded CUDA backend from ([^\n]+)", result.stderr)
        normalized = [path.replace("\\", "/").lower() for path in paths]
        if not normalized or any(("/cuda12/" in path) != (mode == "cuda12") for path in normalized):
            raise RuntimeError(f"Wrong CUDA plugin was loaded: {paths}")
    return output


def unicode_cpu_inference(probe, bundle, model, logs, reference):
    # Keep the complete verified payload on the same volume. Hardlinks avoid
    # copying multi-GB CUDA binaries; the probe only reads these files.
    with tempfile.TemporaryDirectory(prefix="unicode-backend-", dir=bundle.parent) as temporary:
        relocated = Path(temporary) / "安装 with spaces" / "bundle"
        shutil.copytree(bundle, relocated, copy_function=os.link)
        verify(relocated)
        output = infer(probe, relocated, model, "cpu-file", logs)
        path = Path(output["cpu_backend_file"])
        if path.parent != relocated / "lib" or "安装 with spaces" not in path.parts:
            raise RuntimeError("CPU single-file probe did not use the Unicode SDK path")
        cosine = sum(a * b for a, b in zip(reference["embedding"], output["embedding"])) / (
            reference["norm"] * output["norm"])
        if cosine < 0.999:
            raise RuntimeError(f"Unicode CPU backend embedding disagreement: cosine={cosine}")
        return {"path": str(path), "dimension": output["dimension"], "cosine_similarity": cosine}


def main():
    for stream in (sys.stdout, sys.stderr):
        if hasattr(stream, "reconfigure"):
            stream.reconfigure(encoding="utf-8")
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--bundle", type=Path, default=Path("target/native/bundle"))
    parser.add_argument("--probe", type=Path)
    parser.add_argument("--model-cache", type=Path, default=Path("target/models"))
    parser.add_argument("--model", type=Path, help="Use existing weights, still checked against the pinned SHA256")
    parser.add_argument("--logs", type=Path, default=Path("target/evidence"))
    parser.add_argument("--mode", choices=["cpu", "cuda12", "cuda13", "metal"], default="cpu")
    parser.add_argument("--model-kind", choices=MODELS, default="embeddinggemma")
    args = parser.parse_args()
    _, expected, _ = MODELS[args.model_kind]
    bundle = args.bundle.resolve()
    manifest = verify(bundle)
    probe = args.probe or bundle.parent / "probe" / ("native-smoke.exe" if os.name == "nt" else "native-smoke")
    model = args.model.resolve() if args.model else model_file(args.model_cache.resolve(), args.model_kind)
    if digest(model) != expected:
        raise RuntimeError("Model checksum mismatch")
    cpu = infer(probe.resolve(), bundle, model, "cpu", args.logs)
    evidence = {"model_kind": args.model_kind, "model_sha256": expected, "manifest_sha256": digest(bundle / "manifest.json"),
                "cpu_dimension": cpu["dimension"], "mode": args.mode}
    if os.name == "nt" and manifest["variant"] == "cuda":
        evidence["unicode_cpu_backend"] = unicode_cpu_inference(
            probe.resolve(), bundle, model, args.logs, cpu)
    if args.mode != "cpu":
        gpu = infer(probe.resolve(), bundle, model, args.mode, args.logs)
        dot = sum(a * b for a, b in zip(cpu["embedding"], gpu["embedding"]))
        cosine = dot / (cpu["norm"] * gpu["norm"])
        if cosine < 0.999:
            raise RuntimeError(f"CPU/GPU embedding disagreement: cosine={cosine}")
        evidence["cosine_similarity"] = cosine
        if args.mode == "metal":
            evidence["metal_compute"] = gpu["metal_compute"]
    (args.logs / "result.json").write_text(json.dumps(evidence, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(evidence), flush=True)


if __name__ == "__main__":
    main()

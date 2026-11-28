#!/usr/bin/env python3
"""Audit native dependencies, Linux ABI ceilings, and macOS deployment targets."""
import argparse
from collections import Counter
import json
import os
from pathlib import Path
import re
import subprocess
from runtime import LINUX_ABI, MACOS_DEPLOYMENT_TARGETS, digest, verify

LINUX_LIMITS = LINUX_ABI


def required_versions(text):
    """Read imports only: exported version definitions are not requirements."""
    requirements = set()
    in_needs = False
    for line in text.splitlines():
        if re.match(r"^Version .* section ", line):
            in_needs = line.startswith("Version needs section ")
        if in_needs:
            requirement = re.search(r"\bName: ((?:GLIBC|GLIBCXX|CXXABI)_\S+)\s+Flags: (.*?)\s+Version:", line)
            if requirement and "WEAK" not in requirement[2].upper().split():
                requirements.add(requirement[1])
    return sorted(requirements)


def check_versions(requirements, label):
    for name in requirements:
        family, version = name.split("_", 1)
        limit = LINUX_LIMITS[family]
        if (not re.fullmatch(r"\d+(?:\.\d+)+", version)
                or tuple(map(int, version.split("."))) > tuple(map(int, limit.split(".")))):
            raise RuntimeError(f"Linux glibc 2.28 ABI exceeded: {label} needs {name}; maximum {family}_{limit}")


def readelf(path, option):
    return subprocess.check_output(["readelf", option, "--wide", str(path)],
                                   text=True, env={**os.environ, "LC_ALL": "C"})


def macos_deployment_versions(text, label, limit):
    """Check every Mach-O member, including assembly objects in static archives."""
    headers = list(re.finditer(r"^([^\s].*):\s*$", text, flags=re.M))
    if not headers:
        raise RuntimeError(f"Missing Mach-O objects in macOS deployment audit: {label}")
    requirements = []
    ceiling = tuple(map(int, limit.split("."))) + (0,) * (3 - len(limit.split(".")))
    for index, header in enumerate(headers):
        member = header[1]
        end = headers[index + 1].start() if index + 1 < len(headers) else len(text)
        body = text[header.end():end]
        deployment = []
        for command in re.split(r"^Load command \d+\s*$", body, flags=re.M):
            kind = re.search(r"^\s*cmd (LC_BUILD_VERSION|LC_VERSION_MIN_\S+)\s*$", command, flags=re.M)
            if not kind:
                continue
            if kind[1] == "LC_BUILD_VERSION":
                platform = re.search(r"^\s*platform (\S+)\s*$", command, flags=re.M)
                if not platform or platform[1].lower() not in ("1", "macos"):
                    raise RuntimeError(f"Non-macOS Mach-O platform in {label}: {member}")
                field = "minos"
            elif kind[1] == "LC_VERSION_MIN_MACOSX":
                field = "version"
            else:
                raise RuntimeError(f"Non-macOS Mach-O platform in {label}: {member}")
            version = re.search(rf"^\s*{field} (\d+(?:\.\d+){{1,2}})\s*$", command, flags=re.M)
            if not version or int(version[1].split(".")[0]) == 0:
                raise RuntimeError(f"Invalid macOS deployment version in {label}: {member}")
            deployment.append(version[1])
        if len(deployment) != 1:
            raise RuntimeError(f"Expected one macOS deployment version in {label}: {member}")
        minimum = deployment[0]
        value = tuple(map(int, minimum.split("."))) + (0,) * (3 - len(minimum.split(".")))
        if value > ceiling:
            raise RuntimeError(f"macOS deployment target exceeded: {label}: {member} needs {minimum}; maximum {limit}")
        requirements.append({"object": member, "minimum": minimum})
    return requirements


def audit(bundle, logs, probe=None):
    manifest = verify(bundle)
    logs.mkdir(parents=True, exist_ok=True)
    evidence = []
    versions = {}
    linux = "linux" in manifest["target"]
    macos = manifest["target"] in MACOS_DEPLOYMENT_TARGETS
    files = sorted(path for path in (bundle / "lib").rglob("*") if path.is_file())
    if linux or macos:
        # Static SDK members acquire symbol versions at final link. Audit an
        # independently linked consumer as well as every shared core/plugin.
        probe = probe or bundle.parent / "probe" / "native-smoke"
        if not probe.is_file():
            platform = "Linux ABI" if linux else "macOS deployment"
            raise RuntimeError(f"{platform} audit requires the external-mode consumer: {probe}")
        files.append(probe)
    for path in files:
        relative = "probe/native-smoke" if path == probe else path.relative_to(bundle).as_posix()
        if macos and (path.suffix in (".a", ".dylib") or path == probe):
            text = subprocess.check_output(["otool", "-l", str(path)], text=True,
                                           env={**os.environ, "LC_ALL": "C"})
            versions[relative] = macos_deployment_versions(text, relative, MACOS_DEPLOYMENT_TARGETS[manifest["target"]])
            if path.suffix == ".a":
                # Require inventory parity so no archive member can be skipped.
                members = subprocess.check_output(["ar", "-t", str(path)], text=True).splitlines()
                members = [name for name in members if not re.fullmatch(r"__\.SYMDEF(?:_64)?(?: SORTED)?", name)]
                parsed = []
                for entry in versions[relative]:
                    match = re.fullmatch(re.escape(str(path)) + r"\((.*)\)", entry["object"])
                    if not match:
                        raise RuntimeError(f"Unexpected Mach-O archive member in {relative}: {entry['object']}")
                    parsed.append(match[1])
                if Counter(members) != Counter(parsed):
                    raise RuntimeError(f"Missing Mach-O deployment metadata for archive members: {relative}")
            evidence.append(f"=== {relative}\n" + json.dumps(versions[relative], indent=2))
        elif ".so" in path.name or path == probe:
            text = readelf(path, "--dynamic")
            evidence.append(f"=== {relative}\n{text}")
            imports = re.findall(r"\(NEEDED\).*?\[([^]]+)\]", text)
            rpath = re.findall(r"\((?:RPATH|RUNPATH)\).*?\[([^]]+)\]", text)
            if path != probe and rpath != ["$ORIGIN/.." if "/cuda12/" in relative else "$ORIGIN"]:
                raise RuntimeError(f"Non-relocatable RPATH: {relative}: {rpath}")
            if "ggml-cuda" in path.name:
                major = "12" if "/cuda12/" in relative else "13"
                if not any(name.startswith("libcublas.so." + major) for name in imports):
                    raise RuntimeError(f"Wrong CUDA imports: {relative}: {imports}")
            elif any(re.match(r"lib(cuda|cudart|cublas)", name) for name in imports):
                raise RuntimeError(f"Core/CPU library directly depends on CUDA: {relative}")
            text = readelf(path, "--version-info")
            evidence.append(f"=== {relative} symbol versions\n{text}")
            versions[relative] = required_versions(text)
            check_versions(versions[relative], relative)
        elif path.suffix == ".dll":
            text = subprocess.check_output(["dumpbin", "/DEPENDENTS", str(path)], text=True, errors="replace")
            evidence.append(f"=== {relative}\n{text}")
            imports = re.findall(r"^\s+(\S+\.dll)\s*$", text, flags=re.M | re.I)
            if "ggml-cuda" in path.name:
                major = "12" if "/cuda12/" in relative else "13"
                if f"cublas64_{major}.dll" not in [name.lower() for name in imports]:
                    raise RuntimeError(f"Wrong CUDA imports: {relative}: {imports}")
            elif any(re.match(r"(?:nvcuda|cudart|cublas)", name, re.I) for name in imports):
                raise RuntimeError(f"Core/CPU DLL directly depends on CUDA: {relative}")
    (logs / "native-imports.txt").write_text("\n".join(evidence), encoding="utf-8")
    if linux:
        (logs / "linux-abi.json").write_text(json.dumps({"limits": LINUX_LIMITS,
            "requirements": versions}, indent=2) + "\n", encoding="utf-8")
    if macos:
        (logs / "macos-deployment.json").write_text(json.dumps({
            "target": manifest["target"], "manifest_sha256": digest(bundle / "manifest.json"),
            "maximum_deployment_target": MACOS_DEPLOYMENT_TARGETS[manifest["target"]],
            "files": versions,
        }, indent=2) + "\n", encoding="utf-8")
    print(f"Audited {len(files)} native files; platform contract verified")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--bundle", type=Path, required=True)
    parser.add_argument("--logs", type=Path, required=True)
    parser.add_argument("--probe", type=Path)
    args = parser.parse_args()
    audit(args.bundle, args.logs, args.probe)


if __name__ == "__main__":
    main()

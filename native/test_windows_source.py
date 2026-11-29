import hashlib
from pathlib import Path
import tarfile
import tempfile
import unittest
from unittest.mock import patch

from reuse import repack
from runtime import (REVISION, digest, fallback, source_from_build, source_identity,
                     verify, verify_source, write_json)
import test_runtime


class WindowsSourceTests(unittest.TestCase):
    target = "x86_64-pc-windows-msvc"

    def source_fixture(self, root):
        source = root / "source"
        name = "ggml/src/ggml-backend-reg.cpp"
        file = source / name
        file.parent.mkdir(parents=True)
        file.write_bytes(b"patched source fixture")
        encoded = name.encode()
        tree = hashlib.sha256(len(encoded).to_bytes(8, "big") + encoded + digest(file).encode()).hexdigest()
        metadata = root / "windows-source-patch.json"
        write_json(metadata, {"id": "ggml-backend-load-utf8-v1", "base_revision": REVISION,
            "file": name, "original_sha256": "1" * 64, "patched_sha256": digest(file), "tree_sha256": tree})
        out = root / "build/out"
        out.mkdir(parents=True)
        cargo = {"source_dir": str(source), "source_revision": REVISION,
                 "source_tree_sha256": tree, "source_patch": "ggml-backend-load-utf8-v1",
                 "source_patch_sha256": digest(metadata)}
        return source, metadata, out, cargo

    def test_windows_source_requires_exact_tree_file_and_cargo_patch_metadata(self):
        with tempfile.TemporaryDirectory() as temp:
            source, metadata, out, cargo = self.source_fixture(Path(temp))
            with patch("runtime.WINDOWS_SOURCE_PATCH", metadata):
                def write_cargo(values):
                    (out.parent / "output").write_text("".join(f"cargo:{key}={value}\n" for key, value in values.items()))
                write_cargo(cargo)
                self.assertEqual(source_from_build(out, self.target), source)
                for key in ("source_tree_sha256", "source_patch", "source_patch_sha256"):
                    for missing in (False, True):
                        changed = dict(cargo)
                        if missing:
                            del changed[key]
                        else:
                            changed[key] = "wrong"
                        with self.subTest(key=key, missing=missing):
                            write_cargo(changed)
                            with self.assertRaisesRegex(RuntimeError, "locked source tree/patch"):
                                source_from_build(out, self.target)
                write_cargo(cargo)
                with self.assertRaisesRegex(RuntimeError, "locked source tree/patch"):
                    source_from_build(out, "x86_64-unknown-linux-gnu")
                (source / "ggml/src/ggml-backend-reg.cpp").write_bytes(b"unpatched or tampered")
                with self.assertRaisesRegex(RuntimeError, "source tree mismatch"):
                    verify_source(source, self.target)

    def test_windows_patch_manifest_cannot_be_missing_or_tampered_even_in_legacy_mode(self):
        with tempfile.TemporaryDirectory() as temp:
            bundle = test_runtime.ContractTests().fixture_bundle(Path(temp) / "bundle", self.target, "cpu")
            original = verify(bundle)
            for key, value in (("source_patch", None), ("source_tree_sha256", "0" * 64),
                               ("source_patch", {**original["source_patch"], "metadata_sha256": "0" * 64})):
                changed = {**original, key: value}
                if value is None:
                    del changed[key]
                write_json(bundle / "manifest.json", changed)
                for legacy in (False, True):
                    with self.subTest(key=key, legacy=legacy), self.assertRaisesRegex(RuntimeError, "Windows source patch provenance"):
                        verify(bundle, allow_legacy=legacy)

    def test_r2_windows_payload_is_readable_but_cannot_be_relabelled_as_fixed(self):
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)
            bundle = test_runtime.ContractTests().fixture_bundle(root / "bundle", self.target, "cpu")
            manifest = verify(bundle)
            manifest["release"] = "zvec-0.1.162-r2"
            del manifest["source_patch"]
            del manifest["source_tree_sha256"]
            write_json(bundle / "manifest.json", manifest)
            self.assertEqual(verify(bundle, allow_legacy=True), manifest)
            archive = root / "r2.tar.gz"
            with tarfile.open(archive, "w:gz") as stream:
                for file in bundle.rglob("*"):
                    if file.is_file():
                        stream.add(file, arcname=file.relative_to(bundle).as_posix())
            with self.assertRaisesRegex(RuntimeError, "Windows source patch provenance"):
                repack(archive, root / "rejected", self.target, "cpu", "1" * 40, {}, "2" * 40)

    def test_non_windows_payload_cannot_claim_windows_patch(self):
        with tempfile.TemporaryDirectory() as temp:
            bundle = test_runtime.ContractTests().fixture_bundle(Path(temp) / "bundle", "aarch64-unknown-linux-gnu", "cpu")
            manifest = verify(bundle)
            manifest["source_patch"] = source_identity(self.target)["source_patch"]
            write_json(bundle / "manifest.json", manifest)
            with self.assertRaisesRegex(RuntimeError, "Unexpected source patch"):
                verify(bundle)

    def test_cuda12_rejects_mismatched_primary_target_or_patch_before_compiling(self):
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)
            bundle = test_runtime.ContractTests().fixture_bundle(root / "bundle", self.target, "cuda")
            build = root / "build"
            build.mkdir()
            record = {"revision": REVISION, "target": self.target, "path": str(root / "source"),
                      **source_identity(self.target)}
            for change in ({"target": "x86_64-unknown-linux-gnu"}, {"source_patch": None},
                           {"source_tree_sha256": "0" * 64}):
                write_json(build / "source-root.json", {**record, **change})
                with self.subTest(change=change), patch("runtime.subprocess.check_output") as compile:
                    with self.assertRaises(RuntimeError):
                        fallback(bundle, build, root / "cuda")
                    compile.assert_not_called()

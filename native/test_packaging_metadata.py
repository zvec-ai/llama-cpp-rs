import json
from pathlib import Path
import tempfile
import unittest

from runtime import (ROOT, CRATE_VERSION, RELEASE, REVISION, bindings_sha256,
                     collect_libraries, package, seal, source_identity, verify, write_json)


class PackagingMetadataTests(unittest.TestCase):
    def fixture_bundle(self, root):
        target = "x86_64-pc-windows-msvc"
        entry = json.loads((ROOT / "native/contracts/fixtures/runtime-lock.json").read_text())["targets"][target]["cpu"]
        (root / "lib").mkdir(parents=True)
        (root / "lib/llama.lib").write_bytes(b"native library fixture")
        write_json(root / "manifest.json", {
            "schema": 2, "bindings_sha256": bindings_sha256(), "crate_version": CRATE_VERSION,
            "release": RELEASE, "variant": "cpu", "llama_cpp_revision": REVISION,
            "target": target, "features": entry["features"], "linkage": "static",
            **source_identity(target),
            "primary_cmake": entry["cmake"],
        })
        seal(root)
        verify(root)
        return root

    def test_collection_keeps_native_libraries_and_excludes_cache_metadata(self):
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)
            out, bundle = root / "build/out", root / "bundle"
            payloads = {"libggml.a": b"static", "libllama.so": b"shared",
                        "libllama.so.1.2": b"versioned", "llama.lib": b"import",
                        "ggml-cuda.dll": b"windows", "libllama.dylib": b"macos"}
            locations = [out, out / "lib", out / "lib64", out / "backends",
                         out / "build/bin/Release", out / "build/common"]
            for directory, (name, contents) in zip(locations, payloads.items()):
                directory.mkdir(parents=True, exist_ok=True)
                (directory / name).write_bytes(contents)
                (directory / ("._" + name)).write_bytes(b"AppleDouble metadata")
            (out / "build-output.txt").write_text("not a runtime library")
            collect_libraries(out, bundle)
            self.assertEqual({path.name: path.read_bytes() for path in (bundle / "lib").iterdir()}, payloads)

    def test_verify_rejects_even_checksummed_appledouble_files(self):
        for name in ("lib/._llama.lib", "licenses/._license", "._manifest.json"):
            with self.subTest(name=name), tempfile.TemporaryDirectory() as temp:
                bundle = self.fixture_bundle(Path(temp) / "bundle")
                sidecar = bundle / name
                sidecar.parent.mkdir(parents=True, exist_ok=True)
                sidecar.write_bytes(b"AppleDouble metadata")
                seal(bundle)
                for legacy in (False, True):
                    with self.assertRaisesRegex(RuntimeError, "AppleDouble metadata is not an SDK payload"):
                        verify(bundle, allow_legacy=legacy)

    def test_package_rejects_unlisted_metadata_or_metadata_directories(self):
        for name, directory in (("lib/._llama.lib", False), ("lib/._cached", True)):
            with self.subTest(name=name), tempfile.TemporaryDirectory() as temp:
                root = Path(temp)
                bundle = self.fixture_bundle(root / "bundle")
                sidecar = bundle / name
                if directory:
                    sidecar.mkdir()
                else:
                    sidecar.write_bytes(b"metadata restored after sealing")
                with self.assertRaisesRegex(RuntimeError, "AppleDouble metadata is not an SDK payload"):
                    package(bundle, root / "dist")
                self.assertFalse((root / "dist").exists())

from pathlib import Path
import json
import tarfile
import tempfile
import unittest
from unittest.mock import patch

from reuse import repack
from runtime import RELEASE, digest, package, verify, source_identity
import test_runtime


class ReuseRevisionTests(unittest.TestCase):
    target = "aarch64-unknown-linux-gnu"
    variant = "cpu"

    def repacked_fixture(self, root):
        bundle = test_runtime.ContractTests().fixture_bundle(root / "original", self.target, self.variant)
        original = verify(bundle)
        package(bundle, root / "original-dist")
        archive = next((root / "original-dist").glob("*.tar.gz"))
        first = repack(archive, root / "first", self.target, self.variant, "1" * 40,
                       {"run": "https://example.test/original-run", "artifact_id": 1}, "2" * 40)
        package(root / "first", root / "first-dist")
        return original, first, next((root / "first-dist").glob("*.tar.gz"))

    def test_nested_repack_preserves_native_build_payload_and_provenance(self):
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            original, first, archive = self.repacked_fixture(root)
            second = repack(archive, root / "second", self.target, self.variant, "2" * 40,
                            {"run": "https://example.test/repack-run", "artifact_id": 2}, "3" * 40)
            self.assertEqual(second["source_commit"], original["source_commit"])
            self.assertEqual(second["files"], original["files"])
            self.assertEqual(second["packaging_commit"], "3" * 40)
            self.assertEqual(second["provenance"]["artifact_commit"], "2" * 40)
            self.assertEqual(second["provenance"]["previous"], first["provenance"])
            self.assertEqual(second["provenance"]["manifest_sha256"], digest(root / "first/manifest.json"))
            self.assertEqual(second["provenance"]["archive_sha256"], digest(archive))

    def check_legacy_repack(self, release):
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            # Restore release constants before verifying the current repack; native
            # payloads and their original build commit must not be rewritten.
            with patch("runtime.RELEASE", release), \
                    patch("reuse.RELEASE", release), \
                    patch("test_runtime.RELEASE", release):
                original, first, archive = self.repacked_fixture(root)
            with tarfile.open(archive, "r:gz") as packed:
                self.assertEqual(json.load(packed.extractfile("manifest.json"))["release"],
                                 release)
            converted = repack(archive, root / "current", self.target, self.variant, "2" * 40,
                               {"run": "https://example.test/legacy-run", "artifact_id": 2}, "3" * 40)
            if "windows" in self.target:
                self.assertEqual(converted["source_patch"], source_identity(self.target)["source_patch"])
            self.assertEqual(converted["release"], RELEASE)
            self.assertNotEqual(converted["release"], first["release"])
            self.assertEqual(converted["source_commit"], original["source_commit"])
            self.assertEqual(converted["files"], original["files"])
            self.assertEqual(converted["provenance"]["previous"], first["provenance"])
            self.assertEqual(converted["provenance"]["original_release"], release)
            self.assertEqual(converted["provenance"]["manifest_sha256"], digest(root / "first/manifest.json"))
            self.assertEqual(converted["provenance"]["archive_sha256"], digest(archive))

    def test_legacy_non_windows_reuse_preserves_payload_and_provenance(self):
        for release in ("zvec-0.1.162-r1", "zvec-0.1.162-r2", "zvec-0.1.162-r3"):
            with self.subTest(release=release):
                self.check_legacy_repack(release)

    def test_r3_windows_reuse_retains_verified_unicode_patch(self):
        for target, variant in (("x86_64-pc-windows-msvc", "cpu"),
                                ("x86_64-pc-windows-msvc", "cuda"),
                                ("aarch64-pc-windows-msvc", "cpu")):
            with self.subTest(target=target, variant=variant):
                self.target, self.variant = target, variant
                self.check_legacy_repack("zvec-0.1.162-r3")

    def test_repacked_artifact_must_match_workflow_packaging_commit(self):
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            _, _, archive = self.repacked_fixture(root)
            # The original native build does not identify the later workflow
            # whose artifact is being reused.
            for index, wrong_commit in enumerate(("1" * 40, "4" * 40)):
                with self.subTest(commit=wrong_commit), self.assertRaisesRegex(RuntimeError, "source run"):
                    repack(archive, root / f"rejected-{index}", self.target, self.variant,
                           wrong_commit, {"run": "wrong"}, "3" * 40)


if __name__ == "__main__":
    unittest.main()

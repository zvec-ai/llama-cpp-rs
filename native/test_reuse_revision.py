from pathlib import Path
import json
import tarfile
import tempfile
import unittest
from unittest.mock import patch

from reuse import repack
from runtime import RELEASE, digest, package, verify
import test_runtime


class ReuseRevisionTests(unittest.TestCase):
    target = "aarch64-pc-windows-msvc"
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

    def test_r1_archive_is_repackaged_without_changing_native_build_or_payload(self):
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            # Construct the original and repackaged r1 archives using the old
            # release constant; restore all constants before testing r2 reuse.
            with patch("runtime.RELEASE", "zvec-0.1.162-r1"), \
                    patch("reuse.RELEASE", "zvec-0.1.162-r1"), \
                    patch("test_runtime.RELEASE", "zvec-0.1.162-r1"):
                original, first, archive = self.repacked_fixture(root)
            with tarfile.open(archive, "r:gz") as packed:
                self.assertEqual(json.load(packed.extractfile("manifest.json"))["release"],
                                 "zvec-0.1.162-r1")
            converted = repack(archive, root / "r2", self.target, self.variant, "2" * 40,
                               {"run": "https://example.test/r1-run", "artifact_id": 2}, "3" * 40)
            self.assertEqual(converted["release"], RELEASE)
            self.assertNotEqual(converted["release"], first["release"])
            self.assertEqual(converted["source_commit"], original["source_commit"])
            self.assertEqual(converted["files"], original["files"])
            self.assertEqual(converted["provenance"]["previous"], first["provenance"])
            self.assertEqual(converted["provenance"]["original_release"], "zvec-0.1.162-r1")
            self.assertEqual(converted["provenance"]["manifest_sha256"], digest(root / "first/manifest.json"))
            self.assertEqual(converted["provenance"]["archive_sha256"], digest(archive))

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

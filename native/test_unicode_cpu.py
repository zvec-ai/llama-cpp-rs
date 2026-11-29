import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import e2e


class UnicodeCpuEvidenceTests(unittest.TestCase):
    def test_private_unicode_bundle_and_evidence(self):
        with tempfile.TemporaryDirectory() as temporary:
            bundle = Path(temporary) / "bundle"
            (bundle / "lib").mkdir(parents=True)
            original = bundle / "lib/ggml-cpu-test.dll"
            original.write_bytes(b"verified payload")
            reference = {"embedding": [1.0, 0.0], "norm": 1.0}

            def infer(_probe, relocated, _model, mode, _logs):
                self.assertEqual(mode, "cpu-file")
                copied = relocated / "lib/ggml-cpu-test.dll"
                self.assertTrue(copied.samefile(original))
                self.assertIn("安装 with spaces", copied.parts)
                return {**reference, "dimension": 768, "cpu_backend_file": str(copied)}

            with patch.object(e2e, "verify") as verify, patch.object(e2e, "infer", side_effect=infer):
                evidence = e2e.unicode_cpu_inference(Path("probe"), bundle, Path("model"),
                                                    Path("logs"), reference)
            self.assertEqual(evidence["cosine_similarity"], 1.0)
            self.assertEqual(evidence["dimension"], 768)
            verify.assert_called_once()
            self.assertFalse(Path(evidence["path"]).exists())
            self.assertEqual(original.read_bytes(), b"verified payload")
            self.assertEqual(list(Path(temporary).iterdir()), [bundle])

    def test_wrong_path_and_disagreeing_embedding_are_rejected(self):
        for wrong_path in (False, True):
            with self.subTest(wrong_path=wrong_path), tempfile.TemporaryDirectory() as temporary:
                bundle = Path(temporary) / "bundle"
                bundle.mkdir()

                def infer(_probe, relocated, _model, _mode, _logs):
                    path = (bundle if wrong_path else relocated) / "lib/ggml-cpu-test.dll"
                    return {"embedding": [0.0, 1.0], "norm": 1.0, "dimension": 768,
                            "cpu_backend_file": str(path)}

                with patch.object(e2e, "verify"), patch.object(e2e, "infer", side_effect=infer):
                    with self.assertRaisesRegex(RuntimeError, "Unicode SDK path|embedding disagreement"):
                        e2e.unicode_cpu_inference(Path("probe"), bundle, Path("model"), Path("logs"),
                                                  {"embedding": [1.0, 0.0], "norm": 1.0})
                self.assertEqual(list(Path(temporary).iterdir()), [bundle])


if __name__ == "__main__":
    unittest.main()

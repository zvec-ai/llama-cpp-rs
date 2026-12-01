import json
from pathlib import Path
import subprocess
import tempfile
import unittest
from unittest.mock import patch

import e2e


class MetalComputeEvidenceTests(unittest.TestCase):
    def test_counts_compute_nodes_and_ignores_views_and_copies(self):
        evidence = e2e.metal_compute_evidence("""
ggml_metal_op_encode_impl: node[    1] - MUL          inp_scaled   (concurrent)
ggml_metal_op_encode_impl: node[    2] - VIEW         (noop)
ggml_metal_op_encode_impl: node[    3] - CPY          input-copy
ggml_metal_op_encode_impl: node[    4] - MUL          ffn-0
ggml_metal_op_encode_impl: node[   12] - ROPE         Qcur-0       (concurrent)
""")
        self.assertEqual(evidence, {
            "diagnostic": "GGML_METAL_GRAPH_DEBUG=1",
            "encoded_compute_nodes": 3, "operations": {"MUL": 2, "ROPE": 1},
        })

    def test_partial_gpu_compute_is_valid_without_matrix_multiplication(self):
        evidence = e2e.metal_compute_evidence(
            "ggml_metal_op_encode_impl: node[   12] - ROPE         Qcur-0\n")
        self.assertEqual(evidence["operations"], {"ROPE": 1})

    def test_placement_noops_copies_and_unrecognized_diagnostics_do_not_pass(self):
        logs = [
            "available device: 0 MTL0\nload_tensors: offloaded 25/25 layers to GPU\n",
            "ggml_metal_op_encode_impl: node[ 1] - VIEW (noop)\n"
            "ggml_metal_op_encode_impl: node[ 2] - CPY copy\n"
            "ggml_metal_op_encode_impl: node[ 3] - CONT copy\n",
            "ggml_metal_op_encode_impl: node[ 1] - MUL (noop)\n",
            "ggml_cpu_compute: node[ 1] - MUL input\n",
            "ggml_metal_op_encode_impl: node[ 1] - UNKNOWN input\n",
        ]
        for stderr in logs:
            with self.subTest(stderr=stderr), self.assertRaisesRegex(RuntimeError, "compute operation"):
                e2e.metal_compute_evidence(stderr)

    def test_infer_enables_diagnostics_and_retains_compute_evidence(self):
        stderr = ("load_tensors: offloaded 25/25 layers to GPU\n"
                  "ggml_metal_op_encode_impl: node[ 1] - MUL inp_scaled\n")
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            result = subprocess.CompletedProcess(
                ["probe"], 0, json.dumps({"dimension": 768, "norm": 1, "embedding": [1.0]}), stderr)
            with patch.object(e2e.subprocess, "run", return_value=result) as run:
                output = e2e.infer(root / "probe", root / "bundle", root / "model", "metal", root / "logs")
            self.assertEqual(run.call_args.kwargs["env"]["GGML_METAL_GRAPH_DEBUG"], "1")
            self.assertEqual(output["metal_compute"]["operations"], {"MUL": 1})
            self.assertEqual((root / "logs/metal.stderr.log").read_text(), stderr)

    def test_failed_probe_cannot_be_rescued_by_encoding_log(self):
        stderr = "ggml_metal_op_encode_impl: node[ 1] - MUL inp_scaled\n"
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            result = subprocess.CompletedProcess(["probe"], 1, "", stderr)
            with patch.object(e2e.subprocess, "run", return_value=result):
                with self.assertRaises(subprocess.CalledProcessError):
                    e2e.infer(root / "probe", root / "bundle", root / "model", "metal", root / "logs")


if __name__ == "__main__":
    unittest.main()

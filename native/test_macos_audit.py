import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

from audit import audit, macos_deployment_versions
from runtime import digest


def build_version(member="libllama.a(llama.cpp.o)", minimum="14.5", platform="1"):
    return f"""{member}:
Load command 0
      cmd LC_SEGMENT_64
  cmdsize 712
Load command 1
      cmd LC_BUILD_VERSION
  cmdsize 24
 platform {platform}
    minos {minimum}
      sdk 26.0
   ntools 0
"""


class MacosDeploymentTests(unittest.TestCase):
    def test_each_archive_object_is_audited_independent_of_sdk_version(self):
        text = "Archive : libllama.a\n" + build_version() + build_version("libllama.a(embedded.s.o)", "14.5.0", "MACOS")
        self.assertEqual(macos_deployment_versions(text, "libllama.a", "14.5"), [
            {"object": "libllama.a(llama.cpp.o)", "minimum": "14.5"},
            {"object": "libllama.a(embedded.s.o)", "minimum": "14.5.0"},
        ])
        with self.assertRaisesRegex(RuntimeError, r"embedded.s.o.*needs 15.5; maximum 14.5"):
            macos_deployment_versions(text.replace("minos 14.5.0", "minos 15.5"), "libllama.a", "14.5")

    def test_legacy_macos_command_and_numeric_comparison(self):
        text = """libggml.a(cpu.o):
Load command 0
      cmd LC_VERSION_MIN_MACOSX
  cmdsize 16
  version 10.9
      sdk 15.5
"""
        self.assertEqual(macos_deployment_versions(text, "libggml.a", "10.10")[0]["minimum"], "10.9")
        with self.assertRaisesRegex(RuntimeError, "needs 14.1; maximum 14.0"):
            macos_deployment_versions(text.replace("10.9", "14.1"), "libggml.a", "14.0")

    def test_missing_malformed_and_foreign_versions_are_rejected(self):
        bad = ["Archive : empty.a\n", "member.o:\nLoad command 0\n cmd LC_SEGMENT_64\n",
               build_version(minimum="n/a"), build_version(minimum="0.0"),
               build_version().replace("minos 14.5", "version 14.5"),
               build_version().replace(" platform 1\n", ""),
               build_version(platform="2"), build_version(platform="IOS"),
               build_version().replace("LC_BUILD_VERSION", "LC_VERSION_MIN_IPHONEOS"),
               build_version() + "Load command 2\n cmd LC_VERSION_MIN_MACOSX\n version 14.5\n"]
        for text in bad:
            with self.subTest(text=text), self.assertRaises(RuntimeError):
                macos_deployment_versions(text, "fixture", "14.5")
        with self.assertRaisesRegex(RuntimeError, "missing.o"):
            macos_deployment_versions(build_version() + "missing.o:\nLoad command 0\n cmd LC_SYMTAB\n", "fixture", "14.5")

    def test_static_sdk_requires_consumer_and_records_exact_manifest(self):
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)
            bundle = root / "bundle"
            (bundle / "lib").mkdir(parents=True)
            (bundle / "lib/libllama.a").write_bytes(b"archive fixture")
            manifest = {"target": "aarch64-apple-darwin"}
            (bundle / "manifest.json").write_text(json.dumps(manifest))
            with patch("audit.verify", return_value=manifest):
                with self.assertRaisesRegex(RuntimeError, "external-mode consumer"):
                    audit(bundle, root / "logs")
                probe = root / "probe/native-smoke"
                probe.parent.mkdir()
                probe.write_bytes(b"Mach-O fixture")

                def otool(arguments, **kwargs):
                    if arguments[:2] == ["ar", "-t"]:
                        return "__.SYMDEF\nllama.cpp.o\n"
                    self.assertEqual(arguments[:2], ["otool", "-l"])
                    return build_version(arguments[-1] + ("(llama.cpp.o)" if arguments[-1].endswith(".a") else ""))

                with patch("audit.subprocess.check_output", side_effect=otool) as command:
                    audit(bundle, root / "logs")
                self.assertEqual(command.call_count, 3)
                report = json.loads((root / "logs/macos-deployment.json").read_text())
                self.assertEqual(report["target"], manifest["target"])
                self.assertEqual(report["maximum_deployment_target"], "14.5")
                self.assertEqual(report["manifest_sha256"], digest(bundle / "manifest.json"))
                self.assertEqual(set(report["files"]), {"lib/libllama.a", "probe/native-smoke"})
                with patch("audit.subprocess.check_output", side_effect=lambda args, **kwargs:
                           build_version(args[-1], "15.5") if args[-1] == str(probe) else otool(args)):
                    with self.assertRaisesRegex(RuntimeError, "probe/native-smoke.*needs 15.5"):
                        audit(bundle, root / "logs")
                with patch("audit.subprocess.check_output", side_effect=lambda args, **kwargs:
                           "__.SYMDEF\nllama.cpp.o\ninvalid.o\n" if args[0] == "ar" else otool(args)):
                    with self.assertRaisesRegex(RuntimeError, "Missing Mach-O deployment metadata for archive members"):
                        audit(bundle, root / "logs")

    def test_intel_uses_its_separate_baseline_and_custom_probe(self):
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)
            bundle = root / "bundle"
            (bundle / "lib").mkdir(parents=True)
            (bundle / "lib/libllama.a").write_bytes(b"archive fixture")
            probe = root / "external-consumer"
            probe.write_bytes(b"Mach-O fixture")
            with patch("audit.verify", return_value={"target": "x86_64-apple-darwin"}), \
                    patch("audit.subprocess.check_output", return_value=build_version(minimum="14.5")):
                with self.assertRaisesRegex(RuntimeError, "needs 14.5; maximum 14.0"):
                    audit(bundle, root / "logs", probe)

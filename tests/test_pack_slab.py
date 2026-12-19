"""First-run checks without optional model packages."""
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest


class PackSlab(unittest.TestCase):
    def invoke(self, *args):
        tool = Path(__file__).resolve().parents[1] / "tools/pack_slab.py"
        result = subprocess.run([sys.executable, "-IS", tool, *args], capture_output=True, text=True)
        self.assertNotIn("Traceback", result.stderr)
        return result

    def test_help(self):
        for flag in ("-h", "--help"):
            result = self.invoke(flag)
            self.assertEqual(result.returncode, 0, result.stderr)
            self.assertIn("--full-lookup", result.stdout)
            self.assertIn("qwen35moe", result.stdout)

    def test_input_errors_before_import_or_creation(self):
        with tempfile.TemporaryDirectory() as tmp:
            model, out = Path(tmp) / "model.gguf", Path(tmp) / "bundle"
            self.assertIn("Input file not found", self.invoke(model, out, "--full").stderr)
            model.touch()
            self.assertIn("lookup.gguf", self.invoke(model, out, "--full-lookup", Path(tmp) / "lookup.gguf").stderr)
            self.assertIn("Bundle directory not found", self.invoke(model, out, "--verify-only").stderr)
            self.assertEqual(self.invoke(model, out, "--full", "--meta-only").returncode, 2)
            missing = self.invoke(model, out, "--full")
            self.assertNotEqual(missing.returncode, 0)
            self.assertIn("gguf and numpy", missing.stderr)
            self.assertFalse(out.exists())

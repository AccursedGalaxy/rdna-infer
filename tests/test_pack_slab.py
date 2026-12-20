"""First-run checks without optional model packages."""
from pathlib import Path
import subprocess
import sys
import tempfile
from types import SimpleNamespace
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
            self.assertIn("--second-shard", result.stdout)

    def test_nano_shard_order_and_completeness(self):
        from tools.pack_slab import merge_nano_shards

        def shard(index, start, end):
            meta = {"split.count": 2, "split.no": index, "split.tensors.count": 1048}
            fields = {k: SimpleNamespace(contents=lambda x=v: x) for k, v in meta.items()}
            return SimpleNamespace(fields=fields, tensors=[SimpleNamespace(name=str(i)) for i in range(start, end)])

        first = shard(0, 0, 952)
        second = shard(1, 952, 1048)
        with self.assertRaises(ValueError):
            merge_nano_shards(second, first)
        with self.assertRaises(ValueError):
            merge_nano_shards(first, shard(1, 951, 1047))
        with self.assertRaises(ValueError):
            merge_nano_shards(first, shard(1, 952, 1047))
        merge_nano_shards(first, second)
        self.assertEqual(len(first.tensors), 1048)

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

import json
from pathlib import Path
import re
from statistics import median
import subprocess
import sys
import tempfile
import unittest

ROOT = Path(__file__).resolve().parents[1]
RECEIPTS = ROOT / "benchmarks/receipts"


def runs(name):
    return json.loads((RECEIPTS / (name + ".json")).read_text())["runs"]


class ReceiptTests(unittest.TestCase):
    def test_chart(self):
        chat = {r["case"]: r for r in runs("qwen35-122b-chat")}
        for name, rate, total in (("rdna-nospec-uring", 24.08, 60.53),
                                  ("llama-cache-6144", 12.09, 110.23)):
            turns = chat[name]["turns"]
            self.assertEqual(median(t["client_decode_tok_s"] for t in turns), rate)
            self.assertEqual(round(sum(t["client_total_s"] for t in turns), 2), total)
        swift = {r["engine"]: r for r in runs("swift-opencode") if r["quant"] == "IQ3_XXS"}
        for engine, rate in (("rdna-infer", 102.3), ("llama.cpp", 33.6)):
            self.assertEqual(round(median(t["decode_tok_s"] for t in swift[engine]["turns"]), 1), rate)

    def test_terminal_bench(self):
        cases = runs("terminal-bench")
        self.assertEqual(len({(r["model"], r["task"]) for r in cases}), 15)
        self.assertEqual(sum(r["limit_seconds"] == 600 for r in cases), 9)
        for r in cases:
            tokens = sum(t["generated_tokens"] for t in r["turns"])
            weighted = sum(t["generated_tokens"] * t["decode_tok_s"] for t in r["turns"])
            self.assertEqual(round(weighted / tokens, 1), r["avg_decode_tok_s"])

    def test_receipt_links_and_fields(self):
        schema = json.loads((ROOT / "benchmarks/receipt.schema.json").read_text())
        for doc in ("README.md", "docs/BENCHMARKS.md", "benchmarks/README.md"):
            path = ROOT / doc
            for link in re.findall(r"\]\(([^)]*receipts/[^)]+\.json)\)", path.read_text()):
                self.assertTrue((path.parent / link).is_file(), link)
        for path in RECEIPTS.glob("*.json"):
            data = json.loads(path.read_text())
            self.assertEqual(data["schema_version"], 1)
            self.assertTrue(data["runs"])
            for run in data["runs"]:
                self.assertLessEqual(set(schema["$defs"]["run"]["required"]), run.keys())
                self.assertTrue(run["turns"])
                self.assertGreaterEqual(run["min_free_vram_mib"], 2048)
                self.assertAlmostEqual(run["min_free_vram_mib"] + run["peak_vram_mib"],
                                       data["hardware"]["vram_mib"])
                self.assertNotIn("/home/", str(run["command"]))

    def test_export_is_offline_and_rejects_bad_logs(self):
        # Use the saved long-context timings and guard counters without running a model.
        run = runs("qwen35-122b-122k")[0]
        stats = "".join(" ".join(f"{k}={v}" for k, v in turn.items()) + "\n"
                        for turn in run["turns"])
        guard = ("[safe_gpu_run] rc=0 junction_peak=96C Tctl_peak=68625mC "
                 "vram_peak_bytes=14618509312 free_min_bytes=2544582656\n")
        with tempfile.TemporaryDirectory() as tmp:
            log = Path(tmp) / "stderr"
            args = [sys.executable, "-S", str(ROOT / "tools/benchmark_receipt.py"),
                    "--log", str(log), "--workload", "fixture", "--commit", run["commit_sha"],
                    "--gpu", "RX 6800 XT", "--mesa", "26.2.5", "--cpu", "5800X", "--ram-gib",
                    "32", "--nvme", "980 PRO", "--mclk-mhz", "1000", "--power-profile", "COMPUTE",
                    "--model", run["model"], "--quant", run["quant"], "--",
                    "./scripts/safe_gpu_run.sh", "--timeout", "300", "--max-junction", "95",
                    "--cooldown", "3", "--", "./build/rdna-infer", "run", "bundle",
                    "--ctx", "147456", "--stats"]

            def export(text):
                log.write_text(text)
                return subprocess.run(args, cwd=tmp, capture_output=True, text=True)

            result = export(stats + guard)
            self.assertEqual(result.returncode, 0, result.stderr)
            self.assertEqual(json.loads(result.stdout)["runs"][0]["turns"], run["turns"])
            for bad in (guard, stats, stats + guard * 2, stats + guard.replace("rc=0", "rc=1"),
                        stats + "val_errors=1\n" + guard, stats.replace("874162.0", "nan") + guard,
                        stats + guard.replace("2544582656", "1024")):
                result = export(bad)
                self.assertNotEqual(result.returncode, 0)
                self.assertFalse(result.stdout)

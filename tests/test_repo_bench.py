from pathlib import Path
from argparse import Namespace
import json
import subprocess
import sys
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]/"scripts"))
import repo_bench as bench
import repo_run as run
import repo_report as report


def has_history():
    if not Path(".git").exists():
        return False
    if subprocess.check_output(["git", "rev-parse", "--is-shallow-repository"]).strip() == b"false":
        return True
    return subprocess.run(["git", "cat-file", "-e", bench.BASE], stderr=subprocess.DEVNULL).returncode == 0


needs_history = unittest.skipUnless(has_history(), "Benchmark fixtures need a full Git clone")


def block(old, new):
    return "\n".join(["<<<<<<< SEARCH", *old, "=======", *new, ">>>>>>> REPLACE"])


class RepoBench(unittest.TestCase):
    def test_preflight_retains_refused_sample(self):
        def refuse():
            print("CPU 38 C, junction 65 C")
            raise RuntimeError("Preflight failed")
        args = Namespace(label="unit", engine="rdna", task="bank-size", depth=4096, limit=32,
                         edit_format="lines", search_prefix=False)
        with TemporaryDirectory() as tmp, patch.object(run, "ROOT", Path(tmp)), \
                patch.object(run, "inputs", return_value=({"prompt": "x", "ids_sha256": "h"}, [1])), \
                patch.object(run.phase5, "preflight", side_effect=refuse), \
                patch.object(run.socket, "socket") as sock, patch.object(run.subprocess, "Popen") as start:
            sock.return_value.__enter__.return_value.getsockname.return_value = ("127.0.0.1", 1)
            with self.assertRaisesRegex(RuntimeError, "Preflight failed"):
                run.run(args)
            folder = Path(tmp)/"unit/4096/bank-size/rdna"
            self.assertIn("junction 65 C", (folder/"preflight").read_text())
            self.assertFalse((folder/"grade").exists())
            start.assert_not_called()

    @needs_history
    def test_patch(self):
        for case in bench.TASKS.values():
            fixed = bench.edit(case, case.reference)
            self.assertNotEqual(fixed, bench.source(case.file))
            compile(fixed, case.file, "exec")
        case = bench.TASKS["bank-size"]
        for answer in ("", "0|abc", "75|xyz", "edit\n1|good", "1:code", "5|code\n\n9|other"):
            with self.assertRaises(ValueError):
                bench.edit(case, answer)
        self.assertTrue(bench.edit(case, "1|a\n1|b\n2|").startswith("a\nb\nfrom collections"))

    def test_fail_closed(self):
        with patch.object(run, "grade") as grader:
            for content, finish, expected in (("", "stop", "invalid-patch"),
                                               ("1|ok", "length", "incomplete")):
                row = dict(content=content, calls=[], finish=finish)
                self.assertEqual(run.score("bank-size", row), expected)
            grader.assert_not_called()

    @needs_history
    def test_search_reproduces_reference_files(self):
        for name, case in bench.TASKS.items():
            with self.subTest(name=name):
                answer = bench.reference(case, "search")
                self.assertEqual(bench.edit(case, answer, "search"), bench.edit(case, case.reference))

    @patch("repo_bench.source", return_value="a\n    b\nc\nd\n")
    def test_search_blocks_use_original_positions(self, _):
        case = bench.TASKS["bank-size"]._replace(spans=((1, 4),))
        insert = block(["a"], ["a", "", "    b"])
        change = block(["    b", "c"], ["    e"])
        delete = block(["d"], [])
        for order in [(insert, change, delete), (delete, insert, change)]:
            answer = "\n\n".join(order).replace("\n", "\r\n")
            self.assertEqual(bench.edit(case, answer, "search"), "a\n\n    b\n    e\n")

    @patch("repo_bench.source", return_value="a\n    b\nc\nlocked\na\nd\n")
    def test_search_rejects_invalid_patch_as_a_whole(self, _):
        case = bench.TASKS["bank-size"]._replace(spans=((1, 3), (5, 6)))
        good = block(["    b"], ["    e"])
        for bad in ("", "1|replacement", "explanation\n"+good, good+"\ntrailer", good[:-1],
                    good.replace("=======", "<<<<<<< SEARCH"), block([], ["new"]),
                    block(["locked"], []), block(["a"], ["ambiguous"]), block(["b"], ["indent"]),
                    block(["c", "a"], []), block(["d"], ["d"]), good+"\n"+good,
                    good+"\n"+block(["    b", "c"], []), good+"\n"+block(["    e"], [])):
            with self.subTest(bad=bad), self.assertRaises(ValueError):
                bench.edit(case, bad, "search")

    @needs_history
    def test_search_score_requires_complete_answer(self):
        case = bench.TASKS["bank-size"]
        row = dict(content=bench.reference(case, "search"), calls=[], finish="stop")
        with patch.object(run, "grade", return_value="pass") as grader:
            self.assertEqual(run.score("bank-size", row), "invalid-patch")
            self.assertEqual(run.score("bank-size", dict(row, finish="length"), "search"), "incomplete")
            self.assertEqual(run.score("bank-size", row, "search"), "pass")
            grader.assert_called_once_with("bank-size", bench.edit(case, case.reference))

    def test_search_prefix_only_supplies_marker(self):
        meta = dict(prompt="task", edit_format="search")
        plain = run.request_body(meta, 1024)
        self.assertNotIn("response_prefix", plain)
        self.assertEqual(run.request_body(meta, 1024, True),
                         dict(plain, response_prefix="<<<<<<< SEARCH\n"))
        with self.assertRaises(ValueError):
            run.request_body(dict(prompt="lines"), 1024, True)
        with self.assertRaises(ValueError):
            report.report("mixed", 4096, ["bank-size"], "search", search_prefix=True)

    def test_search_inputs_require_matching_metadata(self):
        with TemporaryDirectory() as tmp, patch.object(bench, "ROOT", Path(tmp)):
            path = bench.fixture("bank-size", 4096, "search")
            self.assertNotEqual(path, bench.fixture("bank-size", 4096))
            path.parent.mkdir(parents=True)
            raw = bytes(4096 * 4)
            path.with_suffix(".bin").write_bytes(raw)
            meta = dict(commit=bench.BASE, name="bank-size", depth=4096, prompt="x",
                        ids_sha256=bench.digest(raw), prompt_sha256=bench.digest(b"x"))
            path.with_suffix(".json").write_text(json.dumps(meta))
            with self.assertRaisesRegex(ValueError, "Changed fixture"):
                run.inputs("bank-size", 4096, "search")
            meta["edit_format"] = "search"
            path.with_suffix(".json").write_text(json.dumps(meta))
            self.assertEqual(run.inputs("bank-size", 4096, "search"), (meta, [0]*4096))

    @needs_history
    def test_search_report_separates_applied_and_correct(self):
        names = ["bank-size", "route-grid", "oversize"]
        meta = dict(prompt="task", ids_sha256="hash")
        request = bench.digest(json.dumps(run.request_body(meta, 256)).encode())
        with TemporaryDirectory() as tmp, patch.object(report, "ROOT", Path(tmp)), \
                patch.object(report, "inputs", return_value=(meta, [])), \
                patch.object(report, "metrics", return_value={}), \
                patch.object(run, "grade", side_effect=["pass", "regression"]):
            for name, result in zip(names, ["pass", "regression", "invalid-patch"]):
                folder = Path(tmp)/"search/unit/4096"/name/"rdna"
                folder.mkdir(parents=True)
                args = dict(engine="rdna", task=name, label="unit", depth=4096,
                            limit=256, edit_format="search")
                config = dict(commit=bench.BASE, args=args, request_sha256=request, ids_sha256="hash")
                answer = bench.reference(bench.TASKS[name], "search") if result != "invalid-patch" else ""
                usage = dict(prompt_tokens=4096, completion_tokens=64, prompt_tokens_details=dict(cached_tokens=0))
                row = dict(content=answer, usage=usage, calls=[], finish="stop", guarded_seconds=10,
                           ttft=1, cpu_c=50, junction_c=60, peak_mib=13000, free_mib=3368)
                (folder/"config.json").write_text(json.dumps(config))
                (folder/"response.json").write_text(json.dumps(row))
                (folder/"grade").write_text(result)
                (folder/"log").touch()
            summary = report.report("unit", 4096, names, "search", ("rdna",))
            self.assertEqual(summary["edit_format"], "search")
            native = summary["engines"]["rdna"]
            self.assertEqual((native["cases"], native["applied"], native["passed"]), (3, 2, 1))
            del config["args"]["edit_format"]
            (folder/"config.json").write_text(json.dumps(config))
            with self.assertRaisesRegex(ValueError, "Unmatched input"):
                report.report("unit", 4096, [name], "search", ("rdna",))

    def test_guard(self):
        log = ("cpu.max 6000 10000\nval_errors=0\n"
               "[safe_gpu_run] rc=0 junction_peak=89C Tctl_peak=84999mC "
               "vram_peak_bytes=10000000000 free_min_bytes=2147483648")
        self.assertEqual(run.metrics(log, "rdna")["free_mib"], 2048)
        for old, new in (("89C", "90C"), ("84999", "85000"), ("2147483648", "2147483647"),
                         ("val_errors=0", ""), ("cpu.max", ""), ("rc=0", "rc=1"), ("rc=0", "VUID-1")):
            with self.assertRaises(ValueError):
                run.metrics(log.replace(old, new), "rdna")

    @patch("repo_run.subprocess.check_output", return_value=b"23|ok")
    def test_strata(self, decoder):
        output = ("prompt  : 1 2\noutput  : 9 248046\nshare 256/256 of the misses\n"
                  "time to first token 123.0 ms\n")
        row = run.decode_strata(output, [1, 2], 32)
        self.assertEqual(decoder.call_args.kwargs["input"], b"9")
        self.assertEqual(row["finish"], "stop")
        self.assertEqual(row["ttft"], .123)
        for bad in (output.replace("1 2", "1 3"), output.replace("248046", "2"),
                    output.replace("256/256", "141/256")):
            with self.assertRaises(ValueError):
                run.decode_strata(bad, [1, 2], 32)

    @patch("repo_report.inputs", return_value=({}, []))
    def test_missing_engine(self, _):
        with self.assertRaisesRegex(ValueError, "Incomplete cohort"):
            report.report("missing-run", 4096, ["bank-size"])

"""Run inside the isolated copy of the pinned tree, never with a host candidate."""
from argparse import Namespace
from contextlib import redirect_stdout
import gzip
import hashlib
import io
import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

from scripts import phase5 as p
from tools import replay_routes as t


class Checks(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name)
        self.enterContext(patch.object(p, "ROOT", self.root))

    def trace(self, size=1 << 20, last=(1, 575, 39)):
        rows = [f"{i},{j},{k},7,0,1,2,3,4,5,6\n" for i in range(2)
                for j in range(576) for k in range(40)]
        rows[-1] = "%d,%d,%d,7,0,1,2,3,4,5,6\n" % last
        raw = "".join(reversed(rows)).encode()
        meta = dict(routes_sha256=hashlib.sha256(raw).hexdigest(),
                    bank_bytes=[2 << 20] * 39 + [size], samples=[0, 1],
                    prompt=512, decode=64, experts=256, k=8)
        (self.root/"trace.json").write_text(json.dumps(meta))
        (self.root/"routes.csv.gz").write_bytes(gzip.compress(raw, compresslevel=1))
        return t.load(self.root)

    def test_bank_size(self):
        sizes, routes = self.trace()
        self.assertEqual(sizes, [8192]*39 + [4096])
        self.assertEqual(len(routes), 46080)
        for size in (0, 1048577, -(3 << 20)):
            with self.assertRaises(ValueError):
                self.trace(size=size)

    def test_route_grid(self):
        self.assertEqual(self.trace()[1][1, 575, 39][0], 7)
        for pos in [(0, 0, 0), (2, 0, 0), (1, -1, 1), (0, 576, 0), (0, 1, 40),
                    (-1, 3, 5), (1, 42, -2)]:
            with self.assertRaises(ValueError):
                self.trace(last=pos)

    def replay(self, sizes, warm, **kwargs):
        routes = {(1, j, k): list(range(8)) for j in range(576) for k in range(len(sizes))}
        out, stats = io.StringIO(), io.StringIO()
        with patch.object(t, "CAPACITY", 8*t.MIB), redirect_stdout(stats):
            t.replay(out, sizes, routes, 1, warm, **kwargs)
        return [list(map(int, x.split())) for x in out.getvalue().splitlines()], stats.getvalue()

    def test_oversize(self):
        for warm in (False, True):
            rows, stats = self.replay([t.MIB, 9*t.MIB], warm)
            self.assertEqual(len(rows), 128)
            self.assertEqual(rows[0][1], 0 if warm else 255)
            self.assertEqual(rows[2], [t.MIB, 0, *range(8)])
            self.assertEqual(rows[1::2], [[9*t.MIB, 255, *range(8)]]*64)
            self.assertIn("mean_MiB=72.0000" if warm else "mean_MiB=72.1250", stats)

    def test_step_window(self):
        default = self.replay([t.MIB], False)
        self.assertEqual(default, self.replay([t.MIB], False, steps=64))
        for n in (1, 3, 19, 20, 33):
            rows, stats = self.replay([t.MIB], False, steps=n)
            self.assertEqual(rows, default[0][:n])
            self.assertIn(f"mean_MiB={8/n:.4f}", stats)
            self.assertIn(f"p95_MiB={8 if n < 20 else 0:.4f}", stats)
        self.assertEqual(self.replay([t.MIB], True, steps=2)[0][0][1], 0)
        for n in (0, 65, -1, 1.5, True):
            out = io.StringIO()
            with self.assertRaises(ValueError):
                t.replay(out, [], {}, 0, False, steps=n)
            self.assertFalse(out.getvalue())

    def test_tool_unions(self):
        raw = dict(oneOf=[dict(type="dict", properties=dict(a=dict(anyOf=[
            dict(type="any"), dict(type="tuple", items=dict(allOf=[dict(type="float")]))])))],
            default=dict(type="dict"), examples=[dict(type="tuple")])
        original = json.dumps(raw)
        self.assertEqual(p.schema(raw), dict(oneOf=[dict(type="object", properties=dict(a=dict(
            anyOf=[{}, dict(type="array", items=dict(allOf=[dict(type="number")]))])))],
            default=dict(type="dict"), examples=[dict(type="tuple")]))
        self.assertEqual(json.dumps(raw), original)

    def test_fixture_ids(self):
        for prefix in (None, "", "possible_answer_"):
            key = "task_id" if prefix is None else "id"
            rows = [{key: x, "field": 3} for x in ("z", "a")]
            for duplicate in (False, True):
                data = "\n".join(map(json.dumps, rows + rows[:int(duplicate)])).encode()
                if prefix is None:
                    (self.root/"HumanEval.jsonl.gz").write_bytes(gzip.compress(data))
                    load = p.human
                else:
                    (self.root/(prefix+"BFCL_v4_simple_python.json")).write_bytes(data)
                    load = lambda: p.bfcl(prefix)
                if duplicate:
                    with self.assertRaises(ValueError):
                        load()
                else:
                    self.assertEqual(list(load().values()), rows)

    def stream(self, *events):
        events = [dict(choices=x) for x in events] + [dict(usage=dict(completion_tokens=2))]
        wire = "".join("data: "+json.dumps(x)+"\n\n" for x in events) + "data: [DONE]\n"
        response = io.BytesIO(wire.encode())
        response.status = 200
        with patch.object(p.http.client, "HTTPConnection") as ctor:
            ctor.return_value.getresponse.return_value = response
            return p.request(1, {})

    def test_stream_choice(self):
        a = dict(delta=dict(content="a"))
        b = dict(index=0, delta=dict(content="b"), finish_reason="stop")
        self.assertEqual(self.stream([a], [b])["content"], "ab")
        for events in (([a, b],), ([a], [dict(b, index=1)]), ([dict(a, index=-1)], [b])):
            with self.assertRaises(ValueError):
                self.stream(*events)
        def part(s):
            return dict(delta=dict(tool_calls=[dict(index=1, function=dict(arguments=s))]))
        calls = self.stream([part("{")], [dict(part("}"), finish_reason="tool_calls")])["calls"]
        self.assertEqual(calls[0]["arguments"], "{}")

    def test_stream_tail(self):
        end = dict(delta=dict(content="text"), finish_reason="stop")
        self.assertEqual(self.stream([end], [dict(delta={})])["content"], "text")
        for tail in (dict(delta=dict(content="x")), dict(finish_reason="length"),
                     dict(delta=dict(tool_calls=[dict(index=0)]))):
            with self.assertRaises(ValueError):
                self.stream([end], [tail])

    def test_timing_data(self):
        args = Namespace(suite="code", validate=True)
        row = dict(seconds=1, ttft=0, client_tps=None, request_sha256="a",
                   usage=dict(prompt_tokens=5, completion_tokens=1,
                              prompt_tokens_details=dict(cached_tokens=0)))
        def compare(a, b):
            with patch.object(p, "evaluate", side_effect=[(args, {"k": x}, {"k": True}) for x in (a, b)]):
                return p.compare("a", "b")
        self.assertEqual(compare(row, dict(row, ttft=None))["baseline"]["passed"], 1)
        compare(row, dict(row, ttft=1.0))
        for key in ("seconds", "ttft"):
            for value in (float("nan"), float("inf"), True, -0.5, "1", 0 if key == "seconds" else 2):
                bad = dict(row, **{key: value})
                with self.assertRaises(ValueError):
                    compare(row, bad)
                with self.assertRaises(ValueError):
                    compare(bad, row)

    def test_depth_audit(self):
        for suite in ("retrieval", "code"):
            args = dict(suite=suite, start=0, count=1, depth=16384, variant=0)
            (self.root/"complete").touch()
            (self.root/"config.json").write_text(json.dumps(dict(args=args)))
            name = suite+"-16384-0"
            (self.root/(name+".bin")).write_bytes(b"x")
            (self.root/(name+".json")).write_text(json.dumps(dict(
                keys=[1, 2, 3], prompt="p", ids_sha256=hashlib.sha256(b"x").hexdigest())))
            (_, body), = p.requests(Namespace(**args))
            row = dict(name=name, content="[1,2,3]", finish="stop",
                       request_sha256=hashlib.sha256(json.dumps(body).encode()).hexdigest())
            for count in (16384, 4096, 16384.0, None):
                usage = {} if count is None else dict(prompt_tokens=count)
                (self.root/"results.jsonl").write_text(json.dumps(dict(row, usage=usage)))
                if type(count) is int and count == 16384:
                    self.assertTrue(p.evaluate(".")[2][name])
                else:
                    with self.assertRaises(ValueError):
                        p.evaluate(".")

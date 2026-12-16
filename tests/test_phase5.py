import hashlib
import io
import json
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from argparse import Namespace
from unittest.mock import patch

from scripts.phase5 import check_keys, command, compare, prepare, request, requests, schema, test_call as check_call


class Phase5(unittest.TestCase):
    @patch("scripts.phase5.subprocess.check_output")
    def test_prepare_held_out(self, fixture):
        def fake_fixture(cmd, *, input):
            self.assertEqual(cmd[-1], "--retrieval")
            cmd[-2].write_bytes(bytes(int(cmd[2]) * 4))
            return input + "".join(f" = {k}\n" for k in cmd[3:6]).encode()
        fixture.side_effect = fake_fixture
        with TemporaryDirectory() as tmp, patch("scripts.phase5.ROOT", Path(tmp)), patch("builtins.print"):
            root = Path(tmp)
            for name in ("ggml-vulkan/ggml-vulkan.cpp", "ggml-cpu/ops.cpp", "ggml-sycl/ggml-sycl.cpp"):
                path = root / "upstream/ggml/src" / name
                path.parent.mkdir(parents=True)
                path.write_text(name)
            prepare(retrieval=True, held_out=True, depths=[4096, 16384])
            self.assertEqual(fixture.call_count, 6)
            self.assertFalse((root / "retrieval-4096-0.bin").exists())
            self.assertEqual(len({c.kwargs["input"] for c in fixture.call_args_list}), 3)
            for depth in (4096, 16384):
                for variant in (3, 4, 5):
                    args = Namespace(suite="retrieval", start=0, count=1, depth=depth, variant=variant)
                    (name, body), = requests(args)
                    self.assertEqual(name, f"retrieval-{depth}-{variant}")
                    self.assertNotIn("response_prefix", body)

    def test_strict_keys(self):
        keys = [83312, 79503, 43030]
        self.assertTrue(check_keys("[83312, 79503, 43030]\n\nReview", keys))
        for answer in ('["83312", "79503", "43030"]', '[83312.0,79503,43030]',
                       '\n[83312,79503,43030]', '[]', 'invalid'):
            self.assertFalse(check_keys(answer, keys))

    def test_retrieval_only(self):
        keys = [1, 2, 3]
        self.assertTrue(check_keys("[1,\n2,3]\n", keys, whole=True))
        for answer in ("[1,2,3]\nReview", "[true,2,3]", "[1,2,3.0]", '["1",2,3]', "[3,2,1]"):
            self.assertFalse(check_keys(answer, keys, whole=True))

    def test_stable_retrieval_command(self):
        args = Namespace(engine="rdna", suite="retrieval", depth=16384, chunk=128,
                         stable_prefill=True, validate=True)
        cmd = command(args, 8080)
        self.assertIn("--stable-prefill", cmd)
        self.assertEqual(cmd[cmd.index("--chunk") + 1], "128")
        args.chunk = None
        self.assertNotIn("--chunk", command(args, 8080))
        self.assertEqual(cmd[cmd.index("--ctx") + 1], "17408")
        args.rdna_bin = "snapshot/rdna-infer"
        self.assertEqual(command(args, 8080)[0], args.rdna_bin)
        args.engine = "llama"
        with self.assertRaises(ValueError):
            command(args, 8080)
        args.rdna_bin = None
        with self.assertRaises(ValueError):
            command(args, 8080)

    def test_tool_schema(self):
        raw = {"type": "dict", "properties": {"x": {"type": "float"}, "n": {"type": "integer"}}}
        converted = schema(raw)
        self.assertEqual(converted["type"], "object")
        self.assertEqual(converted["properties"]["x"]["type"], "number")
        self.assertEqual(converted["properties"]["n"]["type"], "integer")

    def test_call_requires_one_typed_match(self):
        answers = {"a": {"ground_truth": [{"f": {"n": [1], "opt": ["", "m"]}}]}}
        def result(**args):
            return {"name": "a", "finish": "tool_calls",
                    "calls": [{"name": "f", "arguments": json.dumps(args)}]}
        self.assertTrue(check_call(answers, result(n=1)))
        self.assertTrue(check_call(answers, result(n=1, opt="m")))
        for wrong in (result(), result(n="1"), result(n=True), result(n=1, extra=2),
                      result(n=1, opt=""), dict(result(n=1), finish="length")):
            self.assertFalse(check_call(answers, wrong))
        duplicate = result(n=1)
        duplicate["calls"] *= 2
        self.assertFalse(check_call(answers, duplicate))
        nested = {"a": {"ground_truth": [{"f": {"n": [[{"x": 1}]]}}]}}
        self.assertTrue(check_call(nested, result(n=[{"x": 1}])))
        for value in (True, 1.0, "1"):
            self.assertFalse(check_call(nested, result(n=[{"x": value}])))
        bad = result()
        bad["calls"][0]["arguments"] = '{"n":[{"x":0,"x":1}]}'
        self.assertFalse(check_call(nested, bad))

    def test_compare_matches_complete_unassisted_runs(self):
        with TemporaryDirectory() as tmp, patch("scripts.phase5.ROOT", Path(tmp)):
            root = Path(tmp)
            (root / "retrieval-4096-3.bin").write_bytes(b"fixture")
            fixture = dict(keys=[1, 2, 3], prompt="Task", ids_sha256=hashlib.sha256(b"fixture").hexdigest())
            (root / "retrieval-4096-3.json").write_text(json.dumps(fixture))
            args = dict(suite="retrieval", start=0, count=1, depth=4096, variant=3, validate=True)
            def save(label, content, *, cached=0, tokens=4096, valid=True, **settings):
                folder = root / label
                folder.mkdir(exist_ok=True)
                config = dict(args, **settings)
                (folder / "config.json").write_text(json.dumps(dict(args=config)))
                (name, body), = requests(Namespace(**config))
                digest = hashlib.sha256(json.dumps(body).encode()).hexdigest()
                row = dict(name=name, content=content, finish="stop", ttft=1, seconds=2, client_tps=5,
                           request_sha256=digest if valid else "wrong",
                           usage=dict(prompt_tokens=tokens, completion_tokens=6,
                                      prompt_tokens_details=dict(cached_tokens=cached)))
                (folder / "results.jsonl").write_text(json.dumps(row))
                (folder / "complete").touch()

            save("one", "[1,2,3]")
            save("two", "[1,2,3.0]")
            pair = compare("one", "two")
            self.assertEqual(pair["regressions"], ["retrieval-4096-3"])
            self.assertEqual(pair["baseline"]["correct_per_minute"], 30)
            self.assertEqual(pair["candidate"]["passed"], 0)
            self.assertEqual(compare("two", "one")["improvements"], pair["regressions"])
            save("one", "[]")
            self.assertEqual(compare("two", "one")["shared_failures"], pair["regressions"])
            for override in (dict(cached=1), dict(tokens=4095), dict(response_prefix="["),
                             dict(valid=False), dict(validate=False), dict(count=2)):
                save("two", "[1,2,3]", **override)
                with self.assertRaises(ValueError):
                    compare("one", "two")

    @patch("scripts.phase5.http.client.HTTPConnection")
    def test_stream_keeps_literal_quotes_and_rejects_truncation(self, client):
        stream = b""
        for token in ('["', '83312', '"]'):
            data = {"choices": [{"delta": {"content": token}}]}
            stream += b"data: " + json.dumps(data).encode() + b"\n\n"
        stream += b'data: {"choices":[{"finish_reason":"stop"}],"usage":{"completion_tokens":3}}\n'
        for complete in (True, False):
            response = io.BytesIO(stream + (b"data: [DONE]\n" if complete else b""))
            response.status = 200
            client.return_value.getresponse.return_value = response
            if complete:
                self.assertEqual(request(1, {})["content"], '["83312"]')
            else:
                with self.assertRaises(ValueError):
                    request(1, {})

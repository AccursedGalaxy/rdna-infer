"""Launcher lifecycle on loopback with CPU-only stand-ins for the guard and client."""
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys
import tempfile
import time
import unittest


ROOT = Path(__file__).resolve().parents[1]


class Launcher(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name)
        bundle = self.root / "runs/phase1b"
        bundle.mkdir(parents=True)
        (bundle / "manifest.json").write_text("{}")
        scripts = self.root / "scripts"
        scripts.mkdir()
        self.launcher = scripts / "opencode_rdna.py"
        shutil.copy(ROOT / "scripts/opencode_rdna.py", self.launcher)
        guard = scripts / "safe_gpu_run.sh"
        guard.write_text("""#!/usr/bin/env python3
import http.server, os, sys
from pathlib import Path
assert sys.argv[1:8] == ["--timeout","14400","--max-junction","105","--cooldown","6","--"]
assert os.environ["SAFE_GPU_RUN_PROFILE"] == "terminal-bench"
assert os.environ["SAFE_GPU_RUN_MARGIN_C"] == "5"
assert os.environ["VK_DRIVER_FILES"] == "/example/driver.json"
class Handler(http.server.BaseHTTPRequestHandler):
    def do_GET(self):
        assert self.path == "/health"
        self.send_response(200)
        self.end_headers()
        self.wfile.write(b'{"status":"ok"}')
with Path("starts").open("a") as out:
    print(os.getpid(), file=out)
http.server.HTTPServer(("127.0.0.1", int(sys.argv[-1])), Handler).serve_forever()
""")
        guard.chmod(0o700)
        client = self.root / "client"
        client.write_text("""#!/usr/bin/env python3
import json, os, sys, time
from pathlib import Path
cfg = json.loads(Path(os.environ["OPENCODE_CONFIG"]).read_text())
print(cfg["model"], cfg["provider"]["local"]["options"]["baseURL"], flush=True)
if "stay" in sys.argv:
    time.sleep(1.6)
""")
        client.chmod(0o700)
        self.env = dict(os.environ, XDG_RUNTIME_DIR=tmp.name, OPENCODE_BIN=str(client),
                        VK_DRIVER_FILES="/example/driver.json")
        self.addCleanup(self.launch, "--stop-daemon")

    def launch(self, *args, ok=True):
        result = subprocess.run([sys.executable, self.launcher, "--binary", sys.executable, *args],
                                env=self.env, cwd=self.root, text=True, capture_output=True, timeout=10)
        self.assertEqual(result.returncode == 0, ok, result.stderr)
        return result.stdout.strip() if ok else result.stderr

    def test_missing_bundle(self):
        self.assertIn("--model-dir", self.launch("--model-dir", "missing", ok=False))
        self.assertFalse((self.root / "starts").exists())

    def test_effort(self):
        for effort in ("low", "high", "off", "xhigh"):
            plan = json.loads(self.launch("--dry-run", "--effort", effort))
            self.assertTrue(plan["daemon"])
            self.assertEqual(plan["idle_timeout"], 900)
            cfg = plan["config"]
            models = cfg["provider"]["local"]["models"]
            self.assertEqual(list(models.keys()), ["Swift"])
            self.assertEqual(models["Swift"]["options"]["reasoningEffort"], effort)
            self.assertEqual(models["Swift"]["limit"], dict(context=262144, output=65536))
            self.assertEqual(cfg["model"], "local/Swift")

    def test_reconnect_status_and_stop(self):
        self.assertEqual(self.launch("--status"), "No daemon running.")
        first = self.launch("--idle-timeout", "0")
        self.assertTrue(first.startswith("local/Swift "))
        self.assertIn("Running on 127.0.0.1:", self.launch("--status"))
        self.assertEqual(self.launch("--effort", "high"), first)
        self.assertIn("settings differ", self.launch("--fast", ok=False))
        self.assertEqual(self.launch("--daemon"), first)
        self.assertEqual(len((self.root / "starts").read_text().splitlines()), 1)
        self.assertEqual(self.launch("--stop-daemon"), "Daemon stopped.")
        self.assertEqual(self.launch("--stop-daemon"), "No daemon running.")
        self.assertEqual(self.launch("--status"), "No daemon running.")
        self.launch("--no-daemon")
        self.assertEqual(len((self.root / "starts").read_text().splitlines()), 2)
        self.assertEqual(self.launch("--status"), "No daemon running.")

    def test_idle_teardown_releases_cleanly(self):
        self.launch("--idle-timeout", "1", "--", "stay")
        self.launch()
        self.assertEqual(len((self.root / "starts").read_text().splitlines()), 1)
        time.sleep(1.6)
        self.assertEqual(self.launch("--status"), "No daemon running.")
        self.assertEqual(self.launch("--stop-daemon"), "No daemon running.")
        self.assertFalse((self.root / "opencode-rdna/control").exists())
        log = (self.root / "opencode-rdna/server.log").read_text()
        self.assertIn("daemon stopped (idle timeout (1s)); VRAM released.", log)
        self.launch()
        self.assertEqual(len((self.root / "starts").read_text().splitlines()), 2)

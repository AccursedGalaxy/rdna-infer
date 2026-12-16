"""Exercise the guard with temporary sensor files and CPU-only children."""
import os
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest


class Guard(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        root = Path(tmp.name) / "repo"
        self.guard = root / "scripts/safe_gpu_run.sh"
        self.guard.parent.mkdir(parents=True)
        src = Path(__file__).resolve().parents[1] / "scripts/safe_gpu_run.sh"
        self.guard.write_text(src.read_text().replace("/sys/class/", f"{root}/sys/class/"))
        self.guard.chmod(0o700)
        self.stop = root / "runs/phase5/STOP"
        self.stop.parent.mkdir(parents=True)
        gpu = root / "sys/class/drm/card1/device"
        self.cpu = root / "sys/class/hwmon/hwmon0/temp1_input"
        self.gpu = gpu / "hwmon/hwmon1/temp2_input"
        for path, label in ((self.cpu, "Tctl"), (self.gpu, "junction")):
            path.parent.mkdir(parents=True)
            path.with_name(path.name.replace("input", "label")).write_text(label)
            path.write_text("50000\n")
        (gpu / "mem_info_vram_total").write_text(f"{4096 << 20}\n")
        self.used = gpu / "mem_info_vram_used"
        self.used.write_text(f"{2048 << 20}\n")

    def invoke(self, *cmd, margin="0"):
        return subprocess.run([self.guard, "--timeout", "2", "--max-junction", "95",
                               "--cooldown", "0", "--", *(cmd or ["true"])],
                              cwd=self.guard.parent,
                              env=dict(os.environ, SAFE_GPU_RUN_MARGIN_C=margin),
                              capture_output=True, text=True, timeout=5)

    def test_preflight(self):
        self.assertEqual(self.invoke().returncode, 0)
        for margin in ["-1", "5+1", ""]:
            self.assertEqual(self.invoke(margin=margin).returncode, 2)
        self.stop.touch()
        self.assertIn("REFUSED: STOP file", self.invoke().stderr)
        self.stop.unlink()
        self.used.write_text(f"{(2048 << 20) + 1}\n")
        self.assertIn("REFUSED: VRAM reserve", self.invoke().stderr)
        self.cpu.unlink()
        self.assertIn("REFUSED: sensor read failure", self.invoke().stderr)

    def test_abort(self):
        for path, limit, reason in [(self.cpu, 90000, "CPU Tctl"), (self.gpu, 95000, "GPU junction")]:
            for margin in (0, 5):
                with self.subTest(sensor=reason, margin=margin):
                    temp = limit - margin * 1000
                    child = ("import sys, time; from pathlib import Path; "
                             "p = Path(sys.argv[1]); tmp = p.with_suffix('.new'); "
                             "tmp.write_text(sys.argv[2] + '\\n'); tmp.replace(p); time.sleep(3)")
                    result = self.invoke(sys.executable, "-c", child, str(path), str(temp),
                                         margin=str(margin))
                    self.assertEqual(result.returncode, 124, result.stderr)
                    self.assertIn(f"ABORTED by safe_gpu_run.sh: {reason} limit", result.stderr)
                    path.write_text("50000\n")

    def test_helpers_stop_on_sensor_loss(self):
        # A surviving helper would hold the output pipe open past invoke's timeout.
        child = ("import sys, time, subprocess; from pathlib import Path; "
                 "subprocess.Popen(['sleep', '7']); time.sleep(.1); "
                 "Path(sys.argv[1]).unlink(); time.sleep(3)")
        result = self.invoke(sys.executable, "-c", child, str(self.gpu), margin="5")
        self.assertEqual(result.returncode, 124, result.stderr)
        self.assertIn("Tctl_mC=50000 junction_C=50 free_mib=2048", result.stderr)
        self.assertIn("ABORTED by safe_gpu_run.sh: sensor read failure", result.stderr)

    def test_exit_status(self):
        result = self.invoke(sys.executable, "-c", "raise SystemExit(17)")
        self.assertEqual(result.returncode, 17)
        self.assertIn("[safe_gpu_run] rc=17 ", result.stderr)

    def test_helper_outlives_parent(self):
        child = "import subprocess; subprocess.Popen(['sleep', '7'])"
        result = self.invoke(sys.executable, "-c", child)
        self.assertEqual(result.returncode, 124, result.stderr)
        self.assertIn("workload exited with helpers still running", result.stderr)

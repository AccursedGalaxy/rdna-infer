"""Exercise the guard with temporary sensor files and CPU-only children."""
import os
from pathlib import Path
import signal
import subprocess
import sys
import tempfile
import time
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

    def invoke(self, *cmd, margin="0", junction="95", profile="", compute=""):
        return subprocess.run([self.guard, "--timeout", "2", "--max-junction", junction,
                               "--cooldown", "0", "--", *(cmd or ["true"])],
                              cwd=self.guard.parent,
                              env=dict(os.environ, SAFE_GPU_RUN_MARGIN_C=margin,
                                       SAFE_GPU_RUN_PROFILE=profile, SAFE_GPU_RUN_COMPUTE=compute),
                              capture_output=True, text=True, timeout=5)

    def test_missing_sensor_explains_support(self):
        self.gpu.with_name("temp2_label").unlink()
        result = self.invoke("touch", "started")
        self.assertNotEqual(result.returncode, 0)
        self.assertIn("Missing junction sensor", result.stderr)
        self.assertIn("issues/1", result.stderr)
        self.assertFalse((self.guard.parent / "started").exists())

    def compute_sensors(self):
        device = self.used.parent
        mode = device / "pp_power_profile_mode"
        mode.write_text(" 5 COMPUTE*:\n")
        (device / "power_dpm_force_performance_level").write_text("auto\n")
        (device / "gpu_busy_percent").write_text("22\n")
        for field in ("power1_average", "freq1_input", "freq2_input"):
            (self.gpu.parent / field).write_text("1000000\n")
        return mode

    def test_compute_profile(self):
        mode = self.compute_sensors()
        opts = dict(margin="5", compute="1")
        result = self.invoke(**opts)
        self.assertEqual(result.returncode, 0, result.stderr)
        self.assertIn("mode=COMPUTE level=auto busy_pct=22", result.stderr)
        child = "import sys,time,pathlib; pathlib.Path(sys.argv[1]).write_text('0 BOOTUP_DEFAULT*:'); time.sleep(3)"
        result = self.invoke(sys.executable, "-c", child, str(mode), **opts)
        self.assertEqual(result.returncode, 124, result.stderr)
        self.assertIn("ABORTED by safe_gpu_run.sh: COMPUTE", result.stderr)
        self.assertIn("REFUSED: COMPUTE", self.invoke(**opts).stderr)

    def test_compute_junction_margin(self):
        self.compute_sensors()
        self.check_opencode_margin("1")

    def test_junction_margin(self):
        self.check_opencode_margin("")

    def test_terminal_bench_junction_only(self):
        self.compute_sensors()
        opts = dict(junction="105", margin="5", profile="terminal-bench", compute="1")
        critical = self.gpu.with_name("temp2_crit")
        critical.write_text("110000\n")
        child = ("import sys,time; from pathlib import Path; "
                 "p=Path(sys.argv[1]); tmp=p.with_suffix('.new'); "
                 "tmp.write_text(sys.argv[2]+'\\n'); tmp.replace(p); time.sleep(.2)")
        for value, expected in [(95000, 0), (104999, 0), (105000, 124)]:
            result = self.invoke(sys.executable, "-c", child, str(self.gpu), str(value), **opts)
            self.gpu.write_text("50000\n")
            self.assertEqual(result.returncode, expected, result.stderr)
            self.assertIn("profile=terminal-bench junction_stop_C=105", result.stderr)
            self.assertNotIn("edge", result.stderr)
        self.assertIn("GPU junction limit", result.stderr)
        self.cpu.write_text("85000\n")
        self.assertIn("CPU Tctl limit", self.invoke(**opts).stderr)
        self.cpu.write_text("50000\n")
        critical.write_text("109000\n")
        self.assertIn("sensor read failure", self.invoke(**opts).stderr)
        critical.unlink()
        self.assertNotEqual(self.invoke(**opts).returncode, 0)

    def check_opencode_margin(self, compute):
        hw = self.gpu.parent
        for i, label, critical in [(1, "edge", 100000), (2, "junction", 110000), (3, "mem", 100000)]:
            (hw / f"temp{i}_label").write_text(label + "\n")
            (hw / f"temp{i}_crit").write_text(f"{critical}\n")
            (hw / f"temp{i}_input").write_text("50000\n")
        self.assertNotEqual(self.invoke(junction="105", margin="5").returncode, 0)
        for limit, margin in [("105", "0"), ("106", "5"), ("110", "5"), ("105+1", "5")]:
            self.assertNotEqual(self.invoke(junction=limit, margin=margin, profile="opencode").returncode, 0)
        opts = dict(junction="105", margin="5", profile="opencode", compute=compute)
        result = self.invoke(**opts)
        self.assertEqual(result.returncode, 0, result.stderr)
        self.assertIn("junction_stop_C=105", result.stderr)
        if compute:
            self.assertIn("mode=COMPUTE level=auto", result.stderr)
        for path, target, reason in [(self.cpu, 85000, "CPU Tctl"), (self.gpu, 105000, "GPU junction"),
                                      (hw/"temp1_input", 95000, "GPU edge"), (hw/"temp3_input", 95000, "GPU memory")]:
            child = ("import sys,time; from pathlib import Path; "
                     "p=Path(sys.argv[1]); tmp=p.with_suffix('.new'); "
                     "tmp.write_text(sys.argv[2]+'\\n'); tmp.replace(p); time.sleep(.2)")
            for value, expected in [(target-1, 0), (target, 124)]:
                with self.subTest(path=path, value=value):
                    r = self.invoke(sys.executable, "-c", child, str(path), str(value), **opts)
                    path.write_text("50000\n")
                    self.assertEqual(r.returncode, expected, r.stderr)
                    if expected:
                        self.assertIn(reason + " limit", r.stderr)
        self.gpu.write_text("85000\n")
        self.assertIn("start limit", self.invoke(**opts).stderr)
        self.gpu.write_text("50000\n")
        (hw/"temp2_crit").write_text("109000\n")
        self.assertNotEqual(self.invoke(**opts).returncode, 0)
        (hw/"temp2_crit").write_text("110000\n")
        (hw/"temp3_input").unlink()
        self.assertNotEqual(self.invoke(**opts).returncode, 0)

    def test_preflight(self):
        self.assertEqual(self.invoke().returncode, 0)
        for margin in ["-1", "5+1", ""]:
            self.assertEqual(self.invoke(margin=margin).returncode, 2)
        self.stop.touch()
        self.assertIn("REFUSED: STOP file", self.invoke().stderr)
        self.stop.unlink()
        (self.stop.parent.parent / "phase6").mkdir()
        stop = self.stop.parent.parent / "phase6/STOP"
        stop.touch()
        self.assertIn("REFUSED: STOP file", self.invoke().stderr)
        stop.unlink()
        self.used.write_text(f"{(2048 << 20) + 1}\n")
        self.assertIn("REFUSED: VRAM reserve", self.invoke().stderr)
        self.cpu.unlink()
        self.assertIn("REFUSED: sensor read failure", self.invoke().stderr)

    def test_invalid_duration_before_launch(self):
        marker = self.guard.parent / "started"
        for flag, values in (("--timeout", ["0", "-1", "abc", "1.5", "1" * 24]),
                             ("--cooldown", ["-1", "abc", "0.5", "1" * 24]),
                             ("--max-junction", ["abc"])):
            for args in ([flag], [flag, "--"], *([flag, v, "--"] for v in values)):
                with self.subTest(args=args):
                    cmd = [self.guard, *args]
                    if len(args) > 1:
                        cmd.extend(["touch", marker])
                    result = subprocess.run(cmd, capture_output=True, text=True, timeout=3)
                    self.assertEqual(result.returncode, 2, result.stderr)
                    self.assertIn(flag, result.stderr)
        time.sleep(.1)
        self.assertFalse(marker.exists())

    def test_unexpected_exit_kills_group(self):
        # Fail the supervisor's polling command after setsid and helper startup.
        ready = self.guard.parent / "ready"
        marker = self.guard.parent / "survived"
        poll = self.guard.parent / "sleep"
        poll.write_text('#!/bin/sh\nif test -f ready; then exit 37; fi\nexec /bin/sleep "$@"\n')
        poll.chmod(0o700)
        child = ("import pathlib, subprocess, time; "
                 "subprocess.Popen(['/bin/sh', '-c', '/bin/sleep .4; touch survived']); "
                 "pathlib.Path('ready').touch(); time.sleep(.4); pathlib.Path('survived').touch()")
        result = subprocess.run([self.guard, "--", sys.executable, "-c", child], cwd=self.guard.parent,
                                env=dict(os.environ, PATH=f"{self.guard.parent}:{os.environ['PATH']}"),
                                capture_output=True, text=True, timeout=4)
        self.assertEqual(result.returncode, 37, result.stderr)
        self.assertTrue(ready.exists())
        time.sleep(.5)
        self.assertFalse(marker.exists())

    def test_signal_kills_group(self):
        child = ("import os, signal, subprocess, time; "
                 "subprocess.Popen(['sleep', '7']); "
                 "os.kill(os.getppid(), signal.SIGHUP); time.sleep(7)")
        # Either survivor would hold the output pipe beyond timeout; reset SIGHUP
        # in case the test runner inherited SIG_IGN (POSIX shells cannot trap ignored signals).
        result = subprocess.run([self.guard, "--timeout", "2", "--max-junction", "95",
                                 "--cooldown", "0", "--", sys.executable, "-c", child],
                                cwd=self.guard.parent,
                                env=dict(os.environ, SAFE_GPU_RUN_MARGIN_C="0",
                                         SAFE_GPU_RUN_PROFILE="", SAFE_GPU_RUN_COMPUTE=""),
                                preexec_fn=lambda: signal.signal(signal.SIGHUP, signal.SIG_DFL),
                                capture_output=True, text=True, timeout=5)
        self.assertEqual(result.returncode, 129, result.stderr)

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

"""runner.run_job against the fake skill (standard library only)."""
import fcntl
import json
import os
import subprocess
import sys
import tempfile
import threading
import time
import unittest
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent))
from h3mac_nodes import runner  # noqa: E402

FAKE = HERE / "fake_skill" / "scripts" / "h3mac.sh"


class RunnerTest(unittest.TestCase):
    def setUp(self):
        self.tmp = Path(tempfile.mkdtemp())
        media = self.tmp / "media"
        media.mkdir()
        for name in ("clip.mp4", "line.wav", "pic.png"):
            (media / name).write_bytes(b"fake " + name.encode())
        self.home = self.tmp / "h3home"
        self.home.mkdir()
        self.runs = self.tmp / "runs.txt"
        self.env = {"H3_FAKE_MEDIA": str(media), "H3_FAKE_PY": sys.executable, "H3MAC_HOME": str(self.home),
                    "H3_FAKE_RUNS": str(self.runs)}
        self.logs = []

    def run_job(self, job, **kw):
        kw.setdefault("env", self.env)
        return runner.run_job(self.tmp / "job", job, runner=FAKE, log=self.logs.append, **kw)

    def test_done_returns_entry_and_file(self):
        steps = []
        e = self.run_job({"id": "clip", "type": "video", "mode": "text", "prompt": "a fox", "seed": 7},
                         profile="quality", on_progress=lambda k, n: steps.append((k, n)))
        self.assertEqual(e["status"], "done")
        self.assertEqual(Path(e["output"]).read_bytes(), b"fake clip.mp4")
        self.assertEqual(e["path"], "fast")   # the skill's own label survives
        self.assertEqual(e["seed"], 7)
        seen = json.loads((self.tmp / "job" / "out" / "received.json").read_text())
        self.assertEqual(seen["profile"], "quality")
        self.assertEqual(seen["jobs"][0]["prompt"], "a fox")
        self.assertEqual(steps, [(1, 3), (2, 3), (3, 3)])
        self.assertTrue(any("正在做" in line for line in self.logs))
        work = self.tmp / "job" / ".h3mac"
        self.assertFalse((work / "clip.mp4").exists(), "the raw copy is dropped")
        self.assertTrue((work / "clip.log").exists(), "the log stays")

    def test_skip_reason_is_the_error(self):
        with self.assertRaisesRegex(runner.H3Error, "skipped this job: fake skip reason"):
            self.run_job({"id": "clip", "type": "video", "prompt": "SKIPME"})

    def test_missing_input_is_skipped_by_the_skill(self):
        with self.assertRaisesRegex(runner.H3Error, "inputs/a.png"):
            self.run_job({"id": "pic", "type": "image", "prompt": "x", "inputs": ["inputs/a.png"]})

    def test_an_unknown_field_is_refused_with_its_name(self):
        with self.assertRaisesRegex(runner.H3Error, "(?s)code 1.*不認得欄位 extends"):
            self.run_job({"id": "clip", "type": "video", "prompt": "x", "extends": "@clip"})

    def test_engine_error(self):
        with self.assertRaisesRegex(runner.H3Error, "fake engine failure"):
            self.run_job({"id": "line", "type": "tts", "prompt": "FAILME"})

    def test_no_result_reports_exit_code_and_tail(self):
        with self.assertRaisesRegex(runner.H3Error, "(?s)code 3.*engine crashed before results"):
            self.run_job({"id": "clip", "type": "video", "prompt": "NORESULT"})

    def test_stale_results_are_not_reused(self):
        out = self.tmp / "job" / "out"
        out.mkdir(parents=True)
        (out / "results.json").write_text(json.dumps({"clip": {"status": "done", "file": "old.mp4"}}))
        with self.assertRaises(runner.H3Error):
            self.run_job({"id": "clip", "type": "video", "prompt": "NORESULT"})

    def test_warning_is_kept(self):
        e = self.run_job({"id": "pic", "type": "image", "prompt": "WARNME"})
        self.assertEqual(e["warning"], "fake warning")

    def test_interrupt_stops_the_run(self):
        t0 = time.time()
        flag = {"on": False}
        threading.Timer(0.8, lambda: flag.update(on=True)).start()
        with self.assertRaises(runner.Interrupted):
            self.run_job({"id": "clip", "type": "video", "prompt": "SLOW"}, interrupted=lambda: flag["on"],
                         poll=0.1)
        self.assertLess(time.time() - t0, 10)
        res = json.loads((self.tmp / "job" / "out" / "results.json").read_text())
        self.assertEqual(res["clip"]["status"], "error")   # the fake's SIGTERM handler wrote it
        self.assertIn("中斷", res["clip"]["error"])

    def test_waits_in_process_for_a_held_lock(self):
        lock = open(self.home / "run.lock", "w")
        fcntl.flock(lock, fcntl.LOCK_EX)
        threading.Timer(1.2, lock.close).start()   # closing releases the flock
        t0 = time.time()
        e = self.run_job({"id": "line", "type": "tts", "prompt": "hi"}, lock_poll=0.2, lock_poll_max=0.4)
        self.assertEqual(e["status"], "done")
        self.assertGreater(time.time() - t0, 1.0)
        self.assertEqual(self.runs.read_text().count("run"), 1, "the runner starts once, after the lock is free")
        self.assertEqual(sum("waiting" in line for line in self.logs), 1)

    def test_lock_probe_never_creates_the_lock_file(self):
        self.assertTrue(runner.lock_free(self.home / "run.lock"))
        self.assertFalse((self.home / "run.lock").exists())

    def test_runner_killed_mid_job(self):
        with self.assertRaisesRegex(runner.H3Error, "stopped without finishing"):
            self.run_job({"id": "clip", "type": "video", "prompt": "HALT"})

    def test_quitting_python_stops_a_running_job(self):
        script = "\n".join([
            "import sys, threading, time",
            f"sys.path.insert(0, {str(HERE.parent)!r})",
            "from h3mac_nodes import runner",
            "def go():",
            "    try:",
            f"        runner.run_job({str(self.tmp / 'job')!r}, {{'id': 'clip', 'type': 'video', 'prompt': 'SLOW'}},",
            f"                       runner={str(FAKE)!r}, env={self.env!r}, log=lambda m: None)",
            "    except runner.H3Error:",
            "        pass",
            "threading.Thread(target=go, daemon=True).start()",
            "time.sleep(1.5)",   # then the interpreter exits with the job still running, as ComfyUI does on quit
        ])
        subprocess.run([sys.executable, "-c", script], timeout=60, check=True)
        res = json.loads((self.tmp / "job" / "out" / "results.json").read_text())
        self.assertEqual(res["clip"]["status"], "error")
        self.assertIn("中斷", res["clip"]["error"])

    def test_waits_for_the_gpu_lock(self):
        busy = self.tmp / "busy"
        busy.write_text("x")
        threading.Timer(1.0, busy.unlink).start()
        e = self.run_job({"id": "line", "type": "tts", "prompt": "hi"}, env=dict(self.env, H3_FAKE_BUSY=str(busy)),
                         lock_poll_max=0.3, poll=0.1)
        self.assertEqual(e["status"], "done")
        self.assertTrue(any("waiting" in line for line in self.logs))

    def test_lock_busy_without_waiting_is_an_error(self):
        busy = self.tmp / "busy"
        busy.write_text("x")
        with self.assertRaisesRegex(runner.H3Error, "已經有一批在跑"):
            self.run_job({"id": "line", "type": "tts", "prompt": "hi"}, env=dict(self.env, H3_FAKE_BUSY=str(busy)),
                         wait_for_lock=False)

    def test_interrupt_while_waiting_for_the_lock(self):
        busy = self.tmp / "busy"
        busy.write_text("x")
        flag = {"on": False}
        threading.Timer(0.5, lambda: flag.update(on=True)).start()
        with self.assertRaises(runner.Interrupted):
            self.run_job({"id": "line", "type": "tts", "prompt": "hi"}, env=dict(self.env, H3_FAKE_BUSY=str(busy)),
                         interrupted=lambda: flag["on"], lock_poll_max=5, poll=0.1)

    def test_comfy_python_env_does_not_reach_the_skill(self):
        os.environ["PYTHONPATH"] = "/somewhere/comfy"
        os.environ["VIRTUAL_ENV"] = "/somewhere/venv"
        try:
            self.run_job({"id": "clip", "type": "video", "prompt": "x"})
        finally:
            del os.environ["PYTHONPATH"], os.environ["VIRTUAL_ENV"]
        seen = json.loads((self.tmp / "job" / "out" / "received.json").read_text())
        self.assertIsNone(seen["pythonpath"])
        self.assertIsNone(seen["virtual_env"])

    def test_caps_and_check(self):
        c = runner.caps(FAKE, env=dict(self.env, H3_FAKE_OFF="tts"))
        self.assertTrue(c["types"]["video"]["ok"])
        self.assertFalse(c["types"]["tts"]["ok"])
        self.assertEqual(c["types"]["tts"]["reason"], "fake: tts is off")
        ok, text = runner.check(FAKE, env=self.env)
        self.assertTrue(ok)
        self.assertIn("fake skill check", text)


class ProgressTest(unittest.TestCase):
    def test_only_moves_forward(self):
        got = []
        p = runner.Progress(lambda k, n: got.append((k, n)))
        for line in ["…0.1 分鐘　正在做：clip（step 2/5  3.1s）", "…0.2 分鐘　正在做：clip（step 1/5  1.0s）",
                     "▶ clip：T2VA", "…0.3 分鐘　正在做：clip（step 5/5  1.0s）"]:
            p.feed(line)
        self.assertEqual(got, [(2, 5), (5, 5)])


if __name__ == "__main__":
    unittest.main()

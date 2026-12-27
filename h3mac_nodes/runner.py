"""One H3 job through the skill's Mac runner: manifest.json in, `h3mac.sh run` as a child process, the
results.json entry out. Standard library only, so the tests run without ComfyUI.

Running the skill's own command (not the engine directly) is the point: its planner picks the task, the size, the
fast path and every engine switch, takes the GPU lock (H3MAC_HOME/run.lock), and on SIGTERM stops the engine and
writes results.json.
"""
import atexit
import fcntl
import json
import os
import queue
import re
import signal
import subprocess
import threading
import time
from pathlib import Path

LOCK_BUSY = "已經有一批在跑"          # h3mac.py: another batch holds run.lock
STEP_RE = re.compile(r"step (\d+)/(\d+)")
DROP_ENV = ("PYTHONPATH", "PYTHONHOME", "PYTHONSTARTUP", "VIRTUAL_ENV", "CONDA_PREFIX", "PYTHONEXECUTABLE",
            "__PYVENV_LAUNCHER__")
RAW_MEDIA = (".mp4", ".wav", ".png")
TAIL_LINES = 25
LIVE = set()                         # runner processes now running (the atexit hook stops them)
LIVE_LOCK = threading.Lock()


class H3Error(RuntimeError):
    pass


class Interrupted(RuntimeError):
    pass


def child_env(extra=None):
    """ComfyUI's environment minus what would point the skill's Python (uv's 3.12) or the engine's .venv at
    ComfyUI's packages."""
    env = {k: v for k, v in os.environ.items() if k not in DROP_ENV}
    env.update(extra or {})
    return env


def lock_path(env=None):
    """The skill's GPU lock: H3MAC_HOME/run.lock, as h3mac.py computes it."""
    home = (env or {}).get("H3MAC_HOME") or os.environ.get("H3MAC_HOME") or "~/h3"
    return Path(home).expanduser() / "run.lock"


def lock_free(path):
    """True when nobody holds the skill's lock now. Only tests it (never creates or truncates the file; a lock file
    that does not exist is free)."""
    try:
        fd = os.open(path, os.O_RDONLY)
    except OSError:
        return True
    try:
        fcntl.flock(fd, fcntl.LOCK_EX | fcntl.LOCK_NB)
    except OSError:
        return False
    else:
        fcntl.flock(fd, fcntl.LOCK_UN)
        return True
    finally:
        os.close(fd)


def write_manifest(job_dir, job):
    job_dir = Path(job_dir)
    job_dir.mkdir(parents=True, exist_ok=True)
    path = job_dir / "manifest.json"
    path.write_text(json.dumps({"stop_on_error": False, "jobs": [job]}, ensure_ascii=False, indent=1),
                    encoding="utf-8")
    return path


def read_result(job_dir, job_id):
    try:
        res = json.loads((Path(job_dir) / "out" / "results.json").read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return None
    return res.get(job_id)


class Progress:
    """h3mac prints `…N 分鐘　正在做：<id>（step k/n  …）` every 10 s while the engine runs; this turns it into
    (done, total) for a progress bar. Steps restart per stage, so the bar only moves forward."""

    def __init__(self, on_progress=None):
        self.on_progress = on_progress
        self.best = 0.0

    def feed(self, line):
        m = STEP_RE.search(line)
        if not m or not self.on_progress:
            return
        k, n = int(m.group(1)), int(m.group(2))
        if n <= 0:
            return
        frac = min(1.0, k / n)
        if frac >= self.best:
            self.best = frac
            self.on_progress(k, n)


def _reader(stream, q):
    try:
        for line in iter(stream.readline, ""):
            q.put(line.rstrip("\n"))
    finally:
        q.put(None)


def _stop(proc, grace=60):
    """Stop a runner. SIGTERM goes to the leader only: h3mac.sh execs uv, which forwards it to h3mac.py exactly
    once (a group-wide SIGTERM would reach h3mac.py twice and cut its own cleanup short). h3mac.py then stops the
    engine, which runs in its own session, and writes results.json. SIGKILL to the whole group only after the grace
    period."""
    try:
        os.kill(proc.pid, signal.SIGTERM)
    except (ProcessLookupError, PermissionError):
        return
    try:
        proc.wait(grace)
        return
    except subprocess.TimeoutExpired:
        pass
    try:
        os.killpg(proc.pid, signal.SIGKILL)
    except (ProcessLookupError, PermissionError):
        return
    try:
        proc.wait(10)
    except subprocess.TimeoutExpired:
        pass


@atexit.register
def _stop_all_at_exit():
    """ComfyUI runs prompts in a daemon thread, so quitting it (Ctrl-C, closing the app) never reaches a runner
    started in its own session. Stop them here. Without this hook the engine still stops, but only because h3mac's
    next progress write fails with a broken pipe; do not rely on that alone."""
    with LIVE_LOCK:
        procs = [p for p in LIVE if p.poll() is None]
    for p in procs:
        try:
            os.kill(p.pid, signal.SIGTERM)
        except (ProcessLookupError, PermissionError):
            pass
    t_end = time.time() + 15
    for p in procs:
        try:
            p.wait(max(0.1, t_end - time.time()))
        except subprocess.TimeoutExpired:
            pass


def _wait_for_lock(path, log, interrupted, poll, max_poll, said):
    """Wait in-process until the skill's lock is free (polling a flock is cheap; respawning the runner is not: each
    attempt plans the job and checks the whole install before it even tries the lock). Logs once."""
    delay = poll
    while not lock_free(path):
        if not said[0]:
            log("[H3 Mac] another H3 job is running on this Mac; waiting for it to finish")
            said[0] = True
        t_end = time.time() + delay
        while time.time() < t_end:
            if interrupted():
                raise Interrupted("interrupted while waiting for the GPU lock")
            time.sleep(min(0.2, delay))
        delay = min(max_poll, delay * 1.5)


def _clean_raw(job_dir):
    """The runner keeps the engine's raw output under .h3mac/ next to out/<id>.*: drop those media copies (the
    logs stay) so a run does not take twice its size in ComfyUI's output folder."""
    work = Path(job_dir) / ".h3mac"
    if work.is_dir():
        for f in work.iterdir():
            if f.is_file() and f.suffix.lower() in RAW_MEDIA:
                try:
                    f.unlink()
                except OSError:
                    pass


def run_job(job_dir, job, *, runner, profile="preview", env=None, log=print, on_progress=None,
            interrupted=lambda: False, wait_for_lock=True, poll=0.5, lock_poll=1.0, lock_poll_max=2.0, grace=60):
    """Run one job. Returns its results.json entry plus "output", the output file's absolute path (the entry's own
    "path" is the skill's fast / quick / standard label). Raises H3Error with the skill's own reason when the job is skipped
    or fails, Interrupted when interrupted() turned true (the run is stopped first). While another H3 job holds the
    Mac's GPU lock, waits for it instead of failing."""
    job_dir = Path(job_dir)
    manifest = write_manifest(job_dir, job)
    cmd = ["sh", str(runner), "run", str(manifest), "--confirmed", "--profile", profile]
    lock, said = lock_path(env), [False]
    while True:
        if wait_for_lock:
            _wait_for_lock(lock, log, interrupted, lock_poll, lock_poll_max, said)
        out = job_dir / "out" / "results.json"
        if out.exists():
            out.unlink()
        tail, busy = [], False
        proc = subprocess.Popen(cmd, cwd=job_dir, stdin=subprocess.DEVNULL, stdout=subprocess.PIPE,
                                stderr=subprocess.STDOUT, text=True, encoding="utf-8", errors="replace",
                                bufsize=1, start_new_session=True, env=child_env(env))
        with LIVE_LOCK:
            LIVE.add(proc)
        q = queue.Queue()
        reader = threading.Thread(target=_reader, args=(proc.stdout, q), daemon=True)
        reader.start()
        progress = Progress(on_progress)
        try:
            while True:
                if interrupted():
                    log("[H3 Mac] interrupted: stopping the engine")
                    _stop(proc, grace)
                    raise Interrupted("interrupted")
                try:
                    line = q.get(timeout=poll)
                except queue.Empty:
                    if proc.poll() is not None and not reader.is_alive():
                        break          # exited, and nothing more will come (the reader's end mark was lost)
                    continue
                if line is None:
                    break
                if LOCK_BUSY in line:
                    busy = True
                tail = (tail + [line])[-TAIL_LINES:]
                if not (busy and said[0]):   # a lost race for the lock: logged once already
                    log(f"[H3 Mac] {line}")
                progress.feed(line)
            proc.wait()
        except BaseException:
            if proc.poll() is None:
                _stop(proc, grace)
            raise
        finally:
            with LIVE_LOCK:
                LIVE.discard(proc)
            proc.stdout.close()
        entry = read_result(job_dir, job["id"])
        if entry is None and busy and proc.returncode != 0 and wait_for_lock:
            if not said[0]:
                log("[H3 Mac] another H3 job is running on this Mac; waiting for it to finish")
                said[0] = True
            _sleep(lock_poll_max, interrupted)   # it took the lock between our probe and its start
            continue
        break
    if entry is None:
        raise H3Error(f"the H3 runner exited with code {proc.returncode} and no result:\n" + "\n".join(tail))
    status = entry.get("status")
    if status == "done":
        path = job_dir / "out" / entry["file"]
        if not path.is_file():
            raise H3Error(f"the H3 runner reported {entry['file']} but it is not in {path.parent}")
        _clean_raw(job_dir)
        return dict(entry, output=str(path))
    if status == "skipped":
        raise H3Error(f"H3 skipped this job: {entry.get('reason') or 'no reason given'}")
    if status == "running":
        raise H3Error("the H3 runner stopped without finishing this job (killed?):\n" + "\n".join(tail))
    raise H3Error(f"H3 job {status or 'failed'}: {(entry.get('error') or entry.get('reason') or '')[-1500:]}")


def _sleep(seconds, interrupted):
    t_end = time.time() + seconds
    while time.time() < t_end:
        if interrupted():
            raise Interrupted("interrupted while waiting for the GPU lock")
        time.sleep(0.2)


def caps(runner, env=None, timeout=300):
    """`h3mac.sh caps`: which job types this Mac can run now, with the reason for each that cannot. The first call
    on a fresh Mac also bootstraps uv and its Python 3.12, hence the long timeout."""
    r = subprocess.run(["sh", str(runner), "caps"], capture_output=True, text=True, timeout=timeout,
                       stdin=subprocess.DEVNULL, env=child_env(env))
    if r.returncode != 0:
        raise H3Error(f"h3mac caps failed ({r.returncode}): {(r.stderr or r.stdout)[-800:]}")
    return json.loads(r.stdout)


def check(runner, env=None, timeout=600):
    """`h3mac.sh check`: the skill's own install report (engine pin, files, models). Returns (ok, text)."""
    r = subprocess.run(["sh", str(runner), "check"], capture_output=True, text=True, timeout=timeout,
                       stdin=subprocess.DEVNULL, env=child_env(env))
    return r.returncode == 0, (r.stdout + r.stderr).strip()

"""CPU tests for several clips in one process (minimax_h3_mlx/worker.py, set_keep_loaded, resident text-encoder layers).

No weights: fake pipelines and a fake encoder layer. The on-device gate (each clip's md5 equal to its single run)
is in docs/audio-jobs.md.

    PYTHONPATH=<pytest> ./.venv/bin/python -m pytest -q tests/test_worker.py
"""

from __future__ import annotations

import io
import json
import sys
from pathlib import Path
from types import SimpleNamespace

import mlx.core as mx
import numpy as np
import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
MLX_DEFAULT_DEVICE = "cpu"  # the CPU while this module's tests run (tests/conftest.py); a module-level switch would leak into later modules

from minimax_h3_mlx import pipeline as pipeline_module  # noqa: E402
from minimax_h3_mlx import worker as worker_module  # noqa: E402
from minimax_h3_mlx.text_encoder import MiniMaxH3TextEncoder  # noqa: E402


# ------------------------------------------------------------------------------------------------ kept components

def test_obtain_keeps_only_what_it_is_asked_to():
    pipe = object.__new__(pipeline_module.MiniMaxH3Pipeline)
    calls = []
    load = lambda: calls.append(1) or object()  # noqa: E731
    a, b = pipe._obtain("dit", load), pipe._obtain("dit", load)
    assert a is not b and len(calls) == 2                 # default: a fresh component every call (stock)
    pipe.set_keep_loaded(dit=True)
    a, b = pipe._obtain("dit", load), pipe._obtain("dit", load)
    assert a is b and len(calls) == 3
    c = pipe._obtain("audio_vae", load)
    assert c is not pipe._obtain("audio_vae", load)       # not asked for: not kept
    pipe.set_keep_loaded(audio_vae=True)                  # dropping "dit" drops what was kept for it
    assert "dit" not in pipe._kept
    pipe.set_keep_loaded(video_vae=True)
    v = pipe._obtain("video_vae", load)
    assert v is pipe._obtain("video_vae", load) and pipe._keeps("video_vae") and not pipe._keeps("audio_vae")


# ------------------------------------------------------------------------------------------------ resident layers

class FakeLayer:
    """A stand-in decoder layer: h -> h * (1 + w), so the output depends on the weights it was updated with."""

    def __init__(self):
        self.w = None
        self.self_attn = SimpleNamespace(rotary_emb=SimpleNamespace(fused_apply=True))

    def update(self, tree):
        self.w = tree["w"]

    def __call__(self, h, mask, cache, position_ids, position_embeddings):
        return h * (1.0 + self.w)


def fake_encoder(resident: bool, reads: list):
    enc = object.__new__(MiniMaxH3TextEncoder)
    enc.num_layers, enc.prefetch_layers, enc.resident_layers = 4, 2, resident
    enc._stream_layer = FakeLayer()
    enc._fast_layer_updates = lambda i: reads.append(i) or [("w", mx.array([0.5 + i], mx.float32))]
    enc._fast_embedding_rows = lambda ids: mx.ones((1, 3, 1), mx.float32)
    return enc


def test_resident_layers_run_the_same_loop_without_reading_again():
    for resident in (False, True):
        reads = []
        enc = fake_encoder(resident, reads)
        first = np.array(enc._hidden_states_fast([(mx.array([[1, 2, 3]]), None, None)], None, None)[0])
        second = np.array(enc._hidden_states_fast([(mx.array([[1, 2, 3]]), None, None)], None, None)[0])
        np.testing.assert_array_equal(first, second)
        np.testing.assert_array_equal(first, np.full((1, 3, 1), 1.5 * 2.5 * 3.5 * 4.5, np.float32))
        assert reads == ([0, 1, 2, 3] if resident else [0, 1, 2, 3] * 2)


# ------------------------------------------------------------------------------------------------ worker

class FakePipe:
    built = 0

    def __init__(self):
        self._audio_config = SimpleNamespace(sampling_rate=32000)
        self.keep = None
        self.calls = []

    @classmethod
    def from_pretrained(cls, *a, **kw):
        cls.built += 1
        return cls()

    def set_keep_loaded(self, **kw):
        self.keep = kw

    delay = 0.0

    def __call__(self, prompt, **kw):
        self.calls.append((prompt, kw["seed"]))
        if FakePipe.delay:
            import time
            time.sleep(FakePipe.delay)
        print(f"step 1/1 for {prompt}")
        audio = np.full((2, 3200), kw["seed"] / 100, np.float32)
        return pipeline_module.GenerationResult(video=None, audio=audio, sample_rate=32000)


_PLAIN_FROM_PRETRAINED = FakePipe.__dict__["from_pretrained"]


@pytest.fixture
def fake(monkeypatch):
    import minimax_h3_mlx.media as media

    FakePipe.built = 0
    FakePipe.delay = 0.0
    # Worker replaces from_pretrained on the pipeline class with a wrapper that caches its pipe. Start each test from
    # the plain method and put it back afterwards (monkeypatch), or the next test's Worker wraps this test's wrapper
    # and gets its cached pipe (in reversed order FakePipe.built stayed 0)
    monkeypatch.setattr(FakePipe, "from_pretrained", _PLAIN_FROM_PRETRAINED)
    monkeypatch.setattr(pipeline_module, "MiniMaxH3Pipeline", FakePipe)
    saved = {}
    monkeypatch.setattr(media, "save_wav", lambda path, audio, rate: saved.__setitem__(str(path), float(audio[0, 0])))
    return saved


def argv(out, seed, *extra):
    return ["a line", "--checkpoint", "/nonexistent", "--resolution", "32x32", "--audio-only", "--seed", str(seed),
            "-o", str(out), *extra]


def test_worker_loads_once_and_refuses_other_process_arguments(fake, tmp_path):
    w = worker_module.Worker(keep_text_encoder=True)
    assert w.run(argv(tmp_path / "a.wav", 3)) == (0, None)
    assert w.run(argv(tmp_path / "b.wav", 4, "--duration", "7")) == (0, None)   # per-clip: seed, duration, output
    assert FakePipe.built == 1 and w.pipe.keep == {"dit": True, "audio_vae": True, "text_encoder": True,
                                                   "video_vae": False}
    assert [s for _, s in w.pipe.calls] == [3, 4]
    rc, refused = w.run(argv(tmp_path / "c.wav", 5, "--steps", "9"))
    assert rc == 2 and "steps" in refused and len(w.pipe.calls) == 2
    assert fake == pytest.approx({str(tmp_path / "a.wav"): 0.03, str(tmp_path / "b.wav"): 0.04})


def test_a_clip_refused_before_anything_loaded_does_not_set_the_arguments(fake, tmp_path, monkeypatch):
    from minimax_h3_mlx import generate_cli

    w, plain = worker_module.Worker(), generate_cli.main
    monkeypatch.setattr(generate_cli, "main", lambda args: 2)                    # as for a mistyped adapter path
    assert w.run(argv(tmp_path / "a.wav", 3, "--steps", "9")) == (2, None)
    monkeypatch.setattr(generate_cli, "main", plain)
    assert w.run(argv(tmp_path / "b.wav", 4)) == (0, None) and FakePipe.built == 1   # corrected: other arguments, same worker
    rc, refused = w.run(argv(tmp_path / "c.wav", 5, "--steps", "9"))
    assert rc == 2 and "steps" in refused


def test_a_clip_that_failed_while_loading_keeps_its_arguments(fake, tmp_path, monkeypatch, capsys):
    """It may have set switches of the whole process already (the W8A8 store): another clip's arguments stay refused."""
    from minimax_h3_mlx import generate_cli

    def main(args):
        raise RuntimeError("no such checkpoint")
    w = worker_module.Worker()
    monkeypatch.setattr(generate_cli, "main", main)
    assert w.run(argv(tmp_path / "a.wav", 3, "--steps", "9")) == (1, None)
    rc, refused = w.run(argv(tmp_path / "b.wav", 4))
    assert rc == 2 and "steps" in refused and w.pipe is None

    def stop(args):
        raise SystemExit("--w8a8-prefetch needs --w8a8-weights")
    monkeypatch.setattr(generate_cli, "main", stop)
    assert w.run(argv(tmp_path / "c.wav", 5, "--steps", "9")) == (1, None)     # a text is no exit code: the worker lives on
    assert "needs --w8a8-weights" in capsys.readouterr().err


def test_the_canvas_is_per_clip_and_the_video_vae_kept_on_request(fake, tmp_path):
    w = worker_module.Worker(keep_video_vae=True)
    assert w.run(argv(tmp_path / "a.wav", 3)) == (0, None)
    b = argv(tmp_path / "b.wav", 4)
    b[b.index("--resolution") + 1] = "64x32"
    assert w.run(b + ["--draft-resolution", "32x32"]) == (0, None)        # another canvas, same pipeline
    assert FakePipe.built == 1 and w.pipe.keep["video_vae"] is True


def test_the_buffer_cache_is_per_clip_and_set_anew_by_each(fake, tmp_path, monkeypatch):
    from minimax_h3_mlx.streaming import dit_buffer_cache_mb

    seen, call = [], FakePipe.__call__
    monkeypatch.setattr(FakePipe, "__call__", lambda self, prompt, **kw: (seen.append(dit_buffer_cache_mb()), call(self, prompt, **kw))[1])
    w = worker_module.Worker()
    for n, more in enumerate(([], ["--dit-cache-mb", "512"], [])):
        assert w.run(argv(tmp_path / f"{n}.wav", n, *more)) == (0, None)
    assert seen == [0, 512, 0] and FakePipe.built == 1


def test_serve_protocol_logs_each_clip_apart(fake, tmp_path):
    reqs = [{"argv": argv(tmp_path / f"{n}.wav", n), "log": str(tmp_path / f"{n}.log")} for n in (1, 2)]
    reqs.append({"argv": argv(tmp_path / "3.wav", 3, "--steps", "9"), "log": str(tmp_path / "3.log")})
    reply = io.StringIO()
    worker_module.serve(io.StringIO("".join(json.dumps(r) + "\n" for r in reqs)), reply)
    out = [json.loads(line) for line in reply.getvalue().splitlines()]
    assert [(o["n"], o["rc"]) for o in out] == [(1, 0), (2, 0), (3, 2)] and "refused" in out[2]
    for n in (1, 2):
        text = (tmp_path / f"{n}.log").read_text()
        assert "step 1/1 for a line" in text and "peak memory footprint" in text
        assert f"{n}.wav" in text and f"{3 - n}.wav" not in text   # nothing of the other clip
    assert "refused" in (tmp_path / "3.log").read_text()


def test_a_read_only_cache_dir_is_a_warning_not_an_error(tmp_path, capsys):
    """--video-vae-param-cache / --adaln-disk-cache on a directory the job cannot write: the run goes on."""
    import os
    import inspect
    from minimax_h3_mlx.load import save_param_cache

    ro = tmp_path / "ro"
    ro.mkdir()
    os.chmod(ro, 0o555)
    try:
        assert save_param_cache(ro / "video-vae-x.safetensors", {"w": mx.zeros((2,))}, "k") is False
        assert "not saved" in capsys.readouterr().out and list(ro.iterdir()) == []
    finally:
        os.chmod(ro, 0o755)
    assert save_param_cache(ro / "video-vae-x.safetensors", {"w": mx.zeros((2,))}, "k") is True
    _, meta = mx.load(str(ro / "video-vae-x.safetensors"), return_metadata=True)
    assert meta["key"] == "k"
    # the AdaLN save sits in the same guard (a full _ensure_cache needs a DiT and its weights)
    src = inspect.getsource(pipeline_module.MiniMaxH3Pipeline._ensure_cache)
    assert "except (OSError, RuntimeError)" in src and "not saved" in src


# ------------------------------------------------------------------------------------------------ socket worker

def _lock_holder(path):
    """A child process holding ``path`` with flock until its stdin closes (another job's GPU lock)."""
    import subprocess

    code = ("import fcntl,sys; f=open(sys.argv[1],'w'); fcntl.flock(f, fcntl.LOCK_EX); print('locked', flush=True); "
            "sys.stdin.read()")
    p = subprocess.Popen([sys.executable, "-c", code, str(path)], stdin=subprocess.PIPE, stdout=subprocess.PIPE,
                         text=True)
    assert p.stdout.readline().strip() == "locked"
    return p


@pytest.fixture
def sock_dir():
    """A short directory: a Unix socket path must fit in 104 bytes (pytest's tmp_path often does not)."""
    import shutil
    import tempfile

    d = Path(tempfile.mkdtemp(prefix="w", dir="/tmp"))
    yield d
    shutil.rmtree(d, ignore_errors=True)


def _serve_in_thread(tmp_path, **kw):
    import threading
    from minimax_h3_mlx import worker_server

    path = str(tmp_path / "w.sock")
    done = {}
    t = threading.Thread(target=lambda: done.setdefault("rc", worker_server.serve_socket(path, poll_s=0.05, **kw)),
                         daemon=True)
    t.start()
    import socket
    import time
    for _ in range(200):                     # listening, not just bound (the file appears at bind)
        probe = socket.socket(socket.AF_UNIX, socket.SOCK_STREAM)
        try:
            probe.connect(path)
            probe.close()
            break
        except OSError:
            probe.close()
            time.sleep(0.02)
    return path, t, done


def _talk(path, *requests):
    import socket

    s = socket.socket(socket.AF_UNIX, socket.SOCK_STREAM)
    s.connect(path)
    rf, wf = s.makefile("r"), s.makefile("w")
    out = []
    for r in requests:
        wf.write(json.dumps(r) + "\n")
        wf.flush()
        out.append(json.loads(rf.readline()))
    rf.close(), wf.close(), s.close()                                   # all three: the worker sees the end
    return out


def test_lock_held_sees_a_flock_without_taking_it(tmp_path):
    from minimax_h3_mlx.worker_server import lock_held

    lock = tmp_path / "run.lock"
    lock.write_text("")
    assert not lock_held(str(lock))
    holder = _lock_holder(lock)
    try:
        assert lock_held(str(lock)) and lock_held(str(lock))            # asking twice: still the holder's
    finally:
        holder.stdin.close(), holder.wait()
    assert not lock_held(str(lock)) and not lock_held(str(tmp_path / "missing"))


def test_socket_worker_runs_clips_only_under_the_lock_and_stays_between_clients(fake, sock_dir):
    lock = sock_dir / "run.lock"
    lock.write_text("")
    path, t, done = _serve_in_thread(sock_dir, identity="e1", lock_path=str(lock), lock_grace_s=60)
    req = lambda n: {"argv": argv(sock_dir / f"{n}.wav", n), "log": str(sock_dir / f"{n}.log")}  # noqa: E731
    hello, refused = _talk(path, {"hello": {"identity": "e1"}}, req(1))
    assert hello["ok"] and "lock is not held" in refused["refused"] and FakePipe.built == 0
    holder = _lock_holder(lock)                                         # the client's job holds the lock
    try:
        a = _talk(path, {"hello": {"identity": "e1"}}, req(2), req(3))
        b = _talk(path, {"hello": {"identity": "e1"}}, req(4))          # a second job: the same process, warm
    finally:
        holder.stdin.close(), holder.wait()
    assert [r["rc"] for r in a[1:] + b[1:]] == [0, 0, 0] and b[0]["clips"] == 3 and FakePipe.built == 1
    assert "peak memory footprint" in (sock_dir / "4.log").read_text()
    stale = _talk(path, {"hello": {"identity": "e2"}})                  # a new engine pin: the old worker goes
    assert "stale" in stale[0]
    t.join(5)
    assert not t.is_alive() and done["rc"] == 0 and not (sock_dir / "w.sock").exists()


def test_socket_worker_exits_when_idle_or_when_another_job_holds_the_lock(fake, sock_dir):
    import time

    path, t, done = _serve_in_thread(sock_dir, idle_exit_s=0.3)
    t.join(5)
    assert not t.is_alive() and not (sock_dir / "w.sock").exists()     # idle timeout
    lock = sock_dir / "run.lock"
    lock.write_text("")
    path, t, done = _serve_in_thread(sock_dir, lock_path=str(lock), lock_grace_s=0.3)
    time.sleep(0.5)
    assert t.is_alive()                                                 # lock free: it stays
    holder = _lock_holder(lock)
    try:
        t.join(5)
        assert not t.is_alive()                                         # another job took the GPU: it went
    finally:
        holder.stdin.close(), holder.wait()


def test_socket_worker_exit_request_and_a_second_server_leaves_the_first(fake, sock_dir):
    from minimax_h3_mlx import worker_server

    path, t, done = _serve_in_thread(sock_dir)
    assert worker_server.serve_socket(path) == 0 and t.is_alive()     # someone serves there: the newcomer leaves
    assert _talk(path, {"exit": True}) == [{"bye": True}]
    t.join(5)
    assert not t.is_alive() and not (sock_dir / "w.sock").exists()


def test_a_clip_whose_lock_goes_away_ends_the_worker(fake, sock_dir):
    """The client was killed outright mid-clip (its lock released): the clip must not run on beside the next job."""
    import threading

    lock = sock_dir / "run.lock"
    lock.write_text("")
    lost = threading.Event()
    path, t, done = _serve_in_thread(sock_dir, lock_path=str(lock), on_lock_lost=lost.set)
    holder = _lock_holder(lock)
    FakePipe.delay = 1.5
    talk = threading.Thread(target=lambda: _talk(path, {"argv": argv(sock_dir / "1.wav", 1), "log": str(sock_dir / "1.log")}),
                            daemon=True)
    talk.start()
    import time
    time.sleep(0.4)
    holder.stdin.close(), holder.wait()                                 # the client's lock is gone mid-clip
    assert lost.wait(3)
    talk.join(5)


def test_requests_outside_the_allowed_folders_or_off_the_fast_path_are_refused(tmp_path):
    from minimax_h3_mlx.worker_server import request_problem

    jobs, models = tmp_path / "jobs", tmp_path / "models"
    (jobs / "j1").mkdir(parents=True), models.mkdir()
    (tmp_path / "link").symlink_to(models)
    ok = ["/a prompt can start with a slash", "--checkpoint", str(tmp_path / "link" / "FL2VA"), "--draft-resolution",
          "448x256", "--output", str(jobs / "j1" / "a.mp4")]
    roots = [str(jobs), str(models)]
    assert request_problem(ok, str(jobs / "j1" / "a.log"), roots, True) is None
    assert "outside" in request_problem(ok, "/etc/x.log", roots, True)
    assert "outside" in request_problem(ok + ["--forward-profile-json", str(jobs / ".." / "x.json")], None, roots, True)
    assert "not a fast-path" in request_problem(ok + ["--ref-image", str(jobs / "j1" / "p.png")], None, roots, True)
    no_draft = [x for x in ok if x not in ("--draft-resolution", "448x256")]
    assert "not a fast-path" in request_problem(no_draft, None, roots, True)
    assert request_problem(no_draft, None, roots, False) is None


def test_only_the_workers_own_user_may_connect(sock_dir):
    import os
    import socket
    from minimax_h3_mlx.worker_server import peer_uid

    a, b = socket.socketpair(socket.AF_UNIX, socket.SOCK_STREAM)
    try:
        assert peer_uid(a) == os.getuid()
    finally:
        a.close(), b.close()


def test_the_busy_file_is_written_only_while_a_clip_runs(fake, sock_dir):
    import threading
    import time

    lock, busy = sock_dir / "run.lock", sock_dir / "gpu.busy"
    lock.write_text("")
    path, t, done = _serve_in_thread(sock_dir, lock_path=str(lock), lock_grace_s=60, busy_path=str(busy))
    holder = _lock_holder(lock)
    FakePipe.delay = 0.8
    try:
        assert not busy.exists()                                        # idle: not busy
        th = threading.Thread(target=lambda: _talk(path, {"argv": argv(sock_dir / "1.wav", 1),
                                                          "log": str(sock_dir / "1.log")}), daemon=True)
        th.start()
        time.sleep(0.4)
        assert busy.read_text().split()[1] == "vworker"                 # during the clip
        th.join(5)
        assert not busy.exists()                                        # after it
        busy.write_text("12345 otherjob\n")                             # a stale one (the lock is ours): replaced
        _talk(path, {"argv": argv(sock_dir / "2.wav", 2), "log": str(sock_dir / "2.log")})
        assert not busy.exists()
        busy.write_text("12345 otherjob\n")                             # written by someone after our clip: kept
        _Busy = __import__("minimax_h3_mlx.worker_server", fromlist=["_Busy"])._Busy
        with _Busy(None):
            pass
        assert busy.read_text().startswith("12345")
    finally:
        holder.stdin.close(), holder.wait()


def test_each_clip_reports_its_own_peak_not_the_lifetime_one():
    import mmap
    import sys as _sys

    if _sys.platform != "darwin":
        pytest.skip("macOS footprint intervals")
    m = mmap.mmap(-1, 200 << 20)
    for i in range(0, 200 << 20, 4096):
        m[i] = 1
    m.close()
    life = worker_module.lifetime_peak_footprint()
    assert worker_module.reset_clip_peak()
    assert worker_module.clip_peak_footprint() < life - (150 << 20)    # the 200 MB of before is not this clip's

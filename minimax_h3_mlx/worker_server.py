"""The clip worker on a Unix socket: one process that stays warm between jobs, for callers that start a new process
per job (off unless ``scripts/generate_worker.py --socket`` is run).

Same clips as ``worker.serve`` (each request is the argument list ``scripts/generate.py`` would get; same graph, same
weights, so a clip's output is the file a single run writes), but the worker outlives its client: the next job
connects to the same process and finds its components loaded. It never takes the GPU lock itself: a clip runs only
while the lock file is held (by the client), and while no client is connected it exits on its own

- after ``idle_exit_s`` seconds without a clip (0: never),
- when the lock has been held for ``lock_grace_s`` seconds by someone who is not its client (another job needs the
  memory: it goes before that job loads much),
- when a client says another identity (``--identity``, e.g. the engine commit: a new engine pin) or asks it to.

and while a clip runs it ends at once if the lock is released (its client died without stopping it): a clip never
runs beside the next lock holder's job. With ``busy_path`` it writes ``<pid> vworker`` there while a clip runs (and
only then), the busy signal the lock holders write, so an idle worker never looks busy.

Only processes of the worker's own user may connect (peer uid checked; the socket file is 0600 in a 0700 folder).
With ``allow_roots`` every path a request names must resolve under one of them, and with ``fast_path_only`` only
text-only fast-path clips are run.

Protocol, one JSON object per line each way, one client at a time:
``{"hello": {"identity": "..."}}`` -> ``{"ok": true, "pid": ...}`` or ``{"stale": "...", "pid": ...}`` (then it exits);
``{"argv": [...], "log": "clip.log"}`` -> ``{"n": 1, "rc": 0, "seconds": ..., "peak_bytes": ...}`` or with ``refused``;
``{"exit": true}`` -> ``{"bye": true}`` (then it exits).
"""

from __future__ import annotations

import errno
import fcntl
import json
import os
import select
import signal
import socket
import struct
import sys
import time

from .worker import Worker, run_logged

# a fast-path clip is text only: a request naming any input file of these kinds is not one
NOT_FAST_PATH = ("--image", "--ref-image", "--ref-video", "--ref-audio", "--context-video", "--drive-audio")


def peer_uid(conn: socket.socket) -> int | None:
    """The uid of the process at the other end of a Unix socket (macOS LOCAL_PEERCRED, Linux SO_PEERCRED)."""
    try:
        if sys.platform == "darwin":
            raw = conn.getsockopt(0, 1, 76)                 # SOL_LOCAL, LOCAL_PEERCRED: struct xucred
            return struct.unpack_from("Ii", raw)[1]         # cr_version, cr_uid
        raw = conn.getsockopt(socket.SOL_SOCKET, getattr(socket, "SO_PEERCRED", 17), 12)
        return struct.unpack("iii", raw)[1]                 # pid, uid, gid
    except OSError:
        return None


def request_problem(argv: list[str], log: str | None, roots: list[str], fast_path_only: bool) -> str | None:
    """Why this clip request is not accepted (None: accepted). Every absolute path in it (the log too; the prompt,
    argv[0], is text) must lie under one of ``roots`` after resolving links; with ``fast_path_only`` it must be a
    text-only fast-path clip (a draft canvas, no input media)."""
    if fast_path_only:
        bad = [flag for flag in NOT_FAST_PATH if flag in argv]
        if bad or "--draft-resolution" not in argv:
            return f"not a fast-path clip ({', '.join(bad) or 'no --draft-resolution'})"
    if roots:
        for value in [*argv[1:], *([log] if log else [])]:
            if isinstance(value, str) and value.startswith("/"):
                real = os.path.realpath(value)
                if not any(real == r or real.startswith(r.rstrip(os.sep) + os.sep) for r in roots):
                    return f"path outside the allowed folders: {value}"
    return None


def lock_held(path: str | None) -> bool:
    """Whether anyone holds ``path`` (flock or fcntl lock), asked without taking it (F_GETLK only queries)."""
    if not path:
        return False
    try:
        fd = os.open(path, os.O_RDONLY)
    except OSError:
        return False
    try:
        # struct flock on macOS / BSD: off_t l_start, off_t l_len, pid_t l_pid, short l_type, short l_whence
        query = struct.pack("qqihh", 0, 0, 0, fcntl.F_WRLCK, os.SEEK_SET)
        start, length, pid, kind, whence = struct.unpack("qqihh", fcntl.fcntl(fd, fcntl.F_GETLK, query))
        return kind != fcntl.F_UNLCK
    except OSError:
        return False
    finally:
        os.close(fd)


def _listen(path: str) -> socket.socket | None:
    """A listening socket at ``path``, or None when a live worker already listens there."""
    os.makedirs(os.path.dirname(path) or ".", mode=0o700, exist_ok=True)
    sock = socket.socket(socket.AF_UNIX, socket.SOCK_STREAM)
    try:
        sock.bind(path)
    except OSError as exc:
        if exc.errno != errno.EADDRINUSE:
            raise
        probe = socket.socket(socket.AF_UNIX, socket.SOCK_STREAM)
        try:
            probe.connect(path)
            probe.close()
            sock.close()
            return None                      # someone is serving: leave it
        except OSError:
            os.unlink(path)                  # a stale file from a worker that is gone
            sock.bind(path)
    os.chmod(path, 0o600)
    sock.listen(8)                           # macOS refuses a connect when the queue is full
    return sock


class _Busy:
    """"<pid> vworker" in the busy file while a clip runs (the signal other services read instead of the process
    list, as the lock holders write it); removed after the clip only if it is still this process's."""

    def __init__(self, path: str | None):
        self.path = path

    def __enter__(self):
        if self.path:
            try:
                tmp = f"{self.path}.{os.getpid()}"
                with open(tmp, "w") as f:
                    f.write(f"{os.getpid()} vworker\n")
                os.replace(tmp, self.path)
            except OSError:
                pass
        return self

    def __exit__(self, *exc):
        if self.path:
            try:
                with open(self.path) as f:
                    mine = f.read().split()[:1] == [str(os.getpid())]
                if mine:
                    os.unlink(self.path)
            except OSError:
                pass
        return False


def _drop_buffer_cache() -> None:
    """Return MLX's cached (free) Metal buffers to the system; the kept weights stay. No effect on any result."""
    try:
        import mlx.core as mx

        (getattr(mx, "clear_cache", None) or mx.metal.clear_cache)()
    except Exception:
        pass


class _Exit(BaseException):
    """Leave the serve loop (a signal, an exit request, a stale identity). A BaseException, so a signal that lands
    while a clip runs is not taken for that clip's own error (Worker.run catches Exception)."""


def _lock_watch(lock_path: str, on_lost, poll_s: float):
    """While a clip runs: if the lock is no longer held (its client died without stopping the clip, e.g. SIGKILL),
    the clip must not go on beside the next lock holder's job: ``on_lost()`` (default: end this process now)."""
    import threading

    stop = threading.Event()

    def watch():
        misses = 0
        while not stop.wait(poll_s):
            misses = 0 if lock_held(lock_path) else misses + 1
            if misses >= 2:
                print("worker: the GPU lock was released during a clip: exiting", file=sys.__stderr__, flush=True)
                on_lost()
                return

    t = threading.Thread(target=watch, daemon=True)
    t.start()
    return stop


def serve_socket(path: str, *, identity: str = "", lock_path: str | None = None, idle_exit_s: float = 0.0,
                 lock_grace_s: float = 3.0, keep_text_encoder: bool = False, keep_video_vae: bool = False,
                 poll_s: float = 0.25, on_lock_lost=None, allow_roots=(), fast_path_only: bool = False,
                 busy_path: str | None = None) -> int:
    roots = [os.path.realpath(r) for r in allow_roots]
    listener = _listen(path)
    if listener is None:
        print(f"worker: another worker serves {path}", flush=True)
        return 0
    worker = Worker(keep_text_encoder=keep_text_encoder, keep_video_vae=keep_video_vae)
    n = 0
    idle_since = time.monotonic()
    held_since = None
    reason = "end"

    def stop(signum, frame):
        raise _Exit(f"signal {signum}")

    import threading

    if threading.current_thread() is threading.main_thread():   # handlers can only be set there (tests use a thread)
        signal.signal(signal.SIGTERM, stop)
        signal.signal(signal.SIGHUP, stop)
    print(f"worker: pid {os.getpid()} on {path} (identity {identity or '-'}, idle exit {idle_exit_s:g} s, "
          f"lock {lock_path or '-'})", flush=True)
    try:
        while True:
            ready, _, _ = select.select([listener], [], [], poll_s)
            now = time.monotonic()
            if not ready:
                if idle_exit_s > 0 and now - idle_since >= idle_exit_s:
                    reason = f"idle {idle_exit_s:g} s"
                    break
                if lock_held(lock_path):
                    held_since = held_since if held_since is not None else now
                    if now - held_since >= lock_grace_s:
                        reason = "another job holds the GPU lock"
                        break
                else:
                    held_since = None
                continue
            conn, _ = listener.accept()
            if peer_uid(conn) != os.getuid():                   # only this account's own processes are clients
                conn.close()
                continue
            with conn, conn.makefile("r", encoding="utf-8") as rf, conn.makefile("w", encoding="utf-8") as wf:
                def send(obj):
                    wf.write(json.dumps(obj) + "\n")
                    wf.flush()

                for line in rf:
                    if not line.strip():
                        continue
                    request = json.loads(line)
                    if "hello" in request:
                        theirs = str(request["hello"].get("identity", ""))
                        if theirs != identity:
                            send({"stale": f"worker identity {identity!r}, client {theirs!r}", "pid": os.getpid()})
                            raise _Exit("stale identity")
                        send({"ok": True, "pid": os.getpid(), "clips": n})
                    elif request.get("exit"):
                        send({"bye": True})
                        raise _Exit("asked to exit")
                    elif "argv" in request:
                        n += 1
                        problem = request_problem(list(request["argv"]), request.get("log"), roots, fast_path_only)
                        if problem:
                            send({"n": n, "rc": 2, "refused": problem})
                            continue
                        if lock_path and not lock_held(lock_path):
                            send({"n": n, "rc": 2, "refused": "the GPU lock is not held: run clips under it"})
                            continue
                        watch = _lock_watch(lock_path, on_lock_lost or (lambda: os._exit(70)), poll_s) \
                            if lock_path else None
                        try:
                            with _Busy(busy_path):
                                reply = run_logged(worker, request["argv"], request.get("log"))
                        finally:
                            if watch is not None:
                                watch.set()
                        _drop_buffer_cache()        # idle with only the kept weights, not the last clip's buffers
                        send({"n": n, **reply})
                    else:
                        send({"refused": "unknown request"})
            idle_since = time.monotonic()        # the client is gone: idle from now, its lock about to go too
            held_since = None
    except _Exit as exc:
        reason = str(exc)
    finally:
        try:
            listener.close()
            if os.path.exists(path):
                os.unlink(path)
        except OSError:
            pass
        print(f"worker: exit after {n} clips ({reason})", flush=True)
    return 0

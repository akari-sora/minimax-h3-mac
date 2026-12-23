#!/usr/bin/env python3
"""Several clips in one process: one JSON request per line on stdin, each the argument list scripts/generate.py
would take for that clip (see minimax_h3_mlx/worker.py for the protocol).

    printf '%s\n' '{"argv": ["a line", "--checkpoint", "...", "--audio-only", "-o", "a.wav"], "log": "a.log"}' \\
        | python scripts/generate_worker.py [--keep-text-encoder]

--keep-text-encoder also keeps the streamed text encoder's layers loaded between clips (with
--text-encoder-fast-stream; ~13 GB for the 4-bit encoder, so only on a Mac with the memory for it).
--keep-video-vae also keeps the video VAE decoder (video clips).

--socket PATH serves on a Unix socket instead and outlives its clients (minimax_h3_mlx/worker_server.py): clips run
only while --lock is held, and it exits after --idle-exit-s, when someone else holds the lock for --lock-grace-s,
or when a client names another --identity.
"""
import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from minimax_h3_mlx.worker import serve  # noqa: E402

if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--keep-text-encoder", action="store_true",
                    help="keep the text encoder's layers loaded between clips (fast stream only)")
    ap.add_argument("--keep-video-vae", action="store_true", help="keep the video VAE decoder between clips")
    ap.add_argument("--socket", help="serve on this Unix socket and stay between clients")
    ap.add_argument("--identity", default="", help="with --socket: clients naming another identity make it exit")
    ap.add_argument("--lock", help="with --socket: the GPU lock file; clips run only while it is held")
    ap.add_argument("--idle-exit-s", type=float, default=0.0, help="with --socket: exit after this idle time")
    ap.add_argument("--lock-grace-s", type=float, default=3.0,
                    help="with --socket: exit when someone else holds --lock this long while it is idle")
    ap.add_argument("--allow-root", action="append", default=[],
                    help="with --socket: every path a request names must lie under one of these (repeatable)")
    ap.add_argument("--fast-path-only", action="store_true",
                    help="with --socket: run only text-only fast-path clips (a draft canvas, no input media)")
    ap.add_argument("--busy-file", help="with --socket: write '<pid> vworker' here while a clip runs (only then)")
    a = ap.parse_args()
    if a.socket:
        from minimax_h3_mlx.worker_server import serve_socket

        raise SystemExit(serve_socket(a.socket, identity=a.identity, lock_path=a.lock, idle_exit_s=a.idle_exit_s,
                                      lock_grace_s=a.lock_grace_s, keep_text_encoder=a.keep_text_encoder,
                                      keep_video_vae=a.keep_video_vae, allow_roots=a.allow_root,
                                      fast_path_only=a.fast_path_only, busy_path=a.busy_file))
    raise SystemExit(serve(keep_text_encoder=a.keep_text_encoder, keep_video_vae=a.keep_video_vae))

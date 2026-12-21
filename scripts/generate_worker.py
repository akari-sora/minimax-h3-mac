#!/usr/bin/env python3
"""Several clips in one process: one JSON request per line on stdin, each the argument list scripts/generate.py
would take for that clip (see minimax_h3_mlx/worker.py for the protocol).

    printf '%s\n' '{"argv": ["a line", "--checkpoint", "...", "--audio-only", "-o", "a.wav"], "log": "a.log"}' \\
        | python scripts/generate_worker.py [--keep-text-encoder]

--keep-text-encoder also keeps the streamed text encoder's layers loaded between clips (with
--text-encoder-fast-stream; ~13 GB for the 4-bit encoder, so only on a Mac with the memory for it).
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
    raise SystemExit(serve(keep_text_encoder=ap.parse_args().keep_text_encoder))

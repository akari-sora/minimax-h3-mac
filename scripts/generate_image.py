#!/usr/bin/env python3
"""Wrapper for the P-Image-OSS image CLI (``python -m minimax_h3_mlx.image_cli``), runnable by path."""

from __future__ import annotations

import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from minimax_h3_mlx.image_cli import main  # noqa: E402

if __name__ == "__main__":
    raise SystemExit(main())

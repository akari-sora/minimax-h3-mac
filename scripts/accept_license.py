#!/usr/bin/env python3
"""Accept the MiniMax H3 Community License once, before downloading the weights or building a store.

    python scripts/accept_license.py                     show the key terms, then type "accept"
    python scripts/accept_license.py --accept-license    accept without a prompt (agents); the terms are still printed
    python scripts/accept_license.py --status            show the record

The exit code is 65 when the licence was not accepted or the yes could not be saved. A record that says
existing-install was made without asking anybody: here a person is asked, and a yes replaces it.

The store builders (quantize_text_encoder.py, convert_int8_w8a8.py, build_stream_quant.py, build_p_image_w8a8.py
and the LoRA converters) ask the same question when no record exists. See minimax_h3_mlx/license_gate.py.
"""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from minimax_h3_mlx.license_gate import main  # noqa: E402

if __name__ == "__main__":
    raise SystemExit(main())

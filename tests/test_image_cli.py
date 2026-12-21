"""The image CLI's usage line names the command that started it (minimax-h3-image once installed)."""
from __future__ import annotations

import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from minimax_h3_mlx import image_cli  # noqa: E402


def _usage_for(argv0: list[str]) -> str:
    saved = sys.argv
    sys.argv = argv0
    try:
        return image_cli.build_parser().format_usage()
    finally:
        sys.argv = saved


def test_usage_names_the_command_that_started_it():
    cases = {
        "/venv/bin/minimax-h3-image": "usage: minimax-h3-image ",
        "/repo/scripts/generate_image.py": "usage: generate_image.py ",
        "/repo/minimax_h3_mlx/image_cli.py": "usage: python -m minimax_h3_mlx.image_cli ",
        "-c": "usage: python -m minimax_h3_mlx.image_cli ",
    }
    for argv0, expected in cases.items():
        assert _usage_for([argv0]).startswith(expected), (argv0, _usage_for([argv0])[:60])
    assert _usage_for([]).startswith("usage: python -m minimax_h3_mlx.image_cli ")


def main() -> int:
    test_usage_names_the_command_that_started_it()
    print("ok  test_usage_names_the_command_that_started_it")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

"""Every test runs with an accepted-licence record, so the store builders the tests call on small synthetic weights
(scripts/convert_int8_w8a8.py, build_stream_quant.py and the other gated scripts) get past the licence check that
runs right after their argument parsing. The record is for the pinned licence text, as `accept_license.py` writes
it. The gate's own tests (tests/test_license_gate.py) pass their own ``env`` and do not see it. Standard library and
pytest only; tests/conftest.py imports it.
"""
import json
import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))  # the checkout, installed or not
from minimax_h3_mlx import license_gate  # noqa: E402


@pytest.fixture(scope="session")
def _accepted_licence_record(tmp_path_factory):
    path = tmp_path_factory.mktemp("licence") / "license-accepted.json"
    path.write_text(json.dumps({"license": license_gate.LICENSE_NAME, "sha256": license_gate.LICENSE_SHA256,
                                "via": "test fixture", "accepted_at": "2026-01-01T00:00:00+00:00", "by": "tests/license_fixture.py"}), encoding="utf-8")
    return path


@pytest.fixture(scope="session", autouse=True)
def _licence_accepted_for_synthetic_weights(_accepted_licence_record):
    """For the whole session: fixtures of a module build toy stores too, before any fixture of a single test runs."""
    with pytest.MonkeyPatch.context() as patch:
        patch.setenv(license_gate.RECORD_ENV_VAR, str(_accepted_licence_record))
        yield

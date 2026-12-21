#!/bin/sh
# Test double of the skill's h3mac.sh: same commands and files, no engine.
exec "${H3_FAKE_PY:-python3}" -I "$(dirname "$0")/fake_h3mac.py" "$@"

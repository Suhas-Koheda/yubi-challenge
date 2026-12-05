#!/bin/sh
# One-command runner (no make/docker required).
set -eu
HERE="$(cd "$(dirname "$0")" && pwd)"
PYTHONPATH="$HERE/src" exec python3 -m yubi_voice_safety "$@"

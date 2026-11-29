#!/usr/bin/env bash
# Modified for PageLens: installed application with explicit data arguments.
set -euo pipefail
python -m pagelens.evaluate "$@"

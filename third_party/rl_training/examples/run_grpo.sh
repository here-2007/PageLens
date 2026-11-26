#!/usr/bin/env bash
# Modified for PageLens: delegate to the configured application launcher.
set -euo pipefail
exec bash "$(dirname "${BASH_SOURCE[0]}")/../../../scripts/training/run_grpo.sh" "$@"

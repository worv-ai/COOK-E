#!/usr/bin/env bash

set -euo pipefail
REPO_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)"
BOOTSTRAP_PYTHON="${KITCHEN_SETUP_PYTHON:-python3}"
exec "$BOOTSTRAP_PYTHON" "$REPO_DIR/scripts/tools/setup_kitchen.py" "$@"

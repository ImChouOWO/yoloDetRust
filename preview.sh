#!/usr/bin/env bash
set -euo pipefail
ROOT="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
exec "$ROOT/python.sh" "$ROOT/src/preview.py" --config "$ROOT/src/preview_conf.yaml" "$@"

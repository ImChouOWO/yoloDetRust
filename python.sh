#!/usr/bin/env bash
set -euo pipefail
ROOT="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
if [[ ! -f "$ROOT/system.json" ]]; then
    echo '找不到 system.json，請先執行 ./install.sh。' >&2
    exit 1
fi
BOOTSTRAP=''
if [[ -f "$ROOT/.tools/bootstrap-python" ]]; then
    IFS= read -r BOOTSTRAP < "$ROOT/.tools/bootstrap-python"
fi
if [[ ! -x "$BOOTSTRAP" ]]; then
    source "$ROOT/src/bootstrap.sh"
    BOOTSTRAP="$(find_bootstrap_python)" || { echo '找不到 Python，請重新執行安裝腳本。' >&2; exit 1; }
fi
exec "$BOOTSTRAP" -B "$ROOT/src/launch.py" "$@"

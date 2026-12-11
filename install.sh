#!/usr/bin/env bash
set -euo pipefail
ROOT="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
case "$(uname -s)" in
  Darwin|Linux) ;;
  *) echo 'Windows 請使用 install.ps1。' >&2; exit 1 ;;
esac

source "$ROOT/src/bootstrap.sh"
REQUESTED=''
PREVIOUS=''
for argument in "$@"; do
    if [[ "$PREVIOUS" == '--python' ]]; then REQUESTED="$argument"; fi
    PREVIOUS="$argument"
done
if BOOTSTRAP="$(find_bootstrap_python "$REQUESTED")"; then
    exec "$BOOTSTRAP" -B "$ROOT/src/install.py" "$@"
fi
echo '沒有可用的 Python 版本（需要 64 位元 CPython 3.10+）。' >&2
while true; do
    if ! read -r -p '是否退出？(y/n)：' ANSWER; then exit 1; fi
    case "$ANSWER" in
        y|Y) exit 1 ;;
        n|N)
            if ! read -r -p '請輸入系統已安裝的 Python 執行檔路徑：' MANUAL; then exit 1; fi
            MANUAL="${MANUAL#\"}"
            MANUAL="${MANUAL%\"}"
            MANUAL="${MANUAL#\'}"
            MANUAL="${MANUAL%\'}"
            case "$MANUAL" in '~/'*) MANUAL="$HOME/${MANUAL#\~/}" ;; esac
            if is_usable_python "$MANUAL"; then
                exec "$MANUAL" -B "$ROOT/src/install.py" "$@" --python "$MANUAL"
            fi
            echo '無法使用此路徑，請確認為 64 位元 CPython 3.10+ 的執行檔。' >&2
            ;;
        *) echo '請輸入 y 或 n。' >&2 ;;
    esac
done

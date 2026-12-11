# 僅找執行標準函式庫 loader 的 Python；套件與推論使用 system.json 指定的版本。
is_usable_python() {
    [[ -n "${1:-}" ]] && command -v "$1" >/dev/null 2>&1 &&
        "$1" -I -c "import platform,struct,sys; sys.exit(sys.version_info < (3,10) or platform.python_implementation() != 'CPython' or struct.calcsize('P') != 8)" >/dev/null 2>&1
}

find_bootstrap_python() {
    local candidate
    local candidates=("${1:-}" python3 python "$ROOT/.venv/bin/python"
        /Library/Frameworks/Python.framework/Versions/*/bin/python3
        /opt/homebrew/bin/python3* /usr/local/bin/python3* /usr/bin/python3
        "$HOME"/.pyenv/versions/*/bin/python3
        "$ROOT"/.tools/python/*/bin/python3)
    for candidate in "${candidates[@]}"; do
        if is_usable_python "$candidate"; then
            printf '%s\n' "$candidate"
            return 0
        fi
    done
    return 1
}

"""每次啟動都讀取 system.json，將參數轉交所選 Python 與執行環境。"""

import os
from pathlib import Path
import signal
import subprocess
import sys

from project_env import load_settings, runtime_environment


def main():
    settings = load_settings()
    if not settings or not Path(settings["python"]).is_file():
        raise RuntimeError("找不到有效的 system.json／Python，請執行安裝腳本。")
    python = settings["python"]
    environment = runtime_environment(settings=settings)
    command = [python, *sys.argv[1:]]
    if sys.platform != "win32":
        os.execve(python, command, environment)
    process = subprocess.Popen(command, env=environment)
    previous = signal.signal(signal.SIGINT, lambda *_: None)
    try:
        return process.wait()
    finally:
        signal.signal(signal.SIGINT, previous)


if __name__ == "__main__":
    try:
        raise SystemExit(main())
    except (OSError, KeyError, ValueError, RuntimeError) as error:
        raise SystemExit(f"環境載入失敗：{error}")

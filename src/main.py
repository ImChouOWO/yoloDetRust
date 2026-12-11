"""無參數啟動 Rust TCP 推論程式；Python 僅定位 Runtime 與轉交執行。"""

import os
from pathlib import Path
import signal
import subprocess
import sys

from project_env import ensure_project_python, runtime_environment

ensure_project_python()

import yaml
from runtime_library import runtime_library

ROOT = Path(__file__).resolve().parent.parent


def main():
    if len(sys.argv) != 1:
        raise ValueError("請直接執行 main，所有參數請修改 src/config.yaml。")
    config_path = ROOT / "src/config.yaml"
    config = yaml.safe_load(config_path.read_text(encoding="utf-8"))
    if not isinstance(config, dict):
        raise ValueError("src/config.yaml 必須是 YAML 物件。")
    binary = (
        ROOT
        / "target/release"
        / ("yolo-main.exe" if sys.platform == "win32" else "yolo-main")
    )
    if not binary.is_file():
        raise ValueError(
            "找不到 yolo-main，請執行安裝腳本或 cargo build --release --locked。"
        )
    environment = runtime_environment()
    if not config.get("runtime", {}).get("library_path") and not environment.get(
        "ORT_DYLIB_PATH"
    ):
        environment["ORT_DYLIB_PATH"] = runtime_library()
    command = [str(binary), "--config", str(config_path)]
    if sys.platform != "win32":
        os.chdir(ROOT)
        os.execve(binary, command, environment)
    process = subprocess.Popen(command, cwd=ROOT, env=environment)
    previous = signal.signal(signal.SIGINT, lambda *_: None)
    try:
        return process.wait()
    finally:
        signal.signal(signal.SIGINT, previous)


if __name__ == "__main__":
    try:
        sys.exit(main())
    except (OSError, ValueError, yaml.YAMLError) as error:
        print(f"錯誤：{error}", file=sys.stderr)
        sys.exit(1)

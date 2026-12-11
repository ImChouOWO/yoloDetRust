"""啟動原生 Rust 引擎，並讀取 JSONL 統計效能。"""

import argparse
import json
import math
from pathlib import Path
import signal
import random
import subprocess
import sys

from project_env import ensure_project_python, runtime_environment

ensure_project_python()

import yaml
from runtime_library import runtime_library

ROOT = Path(__file__).resolve().parent.parent


def report_timings(directory, summary):
    skip = 20 if summary["processed_frames"] > 20 else 0
    fields = [
        "read_ms",
        "wait_ms",
        "preprocess_ms",
        "inference_ms",
        "postprocess_ms",
        "render_ms",
    ]
    totals = dict.fromkeys(fields, 0.0)
    samples = []
    count = 0
    randomizer = random.Random(0)
    # 串流可能長時間執行；平均值完整累計，P95 使用固定容量抽樣，避免載入整份 JSONL。
    with (directory / "results.jsonl").open(encoding="utf-8") as file:
        for index, line in enumerate(file):
            if index < skip or not line.strip():
                continue
            timing = json.loads(line)["timings"]
            count += 1
            for field in fields:
                totals[field] += timing.get(field, 0.0)
            if len(samples) < 10_000:
                samples.append(timing)
            else:
                position = randomizer.randrange(count)
                if position < len(samples):
                    samples[position] = timing
    print(
        f"延遲樣本：{count} 幀；{'已排除前 20 幀' if skip else '未排除暖機'}；P95 抽樣最多 10000 幀"
    )
    print(f"{'階段':<18} {'平均 ms':>12} {'P95 ms':>12}")
    for field in fields:
        values = sorted(row.get(field, 0.0) for row in samples)
        if values:
            print(
                f"{field:<18} {totals[field] / count:>12.3f} {values[math.ceil(len(values) * 0.95) - 1]:>12.3f}"
            )


def report(directory):
    summary = json.loads((directory / "summary.json").read_text(encoding="utf-8"))
    seconds = summary["elapsed_seconds"]
    fps = summary["processed_frames"] / seconds if seconds > 0 else 0
    print(
        f"\n後端：{summary['provider']}｜幀數：{summary['processed_frames']}｜整體 FPS：{fps:.2f}"
    )
    print(
        f"來源 FPS：{summary.get('source_fps')}｜目標 FPS：{summary.get('target_fps')}"
    )
    if (directory / "results.jsonl").is_file():
        report_timings(directory, summary)
    else:
        print("output.save_json=false，未記錄逐幀延遲。")
    print(f"輸出：{directory}")
    if summary.get("profile"):
        print(f"算子追蹤：{summary['profile']}")


def main():
    parser = argparse.ArgumentParser(
        description="依 preview_conf.yaml 啟動 Rust 推論並統計效能。"
    )
    parser.add_argument(
        "--config",
        type=Path,
        default=ROOT / "src/preview_conf.yaml",
        help="設定檔，預設 src/preview_conf.yaml",
    )
    args = parser.parse_args()
    config_path = args.config.expanduser().resolve()
    binary = (
        ROOT
        / "target/release"
        / ("yolo-det-rust.exe" if sys.platform == "win32" else "yolo-det-rust")
    )
    if not binary.is_file():
        raise ValueError(
            "找不到 Rust 執行檔，請先在專案根目錄執行 cargo build --release --locked。"
        )
    config = yaml.safe_load(config_path.read_text(encoding="utf-8"))
    if not isinstance(config, dict):
        raise ValueError(f"設定檔必須包含 YAML 欄位：{config_path}")
    environment = runtime_environment()
    if not config["runtime"].get("library_path") and not environment.get(
        "ORT_DYLIB_PATH"
    ):
        environment["ORT_DYLIB_PATH"] = runtime_library()
    print(f"讀取設定：{config_path}\n執行 Rust 推論；Ctrl+C 結束並統計。", flush=True)
    # 設定檔原樣交給 Rust，保持模型、來源、輸出及相對路徑的設定。
    process = subprocess.Popen(
        [str(binary), "--config", str(config_path)],
        cwd=ROOT,
        env=environment,
        stdout=subprocess.PIPE,
        encoding="utf-8",
    )
    previous_handler = signal.signal(signal.SIGINT, lambda *_: None)
    try:
        stdout, _ = process.communicate()
    finally:
        signal.signal(signal.SIGINT, previous_handler)
    if stdout.strip():
        print(stdout.strip())
    if process.returncode:
        return process.returncode
    for line in reversed(stdout.splitlines()):
        directory = Path(line.strip())
        if directory.is_dir() and (directory / "summary.json").is_file():
            report(directory)
            return 0
    raise ValueError("引擎沒有回傳可讀取的結果目錄。")


if __name__ == "__main__":
    try:
        sys.exit(main())
    except (OSError, ValueError, KeyError, yaml.YAMLError) as error:
        print(f"錯誤：{error}", file=sys.stderr)
        sys.exit(1)

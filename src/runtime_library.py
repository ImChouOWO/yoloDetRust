"""定位 Python 套件提供的原生 ONNX Runtime，推論由 Rust 執行。"""

import importlib.util
from pathlib import Path
import sys


def runtime_library():
    spec = importlib.util.find_spec("onnxruntime")
    if spec is None:
        raise ValueError(
            "找不到 onnxruntime，請重新執行安裝器，或設定 ORT_DYLIB_PATH。"
        )
    folder = Path(spec.origin).parent / "capi"
    pattern = (
        "libonnxruntime*.dylib" if sys.platform == "darwin" else "libonnxruntime.so*"
    )
    if sys.platform == "win32":
        pattern = "onnxruntime.dll"
    paths = sorted(folder.glob(pattern))
    if not paths:
        raise ValueError(f"找不到 ONNX Runtime 動態函式庫：{folder}")
    return str(paths[0])

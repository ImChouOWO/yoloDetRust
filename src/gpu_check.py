"""驗證目前 interpreter 的 GPU 套件及實際運算，不接受靜默 CPU fallback。"""

import ctypes
import importlib.metadata
import importlib.util
import json
from pathlib import Path
import sys

from project_env import cuda_version, native_library_paths


def gpu_device(torch, ort):
    if sys.platform == "darwin":
        if not torch.backends.mps.is_built() or not torch.backends.mps.is_available():
            raise RuntimeError(
                "PyTorch MPS 無法使用；請確認 Apple Silicon、macOS 與目前執行環境支援 Metal。"
            )
        if "CoreMLExecutionProvider" not in ort.get_available_providers():
            raise RuntimeError("ONNX Runtime 缺少 Core ML provider。")
        device = "mps"
    else:
        major, minor = cuda_version()
        if not torch.version.cuda or int(torch.version.cuda.split(".")[0]) != major:
            raise RuntimeError(
                f"需要 CUDA {major}.{minor} GPU 版 PyTorch；請重新執行安裝器。"
            )
        if not torch.cuda.is_available():
            raise RuntimeError(
                f"PyTorch CUDA 無法使用；請確認 NVIDIA GPU 與支援 CUDA {major}.{minor} 的驅動。"
            )
        device = "cuda"
    return device


def verify_gpu():
    for name in (
        "yaml",
        "cv2",
        "numpy",
        "onnx",
        "onnxruntime",
        "torch",
        "torchvision",
        "ultralytics",
    ):
        if importlib.util.find_spec(name) is None:
            raise RuntimeError(f"缺少 Python 套件：{name}")
    import cv2  # noqa: F401 — 驗證 OpenCV 原生模組可載入
    import numpy as np
    import onnx
    import onnxruntime as ort

    if tuple(map(int, ort.__version__.split(".")[:2])) < (1, 22):
        raise RuntimeError(
            "Rust 引擎要求 ONNX Runtime API 22 或更新，請選擇支援新套件的 Python。"
        )
    handles = []
    if sys.platform in {"linux", "win32"}:
        if sys.platform == "win32":
            import os

            handles.extend(os.add_dll_directory(p) for p in native_library_paths())
        capi = Path(ort.__file__).parent / "capi"
        filename = (
            "onnxruntime_providers_cuda.dll"
            if sys.platform == "win32"
            else "libonnxruntime_providers_cuda.so"
        )
        # 在 import torch 前測試：Rust 子程序也必須能自行載入這些原生相依。
        handles.append(ctypes.CDLL(str(capi / filename)))

    import torch
    import torchvision  # noqa: F401 — 驗證與 PyTorch 的原生相依一致

    device = gpu_device(torch, ort)
    actual = (torch.ones((2, 2), device=device) * 2).cpu().numpy()
    if not np.array_equal(actual, np.full((2, 2), 2.0)):
        raise RuntimeError("PyTorch GPU 運算結果不正確。")

    if device == "cuda":
        graph = onnx.helper.make_graph(
            [onnx.helper.make_node("MatMul", ["a", "b"], ["y"])],
            "gpu-check",
            [
                onnx.helper.make_tensor_value_info(n, onnx.TensorProto.FLOAT, [2, 2])
                for n in ("a", "b")
            ],
            [onnx.helper.make_tensor_value_info("y", onnx.TensorProto.FLOAT, [2, 2])],
        )
        model = onnx.helper.make_model(
            graph, opset_imports=[onnx.helper.make_opsetid("", 13)], ir_version=9
        )
        options = ort.SessionOptions()
        options.add_session_config_entry("session.disable_cpu_ep_fallback", "1")
        session = ort.InferenceSession(
            model.SerializeToString(), options, providers=["CUDAExecutionProvider"]
        )
        inputs = np.ones((2, 2), dtype=np.float32)
        output = session.run(None, {"a": inputs, "b": inputs})[0]
        if not np.array_equal(output, np.full((2, 2), 2.0)):
            raise RuntimeError("ONNX Runtime CUDA 運算結果不正確。")
    packages = {
        name: importlib.metadata.version(name)
        for name in (
            "PyYAML",
            "opencv-python",
            "ultralytics",
            "onnx",
            "torch",
            "torchvision",
            "onnxruntime" if sys.platform == "darwin" else "onnxruntime-gpu",
        )
    }
    return {
        "device": device,
        "torch_cuda": torch.version.cuda,
        "providers": ort.get_available_providers(),
        "packages": packages,
    }


if __name__ == "__main__":
    try:
        print(json.dumps(verify_gpu(), ensure_ascii=False))
    except Exception as error:
        raise SystemExit(f"GPU 驗證失敗：{error}")

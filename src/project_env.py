"""安裝器與啟動器共用的 interpreter、執行檔與原生函式庫環境。"""

import json
import os
from pathlib import Path
import platform
import shlex
import sys

ROOT = Path(__file__).resolve().parent.parent
SETTINGS = ROOT / "system.json"
_DLL_HANDLES = []


def cuda_version(version=None):
    version = sys.version_info if version is None else version
    # Python 3.10 可用的 ORT GPU wheel 使用 CUDA 12；與 PyTorch 保持相同主版本。
    return (12, 8) if tuple(version[:2]) == (3, 10) else (13, 0)


def torch_package_index(version=None):
    if sys.platform == "darwin":
        return "https://pypi.org/simple"
    major, minor = cuda_version(version)
    return f"https://download.pytorch.org/whl/cu{major}{minor}"


def load_settings():
    if not SETTINGS.is_file():
        return None
    settings = json.loads(SETTINGS.read_text(encoding="utf-8"))
    required = {
        "project",
        "platform",
        "architecture",
        "python",
        "prefix",
        "virtualenv",
        "paths",
        "library_paths",
    }
    if not isinstance(settings, dict) or not required.issubset(settings):
        raise RuntimeError("system.json 欄位不完整，請重新執行安裝腳本。")
    if (
        settings["platform"] != sys.platform
        or settings["architecture"] != platform.machine()
        or Path(settings["project"]).resolve() != ROOT.resolve()
    ):
        raise RuntimeError("專案位置或設備已變更，請重新執行 install.sh／install.ps1。")
    return settings


def prepend_paths(current, directories):
    paths = []
    seen = set()
    for value in [*map(str, directories), *current.split(os.pathsep)]:
        key = os.path.normcase(os.path.normpath(value))
        if value and key not in seen:
            seen.add(key)
            paths.append(value)
    return os.pathsep.join(paths)


def native_library_paths():
    paths = []
    for base in map(Path, filter(None, sys.path)):
        for folder in (base / "torch/lib", base / "onnxruntime/capi"):
            if folder.is_dir():
                paths.append(str(folder))
        nvidia = base / "nvidia"
        if nvidia.is_dir():
            for component in nvidia.iterdir():
                for name in ("bin", "lib", "lib64"):
                    folder = component / name
                    if folder.is_dir():
                        paths.append(str(folder))
    return list(dict.fromkeys(paths))


def runtime_environment(environment=None, settings=None):
    env = dict(os.environ if environment is None else environment)
    settings = load_settings() if settings is None else settings
    libraries = settings["library_paths"] if settings else native_library_paths()
    directories = []
    if settings:
        directories.extend(settings["paths"])
        if settings["virtualenv"]:
            env["VIRTUAL_ENV"] = settings["virtualenv"]
        else:
            env.pop("VIRTUAL_ENV", None)
    if sys.platform == "win32":
        directories.extend(libraries)
    env["PATH"] = prepend_paths(env.get("PATH", ""), directories)
    if sys.platform == "linux":
        env["LD_LIBRARY_PATH"] = prepend_paths(
            env.get("LD_LIBRARY_PATH", ""), libraries
        )
    env.setdefault("YOLO_CONFIG_DIR", str(ROOT / ".tools/ultralytics"))
    env.pop("PYTHONHOME", None)
    return env


def ensure_project_python():
    settings = load_settings()
    if not settings:
        return
    python = settings["python"]
    if not Path(python).is_file():
        raise RuntimeError("安裝時選定的 Python 不存在，請重新執行安裝腳本。")
    env = runtime_environment(settings=settings)
    same_prefix = Path(sys.prefix).resolve() == Path(settings["prefix"]).resolve()
    libraries_changed = sys.platform == "linux" and env.get(
        "LD_LIBRARY_PATH"
    ) != os.environ.get("LD_LIBRARY_PATH")
    if not same_prefix or libraries_changed:
        if env.get("YOLO_ENV_REEXEC") == str(SETTINGS):
            raise RuntimeError("Python 環境不符合安裝紀錄，請重新執行安裝腳本。")
        env["YOLO_ENV_REEXEC"] = str(SETTINGS)
        os.execve(python, [python, *sys.argv], env)
    os.environ.update(env)
    if sys.platform == "win32":
        for folder in native_library_paths():
            _DLL_HANDLES.append(os.add_dll_directory(folder))


def write_settings(settings):
    SETTINGS.parent.mkdir(parents=True, exist_ok=True)
    temporary = SETTINGS.with_suffix(".tmp")
    temporary.write_text(
        json.dumps(settings, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    temporary.replace(SETTINGS)
    tools = ROOT / ".tools"
    tools.mkdir(exist_ok=True)
    # 純文字僅用於啟動標準函式庫 loader；實際環境永遠重新讀取 system.json。
    (tools / "bootstrap-python").write_text(
        settings["base_python"] + "\n", encoding="utf-8"
    )


def install_activation_hook(venv):
    folder = venv / ("Scripts" if sys.platform == "win32" else "bin")
    name = "activate.ps1" if sys.platform == "win32" else "activate"
    script = next((p for p in folder.iterdir() if p.name.casefold() == name), None)
    if script is None:
        raise RuntimeError(f"找不到虛擬環境的啟用腳本：{folder / name}")
    begin, end = "# BEGIN YOLO PROJECT PATH", "# END YOLO PROJECT PATH"
    text = script.read_text(encoding="utf-8-sig")
    if begin in text:
        start = text.index(begin)
        finish = text.index(end, start) + len(end)
        text = text[:start] + text[finish:]
    if sys.platform == "win32":
        hook = ". (Join-Path $env:VIRTUAL_ENV '../src/activate.ps1')"
    else:
        hook = 'eval "$("$VIRTUAL_ENV/bin/python" -B "$VIRTUAL_ENV/../src/project_env.py" --activate-shell)"'
    script.write_text(
        text.rstrip() + f"\n\n{begin}\n{hook}\n{end}\n",
        encoding="utf-8-sig" if sys.platform == "win32" else "utf-8",
    )


if __name__ == "__main__":
    try:
        if sys.argv[1:] != ["--activate-shell"]:
            raise RuntimeError("此模組只提供 --activate-shell 給虛擬環境啟用腳本。")
        settings = load_settings()
        if settings is None:
            raise RuntimeError("找不到 system.json，請先執行安裝腳本。")
        path = prepend_paths(os.environ.get("PATH", ""), settings["paths"])
        print("export YOLO_PYTHON=" + shlex.quote(settings["python"]))
        print("export PATH=" + shlex.quote(path))
    except (OSError, ValueError, RuntimeError) as error:
        raise SystemExit(f"環境載入失敗：{error}")

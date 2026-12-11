"""列舉已安裝的現代 CPython；不下載 Python、不將不同環境混為同一個版本。"""

import glob
import json
import os
from pathlib import Path
import re
import shutil
import subprocess
import sys

MIN_PYTHON = (3, 10)
PROBE = """
import json, platform, struct, sys, sysconfig
from pathlib import Path
print(json.dumps({
    'executable': sys.executable,
    'base_executable': getattr(sys, '_base_executable', sys.executable),
    'prefix': sys.prefix,
    'base_prefix': sys.base_prefix,
    'version': list(sys.version_info[:3]),
    'implementation': platform.python_implementation(),
    'architecture': platform.machine(),
    'bits': struct.calcsize('P') * 8,
    'scripts': sysconfig.get_path('scripts'),
    'user_scripts': sysconfig.get_path('scripts', scheme=sysconfig.get_preferred_scheme('user')),
    'externally_managed': (Path(sysconfig.get_path('stdlib')) / 'EXTERNALLY-MANAGED').is_file(),
}))
"""


def probe_python(path):
    try:
        result = subprocess.run(
            [str(path), "-I", "-c", PROBE],
            capture_output=True,
            text=True,
            timeout=8,
            env=dict(os.environ, PYTHON_MANAGER_AUTOMATIC_INSTALL="false"),
        )
        if result.returncode:
            return None
        info = json.loads(result.stdout)
        if (
            info["implementation"] != "CPython"
            or info["bits"] != 64
            or tuple(info["version"][:2]) < MIN_PYTHON
        ):
            return None
        return info
    except (OSError, ValueError, subprocess.TimeoutExpired):
        return None


def registry_pythons():
    if sys.platform != "win32":
        return []
    import winreg

    found = []
    for hive in (winreg.HKEY_CURRENT_USER, winreg.HKEY_LOCAL_MACHINE):
        for view in (winreg.KEY_WOW64_64KEY, winreg.KEY_WOW64_32KEY):
            try:
                with winreg.OpenKey(
                    hive, r"SOFTWARE\Python", access=winreg.KEY_READ | view
                ) as vendors:
                    for i in range(winreg.QueryInfoKey(vendors)[0]):
                        vendor = winreg.EnumKey(vendors, i)
                        with winreg.OpenKey(vendors, vendor) as versions:
                            for j in range(winreg.QueryInfoKey(versions)[0]):
                                version = winreg.EnumKey(versions, j)
                                try:
                                    with winreg.OpenKey(
                                        versions, version + r"\InstallPath"
                                    ) as entry:
                                        try:
                                            found.append(
                                                winreg.QueryValueEx(
                                                    entry, "ExecutablePath"
                                                )[0]
                                            )
                                        except FileNotFoundError:
                                            found.append(
                                                str(
                                                    Path(winreg.QueryValue(entry, None))
                                                    / "python.exe"
                                                )
                                            )
                                except OSError:
                                    continue
            except OSError:
                continue
    return found


def managed_pythons():
    found = []
    commands = []
    if uv := shutil.which("uv"):
        commands.append(
            [
                uv,
                "--no-cache",
                "python",
                "list",
                "--only-installed",
                "--output-format",
                "json",
            ]
        )
    if conda := shutil.which("conda"):
        commands.append([conda, "env", "list", "--json"])
    for command in commands:
        try:
            result = subprocess.run(command, capture_output=True, text=True, timeout=10)
            if result.returncode:
                continue
            data = json.loads(result.stdout)
            if isinstance(data, list):
                found.extend(item["path"] for item in data if item.get("path"))
            else:
                suffix = "python.exe" if sys.platform == "win32" else "bin/python"
                found.extend(
                    str(Path(prefix) / suffix) for prefix in data.get("envs", [])
                )
        except (OSError, ValueError, subprocess.TimeoutExpired):
            continue
    return found


def discover_pythons(root):
    home = Path.home()
    paths = [sys.executable, getattr(sys, "_base_executable", sys.executable)]
    try:
        windows_candidates = json.loads(os.environ.get("YOLO_PYTHON_CANDIDATES", "[]"))
        if isinstance(windows_candidates, list):
            paths.extend(path for path in windows_candidates if isinstance(path, str))
    except ValueError:
        pass
    for folder in os.environ.get("PATH", "").split(os.pathsep):
        try:
            paths.extend(
                str(p)
                for p in Path(folder).iterdir()
                if re.fullmatch(r"python(?:3(?:\.\d+)?)?(?:\.exe)?", p.name)
                and p.parent.name != "WindowsApps"
            )
        except OSError:
            continue
    patterns = [
        str(root / ".venv/bin/python"),
        str(root / ".venv/Scripts/python.exe"),
        str(root / ".tools/python/*/bin/python3*"),
        str(root / ".tools/python/*/python.exe"),
        str(home / ".pyenv/versions/*/bin/python3*"),
        str(home / ".pyenv/pyenv-win/versions/*/python.exe"),
        "/Library/Frameworks/Python.framework/Versions/*/bin/python3*",
        "/opt/homebrew/opt/python*/bin/python3*",
        "/usr/local/opt/python*/bin/python3*",
    ]
    if sys.platform == "win32":
        local = Path(os.environ.get("LOCALAPPDATA", home / "AppData/Local"))
        patterns.extend(
            [
                str(local / "Programs/Python/Python*/python.exe"),
                str(local / "Python/*/python.exe"),
            ]
        )
    for pattern in patterns:
        paths.extend(glob.glob(pattern))
    paths.extend(registry_pythons())
    paths.extend(managed_pythons())
    found = {}
    seen = set()
    for path in paths:
        key = os.path.normcase(os.path.abspath(path))
        if key in seen:
            continue
        seen.add(key)
        info = probe_python(path)
        if info is None:
            continue
        # 選擇基礎 interpreter，避免把已啟用的 venv 再當作另一個 Python 安裝。
        base = Path(info["base_executable"]).resolve()
        if info["prefix"] != info["base_prefix"]:
            info = probe_python(base)
            if info is None:
                continue
        info["executable"] = str(base)
        found[os.path.normcase(str(base))] = info
    return sorted(
        found.values(), key=lambda x: (x["version"], x["executable"]), reverse=True
    )


def select_python(root, requested=None):
    if requested:
        info = probe_python(requested)
        if info and info["prefix"] == info["base_prefix"]:
            return info
        raise RuntimeError("請指定可執行的 64 位元 CPython 3.10+ 基礎 interpreter。")
    choices = discover_pythons(root)
    if not choices:
        raise RuntimeError("沒有可用的 Python 版本（需要 64 位元 CPython 3.10+）。")
    print("\n可用 Python：")
    for i, item in enumerate(choices, 1):
        version = ".".join(map(str, item["version"]))
        note = "；系統管理，僅建議 venv" if item["externally_managed"] else ""
        print(
            f"  {i}. Python {version} ({item['architecture']}) — {item['executable']}{note}"
        )
    if len(choices) == 1:
        return choices[0]
    while True:
        answer = input("選擇 Python 編號 [1]：").strip() or "1"
        if answer.isdigit() and 1 <= int(answer) <= len(choices):
            return choices[int(answer) - 1]
        print("請輸入清單中的編號。")

"""互動式選擇 Python 與安裝環境，準備 GPU 套件、原生工具與 Rust 引擎。"""

import argparse
from datetime import datetime
import json
import os
from pathlib import Path
import platform
import re
import shlex
import shutil
import subprocess
import sys
import urllib.request

from project_env import (
    cuda_version,
    torch_package_index,
    install_activation_hook,
    load_settings,
    runtime_environment,
    write_settings,
)
from python_discovery import probe_python, select_python

ROOT = Path(__file__).resolve().parent.parent
TOOLS = ROOT / ".tools"
MIN_RUST = (1, 92)


class Installer:
    def __init__(self, dry_run=False):
        self.dry_run = dry_run
        self.env = dict(
            os.environ,
            YOLO_CONFIG_DIR=str(TOOLS / "ultralytics"),
            PYTHONDONTWRITEBYTECODE="1",
        )
        self.python = None
        self.selected = None
        self.use_venv = True
        self.user_install = False
        self.binary = (
            ROOT
            / "target/release"
            / ("yolo-det-rust.exe" if sys.platform == "win32" else "yolo-det-rust")
        )
        self.gpu_report = None
        self.refresh_path()

    def refresh_path(self):
        paths = [str(TOOLS / "bin"), "/opt/homebrew/bin", "/usr/local/bin"]
        if sys.platform == "win32":
            import winreg

            paths = [str(TOOLS / "bin")]
            for hive, key in [
                (
                    winreg.HKEY_LOCAL_MACHINE,
                    r"SYSTEM\CurrentControlSet\Control\Session Manager\Environment",
                ),
                (winreg.HKEY_CURRENT_USER, "Environment"),
            ]:
                try:
                    with winreg.OpenKey(hive, key) as entry:
                        value = winreg.QueryValueEx(entry, "Path")[0]
                        paths.extend(os.path.expandvars(value).split(os.pathsep))
                except FileNotFoundError:
                    pass
        self.env["PATH"] = os.pathsep.join(
            dict.fromkeys([*paths, *self.env.get("PATH", "").split(os.pathsep)])
        )

    def which(self, name):
        return shutil.which(name, path=self.env["PATH"])

    def run(self, *command):
        command = [str(value) for value in command]
        print("+ " + shlex.join(command), flush=True)
        if not self.dry_run:
            subprocess.run(command, cwd=ROOT, env=self.env, check=True)

    def download(self, url, filename):
        path = TOOLS / filename
        print(f"下載：{url}", flush=True)
        if not self.dry_run:
            TOOLS.mkdir(exist_ok=True)
            urllib.request.urlretrieve(url, path)
        return path

    def admin(self):
        if os.geteuid() == 0:
            return []
        if not self.which("sudo"):
            raise RuntimeError("系統套件安裝需要 root 或 sudo。")
        return ["sudo"]

    def choose_environment(self, requested=None, use_venv=None):
        self.selected = select_python(ROOT, requested)
        if use_venv is None:
            while True:
                answer = (
                    input(
                        "使用專案虛擬環境？[Y/n]（n 安裝至所選 Python 的使用者套件目錄）："
                    )
                    .strip()
                    .lower()
                )
                if answer in {"", "y", "yes", "n", "no"}:
                    use_venv = answer not in {"n", "no"}
                    break
                print("請輸入 y 或 n。")
        self.use_venv = use_venv
        self.user_install = not use_venv
        if not use_venv and self.selected["externally_managed"]:
            raise RuntimeError(
                "此 Python 由系統套件管理器保護，請重跑並選擇虛擬環境或另一個 Python。"
            )
        if sys.platform == "darwin" and self.selected["architecture"] not in {
            "arm64",
            "aarch64",
        }:
            raise RuntimeError(
                "目前 macOS GPU 安裝需使用 Apple Silicon 的原生 arm64 Python。"
            )
        self.python = (
            (
                ROOT
                / ".venv"
                / ("Scripts/python.exe" if sys.platform == "win32" else "bin/python")
            )
            if use_venv
            else Path(self.selected["executable"])
        )
        label = ".venv" if use_venv else "使用者套件目錄"
        print(
            f"\n選定 Python：{self.selected['executable']}\n安裝環境：{label}",
            flush=True,
        )

    def ensure_uv(self):
        uv = self.which("uv")
        if uv:
            return uv
        self.env.update(
            UV_UNMANAGED_INSTALL=str(TOOLS / "bin"),
            UV_PYTHON_INSTALL_DIR=str(TOOLS / "python"),
            UV_CACHE_DIR=str(TOOLS / "uv-cache"),
        )
        if sys.platform == "win32":
            script = self.download("https://astral.sh/uv/install.ps1", "install-uv.ps1")
            self.run(
                "powershell",
                "-NoProfile",
                "-ExecutionPolicy",
                "Bypass",
                "-File",
                script,
            )
        else:
            script = self.download("https://astral.sh/uv/install.sh", "install-uv.sh")
            self.run("sh", script)
        return str(TOOLS / "bin" / ("uv.exe" if sys.platform == "win32" else "uv"))

    def prepare_python(self):
        if self.use_venv:
            folder = ROOT / ".venv"
            current = probe_python(self.python) if self.python.is_file() else None
            same = (
                current
                and current["version"] == self.selected["version"]
                and Path(current["base_executable"]).resolve()
                == Path(self.selected["executable"]).resolve()
            )
            if folder.exists() and not same:
                backup = folder.with_name(
                    ".venv.backup-" + datetime.now().strftime("%Y%m%d-%H%M%S")
                )
                index = 1
                while backup.exists():
                    backup = folder.with_name(
                        f".venv.backup-{datetime.now():%Y%m%d-%H%M%S}-{index}"
                    )
                    index += 1
                print(f"既有 .venv 不符所選 Python，保留為 {backup.name}")
                if not self.dry_run:
                    folder.rename(backup)
            if not same:
                uv = self.ensure_uv()
                self.run(
                    uv,
                    "venv",
                    "--seed",
                    "--no-python-downloads",
                    "--python",
                    self.selected["executable"],
                    folder,
                )
        pip = (
            subprocess.run(
                [str(self.python), "-m", "pip", "--version"], capture_output=True
            )
            if not self.dry_run
            else None
        )
        if pip is not None and pip.returncode:
            if self.user_install:
                script = self.download(
                    "https://bootstrap.pypa.io/get-pip.py", "get-pip.py"
                )
                self.run(self.python, script, "--user")
            else:
                uv = self.ensure_uv()
                self.run(uv, "pip", "install", "--python", self.python, "pip")

    def pip(self, *arguments):
        command = [self.python, "-m", "pip", "install"]
        if self.user_install:
            command.append("--user")
        self.run(*command, *arguments)

    def validate_driver(self):
        if sys.platform == "darwin" or self.dry_run:
            return
        required = cuda_version(self.selected["version"])
        label = ".".join(map(str, required))
        smi = self.which("nvidia-smi")
        if not smi:
            raise RuntimeError(
                f"找不到 nvidia-smi；請先安裝支援 CUDA {label} 的 NVIDIA 驅動。"
            )
        result = subprocess.run(
            [smi], env=self.env, capture_output=True, text=True, check=True
        )
        match = re.search(r"CUDA (?:UMD )?Version:[ \t]*(\d+)\.(\d+)\b", result.stdout)
        if not match:
            raise RuntimeError("無法從 nvidia-smi 讀取 NVIDIA 驅動支援的 CUDA 版本。")
        available = tuple(map(int, match.groups()))
        if available < required:
            raise RuntimeError(f"NVIDIA 驅動未支援 CUDA {label}；請先更新驅動。")

    def system_packages(self):
        print("\n[1/5] 編譯工具與 FFmpeg／FFplay", flush=True)
        media_missing = any(
            not self.which(name) for name in ["ffmpeg", "ffprobe", "ffplay"]
        )
        if sys.platform == "darwin":
            tools_ready = (
                subprocess.run(["xcode-select", "-p"], capture_output=True).returncode
                == 0
            )
            if not tools_ready:
                self.run("xcode-select", "--install")
                if not self.dry_run:
                    raise RuntimeError(
                        "請完成 Apple Command Line Tools 安裝視窗後，再次執行 ./install.sh。"
                    )
            if media_missing:
                brew = self.which("brew")
                if not brew:
                    script = self.download(
                        "https://raw.githubusercontent.com/Homebrew/install/HEAD/install.sh",
                        "install-homebrew.sh",
                    )
                    self.run("/bin/bash", script)
                    brew = (
                        "/opt/homebrew/bin/brew"
                        if platform.machine() == "arm64"
                        else "/usr/local/bin/brew"
                    )
                self.run(brew, "install", "ffmpeg")
                if not self.dry_run:
                    self.env["PATH"] = (
                        str(Path(brew).parent) + os.pathsep + self.env["PATH"]
                    )
        elif sys.platform == "linux":
            build_missing = any(
                not self.which(name) for name in ["cc", "make", "pkg-config"]
            )
            if media_missing or build_missing:
                admin = self.admin()
                if self.which("apt-get"):
                    self.run(*admin, "apt-get", "update")
                    self.run(
                        *admin,
                        "apt-get",
                        "install",
                        "-y",
                        "build-essential",
                        "pkg-config",
                        "ffmpeg",
                        "curl",
                        "ca-certificates",
                        "libgomp1",
                        "zlib1g",
                    )
                elif self.which("dnf"):
                    self.run(
                        *admin,
                        "dnf",
                        "install",
                        "-y",
                        "gcc",
                        "gcc-c++",
                        "make",
                        "pkgconf-pkg-config",
                        "ffmpeg",
                        "curl",
                        "ca-certificates",
                        "zlib",
                    )
                elif self.which("pacman"):
                    self.run(
                        *admin,
                        "pacman",
                        "-S",
                        "--needed",
                        "--noconfirm",
                        "base-devel",
                        "ffmpeg",
                        "curl",
                        "ca-certificates",
                        "zlib",
                    )
                else:
                    raise RuntimeError("Linux 需提供 apt-get、dnf 或 pacman。")
        elif sys.platform == "win32":
            if not self.which("winget") and not self.dry_run:
                raise RuntimeError("請先安裝 Microsoft App Installer，以提供 winget。")
            vswhere = (
                Path(self.env.get("ProgramFiles(x86)", "C:/Program Files (x86)"))
                / "Microsoft Visual Studio/Installer/vswhere.exe"
            )
            msvc_ready = False
            if vswhere.is_file():
                result = subprocess.run(
                    [
                        str(vswhere),
                        "-latest",
                        "-products",
                        "*",
                        "-requires",
                        "Microsoft.VisualStudio.Component.VC.Tools.x86.x64",
                        "-property",
                        "installationPath",
                    ],
                    capture_output=True,
                    text=True,
                )
                msvc_ready = bool(result.stdout.strip())
            if not msvc_ready:
                self.run(
                    "winget",
                    "install",
                    "--exact",
                    "--id",
                    "Microsoft.VisualStudio.BuildTools",
                    "--accept-package-agreements",
                    "--accept-source-agreements",
                    "--override",
                    "--wait --passive --norestart --add Microsoft.VisualStudio.Workload.VCTools --includeRecommended",
                )
            if media_missing:
                self.run(
                    "winget",
                    "install",
                    "--exact",
                    "--id",
                    "Gyan.FFmpeg",
                    "--accept-package-agreements",
                    "--accept-source-agreements",
                )
            if not self.dry_run:
                import winreg

                for hive, key in [
                    (
                        winreg.HKEY_LOCAL_MACHINE,
                        r"SYSTEM\CurrentControlSet\Control\Session Manager\Environment",
                    ),
                    (winreg.HKEY_CURRENT_USER, "Environment"),
                ]:
                    try:
                        with winreg.OpenKey(hive, key) as entry:
                            path = winreg.QueryValueEx(entry, "Path")[0]
                            self.env["PATH"] += os.pathsep + os.path.expandvars(path)
                    except FileNotFoundError:
                        pass
        else:
            raise RuntimeError(f"不支援的系統：{sys.platform}")

    def rust(self):
        print("\n[2/5] Rust 工具鏈", flush=True)
        cargo = self.which("cargo")
        rustc = self.which("rustc")
        if cargo and rustc:
            version = subprocess.check_output([rustc, "--version"], text=True)
            match = re.search(r"(\d+)\.(\d+)", version)
            if match and tuple(map(int, match.groups())) >= MIN_RUST:
                return cargo
        self.env.update(
            CARGO_HOME=str(TOOLS / "cargo"), RUSTUP_HOME=str(TOOLS / "rustup")
        )
        cargo = (
            TOOLS / "cargo/bin" / ("cargo.exe" if sys.platform == "win32" else "cargo")
        )
        rustup = cargo.with_name("rustup.exe" if sys.platform == "win32" else "rustup")
        if rustup.is_file():
            self.run(rustup, "toolchain", "install", "stable", "--profile", "minimal")
            self.run(rustup, "default", "stable")
        elif sys.platform == "win32":
            host = (
                "aarch64-pc-windows-msvc"
                if platform.machine().lower() == "arm64"
                else "x86_64-pc-windows-msvc"
            )
            installer = self.download(
                f"https://static.rust-lang.org/rustup/dist/{host}/rustup-init.exe",
                "rustup-init.exe",
            )
            self.run(
                installer,
                "-y",
                "--no-modify-path",
                "--profile",
                "minimal",
                "--default-toolchain",
                "stable",
            )
        else:
            installer = self.download("https://sh.rustup.rs", "rustup-init.sh")
            self.run(
                "sh",
                installer,
                "-y",
                "--no-modify-path",
                "--profile",
                "minimal",
                "--default-toolchain",
                "stable",
            )
        self.env["PATH"] = str(cargo.parent) + os.pathsep + self.env["PATH"]
        return str(cargo)

    def python_packages(self):
        print("\n[3/5] 所選 Python 的 GPU 套件", flush=True)
        self.prepare_python()
        self.pip("--upgrade", "pip")
        # 從平台 GPU 來源重裝，避免沿用相同版本號的 CPU wheel。
        index = torch_package_index(self.selected["version"])
        self.pip(
            "--upgrade",
            "--force-reinstall",
            "torch",
            "torchvision",
            "--index-url",
            index,
        )
        wrong_runtime = "onnxruntime-gpu" if sys.platform == "darwin" else "onnxruntime"
        self.remove_other_runtime(wrong_runtime)
        # 兩種 ORT distribution 共用模組，重新安裝正確版本避免殘留檔案。
        runtime = (
            "onnxruntime" if sys.platform == "darwin" else "onnxruntime-gpu[cuda,cudnn]"
        )
        self.pip("--upgrade", "--force-reinstall", runtime)
        self.pip("--upgrade", "-r", ROOT / "requirements.txt")
        self.run(self.python, "-m", "pip", "check")
        self.configure_environment()

    def remove_other_runtime(self, package):
        if self.dry_run:
            print(f"若安裝目錄內已有 {package}，將先移除；不更動其他 Python 環境。")
            return
        code = """
import importlib.metadata, pathlib, site, sys, sysconfig
try:
    folder = pathlib.Path(importlib.metadata.distribution(sys.argv[1]).locate_file('')).resolve()
except importlib.metadata.PackageNotFoundError:
    raise SystemExit(0)
target = pathlib.Path(site.getusersitepackages() if sys.argv[2] == 'user' else sysconfig.get_path('purelib')).resolve()
print(int(folder == target))
"""
        mode = "user" if self.user_install else "venv"
        result = subprocess.check_output(
            [str(self.python), "-c", code, package, mode], env=self.env, text=True
        )
        if result.strip() == "1":
            self.run(self.python, "-m", "pip", "uninstall", "-y", package)

    def configure_environment(self):
        if self.dry_run:
            print(
                "將寫入 system.json：interpreter、FFmpeg／GPU 路徑，並設定虛擬環境的啟用腳本。"
            )
            return
        code = "import json,sys; sys.path.insert(0,sys.argv[1]); from project_env import native_library_paths; print(json.dumps(native_library_paths()))"
        libraries = json.loads(
            subprocess.check_output(
                [str(self.python), "-c", code, str(ROOT / "src")],
                env=self.env,
                text=True,
            )
        )
        target = probe_python(self.python)
        if target is None:
            raise RuntimeError("所選 Python 環境無法執行。")
        paths = [str(self.python.parent)]
        if self.user_install:
            paths.append(target["user_scripts"])
        tools = {}
        for name in ("ffmpeg", "ffprobe", "ffplay"):
            executable = self.which(name)
            if not executable:
                raise RuntimeError(f"找不到 {name}，請確認系統套件安裝成功。")
            tools[name] = executable
            paths.append(str(Path(executable).parent))
        if sys.platform == "win32":
            paths.extend(libraries)
        self.settings = {
            "project": str(ROOT),
            "platform": sys.platform,
            "architecture": platform.machine(),
            "python": str(self.python),
            "prefix": target["prefix"],
            "base_python": self.selected["executable"],
            "version": target["version"],
            "virtualenv": str(ROOT / ".venv") if self.use_venv else None,
            "paths": list(dict.fromkeys(paths)),
            "library_paths": libraries,
            "tools": tools,
            "torch_index": torch_package_index(self.selected["version"]),
        }
        self.env = runtime_environment(self.env, self.settings)

    def prepare_configs(self):
        for name in ("config", "preview_conf"):
            local = ROOT / "src" / f"{name}.yaml"
            template = ROOT / "src" / f"{name}.example.yaml"
            if local.is_file():
                continue
            if local.exists() or local.is_symlink():
                raise RuntimeError(f"本機設定路徑不是可用的檔案：{local}")
            if not template.is_file():
                raise RuntimeError(f"找不到設定範例：{template}")
            print(f"建立本機設定：{template.name} → {local.name}")
            if not self.dry_run:
                shutil.copyfile(template, local)

    def build(self, cargo):
        self.prepare_configs()
        print("\n[4/5] 編譯 Rust 推論引擎", flush=True)
        self.run(
            cargo,
            "build",
            "--release",
            "--locked",
            "--manifest-path",
            ROOT / "Cargo.toml",
        )
        print("\n[5/5] 驗證 GPU、套件、設定與輸出功能", flush=True)
        for name in ("ffmpeg", "ffprobe", "ffplay"):
            self.run(name, "-version")
        self.run(
            "ffmpeg",
            "-v",
            "error",
            "-f",
            "lavfi",
            "-i",
            "color=c=black:s=16x16:r=1",
            "-frames:v",
            "1",
            "-c:v",
            "libx264",
            "-f",
            "null",
            "-",
        )
        self.run(
            self.binary, "--config", ROOT / "src/preview_conf.yaml", "--check-config"
        )
        self.run(
            self.binary.with_name(
                "yolo-main.exe" if sys.platform == "win32" else "yolo-main"
            ),
            "--config",
            ROOT / "src/config.yaml",
            "--check-config",
        )
        if self.dry_run:
            self.run(self.python, ROOT / "src/gpu_check.py")
            print("\n安裝計畫預覽結束，未執行安裝或修改設定。")
            return
        result = subprocess.run(
            [str(self.python), str(ROOT / "src/gpu_check.py")],
            env=self.env,
            text=True,
            capture_output=True,
        )
        if result.returncode:
            raise RuntimeError(result.stderr.strip() or result.stdout.strip())
        self.gpu_report = json.loads(result.stdout)
        self.settings["gpu"] = self.gpu_report
        self.settings["tools"]["cargo"] = str(cargo)
        write_settings(self.settings)
        if self.use_venv:
            install_activation_hook(ROOT / ".venv")
        output = ROOT / "output"
        output.mkdir(exist_ok=True)
        report = dict(
            self.settings,
            gpu=self.gpu_report,
            binary=str(self.binary),
            nvidia_driver_installed=False,
            cuda_toolkit_installed=False,
        )
        (output / "install-report.json").write_text(
            json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8"
        )
        print(f"\n完成。Python：{self.python}；GPU：{self.gpu_report['device']}")
        print(
            "./main.sh 執行推論；./preview.sh 預覽；./python.sh main.py 啟動 Python 畫面。"
        )
        if self.use_venv:
            activate = (
                ". .venv/Scripts/Activate.ps1"
                if sys.platform == "win32"
                else "source .venv/bin/activate"
            )
            print(f"需要在終端機手動使用環境時：{activate}")
        print(
            "NVIDIA 驅動與完整 CUDA Toolkit 不由腳本安裝；GPU wheel 提供所需 CUDA／cuDNN 執行庫。"
        )

    def check(self):
        settings = load_settings()
        if settings is None:
            raise RuntimeError("找不到環境設定，請先執行 install.sh／install.ps1。")
        self.python = Path(settings["python"])
        self.env = runtime_environment(self.env, settings)
        missing = False
        for name in ("ffmpeg", "ffprobe", "ffplay"):
            ready = self.which(name)
            print(f"{name}: {ready or '缺少'}")
            missing |= not bool(ready)
        for path in (
            self.python,
            self.binary,
            self.binary.with_name(
                "yolo-main.exe" if sys.platform == "win32" else "yolo-main"
            ),
        ):
            print(f"{path}: {'OK' if path.is_file() else '缺少'}")
            missing |= not path.is_file()
        if self.python.is_file():
            result = subprocess.run(
                [str(self.python), str(ROOT / "src/gpu_check.py")], env=self.env
            )
            missing |= result.returncode != 0
        return int(missing)


def main():
    parser = argparse.ArgumentParser(
        description="選擇 Python、虛擬環境並安裝 GPU 推論環境。"
    )
    modes = parser.add_mutually_exclusive_group()
    modes.add_argument("--dry-run", action="store_true", help="僅顯示安裝計畫")
    modes.add_argument("--check", action="store_true", help="檢查已記錄的環境與 GPU")
    parser.add_argument("--python", type=Path, help="指定 Python，略過版本選單")
    virtual = parser.add_mutually_exclusive_group()
    virtual.add_argument("--venv", dest="use_venv", action="store_true")
    virtual.add_argument("--no-venv", dest="use_venv", action="store_false")
    parser.set_defaults(use_venv=None)
    args = parser.parse_args()
    installer = Installer(args.dry_run)
    if args.check:
        return installer.check()
    installer.choose_environment(args.python, args.use_venv)
    installer.validate_driver()
    installer.system_packages()
    installer.refresh_path()
    cargo = installer.rust()
    installer.python_packages()
    installer.build(cargo)
    return 0


if __name__ == "__main__":
    try:
        sys.exit(main())
    except (
        OSError,
        ValueError,
        EOFError,
        RuntimeError,
        subprocess.CalledProcessError,
    ) as error:
        print(f"安裝失敗：{error}", file=sys.stderr)
        sys.exit(1)
    except KeyboardInterrupt:
        raise SystemExit("\n已取消安裝")

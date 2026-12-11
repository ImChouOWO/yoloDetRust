"""不安裝系統或 GPU 套件，驗證 interpreter 選擇、環境隔離與啟動契約。"""

import contextlib
import io
import json
import os
from pathlib import Path
import platform
import shutil
import subprocess
import sys
import tempfile
from types import SimpleNamespace
import unittest
from unittest.mock import patch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
import gpu_check
import install
import project_env
import python_discovery


class InstallationTests(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory(prefix="yolo env's ")
        self.root = Path(self.temp.name)
        self.info = python_discovery.probe_python(
            getattr(sys, "_base_executable", sys.executable)
        )
        self.assertIsNotNone(self.info)
        self.settings = {
            "project": str(self.root),
            "platform": sys.platform,
            "architecture": platform.machine(),
            "python": self.info["executable"],
            "prefix": self.info["prefix"],
            "base_python": self.info["executable"],
            "version": self.info["version"],
            "virtualenv": None,
            "paths": [str(Path(self.info["executable"]).parent)],
            "library_paths": [],
        }

    def tearDown(self):
        self.temp.cleanup()

    def test_probe_returns_base_interpreter_and_version(self):
        self.assertGreaterEqual(tuple(self.info["version"][:2]), (3, 10))
        self.assertEqual(self.info["bits"], 64)
        self.assertEqual(self.info["prefix"], self.info["base_prefix"])

    def test_invalid_interpreter_is_not_selected(self):
        self.assertIsNone(python_discovery.probe_python(self.root / "missing-python"))

    def test_multiple_interpreters_require_a_valid_selection(self):
        other = dict(self.info, executable="/other/python", version=[3, 14, 0])
        with (
            patch.object(
                python_discovery, "discover_pythons", return_value=[self.info, other]
            ),
            patch("builtins.input", side_effect=["bad", "3", "2"]),
            contextlib.redirect_stdout(io.StringIO()),
        ):
            chosen = python_discovery.select_python(self.root)
        self.assertEqual(chosen, other)

    def test_one_interpreter_does_not_ask_for_a_version(self):
        with (
            patch.object(
                python_discovery, "discover_pythons", return_value=[self.info]
            ),
            patch("builtins.input") as prompt,
            contextlib.redirect_stdout(io.StringIO()),
        ):
            self.assertEqual(python_discovery.select_python(self.root), self.info)
        prompt.assert_not_called()

    def test_no_venv_does_not_break_externally_managed_python(self):
        installer = install.Installer(dry_run=True)
        info = dict(self.info, externally_managed=True)
        with patch.object(install, "select_python", return_value=info):
            with self.assertRaisesRegex(RuntimeError, "系統套件管理器"):
                installer.choose_environment(use_venv=False)

    def test_interactive_venv_choice_is_recorded(self):
        installer = install.Installer(dry_run=True)
        info = dict(self.info, externally_managed=False)
        with (
            patch.object(install, "select_python", return_value=info),
            patch("builtins.input", return_value="n"),
            contextlib.redirect_stdout(io.StringIO()),
        ):
            installer.choose_environment()
        self.assertFalse(installer.use_venv)
        self.assertTrue(installer.user_install)
        self.assertEqual(installer.python, Path(info["executable"]))

    def test_mismatched_venv_is_backed_up_without_deleting_data(self):
        self.assert_venv_backed_up(incomplete=False)

    def test_incomplete_venv_is_backed_up_without_deleting_data(self):
        self.assert_venv_backed_up(incomplete=True)

    def assert_venv_backed_up(self, *, incomplete):
        installer = install.Installer()
        installer.selected = self.info
        installer.python = self.root / ".venv/bin/python"
        installer.python.parent.mkdir(parents=True)
        installer.python.touch()
        current = dict(self.info)
        if not incomplete:
            activation = "Activate.ps1" if sys.platform == "win32" else "activate"
            installer.python.with_name(activation).touch()
            current["base_executable"] = str(self.root / "other-python")
        original = self.root / ".venv/keep.txt"
        original.write_text("keep this environment")
        with (
            patch.object(install, "ROOT", self.root),
            patch.object(install, "probe_python", return_value=current),
            patch.object(installer, "run") as run,
            patch.object(
                install.subprocess, "run", return_value=SimpleNamespace(returncode=0)
            ),
            contextlib.redirect_stdout(io.StringIO()),
        ):
            installer.prepare_python()
        backups = list(self.root.glob(".venv.backup-*"))
        self.assertEqual(len(backups), 1)
        self.assertEqual((backups[0] / "keep.txt").read_text(), "keep this environment")
        run.assert_called_once_with(
            self.info["executable"], "-m", "venv", self.root / ".venv"
        )

    def test_matching_venv_repairs_pip_with_ensurepip(self):
        installer = install.Installer()
        installer.selected = self.info
        installer.python = self.root / ".venv/bin/python"
        installer.python.parent.mkdir(parents=True)
        installer.python.touch()
        activation = "Activate.ps1" if sys.platform == "win32" else "activate"
        installer.python.with_name(activation).touch()
        with (
            patch.object(install, "ROOT", self.root),
            patch.object(install, "probe_python", return_value=self.info),
            patch.object(installer, "run") as run,
            patch.object(
                install.subprocess, "run", return_value=SimpleNamespace(returncode=1)
            ),
        ):
            installer.prepare_python()
        run.assert_called_once_with(
            installer.python, "-m", "ensurepip", "--upgrade", "--default-pip"
        )
        self.assertFalse(list(self.root.glob(".venv.backup-*")))

    def test_all_platforms_force_the_correct_gpu_torch_source(self):
        profiles = [([3, 10, 14], "cu128"), ([3, 13, 0], "cu130")]
        for version, wheel in profiles:
            for target in ("darwin", "linux", "win32"):
                with self.subTest(platform=target, version=version):
                    installer = install.Installer(dry_run=True)
                    installer.python = Path(self.info["executable"])
                    installer.selected = dict(self.info, version=version)
                    with (
                        patch.object(install.sys, "platform", target),
                        patch.object(installer, "prepare_python"),
                        patch.object(installer, "configure_environment"),
                        patch.object(installer, "remove_other_runtime"),
                        patch.object(installer, "run") as run,
                        contextlib.redirect_stdout(io.StringIO()),
                    ):
                        installer.python_packages()
                    commands = [
                        tuple(map(str, item.args)) for item in run.call_args_list
                    ]
                    torch = next(c for c in commands if "torch" in c)
                    self.assertIn("--force-reinstall", torch)
                    index = (
                        "https://pypi.org/simple"
                        if target == "darwin"
                        else f"https://download.pytorch.org/whl/{wheel}"
                    )
                    self.assertIn(index, torch)
                    runtime = (
                        "onnxruntime"
                        if target == "darwin"
                        else "onnxruntime-gpu[cuda,cudnn]"
                    )
                    self.assertTrue(any(runtime in c for c in commands))
                    self.assertFalse(any("/cpu" in arg for c in commands for arg in c))

    def test_python_minimum_version_and_architecture(self):
        for version, bits, accepted in [
            ([3, 10, 0], 64, True),
            ([3, 14, 0], 64, True),
            ([3, 9, 20], 64, False),
            ([3, 10, 14], 32, False),
        ]:
            with self.subTest(version=version, bits=bits):
                info = dict(self.info, version=version, bits=bits)
                result = SimpleNamespace(returncode=0, stdout=json.dumps(info))
                with patch.object(
                    python_discovery.subprocess, "run", return_value=result
                ):
                    self.assertEqual(
                        python_discovery.probe_python("python") is not None, accepted
                    )

    def test_driver_requirement_follows_selected_python(self):
        installer = install.Installer()
        result = SimpleNamespace(stdout="Driver Version: 570.0  CUDA Version: 12.8")
        with (
            patch.object(install.sys, "platform", "linux"),
            patch.object(installer, "which", return_value="nvidia-smi"),
            patch.object(install.subprocess, "run", return_value=result),
        ):
            installer.selected = dict(self.info, version=[3, 10, 14])
            installer.validate_driver()
            installer.selected = dict(self.info, version=[3, 13, 0])
            with self.assertRaisesRegex(RuntimeError, "13.0"):
                installer.validate_driver()

    def test_driver_accepts_cuda_umd_version_header(self):
        installer = install.Installer()
        result = SimpleNamespace(
            stdout="NVIDIA-SMI 621.47   KMD Version: 621.47   CUDA UMD Version: 13.5"
        )
        with (
            patch.object(install.sys, "platform", "win32"),
            patch.object(installer, "which", return_value="nvidia-smi"),
            patch.object(install.subprocess, "run", return_value=result),
        ):
            for python_version in ([3, 10, 11], [3, 13, 0]):
                with self.subTest(python_version=python_version):
                    installer.selected = dict(self.info, version=python_version)
                    installer.validate_driver()

    def test_driver_reports_unreadable_cuda_version(self):
        installer = install.Installer()
        installer.selected = self.info
        result = SimpleNamespace(stdout="CUDA UMD Version: N/A")
        with (
            patch.object(install.sys, "platform", "linux"),
            patch.object(installer, "which", return_value="nvidia-smi"),
            patch.object(install.subprocess, "run", return_value=result),
        ):
            with self.assertRaisesRegex(RuntimeError, "無法從 nvidia-smi 讀取"):
                installer.validate_driver()

    def test_python310_gpu_validation_uses_cuda12(self):
        torch = SimpleNamespace(
            version=SimpleNamespace(cuda="12.8"),
            cuda=SimpleNamespace(is_available=lambda: True),
        )
        with (
            patch.object(gpu_check.sys, "platform", "linux"),
            patch.object(gpu_check, "cuda_version", return_value=(12, 8)),
        ):
            self.assertEqual(gpu_check.gpu_device(torch, None), "cuda")
            torch.version.cuda = "13.0"
            with self.assertRaisesRegex(RuntimeError, "12.8"):
                gpu_check.gpu_device(torch, None)

    def test_no_venv_pip_targets_user_packages(self):
        installer = install.Installer(dry_run=True)
        installer.python = Path(self.info["executable"])
        installer.user_install = True
        with patch.object(installer, "run") as run:
            installer.pip("--upgrade", "torch")
        self.assertEqual(
            run.call_args.args[:5], (installer.python, "-m", "pip", "install", "--user")
        )

    def test_user_install_does_not_uninstall_global_ort(self):
        installer = install.Installer()
        installer.python = Path(self.info["executable"])
        installer.user_install = True
        with (
            patch.object(install.subprocess, "check_output", return_value="0\n"),
            patch.object(installer, "run") as run,
        ):
            installer.remove_other_runtime("onnxruntime")
        run.assert_not_called()

    def test_cuda_cpu_build_cannot_pass_gpu_validation(self):
        torch = SimpleNamespace(
            version=SimpleNamespace(cuda=None),
            cuda=SimpleNamespace(is_available=lambda: False),
        )
        with patch.object(gpu_check.sys, "platform", "linux"):
            with self.assertRaisesRegex(RuntimeError, "GPU 版 PyTorch"):
                gpu_check.gpu_device(torch, None)

    def test_mps_must_be_available_and_coreml_present(self):
        torch = SimpleNamespace(
            backends=SimpleNamespace(
                mps=SimpleNamespace(is_built=lambda: True, is_available=lambda: False)
            )
        )
        ort = SimpleNamespace(
            get_available_providers=lambda: ["CoreMLExecutionProvider"]
        )
        with patch.object(gpu_check.sys, "platform", "darwin"):
            with self.assertRaisesRegex(RuntimeError, "MPS 無法使用"):
                gpu_check.gpu_device(torch, ort)
            torch.backends.mps.is_available = lambda: True
            self.assertEqual(gpu_check.gpu_device(torch, ort), "mps")

    def test_target_native_paths_are_not_taken_from_bootstrap_python(self):
        settings = dict(
            self.settings, library_paths=[str(self.root / "target libraries")]
        )
        with (
            patch.object(project_env.sys, "platform", "linux"),
            patch.object(
                project_env, "native_library_paths", return_value=["/wrong/bootstrap"]
            ),
        ):
            env = project_env.runtime_environment(
                {"PATH": "/bin", "VIRTUAL_ENV": "/old", "PYTHONHOME": "/wrong"},
                settings,
            )
        self.assertEqual(env["LD_LIBRARY_PATH"], settings["library_paths"][0])
        self.assertNotIn("VIRTUAL_ENV", env)
        self.assertNotIn("PYTHONHOME", env)

    def test_library_discovery_finds_torch_and_nvidia_components(self):
        folders = [
            self.root / "torch/lib",
            self.root / "onnxruntime/capi",
            self.root / "nvidia/cu13/lib",
            self.root / "nvidia/cudnn/bin",
        ]
        for folder in folders:
            folder.mkdir(parents=True)
        with patch.object(project_env.sys, "path", [str(self.root)]):
            self.assertCountEqual(
                project_env.native_library_paths(), list(map(str, folders))
            )

    def test_settings_reject_a_moved_project(self):
        path = self.root / "system.json"
        path.write_text(json.dumps(dict(self.settings, project="/moved")))
        with (
            patch.object(project_env, "SETTINGS", path),
            patch.object(project_env, "ROOT", self.root),
        ):
            with self.assertRaisesRegex(RuntimeError, "專案位置"):
                project_env.load_settings()

    def test_plain_python_reexecutes_the_recorded_interpreter(self):
        settings = dict(
            self.settings,
            python=self.info["executable"],
            prefix=str(self.root / "venv"),
        )
        with (
            patch.object(project_env, "load_settings", return_value=settings),
            patch.dict(os.environ, {}, clear=True),
            patch.object(project_env.os, "execve") as execute,
        ):
            project_env.ensure_project_python()
        self.assertEqual(execute.call_args.args[0], settings["python"])
        self.assertIn("YOLO_ENV_REEXEC", execute.call_args.args[2])

    def test_shell_launcher_and_activation_keep_the_chosen_environment(self):
        if sys.platform == "win32":
            self.skipTest("POSIX activation case")
        venv = self.root / ".venv"
        subprocess.run(
            [self.info["executable"], "-m", "venv", "--without-pip", str(venv)],
            check=True,
        )
        media = self.root / "media tools"
        media.mkdir()
        (media / "ffmpeg").write_text("#!/bin/sh\nprintf media-ok")
        (media / "ffmpeg").chmod(0o755)
        settings = dict(
            self.settings,
            python=str(venv / "bin/python"),
            prefix=str(venv),
            virtualenv=str(venv),
            paths=[str(venv / "bin"), str(media)],
        )
        with (
            patch.object(project_env, "ROOT", self.root),
            patch.object(project_env, "SETTINGS", self.root / "system.json"),
        ):
            project_env.write_settings(settings)
            project_env.install_activation_hook(venv)
            project_env.install_activation_hook(venv)
        self.assertEqual(
            (venv / "bin/activate").read_text().count("# BEGIN YOLO PROJECT PATH"), 1
        )
        (self.root / "src").mkdir(exist_ok=True)
        for name in ("project_env.py", "launch.py", "bootstrap.sh"):
            shutil.copy2(ROOT / "src" / name, self.root / "src" / name)
        shutil.copy2(ROOT / "python.sh", self.root / "python.sh")
        # 編輯 JSON 後不重新產生 shell 檔案，啟動器仍須讀到新的路徑。
        extra = self.root / "new tool location"
        extra.mkdir()
        record = self.root / "system.json"
        updated = json.loads(record.read_text())
        updated["paths"].append(str(extra))
        record.write_text(json.dumps(updated))
        code = "import json,os,sys; print(json.dumps([sys.prefix,os.environ['PATH']]))"
        result = subprocess.check_output(
            [str(self.root / "python.sh"), "-c", code], text=True
        )
        prefix, path = json.loads(result)
        self.assertEqual(Path(prefix).resolve(), venv.resolve())
        self.assertIn(str(media), path.split(os.pathsep))
        self.assertIn(str(extra), path.split(os.pathsep))
        command = (
            '. "$1/bin/activate"; command -v ffmpeg; deactivate; printf "\\n%s" "$PATH"'
        )
        result = subprocess.check_output(
            ["bash", "-c", command, "test", str(venv)],
            env=dict(os.environ, PATH="/usr/bin:/bin"),
            text=True,
        )
        self.assertEqual(result.splitlines()[0], str(media / "ffmpeg"))
        self.assertTrue(result.endswith("/usr/bin:/bin"))

    def test_powershell_launcher_reads_system_json(self):
        powershell = shutil.which("pwsh")
        if not powershell:
            self.skipTest("PowerShell unavailable on this machine")
        (self.root / "src").mkdir()
        for name in ("project_env.py", "launch.py"):
            shutil.copy2(ROOT / "src" / name, self.root / "src" / name)
        shutil.copy2(ROOT / "python.ps1", self.root / "python.ps1")
        with (
            patch.object(project_env, "ROOT", self.root),
            patch.object(project_env, "SETTINGS", self.root / "system.json"),
        ):
            project_env.write_settings(self.settings)
        code = "import sys; print(sys.prefix)"
        result = subprocess.check_output(
            [
                powershell,
                "-NoProfile",
                "-File",
                str(self.root / "python.ps1"),
                "-c",
                code,
            ],
            text=True,
        )
        self.assertEqual(
            Path(result.strip()).resolve(), Path(self.info["prefix"]).resolve()
        )

    def test_powershell_files_parse(self):
        powershell = shutil.which("pwsh")
        if not powershell:
            self.skipTest("PowerShell unavailable on this machine")
        for script in (
            "install.ps1",
            "main.ps1",
            "preview.ps1",
            "python.ps1",
            "src/activate.ps1",
        ):
            command = "$null = [scriptblock]::Create((Get-Content -LiteralPath $args[0] -Raw))"
            # Use a helper file so PowerShell receives paths containing spaces unchanged.
            parser = self.root / "parse.ps1"
            parser.write_text(command)
            subprocess.run(
                [powershell, "-NoProfile", "-File", str(parser), str(ROOT / script)],
                check=True,
            )


if __name__ == "__main__":
    unittest.main()

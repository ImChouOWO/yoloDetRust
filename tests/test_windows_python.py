"""驗證非 C 槽搜尋、退出選擇與手動指定既有 Python，不下載 Python。"""

import json
import os
from pathlib import Path
import shutil
import subprocess
import sys
import tempfile
import unittest
from unittest.mock import patch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
import python_discovery


class WindowsPythonDiscoveryTests(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory(prefix="python drive test ")
        self.root = Path(self.temp.name)

    def tearDown(self):
        self.temp.cleanup()

    def test_windows_discovered_paths_reach_the_common_version_menu(self):
        executable = self.root / "D drive/Apps/Python313/python.exe"
        executable.parent.mkdir(parents=True)
        executable.touch()
        info = python_discovery.probe_python(
            getattr(sys, "_base_executable", sys.executable)
        )
        info["base_executable"] = str(executable)

        def probe(path):
            return dict(info) if str(path) == str(executable) else None

        with (
            patch.dict(
                os.environ,
                {"YOLO_PYTHON_CANDIDATES": json.dumps([str(executable)]), "PATH": ""},
            ),
            patch.object(python_discovery, "probe_python", side_effect=probe),
            patch.object(python_discovery, "registry_pythons", return_value=[]),
            patch.object(python_discovery, "managed_pythons", return_value=[]),
            patch.object(python_discovery.glob, "glob", return_value=[]),
        ):
            choices = python_discovery.discover_pythons(self.root)
        self.assertEqual(
            [c["executable"] for c in choices], [str(executable.resolve())]
        )

    def test_powershell_minimum_version_and_architecture_boundaries(self):
        powershell = shutil.which("pwsh")
        if not powershell:
            self.skipTest("PowerShell unavailable")
        script = self.root / "versions.ps1"
        script.write_text("""param($Helper, $Root)
$ErrorActionPreference = 'Stop'
. $Helper
$Cases = @(
    @{Version=@(3,10,0); Bits=64; Expected=$true},
    @{Version=@(3,14,0); Bits=64; Expected=$true},
    @{Version=@(3,9,20); Bits=64; Expected=$false},
    @{Version=@(3,10,14); Bits=32; Expected=$false}
)
foreach ($Case in $Cases) {
    $Metadata = @{version=$Case.Version; bits=$Case.Bits; implementation='CPython'} | ConvertTo-Json -Compress
    $Fake = Join-Path $Root 'metadata.ps1'
    Set-Content -LiteralPath $Fake -Value ("Write-Output '" + $Metadata + "'; `$global:LASTEXITCODE=0")
    if ((Test-PythonExecutable $Fake) -ne $Case.Expected) { throw 'Wrong version boundary' }
}
""")
        subprocess.run(
            [
                powershell,
                "-NoProfile",
                "-File",
                str(script),
                str(ROOT / "src/find_python.ps1"),
                str(self.root),
            ],
            check=True,
            timeout=15,
        )

    @unittest.skipIf(sys.platform == "win32", "POSIX shell entry")
    def test_shell_minimum_version_and_architecture_boundaries(self):
        base = getattr(sys, "_base_executable", sys.executable)
        fake = self.root / "metadata-python"
        for version, size, expected in [
            ((3, 10, 0), 8, 0),
            ((3, 14, 0), 8, 0),
            ((3, 9, 20), 8, 1),
            ((3, 10, 14), 4, 1),
        ]:
            with self.subTest(version=version, size=size):
                fake.write_text(
                    f"#!{base}\nimport sys,struct\nsys.version_info={version!r}\nstruct.calcsize=lambda value:{size}\nexec(sys.argv[-1])\n"
                )
                fake.chmod(0o755)
                result = subprocess.run(
                    [
                        "bash",
                        "-c",
                        '. "$1"; is_usable_python "$2"',
                        "test",
                        str(ROOT / "src/bootstrap.sh"),
                        str(fake),
                    ],
                    capture_output=True,
                )
                self.assertEqual(result.returncode, expected, result.stderr)

    def test_powershell_searches_a_non_system_drive(self):
        powershell = shutil.which("pwsh")
        if not powershell:
            self.skipTest("PowerShell unavailable")
        executable = self.root / "Apps/Python313/python.exe"
        executable.parent.mkdir(parents=True)
        executable.touch()
        script = self.root / "search.ps1"
        script.write_text("""param($Helper, $Root, $KnownPython)
$ErrorActionPreference = 'Stop'
. $Helper
New-PSDrive -Name YoloTestDrive -PSProvider FileSystem -Root $Root | Out-Null
try {
    $Expected = (Get-Item (Join-Path $Root 'Apps/Python313/python.exe')).FullName
    $Candidates = @(Get-PythonCandidates -ProjectRoot $Root -SearchRoots @('YoloTestDrive:/'))
    if ($Expected -notin $Candidates) { throw 'Missed Python on a non-system drive' }
    if ((Resolve-PythonExecutable 'YoloTestDrive:/Apps/Python313') -ne $Expected) {
        throw 'Could not resolve a Python directory on another drive'
    }
    if (-not (Test-PythonExecutable $KnownPython)) { throw 'Rejected a usable Python' }
} finally { Remove-PSDrive YoloTestDrive }
""")
        subprocess.run(
            [
                powershell,
                "-NoProfile",
                "-File",
                str(script),
                str(ROOT / "src/find_python.ps1"),
                str(self.root),
                getattr(sys, "_base_executable", sys.executable),
            ],
            check=True,
            timeout=30,
        )

    def test_powershell_user_can_exit_without_downloading_python(self):
        powershell = shutil.which("pwsh")
        if not powershell:
            self.skipTest("PowerShell unavailable")
        (self.root / "src").mkdir()
        shutil.copy2(ROOT / "install.ps1", self.root / "install.ps1")
        (self.root / "src/find_python.ps1").write_text(
            "function Get-PythonCandidates { param($ProjectRoot) return @() }\n"
        )
        result = subprocess.run(
            [powershell, "-NoProfile", "-File", str(self.root / "install.ps1")],
            input="y\n",
            capture_output=True,
            encoding="utf-8",
            timeout=10,
        )
        self.assertEqual(result.returncode, 1, result.stdout + result.stderr)
        self.assertIn("沒有可用的 Python 版本", result.stderr)
        self.assertNotIn("下載", result.stdout + result.stderr)
        self.assertFalse((self.root / ".tools").exists())

    def test_powershell_manual_python_continues_with_the_selected_path(self):
        powershell = shutil.which("pwsh")
        if not powershell:
            self.skipTest("PowerShell unavailable")
        (self.root / "src").mkdir()
        shutil.copy2(ROOT / "install.ps1", self.root / "install.ps1")
        helper = (ROOT / "src/find_python.ps1").read_text(encoding="utf-8-sig")
        helper += "\nfunction Get-PythonCandidates { param($ProjectRoot) return @() }\n"
        (self.root / "src/find_python.ps1").write_text(helper, encoding="utf-8-sig")
        (self.root / "src/install.py").write_text(
            "import json,sys; print(json.dumps(sys.argv[1:]))"
        )
        python = getattr(sys, "_base_executable", sys.executable)
        result = subprocess.run(
            [
                powershell,
                "-NoProfile",
                "-File",
                str(self.root / "install.ps1"),
                "-DryRun",
                "-Venv",
            ],
            input=f"n\n{python}\n",
            capture_output=True,
            encoding="utf-8",
            timeout=15,
        )
        self.assertEqual(result.returncode, 0, result.stdout + result.stderr)
        arguments = json.loads(result.stdout.strip().splitlines()[-1])
        self.assertIn("--dry-run", arguments)
        self.assertIn("--venv", arguments)
        self.assertEqual(Path(arguments[-1]).resolve(), Path(python).resolve())
        self.assertEqual(arguments[-2], "--python")
        self.assertFalse((self.root / ".tools").exists())

    def test_powershell_invalid_manual_path_returns_to_the_exit_question(self):
        powershell = shutil.which("pwsh")
        if not powershell:
            self.skipTest("PowerShell unavailable")
        (self.root / "src").mkdir()
        shutil.copy2(ROOT / "install.ps1", self.root / "install.ps1")
        helper = (ROOT / "src/find_python.ps1").read_text(encoding="utf-8-sig")
        helper += "\nfunction Get-PythonCandidates { param($ProjectRoot) return @() }\n"
        (self.root / "src/find_python.ps1").write_text(helper, encoding="utf-8-sig")
        result = subprocess.run(
            [powershell, "-NoProfile", "-File", str(self.root / "install.ps1")],
            input="n\n/missing/python.exe\ny\n",
            capture_output=True,
            encoding="utf-8",
            timeout=10,
        )
        self.assertEqual(result.returncode, 1, result.stdout + result.stderr)
        self.assertIn("無法使用此路徑", result.stdout + result.stderr)
        self.assertFalse((self.root / ".tools").exists())

    @unittest.skipIf(sys.platform == "win32", "POSIX shell entry")
    def test_unix_manual_path_accepts_spaces_and_recovers_from_invalid_input(self):
        (self.root / "src").mkdir()
        shutil.copy2(ROOT / "install.sh", self.root / "install.sh")
        helper = (ROOT / "src/bootstrap.sh").read_text()
        helper += "\nfind_bootstrap_python() { return 1; }\n"
        (self.root / "src/bootstrap.sh").write_text(helper)
        (self.root / "src/install.py").write_text(
            "import json,sys; print(json.dumps(sys.argv[1:]))"
        )
        python = self.root / "installed Python/python3"
        python.parent.mkdir()
        python.symlink_to(getattr(sys, "_base_executable", sys.executable))
        result = subprocess.run(
            ["bash", str(self.root / "install.sh"), "--dry-run", "--venv"],
            input=f'bad\nn\n/missing/python\nN\n"{python}"\n',
            capture_output=True,
            text=True,
            timeout=10,
        )
        self.assertEqual(result.returncode, 0, result.stdout + result.stderr)
        arguments = json.loads(result.stdout.strip().splitlines()[-1])
        self.assertEqual(arguments[-2:], ["--python", str(python)])
        self.assertIn("--dry-run", arguments)
        self.assertIn("無法使用此路徑", result.stderr)
        self.assertFalse((self.root / ".tools").exists())

    @unittest.skipIf(sys.platform == "win32", "POSIX shell entry")
    def test_unix_user_can_exit_without_downloading_python(self):
        (self.root / "src").mkdir()
        shutil.copy2(ROOT / "install.sh", self.root / "install.sh")
        (self.root / "src/bootstrap.sh").write_text(
            "find_bootstrap_python() { return 1; }\n"
        )
        result = subprocess.run(
            ["bash", str(self.root / "install.sh")],
            input="y\n",
            capture_output=True,
            text=True,
            timeout=5,
        )
        self.assertEqual(result.returncode, 1)
        self.assertIn("沒有可用的 Python 版本", result.stderr)
        self.assertFalse((self.root / ".tools").exists())


if __name__ == "__main__":
    unittest.main()

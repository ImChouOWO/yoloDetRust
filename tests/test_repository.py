"""驗證公開儲存庫不含本機資料，首次安裝可建立設定。"""

import contextlib
import io
from pathlib import Path
import shutil
import subprocess
import sys
import tempfile
import unittest
from unittest.mock import patch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
import install


class RepositoryTests(unittest.TestCase):
    @unittest.skipUnless(shutil.which("git"), "需要 Git 驗證忽略規則")
    def test_private_files_are_ignored_and_public_templates_remain(self):
        ignored = [
            "system.json",
            "src/config.yaml",
            "src/preview_conf.yaml",
            "src/.run-test.yaml",
            ".tools/config-backups/config.yaml",
            ".venv/lib/package.py",
            "target/release/yolo-main",
            "output/install-report.json",
            "logs/run.txt",
            "nested/error.log",
            "error.log.1",
            "results.jsonl",
            "src/weights/best.onnx",
            "input/video.mp4",
            ".env",
        ]
        public = [
            "README.md",
            "Cargo.toml",
            "Cargo.lock",
            "src/main.rs",
            "src/config.example.yaml",
            "src/preview_conf.example.yaml",
            "output/.gitkeep",
            "src/weights/.gitkeep",
            "docs/screenshot.png",
            ".github/workflows/ci.yaml",
            ".env.example",
        ]
        with tempfile.TemporaryDirectory() as folder:
            root = Path(folder)
            shutil.copyfile(ROOT / ".gitignore", root / ".gitignore")
            subprocess.run(["git", "init", "--quiet", folder], check=True)
            result = subprocess.run(
                ["git", "check-ignore", "--no-index", "--stdin", "-z"],
                cwd=root,
                input=("\0".join(ignored + public) + "\0").encode("utf-8"),
                capture_output=True,
                check=True,
            )
        ignored_paths = result.stdout.decode("utf-8").removesuffix("\0").split("\0")
        self.assertEqual(set(ignored_paths), set(ignored))

    def test_install_creates_configs_without_overwriting_local_settings(self):
        with tempfile.TemporaryDirectory() as folder:
            root = Path(folder)
            (root / "src").mkdir()
            for name in ("config", "preview_conf"):
                shutil.copyfile(
                    ROOT / "src" / f"{name}.example.yaml",
                    root / "src" / f"{name}.example.yaml",
                )
            with (
                patch.object(install, "ROOT", root),
                contextlib.redirect_stdout(io.StringIO()),
            ):
                installer = install.Installer(dry_run=True)
                installer.prepare_configs()
                self.assertFalse((root / "src/config.yaml").exists())
                installer.dry_run = False
                installer.prepare_configs()
                for name in ("config", "preview_conf"):
                    self.assertEqual(
                        (root / "src" / f"{name}.yaml").read_bytes(),
                        (root / "src" / f"{name}.example.yaml").read_bytes(),
                    )
                local = root / "src/config.yaml"
                local.write_text("local settings\n", encoding="utf-8")
                installer.prepare_configs()
                self.assertEqual(
                    local.read_text(encoding="utf-8"), "local settings\n"
                )


if __name__ == "__main__":
    unittest.main()

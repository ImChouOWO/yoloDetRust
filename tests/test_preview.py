import contextlib
import importlib.util
import io
import json
import os
from pathlib import Path
import subprocess
import sys
import tempfile
from types import SimpleNamespace
import unittest
from unittest.mock import Mock, patch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
import project_env


class PreviewTests(unittest.TestCase):
    def test_preview_reads_utf8_config_and_engine_output_with_cp950_default(self):
        yaml = SimpleNamespace(
            safe_load=Mock(return_value={"runtime": {"library_path": "configured"}})
        )
        spec = importlib.util.spec_from_file_location("preview", ROOT / "src/preview.py")
        preview = importlib.util.module_from_spec(spec)
        with (
            patch.dict(sys.modules, {"yaml": yaml}),
            patch.object(project_env, "ensure_project_python"),
        ):
            spec.loader.exec_module(preview)

        with tempfile.TemporaryDirectory() as folder:
            root = Path(folder)
            config = ROOT / "src/preview_conf.example.yaml"
            binary = root / "target/release" / (
                "yolo-det-rust.exe" if sys.platform == "win32" else "yolo-det-rust"
            )
            binary.parent.mkdir(parents=True)
            binary.touch()
            output = root / "可讀取的結果"
            output.mkdir()
            summary = {
                "processed_frames": 1,
                "elapsed_seconds": 0.5,
                "provider": "CUDA",
                "profile": "可讀取的追蹤.json",
            }
            (output / "summary.json").write_text(
                json.dumps(summary, ensure_ascii=False), encoding="utf-8"
            )
            (output / "results.jsonl").write_text(
                '{"name": "可", "timings": {"inference_ms": 3.0}}\n',
                encoding="utf-8",
            )

            def launch_engine(command, *, encoding="cp950", **options):
                self.assertEqual(command, [str(binary), "--config", str(config)])
                emit_path = (
                    "import sys; sys.stdout.buffer.write(sys.argv[1].encode('utf-8'))"
                )
                return subprocess.Popen(
                    [sys.executable, "-c", emit_path, str(output)],
                    encoding=encoding,
                    **options,
                )

            engine = SimpleNamespace(Popen=launch_engine, PIPE=subprocess.PIPE)
            console = io.StringIO()
            with (
                patch.object(preview, "ROOT", root),
                patch.object(
                    preview, "runtime_environment", return_value=os.environ.copy()
                ),
                patch.object(preview, "subprocess", engine),
                patch.object(sys, "argv", ["preview.py", "--config", str(config)]),
                patch.object(
                    io, "text_encoding", lambda encoding, *_: encoding or "cp950"
                ),
                contextlib.redirect_stdout(console),
            ):
                self.assertEqual(preview.main(), 0)

            self.assertIn("# 可提交的設定範例", yaml.safe_load.call_args.args[0])
            self.assertIn(str(output), console.getvalue())
            self.assertIn("延遲樣本：1 幀", console.getvalue())
            self.assertIn(summary["profile"], console.getvalue())

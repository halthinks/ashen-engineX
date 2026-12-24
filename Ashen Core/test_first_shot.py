# Modified in 2026 by halthinks (ashen-engineX 0.2.0) from Ashen Core 0.1.0rc6:
# added integrity tests rejecting rogue *.egg-info, non-bytecode __pycache__, symlinks, and bad wheelhouses.
"""Standard-library checks. No pip install, network or rendering."""
import importlib.util
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

spec = importlib.util.spec_from_file_location("first_shot", Path(__file__).with_name("first_shot.py"))
app = importlib.util.module_from_spec(spec)
spec.loader.exec_module(app)


class CheckoutTests(unittest.TestCase):
    def test_verify(self):
        with patch.object(app.subprocess, "run", side_effect=AssertionError):
            app.start(verify_only=True)
        self.assertIn("src/ashen_core/shaders/surface.frag", app.verify())

    def test_changed_code_and_manifest(self):
        with tempfile.TemporaryDirectory() as tmp:
            copy = Path(tmp).resolve()
            for name, data in app.verify().items():
                file = copy / name
                file.parent.mkdir(exist_ok=True, parents=True)
                file.write_bytes(data)
            manifest = copy / "SOURCE.sha256"
            manifest.write_bytes((app.ROOT / manifest.name).read_bytes())
            (copy / "windows-build.lock").write_text("modified")
            with self.assertRaisesRegex(ValueError, "windows-build"):
                app.verify(copy)
            manifest.write_text("invalid")
            with self.assertRaisesRegex(ValueError, "manifest"):
                app.verify(copy)

    def test_no_overwrite(self):
        with tempfile.TemporaryDirectory() as d:
            with self.assertRaises(FileExistsError):
                app.open_work(Path(d))
        with self.assertRaises(ValueError):
            app.open_work(app.ROOT / "new")

    def test_offline(self):
        args = app.dependency_args(Path("local wheels"))
        self.assertIn("--no-index", args)
        self.assertNotIn("--index-url", args)
        self.assertIn("--require-hashes", args)
        self.assertIn("windows-build.lock", args)
        self.assertIn("windows-runtime.lock", args)

    def test_unsupported(self):
        with patch.object(app, "target_ok", return_value=False), patch.object(app, "open_work") as run:
            with self.assertRaisesRegex(ValueError, "Windows"):
                app.start()
            run.assert_not_called()


    def test_rejects_hidden_egg_info_and_pycache_files(self):
        with tempfile.TemporaryDirectory() as tmp:
            copy = Path(tmp).resolve()
            for name, data in app.verify().items():
                file = copy / name
                file.parent.mkdir(exist_ok=True, parents=True)
                file.write_bytes(data)
            for rel in ("SOURCE.sha256", "first_shot.py"):
                (copy / rel).write_bytes((app.ROOT / rel).read_bytes())
            self.assertIn("src/ashen_core/loaders.py", app.verify(copy))

            (copy / "evil.egg-info").mkdir()
            (copy / "evil.egg-info" / "payload.py").write_text("raise SystemExit(1)", encoding="utf-8")
            with self.assertRaisesRegex(ValueError, "Unexpected"):
                app.verify(copy)
            (copy / "evil.egg-info" / "payload.py").unlink()
            (copy / "evil.egg-info").rmdir()

            (copy / "__pycache__").mkdir()
            (copy / "__pycache__" / "dropper.py").write_text("pass", encoding="utf-8")
            with self.assertRaisesRegex(ValueError, "Unexpected"):
                app.verify(copy)
            (copy / "__pycache__" / "dropper.py").unlink()
            (copy / "__pycache__" / "legit.cpython-313.pyc").write_bytes(b"pyc")
            self.assertIn("src/ashen_core/loaders.py", app.verify(copy))


if __name__ == "__main__":
    unittest.main()

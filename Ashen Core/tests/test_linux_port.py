"""Tests for Linux headless OpenGL context selection and MP4 encoding."""
import os
from pathlib import Path
import shutil
import tempfile
import unittest
from unittest.mock import MagicMock, patch

import numpy as np

from ashen_core import Renderer, encode_mp4, save_png
from ashen_core.renderer import _create_context, _parse_device_index


class LinuxBackendSelectionTests(unittest.TestCase):
    def test_parse_device_index(self):
        with patch.dict(os.environ, {}, clear=False):
            os.environ.pop("ASHEN_GL_DEVICE_INDEX", None)
            self.assertIsNone(_parse_device_index(None))
            self.assertEqual(_parse_device_index(0), 0)
            self.assertEqual(_parse_device_index("2"), 2)
        with patch.dict(os.environ, {"ASHEN_GL_DEVICE_INDEX": "1"}):
            self.assertEqual(_parse_device_index(None), 1)
        with self.assertRaises(ValueError):
            _parse_device_index(-1)
        with self.assertRaises(ValueError):
            _parse_device_index("bad")

    def test_linux_auto_prefers_egl_then_osmesa(self):
        fake_ctx = MagicMock()
        calls = []

        def fake_create(**kwargs):
            calls.append(kwargs)
            if kwargs.get("backend") == "egl":
                raise RuntimeError("no egl")
            return fake_ctx

        with patch("ashen_core.renderer.sys.platform", "linux"), \
             patch.dict(os.environ, {}, clear=False), \
             patch("ashen_core.renderer.gl.create_standalone_context", side_effect=fake_create):
            os.environ.pop("DISPLAY", None)
            os.environ.pop("ASHEN_GL_BACKEND", None)
            os.environ.pop("ASHEN_GL_DEVICE_INDEX", None)
            ctx, used = _create_context(require=330)
            self.assertIs(ctx, fake_ctx)
            self.assertEqual(used, "osmesa")
            self.assertEqual(calls, [
                {"require": 330, "backend": "egl"},
                {"require": 330, "backend": "osmesa"},
            ])

    def test_linux_explicit_egl_device_index(self):
        fake_ctx = MagicMock()
        with patch("ashen_core.renderer.sys.platform", "linux"), \
             patch("ashen_core.renderer.gl.create_standalone_context", return_value=fake_ctx) as mock_gl:
            ctx, used = _create_context(require=330, backend="egl", device_index=0)
            self.assertIs(ctx, fake_ctx)
            self.assertEqual(used, "egl")
            mock_gl.assert_called_once_with(require=330, backend="egl", device_index=0)

    def test_encode_mp4_roundtrip_if_ffmpeg_present(self):
        if not shutil.which("ffmpeg"):
            self.skipTest("ffmpeg not installed")
        with tempfile.TemporaryDirectory() as tmp:
            frames_dir = Path(tmp) / "frames"
            for i in range(4):
                img = np.full((64, 96, 3), i * 40, dtype=np.uint8)
                save_png(frames_dir / f"frame_{i:06d}.png", img)
            mp4 = Path(tmp) / "out.mp4"
            result = encode_mp4(frames_dir, mp4, fps=24, count=4)
            self.assertEqual(result, mp4)
            self.assertTrue(mp4.is_file())
            self.assertGreater(mp4.stat().st_size, 0)


if __name__ == "__main__":
    unittest.main()

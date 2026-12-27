"""Tests for Linux headless OpenGL context selection, BT.709 MP4 encoding, camera roll, and motion blur."""
import os
import sys
from pathlib import Path
import shutil
import subprocess
import tempfile
import unittest
from unittest.mock import MagicMock, patch

import numpy as np
from PIL import Image

from ashen_core import Camera, Material, Renderer, Scene, box, encode_mp4, render_sequence, render_video, save_png
from ashen_core.cli import _nvidia_egl_hint
from ashen_core.renderer import _create_context, _parse_device_index
from ashen_core.scene import view_matrix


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

    def test_linux_auto_with_display_tries_egl_x11_osmesa(self):
        fake_ctx = MagicMock()
        calls = []

        def fake_create(**kwargs):
            calls.append(kwargs)
            if kwargs.get("backend") == "egl":
                raise RuntimeError("no egl")
            return fake_ctx

        with patch("ashen_core.renderer.sys.platform", "linux"), \
             patch.dict(os.environ, {"DISPLAY": ":0"}, clear=False), \
             patch("ashen_core.renderer.gl.create_standalone_context", side_effect=fake_create):
            os.environ.pop("ASHEN_GL_BACKEND", None)
            os.environ.pop("ASHEN_GL_DEVICE_INDEX", None)
            ctx, used = _create_context(require=330)
            self.assertIs(ctx, fake_ctx)
            self.assertEqual(used, "x11")
            self.assertEqual(calls, [
                {"require": 330, "backend": "egl"},
                {"require": 330},
            ])

    def test_linux_explicit_x11_omits_glcontext_backend_kwarg(self):
        fake_ctx = MagicMock()
        with patch("ashen_core.renderer.sys.platform", "linux"), \
             patch.dict(os.environ, {"ASHEN_GL_BACKEND": "x11"}, clear=False), \
             patch("ashen_core.renderer.gl.create_standalone_context", return_value=fake_ctx) as mock_gl:
            ctx, used = _create_context(require=330)
            self.assertIs(ctx, fake_ctx)
            self.assertEqual(used, "x11")
            mock_gl.assert_called_once_with(require=330)

        with patch("ashen_core.renderer.sys.platform", "linux"), \
             patch("ashen_core.renderer.gl.create_standalone_context", return_value=fake_ctx) as mock_gl2:
            ctx, used = _create_context(require=330, backend="x11")
            self.assertIs(ctx, fake_ctx)
            self.assertEqual(used, "x11")
            mock_gl2.assert_called_once_with(require=330)

    def test_linux_explicit_egl_device_index(self):
        fake_ctx = MagicMock()
        with patch("ashen_core.renderer.sys.platform", "linux"), \
             patch("ashen_core.renderer.gl.create_standalone_context", return_value=fake_ctx) as mock_gl:
            ctx, used = _create_context(require=330, backend="egl", device_index=0)
            self.assertIs(ctx, fake_ctx)
            self.assertEqual(used, "egl")
            mock_gl.assert_called_once_with(require=330, backend="egl", device_index=0)

    def test_doctor_nvidia_llvmpipe_hint(self):
        import io
        import json
        from contextlib import redirect_stdout
        from ashen_core import cli

        sw_dev = {"GL_RENDERER": "llvmpipe (LLVM 15.0.6, 256 bits)", "GL_VENDOR": "Mesa/X.org"}
        hw_dev = {"GL_RENDERER": "NVIDIA L4/PCIe/SSE2", "GL_VENDOR": "NVIDIA Corporation"}
        with patch("ashen_core.cli.shutil.which", return_value="/usr/bin/nvidia-smi"), \
             patch("ashen_core.cli.os.path.exists", return_value=False):
            hint = _nvidia_egl_hint(sw_dev, "egl", platform="linux")
            self.assertIsNotNone(hint)
            self.assertIn("10_nvidia.json", hint)
            self.assertIn("llvmpipe", hint)
            self.assertIsNone(_nvidia_egl_hint(hw_dev, "egl", platform="linux"))
            self.assertIsNone(_nvidia_egl_hint(sw_dev, "default", platform="darwin"))

            buf = io.StringIO()
            with patch("ashen_core.cli.sys.platform", "linux"), redirect_stdout(buf):
                rc = cli.main(["doctor"])
            self.assertEqual(rc, 0)
            payload = json.loads(buf.getvalue())
            if "llvmpipe" in payload["device"].get("GL_RENDERER", "").lower():
                self.assertIn("hint", payload)
                self.assertIn("10_nvidia.json", payload["hint"])

    def test_encode_mp4_preserves_bt709_colors_and_tags(self):
        ffmpeg_exe = shutil.which("ffmpeg")
        if not ffmpeg_exe:
            self.skipTest("ffmpeg not installed")
        with tempfile.TemporaryDirectory() as tmp:
            frames_dir = Path(tmp) / "frames"
            target_rgb = np.array([200, 30, 0], dtype=np.uint8)
            for i in range(4):
                img = np.broadcast_to(target_rgb, (64, 96, 3)).copy()
                save_png(frames_dir / f"frame_{i:06d}.png", img)
            mp4 = Path(tmp) / "out.mp4"
            result = encode_mp4(frames_dir, mp4, fps=24, count=4, crf=10)
            self.assertEqual(result, mp4)
            self.assertTrue(mp4.is_file())
            self.assertGreater(mp4.stat().st_size, 0)

            info = subprocess.run(
                [ffmpeg_exe, "-hide_banner", "-i", str(mp4)],
                stdout=subprocess.PIPE,
                stderr=subprocess.STDOUT,
                text=True,
                check=False,
            ).stdout
            self.assertIn("bt709", info.lower())

            decoded_raw = subprocess.run(
                [
                    ffmpeg_exe, "-hide_banner", "-loglevel", "error",
                    "-i", str(mp4),
                    "-frames:v", "1",
                    "-vf", "scale=in_color_matrix=bt709:in_range=tv:out_range=pc",
                    "-f", "rawvideo", "-pix_fmt", "rgb24", "pipe:1",
                ],
                stdout=subprocess.PIPE,
                check=True,
            ).stdout
            decoded = np.frombuffer(decoded_raw, dtype=np.uint8).reshape(64, 96, 3)
            center = decoded[32, 48].astype(int)
            np.testing.assert_allclose(center, target_rgb.astype(int), atol=3)

    def test_camera_roll_banking(self):
        v0 = view_matrix((0, -5, 0), (0, 0, 0), roll=0.0)
        v0_default = view_matrix((0, -5, 0), (0, 0, 0))
        np.testing.assert_array_equal(v0, v0_default)

        v90 = view_matrix((0, -5, 0), (0, 0, 0), roll=90.0)
        rot = v90[:3, :3]
        np.testing.assert_allclose(rot @ rot.T, np.eye(3), atol=1e-12)
        self.assertAlmostEqual(float(np.linalg.det(rot)), 1.0, places=12)
        # Looking along +Y with +90 deg right bank: new camera right points along -Z, camera up points along +X
        np.testing.assert_allclose(rot[0], [0.0, 0.0, -1.0], atol=1e-12)
        np.testing.assert_allclose(rot[1], [1.0, 0.0, 0.0], atol=1e-12)

        cam = Camera.orbit((0, 0, 0), 5.0, -90.0, 0.0, fov=45.0, roll=15.0)
        self.assertEqual(cam.roll, 15.0)
        self.assertEqual(cam.matrix(16 / 9).shape, (4, 4))
        with self.assertRaises(ValueError):
            Camera.look_at((0, -5, 0), (0, 0, 0), roll=float("nan")).matrix(1.0)

    def test_render_sequence_temporal_motion_blur_subframes(self):
        with tempfile.TemporaryDirectory() as tmp, Renderer(96, 64, 256, samples=1) as renderer:
            def moving_box(t):
                sc = Scene(ambient=1.0, fog=0.0, zenith=(0, 0, 0), horizon=(0, 0, 0))
                sc.add(box(0.8, 0.8, 0.8), Material("#ffffff", roughness=1.0), position=(-1.2 + 48.0 * t, 0.0, -0.4))
                return sc, Camera.look_at((0, -4, 0), (0, 0, 0), fov=45)

            sharp_dir = Path(tmp) / "sharp"
            blur_dir = Path(tmp) / "blur"
            render_sequence(renderer, moving_box, sharp_dir, count=1, fps=24, subframes=1)
            render_sequence(renderer, moving_box, blur_dir, count=1, fps=24, subframes=8, shutter=0.8)

            sharp = np.asarray(Image.open(sharp_dir / "frame_000000.png"))
            blur = np.asarray(Image.open(blur_dir / "frame_000000.png"))
            self.assertFalse(np.array_equal(sharp, blur))
            mid_sharp = int(((sharp > 20) & (sharp < 235)).sum())
            mid_blur = int(((blur > 20) & (blur < 235)).sum())
            self.assertGreater(mid_blur, mid_sharp)

            with self.assertRaises(ValueError):
                render_sequence(renderer, moving_box, Path(tmp) / "bad1", count=1, fps=24, subframes=129)
            with self.assertRaises(ValueError):
                render_sequence(renderer, moving_box, Path(tmp) / "bad2", count=1, fps=24, subframes=2, shutter=0.0)

    def test_encode_hevc_hvc1_bt709_roundtrip_and_cli(self):
        from ashen_core import cli

        ffmpeg_exe = shutil.which("ffmpeg")
        if not ffmpeg_exe:
            self.skipTest("ffmpeg not installed")
        encoders = subprocess.run(
            [ffmpeg_exe, "-hide_banner", "-encoders"],
            stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True, check=False,
        ).stdout
        if "libx265" not in encoders:
            self.skipTest("libx265 not enabled in ffmpeg")

        with tempfile.TemporaryDirectory() as tmp:
            frames_dir = Path(tmp) / "frames"
            target_rgb = np.array([200, 30, 0], dtype=np.uint8)
            for i in range(4):
                save_png(frames_dir / f"frame_{i:06d}.png", np.broadcast_to(target_rgb, (64, 96, 3)).copy())
            hevc_mp4 = Path(tmp) / "out_hevc.mp4"
            import io
            from contextlib import redirect_stdout
            with redirect_stdout(io.StringIO()):
                rc = cli.main(["encode", "--input", str(frames_dir), "--output", str(hevc_mp4), "--codec", "hevc", "--crf", "12"])
            self.assertEqual(rc, 0)
            self.assertTrue(hevc_mp4.is_file())

            info = subprocess.run(
                [ffmpeg_exe, "-hide_banner", "-i", str(hevc_mp4)],
                stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True, check=False,
            ).stdout.lower()
            self.assertIn("hevc", info)
            self.assertIn("hvc1", info)
            self.assertIn("bt709", info)

            decoded_raw = subprocess.run(
                [
                    ffmpeg_exe, "-hide_banner", "-loglevel", "error",
                    "-i", str(hevc_mp4), "-frames:v", "1",
                    "-vf", "scale=in_color_matrix=bt709:in_range=tv:out_range=pc",
                    "-f", "rawvideo", "-pix_fmt", "rgb24", "pipe:1",
                ],
                stdout=subprocess.PIPE, check=True,
            ).stdout
            decoded = np.frombuffer(decoded_raw, dtype=np.uint8).reshape(64, 96, 3)
            np.testing.assert_allclose(decoded[32, 48].astype(int), target_rgb.astype(int), atol=3)

    def test_encode_prores_422_10bit_bt709_roundtrip_and_cli(self):
        from ashen_core import cli

        ffmpeg_exe = shutil.which("ffmpeg")
        if not ffmpeg_exe:
            self.skipTest("ffmpeg not installed")
        encoders = subprocess.run(
            [ffmpeg_exe, "-hide_banner", "-encoders"],
            stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True, check=False,
        ).stdout
        if "prores_ks" not in encoders:
            self.skipTest("prores_ks not enabled in ffmpeg")

        with tempfile.TemporaryDirectory() as tmp:
            frames_dir = Path(tmp) / "frames"
            target_rgb = np.array([200, 30, 0], dtype=np.uint8)
            for i in range(4):
                save_png(frames_dir / f"frame_{i:06d}.png", np.broadcast_to(target_rgb, (64, 96, 3)).copy())

            with self.assertRaises(ValueError):
                encode_mp4(frames_dir, Path(tmp) / "wrong_ext.mp4", codec="prores")

            mov = Path(tmp) / "out_prores.mov"
            import io
            from contextlib import redirect_stdout
            with redirect_stdout(io.StringIO()):
                rc = cli.main(["encode", "--input", str(frames_dir), "--output", str(mov), "--codec", "prores"])
            self.assertEqual(rc, 0)
            self.assertTrue(mov.is_file())

            info = subprocess.run(
                [ffmpeg_exe, "-hide_banner", "-i", str(mov)],
                stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True, check=False,
            ).stdout.lower()
            self.assertIn("prores", info)
            self.assertIn("yuv422p10le", info)
            self.assertIn("bt709", info)

            decoded_raw = subprocess.run(
                [
                    ffmpeg_exe, "-hide_banner", "-loglevel", "error",
                    "-i", str(mov), "-frames:v", "1",
                    "-vf", "scale=in_color_matrix=bt709:in_range=tv:out_range=pc",
                    "-f", "rawvideo", "-pix_fmt", "rgb24", "pipe:1",
                ],
                stdout=subprocess.PIPE, check=True,
            ).stdout
            decoded = np.frombuffer(decoded_raw, dtype=np.uint8).reshape(64, 96, 3)
            np.testing.assert_allclose(decoded[32, 48].astype(int), target_rgb.astype(int), atol=3)

    def test_encode_nvenc_command_construction_and_codec_validation(self):
        with tempfile.TemporaryDirectory() as tmp:
            frames_dir = Path(tmp) / "frames"
            save_png(frames_dir / "frame_000000.png", np.zeros((32, 32, 3), dtype=np.uint8))

            with self.assertRaises(ValueError):
                encode_mp4(frames_dir, Path(tmp) / "bad.mp4", codec="vp9_unknown")
            with self.assertRaises(ValueError):
                encode_mp4(frames_dir, Path(tmp) / "bad.mov", codec="hevc")

            fake_proc = MagicMock(returncode=0, stdout="", stderr="")
            with patch("ashen_core.output.shutil.which", return_value="/usr/bin/ffmpeg"), \
                 patch("ashen_core.output.subprocess.run", return_value=fake_proc) as mock_run:
                encode_mp4(frames_dir, Path(tmp) / "nv_hevc.mp4", codec="hevc_nvenc", preset="slow", crf=19)
                cmd_hevc = mock_run.call_args[0][0]
                self.assertIn("hevc_nvenc", cmd_hevc)
                self.assertIn("p5", cmd_hevc)
                self.assertIn("hvc1", cmd_hevc)
                self.assertIn("bt709", cmd_hevc)

                encode_mp4(frames_dir, Path(tmp) / "nv_h264.mp4", codec="h264_nvenc", preset="p4", crf=18)
                cmd_h264 = mock_run.call_args[0][0]
                self.assertIn("h264_nvenc", cmd_h264)
                self.assertIn("p4", cmd_h264)


    def test_render_video_zero_png_pipe_and_cli_stream(self):
        ffmpeg_exe = shutil.which("ffmpeg")
        if not ffmpeg_exe:
            self.skipTest("ffmpeg not installed")
        from ashen_core import cli

        target_rgb = (200, 30, 0)
        with tempfile.TemporaryDirectory() as tmp:
            with Renderer(96, 64, 256, samples=1) as renderer:
                def solid_frame(t):
                    # Flat unlit sky scene with exact sRGB horizon=zenith color
                    c = tuple(v / 255.0 for v in target_rgb)
                    sc = Scene(ambient=1.0, fog=0.0, zenith=c, horizon=c)
                    return sc, Camera.look_at((0, -4, 0), (0, 0, 0), fov=45)

                mp4_path = Path(tmp) / "streamed.mp4"
                out = render_video(renderer, solid_frame, mp4_path, count=4, fps=24, subframes=2, shutter=0.5, codec="h264", crf=10)
                self.assertEqual(out, mp4_path)
                self.assertTrue(mp4_path.is_file())
                self.assertEqual(list(Path(tmp).glob("*.png")), [])

                mov_path = Path(tmp) / "streamed_prores.mov"
                render_video(renderer, solid_frame, mov_path, count=3, fps=24, codec="prores")
                self.assertTrue(mov_path.is_file())

            decoded_raw = subprocess.run(
                [
                    ffmpeg_exe, "-hide_banner", "-loglevel", "error",
                    "-i", str(mp4_path),
                    "-frames:v", "1",
                    "-vf", "scale=in_color_matrix=bt709:in_range=tv:out_range=pc",
                    "-f", "rawvideo", "-pix_fmt", "rgb24", "pipe:1",
                ],
                stdout=subprocess.PIPE,
                check=True,
            ).stdout
            decoded = np.frombuffer(decoded_raw, dtype=np.uint8).reshape(64, 96, 3)
            np.testing.assert_allclose(decoded[32, 48].astype(int), np.array(target_rgb), atol=3)

            cli_mp4 = Path(tmp) / "cli_stream.mp4"
            rc = cli.main(["stream", "colonnade", "--width", "96", "--height", "64", "--frames", "3", "--codec", "hevc", "--output", str(cli_mp4)])
            self.assertEqual(rc, 0)
            self.assertTrue(cli_mp4.is_file())

            cli_seq_nopng = Path(tmp) / "cli_nopng.mp4"
            rc2 = cli.main(["sequence", "colonnade", "--width", "96", "--height", "64", "--frames", "2", "--no-pngs", "--mp4", str(cli_seq_nopng)])
            self.assertEqual(rc2, 0)
            self.assertTrue(cli_seq_nopng.is_file())
            self.assertEqual(list(Path(tmp).glob("*.png")), [])

    def test_macos_cgl_backend_and_python315_cli_help(self):
        import io
        from contextlib import redirect_stdout
        from ashen_core import cli

        fake_ctx = MagicMock()
        with patch("ashen_core.renderer.sys.platform", "darwin"), \
             patch.dict(os.environ, {}, clear=False), \
             patch("ashen_core.renderer.gl.create_standalone_context", return_value=fake_ctx) as mock_gl:
            os.environ.pop("ASHEN_GL_BACKEND", None)
            ctx, used = _create_context(require=330)
            self.assertIs(ctx, fake_ctx)
            self.assertEqual(used, "cgl")
            mock_gl.assert_called_once_with(require=330)

        with patch("ashen_core.renderer.sys.platform", "darwin"), \
             patch("ashen_core.renderer.gl.create_standalone_context", return_value=fake_ctx) as mock_gl2:
            ctx2, used2 = _create_context(require=330, backend="cgl")
            self.assertIs(ctx2, fake_ctx)
            self.assertEqual(used2, "cgl")
            mock_gl2.assert_called_once_with(require=330)

        # Ensure `ashen --help` and `ashen encode --help` succeed cleanly on Python 3.10-3.15+ (no unescaped % format specifiers)
        buf = io.StringIO()
        with redirect_stdout(buf):
            with self.assertRaises(SystemExit) as cm:
                cli.main(["encode", "--help"])
            self.assertEqual(cm.exception.code, 0)
        self.assertIn("frame_", buf.getvalue())

    def test_software_frustum_preclip_homogeneous_accuracy(self):
        import numpy as np
        from ashen_core import Camera
        from ashen_core.renderer import _clip_vertices_to_frustum

        cam = Camera.look_at((5, -7, 4), (0, 0, 1))
        mvp = cam.matrix(16.0 / 9.0)

        # 1. Completely inside triangle returns original array unchanged
        inside_tri = np.zeros((3, 26), dtype="f4")
        inside_tri[:, :3] = [[-0.5, -0.5, 0.5], [0.5, -0.5, 0.5], [0.0, 0.5, 1.0]]
        inside_tri[:, 5] = 1.0
        same = _clip_vertices_to_frustum(inside_tri, mvp)
        self.assertIs(same, inside_tri)

        # 2. Completely behind-camera triangle culls cleanly to 0 rows
        behind_tri = np.zeros((3, 26), dtype="f4")
        behind_tri[:, :3] = [[8.0, -11.0, 6.0], [9.0, -11.0, 6.0], [8.5, -12.0, 7.0]]
        behind_tri[:, 5] = 1.0
        culled = _clip_vertices_to_frustum(behind_tri, mvp)
        self.assertEqual(culled.shape, (0, 26))

        # 3. Large floor quad straddling frustum planes splits into valid in-frustum sub-triangles
        floor = np.zeros((6, 26), dtype="f4")
        floor[:, :3] = [
            [4.5, -4.5, 0.0], [4.5, 4.5, 0.0], [-4.5, 4.5, 0.0],
            [4.5, -4.5, 0.0], [-4.5, 4.5, 0.0], [-4.5, -4.5, 0.0],
        ]
        floor[:, 5] = 1.0
        floor[:, 10] = 1.0
        floor[:, 13] = 1.0
        clipped = _clip_vertices_to_frustum(floor, mvp)
        self.assertGreaterEqual(len(clipped), 9)
        self.assertEqual(len(clipped) % 3, 0)
        clip_coords = clipped[:, :3].astype(np.float64) @ mvp[:, :3].T + mvp[:, 3]
        w = clip_coords[:, 3]
        self.assertTrue(np.all(w > 0.0))
        ndc = np.abs(clip_coords[:, :3]) / w[:, None]
        self.assertTrue(np.all(ndc <= 1.0001))
        n_norms = np.linalg.norm(clipped[:, 3:6], axis=1)
        t_norms = np.linalg.norm(clipped[:, 10:13], axis=1)
        self.assertTrue(np.allclose(n_norms, 1.0, atol=1e-5))
        self.assertTrue(np.allclose(t_norms, 1.0, atol=1e-5))



    @unittest.skipUnless(sys.platform == "darwin", "macOS Metal GPU backend tests require darwin")
    def test_macos_metal_backend_selection_and_doctor_cli(self):
        ctx, used = _create_context(require=330, backend="metal")
        try:
            self.assertEqual(used, "metal")
            self.assertIn("Metal", ctx.info["GL_RENDERER"])
            self.assertGreaterEqual(ctx.info["GL_MAX_TEXTURE_SIZE"], 16384)
            self.assertGreaterEqual(ctx.max_samples, 4)
        finally:
            ctx.release()
        with patch.dict(os.environ, {"ASHEN_GL_BACKEND": "metal"}, clear=False):
            ctx2, used2 = _create_context(require=330)
            try:
                self.assertEqual(used2, "metal")
            finally:
                ctx2.release()

    @unittest.skipUnless(sys.platform == "darwin", "macOS Metal GPU backend tests require darwin")
    def test_macos_metal_msaa_hdr_bloom_and_refraction(self):
        from ashen_core import EnvironmentMap, Material, PunctualLight, Scene, Sun, box, ring
        env_arr = np.full((32, 64, 3), 0.04, dtype=np.float32)
        env_arr[4:10, 20:28] = (6.0, 8.0, 11.0)
        s = Scene(
            sun=Sun(direction=(-0.4, -0.5, 0.75), power=0.6),
            reflection_z=0.0,
            pbr=True,
            env_map=EnvironmentMap.from_array(env_arr),
            env_background=True,
            bloom_strength=0.25,
            bloom_threshold=1.0,
            bloom_knee=0.4,
            bloom_radius=0.9,
        )
        s.add(box(3.0, 3.0, 0.08), Material("#10141c", roughness=0.2, metallic=0.4, reflection=0.35), position=(0, 0, -0.08))
        s.add(ring(0.32, 0.06), Material("#111111", emissive="#ffffff", emissive_color=(1.0, 0.45, 0.12), emissive_strength=16.0), position=(0, 0, 0.5))
        s.add(
            box(0.9, 0.18, 0.9),
            Material("#f5fbff", alpha=0.28, alpha_mode="BLEND", roughness=0.05, ior=1.52, transmission=0.92, dispersion=0.35),
            position=(0, -0.45, 0.45),
        )
        s.add_light(PunctualLight.point(position=(0.4, -0.8, 1.1), color=(0.3, 0.8, 1.0), intensity=3.0, range=5.0))
        cam = Camera.look_at((0.0, -2.4, 1.05), (0.0, 0.0, 0.42), fov=38.0)
        for samp in (1, 2, 4):
            with Renderer(128, 72, shadow_size=256, samples=samp, backend="metal") as r:
                self.assertEqual(r.backend, "metal")
                self.assertFalse(r._needs_frustum_preclip)
                rgb = r.render(s, cam)
                self.assertEqual(rgb.shape, (72, 128, 3))
                self.assertGreater(int(rgb.max()), 180)
                self.assertGreater(float(np.ptp(rgb)), 120.0)

    @unittest.skipUnless(sys.platform == "darwin", "macOS Metal vs CGL pixel parity requires darwin")
    def test_macos_metal_vs_cgl_pixel_parity(self):
        from ashen_core.examples import SCENES
        scene, cam = SCENES["colonnade"](0.25)
        with Renderer(120, 68, shadow_size=256, samples=1, backend="metal") as rm:
            rgb_metal = rm.render(scene, cam)
        with Renderer(120, 68, shadow_size=256, samples=1, backend="cgl") as rc:
            rgb_cgl = rc.render(scene, cam)
        mae = float(np.abs(rgb_metal.astype(np.float64) - rgb_cgl.astype(np.float64)).mean())
        self.assertLess(mae, 1.0)



    @unittest.skipUnless(sys.platform == "darwin", "macOS zero-copy IOSurface VideoToolbox requires darwin")
    def test_macos_metal_zerocopy_iosurface_videotoolbox_orientation_and_bt709(self):
        ffmpeg_exe = shutil.which("ffmpeg")
        if not ffmpeg_exe:
            self.skipTest("ffmpeg required to decode and verify zero-copy VideoToolbox output")
        from ashen_core.examples import SCENES
        with tempfile.TemporaryDirectory() as tmp:
            with Renderer(160, 96, shadow_size=256, samples=2, backend="metal") as r:
                ref_scene, ref_cam = SCENES["colonnade"](0.0)
                ref_rgb = r.render(ref_scene, ref_cam)
                for codec, ext, expected_tag in (
                    ("prores_videotoolbox", ".mov", "yuv422p10le"),
                    ("hevc_videotoolbox", ".mp4", "hvc1"),
                    ("h264_videotoolbox", ".mp4", "avc1"),
                ):
                    out_p = Path(tmp) / f"zc_{codec}{ext}"
                    render_video(r, lambda t: SCENES["colonnade"](t), out_p, count=3, fps=24, codec=codec, crf=14, overwrite=True)
                    self.assertTrue(out_p.is_file())
                    probe = subprocess.run([ffmpeg_exe, "-hide_banner", "-i", str(out_p)], stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True).stdout.lower()
                    self.assertIn("bt709", probe)
                    self.assertIn(expected_tag, probe)
                    dec_raw = subprocess.run(
                        [
                            ffmpeg_exe, "-hide_banner", "-loglevel", "error",
                            "-i", str(out_p), "-frames:v", "1",
                            "-vf", "scale=in_color_matrix=bt709:in_range=tv:out_range=pc",
                            "-f", "rawvideo", "-pix_fmt", "rgb24", "pipe:1",
                        ],
                        stdout=subprocess.PIPE, check=True,
                    ).stdout
                    dec = np.frombuffer(dec_raw, dtype=np.uint8).reshape(96, 160, 3)
                    mae = float(np.abs(dec.astype(np.float64) - ref_rgb.astype(np.float64)).mean())
                    self.assertLess(mae, 6.0, f"{codec} zero-copy IOSurface MAE too high: {mae}")


if __name__ == "__main__":
    unittest.main()

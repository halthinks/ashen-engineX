# Modified in 2026 by halthinks (ashen-engineX 0.2.0) from Ashen Core 0.1.0rc6:
# added --version, --backend, --device-index, NVIDIA EGL diagnostic hints, sequence --subframes/--mp4/--crf, and encode subcommand.
"""Console entry point for the installed renderer."""
import argparse
import json
import math
import os
from pathlib import Path
import shutil
import sys

import moderngl
import numpy as np

from . import __version__, Camera, Renderer, Sun, encode_mp4, render_sequence, save_png
from .examples import SCENES

_SOFTWARE_RENDERERS = ("llvmpipe", "softpipe", "swrast", "lavapipe", "swiftshader")
_NVIDIA_EGL_VENDOR_JSON = "/usr/share/glvnd/egl_vendor.d/10_nvidia.json"


def _nvidia_egl_hint(device: dict, backend: str, *, platform: str | None = None) -> str | None:
    plat = sys.platform if platform is None else platform
    if not plat.startswith("linux"):
        return None
    raw_renderer = str(device.get("GL_RENDERER") or device.get("renderer") or "")
    renderer_name = raw_renderer.lower()
    if not any(sw in renderer_name for sw in _SOFTWARE_RENDERERS):
        return None
    has_nvidia = bool(shutil.which("nvidia-smi") or os.path.exists("/dev/nvidia0"))
    if not has_nvidia:
        return None
    label = raw_renderer or "llvmpipe"
    if not os.path.exists(_NVIDIA_EGL_VENDOR_JSON):
        return (
            f"NVIDIA GPU detected on host, but OpenGL ({backend}) fell back to software "
            f"({label}) because {_NVIDIA_EGL_VENDOR_JSON} is missing. "
            "Run `sudo bash scripts/setup_linux.sh` to register libEGL_nvidia.so.0 with libglvnd."
        )
    return (
        f"NVIDIA GPU detected on host, but OpenGL ({backend}) selected software "
        f"({label}). Check `--backend egl --device-index 0` and container GPU mounts."
    )


def _add_gl_args(cmd):
    cmd.add_argument("--backend", default=None, choices=("auto", "default", "egl", "x11", "osmesa", "wgl", "cgl", "headless"), help="OpenGL context backend (auto, egl, x11, osmesa)")
    cmd.add_argument("--device-index", type=int, default=None, help="EGL GPU device index on Linux")


def main(argv=None):
    parser = argparse.ArgumentParser(prog="ashen")
    parser.add_argument("--version", action="version", version=f"ashen-core {__version__}")
    sub = parser.add_subparsers(dest="command", required=True)
    doc_cmd = sub.add_parser("doctor", help="compile shaders, render a lit scene and verify shadow readback")
    _add_gl_args(doc_cmd)

    for name in ("render", "sequence"):
        cmd = sub.add_parser(name)
        cmd.add_argument("scene", choices=sorted(SCENES))
        cmd.add_argument("--width", type=int, default=1280)
        cmd.add_argument("--height", type=int, default=720)
        cmd.add_argument("--output", type=Path, required=True)
        cmd.add_argument("--view", choices=("main", "alternate"), default="main")
        cmd.add_argument("--light", choices=("original", "east"), default="original")
        _add_gl_args(cmd)
        if name == "render":
            cmd.add_argument("--time", type=float, default=0)
        else:
            cmd.add_argument("--frames", type=int, required=True)
            cmd.add_argument("--fps", type=float, default=24)
            cmd.add_argument("--start", type=int, default=0)
            cmd.add_argument("--subframes", type=int, default=1, help="temporal motion-blur subframes per frame (1..128)")
            cmd.add_argument("--shutter", type=float, default=0.5, help="shutter fraction in (0, 1] when --subframes > 1")
            cmd.add_argument("--mp4", type=Path, default=None, help="optional H.264 MP4 output path via ffmpeg")
            cmd.add_argument("--crf", type=int, default=17, help="ffmpeg x264 CRF quality (lower is sharper)")

    enc_cmd = sub.add_parser("encode", help="encode an existing frame_%06d.png folder to H.264 MP4 via ffmpeg")
    enc_cmd.add_argument("--input", type=Path, required=True, help="directory containing frame_XXXXXX.png")
    enc_cmd.add_argument("--output", type=Path, required=True, help="destination .mp4 file")
    enc_cmd.add_argument("--fps", type=float, default=24)
    enc_cmd.add_argument("--start", type=int, default=0)
    enc_cmd.add_argument("--frames", type=int, default=None)
    enc_cmd.add_argument("--crf", type=int, default=17)
    enc_cmd.add_argument("--preset", default="medium", choices=("ultrafast", "superfast", "veryfast", "faster", "fast", "medium", "slow", "slower", "veryslow", "placebo"))
    enc_cmd.add_argument("--overwrite", action="store_true")

    args = parser.parse_args(argv)
    try:
        if args.command == "encode":
            dest = encode_mp4(
                args.input,
                args.output,
                fps=args.fps,
                start=args.start,
                count=args.frames,
                crf=args.crf,
                preset=args.preset,
                overwrite=args.overwrite,
            )
            print(dest)
            return 0
        if args.command == "doctor":
            with Renderer(144, 96, 512, backend=args.backend, device_index=args.device_index) as r:
                world, cam = SCENES["colonnade"]()
                rgb = r.render(world, cam)
                control = r.render(world, cam, shadows=False)
                changed = int(np.any(rgb != control, axis=2).sum())
                passed = bool(np.ptp(rgb) > 32 and changed > 8)
                report = dict(
                    device=r.device,
                    backend=r.backend,
                    platform=sys.platform,
                    width=144,
                    height=96,
                    shadow_changed_pixels=changed,
                    passed=passed,
                )
                hint = _nvidia_egl_hint(r.device, r.backend)
                if hint is not None:
                    report["hint"] = hint
                print(json.dumps(report))
                return 0 if passed else 1

        def frame(t):
            if not math.isfinite(t):
                raise ValueError("time must be finite")
            scene, camera = SCENES[args.scene](t)
            if args.light == "east":
                d = scene.sun.direction
                scene.sun = Sun((-d[0], d[1], d[2]), scene.sun.power, scene.sun.color)
            if args.view == "alternate":
                delta = np.asarray(camera.eye) - camera.target
                camera = Camera.orbit(camera.target, float(np.linalg.norm(delta)), 26, 24, camera.fov)
            return scene, camera

        if args.command == "sequence":
            if args.frames < 1 or args.start < 0 or not math.isfinite(args.fps) or args.fps <= 0:
                raise ValueError("sequence requires --frames >= 1, --start >= 0, and finite --fps > 0")
            if not (1 <= args.subframes <= 128) or not math.isfinite(args.shutter) or not (0.0 < args.shutter <= 1.0):
                raise ValueError("sequence requires --subframes in 1..128 and --shutter in (0, 1]")
            if args.mp4 is not None:
                if args.width <= 0 or args.height <= 0 or (args.width % 2) != 0 or (args.height % 2) != 0:
                    raise ValueError("sequence --mp4 requires positive even --width and --height")
                if not (0 <= args.crf <= 51):
                    raise ValueError("--crf must be between 0 and 51")

        with Renderer(args.width, args.height, backend=args.backend, device_index=args.device_index) as renderer:
            if args.command == "render":
                scene, camera = frame(args.time)
                save_png(args.output, renderer.render(scene, camera))
            else:
                render_sequence(
                    renderer,
                    frame,
                    args.output,
                    args.frames,
                    args.fps,
                    args.start,
                    subframes=args.subframes,
                    shutter=args.shutter,
                )
                if args.mp4 is not None:
                    encode_mp4(args.output, args.mp4, fps=args.fps, start=args.start, count=args.frames, crf=args.crf)
        return 0
    except (OSError, ValueError, RuntimeError, moderngl.Error) as exc:
        print(f"ashen {args.command}: {exc}", file=sys.stderr)
        return 1

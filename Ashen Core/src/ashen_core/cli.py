# Modified in 2026 by halthinks (ashen-engineX 0.2.0) from Ashen Core 0.1.0rc6:
# added --version, --backend, --device-index, sequence --mp4/--crf, and encode subcommand.
"""Console entry point for the installed renderer."""
import argparse
import json
import math
from pathlib import Path
import sys

import moderngl
import numpy as np

from . import __version__, Camera, Renderer, Sun, encode_mp4, render_sequence, save_png
from .examples import SCENES


def _add_gl_args(cmd):
    cmd.add_argument("--backend", default=None, help="OpenGL context backend (auto, egl, x11, osmesa)")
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
            cmd.add_argument("--mp4", type=Path, default=None, help="optional H.264 MP4 output path via ffmpeg")
            cmd.add_argument("--crf", type=int, default=17, help="ffmpeg x264 CRF quality (lower is sharper)")

    enc_cmd = sub.add_parser("encode", help="encode an existing frame_%06d.png folder to H.264 MP4 via ffmpeg")
    enc_cmd.add_argument("--input", type=Path, required=True, help="directory containing frame_XXXXXX.png")
    enc_cmd.add_argument("--output", type=Path, required=True, help="destination .mp4 file")
    enc_cmd.add_argument("--fps", type=float, default=24)
    enc_cmd.add_argument("--start", type=int, default=0)
    enc_cmd.add_argument("--frames", type=int, default=None)
    enc_cmd.add_argument("--crf", type=int, default=17)
    enc_cmd.add_argument("--preset", default="medium")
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
                print(json.dumps(dict(
                    device=r.device,
                    backend=r.backend,
                    platform=sys.platform,
                    width=144,
                    height=96,
                    shadow_changed_pixels=changed,
                    passed=passed,
                )))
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

        with Renderer(args.width, args.height, backend=args.backend, device_index=args.device_index) as renderer:
            if args.command == "render":
                scene, camera = frame(args.time)
                save_png(args.output, renderer.render(scene, camera))
            else:
                render_sequence(renderer, frame, args.output, args.frames, args.fps, args.start)
                if args.mp4 is not None:
                    encode_mp4(args.output, args.mp4, fps=args.fps, start=args.start, count=args.frames, crf=args.crf)
        return 0
    except (OSError, ValueError, RuntimeError, moderngl.Error) as exc:
        print(f"ashen {args.command}: {exc}", file=sys.stderr)
        return 1

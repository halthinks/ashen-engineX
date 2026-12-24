"""Studio PBR Look-Dev & Orbit Flight Example for Ashen Core (Cook-Torrance GGX + Clearcoat + Emissive + GLB/OBJ/STL).

Usage:
  # Fast 1-frame look-dev still:
  ASHEN_GL_BACKEND=egl python3 examples/pbr_studio_demo.py --out pbr_out --still

  # Load any external .glb, .obj, or .stl model:
  ASHEN_GL_BACKEND=egl python3 examples/pbr_studio_demo.py --glb path/to/model.glb --out pbr_out --still

  # Full 1080p 24fps MP4 orbit flight:
  ASHEN_GL_BACKEND=egl python3 examples/pbr_studio_demo.py --out pbr_out --flight
"""
from __future__ import annotations

import argparse
import math
from pathlib import Path
import time

from ashen_core import (
    Camera,
    Material,
    Renderer,
    Scene,
    Sun,
    box,
    cylinder,
    encode_mp4,
    load_glb,
    load_obj,
    load_stl,
    render_sequence,
    render_video,
    ring,
    save_png,
)


def build_studio_scene(glb_path: str | None = None, obj_path: str | None = None, stl_path: str | None = None) -> Scene:
    scene = Scene(
        sun=Sun(direction=(-0.62, -0.48, 0.62), power=3.2, color=(1.0, 0.86, 0.68)),
        ambient=0.40,
        fog=0.010,
        horizon=(0.04, 0.055, 0.068),
        zenith=(0.015, 0.022, 0.036),
        reflection_z=-0.06,
        pbr=True,
        exposure=1.15,
        fill_color=(0.30, 0.72, 0.95),
        fill_power=0.80,
    )

    # Reflective obsidian turntable floor
    mat_floor = Material("#090c10", roughness=0.14, metallic=0.12, grain=0.10, reflection=0.72, clearcoat=0.65)
    scene.add(box(28.0, 28.0, 0.12), mat_floor, position=(0.0, 0.0, -0.12), casts_shadow=False)

    if glb_path:
        scene.add_asset(load_glb(glb_path, center=True), position=(0.0, 0.0, 0.5))
        return scene

    if obj_path:
        mat_default = Material("#d6a856", roughness=0.22, metallic=0.92, grain=0.12)
        scene.add(load_obj(obj_path, center=True), mat_default, position=(0.0, 0.0, 0.5))
        return scene

    if stl_path:
        mat_default = Material("#c8d0d8", roughness=0.24, metallic=0.88, grain=0.10)
        scene.add(load_stl(stl_path, center=True), mat_default, position=(0.0, 0.0, 0.5))
        return scene

    # Default PBR material study: clearcoat plinth + brushed brass/copper armillary + emissive core
    mat_plinth = Material("#102926", roughness=0.24, metallic=0.08, grain=0.08, clearcoat=0.90)
    mat_brass = Material("#dfb25a", roughness=0.18, metallic=0.95, grain=0.14)
    mat_copper = Material("#c67248", roughness=0.24, metallic=0.92, grain=0.18)
    mat_obsidian = Material("#161a20", roughness=0.36, metallic=0.15, grain=0.12, clearcoat=0.45)
    mat_glow = Material("#164a58", roughness=0.15, metallic=0.0, emissive="#4ae4ff", emissive_strength=3.0)

    scene.add(cylinder(1.85, 0.16, sides=48), mat_plinth, position=(0.0, 0.0, 0.0))
    scene.add(cylinder(1.35, 0.12, sides=48), mat_obsidian, position=(0.0, 0.0, 0.16))
    scene.add(ring(1.15, 0.06, sides=48), mat_brass, position=(0.0, 0.0, 1.35), rotation=(68.0, 18.0, 0.0))
    scene.add(ring(0.88, 0.055, sides=48), mat_copper, position=(0.0, 0.0, 1.35), rotation=(-52.0, 34.0, 0.0))
    scene.add(ring(0.62, 0.045, sides=48), mat_brass, position=(0.0, 0.0, 1.35), rotation=(22.0, -72.0, 0.0))
    scene.add(cylinder(0.24, 0.24, sides=32), mat_glow, position=(0.0, 0.0, 1.23), casts_shadow=False)
    return scene


def main() -> None:
    parser = argparse.ArgumentParser(description="Ashen Core PBR Studio Look-Dev & Orbit Flight Example")
    parser.add_argument("--out", default="pbr_studio_out", help="Output directory")
    parser.add_argument("--glb", default=None, help="Optional .glb model to load")
    parser.add_argument("--obj", default=None, help="Optional .obj model to load")
    parser.add_argument("--stl", default=None, help="Optional .stl model to load")
    parser.add_argument("--width", type=int, default=1280)
    parser.add_argument("--height", type=int, default=720)
    parser.add_argument("--samples", type=int, default=4, choices=(1, 2, 4))
    parser.add_argument("--shadow-size", type=int, default=2048)
    parser.add_argument("--still", action="store_true", help="Render 1 look-dev still PNG")
    parser.add_argument("--flight", action="store_true", help="Render a full video orbit flight")
    parser.add_argument("--stream", action="store_true", help="Stream --flight frames directly to FFmpeg without intermediate PNGs")
    parser.add_argument("--codec", default="h264", choices=("h264", "h264_nvenc", "hevc", "hevc_nvenc", "prores"), help="Video codec for --flight")
    parser.add_argument("--fps", type=int, default=24)
    parser.add_argument("--seconds", type=float, default=6.0)
    args = parser.parse_args()
    if args.width <= 0 or args.height <= 0:
        parser.error("--width and --height must be positive integers")
    if args.flight and (args.width % 2 != 0 or args.height % 2 != 0):
        parser.error("--width and --height must be even for MP4 encoding (--flight)")
    if args.fps <= 0 or not math.isfinite(args.seconds) or args.seconds <= 0:
        parser.error("--fps and --seconds must be finite and positive")

    out_dir = Path(args.out)
    out_dir.mkdir(parents=True, exist_ok=True)
    scene = build_studio_scene(glb_path=args.glb, obj_path=args.obj, stl_path=args.stl)

    with Renderer(args.width, args.height, shadow_size=args.shadow_size, samples=args.samples) as renderer:
        print("Device:", renderer.device, "Backend:", renderer.backend)
        if args.still or not args.flight:
            t0 = time.perf_counter()
            cam = Camera.orbit((0.0, 0.0, 1.05), radius=5.2, azimuth=-126.0, elevation=22.0, fov=36.0)
            frame = renderer.render(scene, cam)
            still_path = out_dir / "pbr_studio_still.png"
            save_png(still_path, frame)
            print(f"Saved still -> {still_path} in {time.perf_counter() - t0:.2f}s")

        if args.flight:
            total_frames = max(1, int(round(args.fps * args.seconds)))
            frames_dir = out_dir / "frames"

            duration = max(args.seconds, 1.0 / max(args.fps, 1))

            def _frame_at(t: float) -> tuple[Scene, Camera]:
                u = min(1.0, max(0.0, t / duration))
                scene.surface_time = t
                az = -140.0 + 70.0 * u
                el = 20.0 + 10.0 * math.sin(math.pi * u)
                rad = 5.4 - 0.8 * math.sin(math.pi * u)
                cam = Camera.orbit((0.0, 0.0, 1.05), radius=rad, azimuth=az, elevation=el, fov=36.0)
                return scene, cam

            ext = ".mov" if args.codec == "prores" else ".mp4"
            vid_path = out_dir / f"pbr_studio_flight{ext}"
            if args.stream:
                render_video(renderer, _frame_at, vid_path, total_frames, fps=args.fps, codec=args.codec, crf=17, overwrite=True)
            else:
                render_sequence(renderer, _frame_at, frames_dir, total_frames, fps=args.fps)
                encode_mp4(frames_dir, vid_path, fps=args.fps, codec=args.codec, crf=17, overwrite=True)
            print(f"Saved flight -> {vid_path}")


if __name__ == "__main__":
    main()

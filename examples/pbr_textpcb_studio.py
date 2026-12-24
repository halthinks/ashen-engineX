"""Studio PBR Look-Dev & Flight Demo for Ashen Core (Cook-Torrance GGX + Clearcoat + Emissive + KiCad/GLB).

Usage:
  # Fast 1-frame look-dev still (recommended before rendering a full flight):
  ASHEN_GL_BACKEND=egl python3 examples/pbr_textpcb_studio.py --out out_pbr --still

  # Load a real KiCad PCB or GLB asset from TextPCB:
  ASHEN_GL_BACKEND=egl python3 examples/pbr_textpcb_studio.py --pcb path/to/board.kicad_pcb --out out_pbr --still

  # Full 1080p 24fps MP4 orbit flight:
  ASHEN_GL_BACKEND=egl python3 examples/pbr_textpcb_studio.py --out out_pbr --flight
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
    load_kicad_pcb,
    render_sequence,
    ring,
    save_png,
)


def build_reference_board_scene(pcb_path: str | None = None, glb_path: str | None = None) -> Scene:
    scene = Scene(
        sun=Sun(direction=(-0.62, -0.48, 0.62), power=3.2, color=(1.0, 0.84, 0.62)),
        ambient=0.42,
        fog=0.012,
        horizon=(0.035, 0.055, 0.062),
        zenith=(0.012, 0.018, 0.028),
        reflection_z=-0.06,
        pbr=True,
        exposure=1.18,
        fill_color=(0.24, 0.78, 0.96),
        fill_power=0.85,
    )

    # Mirror-like obsidian slate bench
    mat_slate = Material("#070a0d", roughness=0.14, metallic=0.12, grain=0.12, reflection=0.72, clearcoat=0.65)
    scene.add(box(28.0, 28.0, 0.12), mat_slate, position=(0.0, 0.0, -0.12), casts_shadow=False)

    if pcb_path:
        scene.add_asset(load_kicad_pcb(pcb_path), position=(0.0, 0.0, 0.06))
        return scene

    if glb_path:
        scene.add_asset(load_glb(glb_path, center=True), position=(0.0, 0.0, 0.35))
        return scene

    # Built-in high-density aerospace TextPCB board for immediate look-dev
    mat_mask = Material("#0b4b32", roughness=0.22, metallic=0.06, grain=0.06, clearcoat=0.92)
    mat_gold = Material("#e0b354", roughness=0.16, metallic=0.96, grain=0.12)
    mat_copper = Material("#c97344", roughness=0.22, metallic=0.94, grain=0.18)
    mat_silicon = Material("#14181d", roughness=0.42, metallic=0.10, grain=0.16, clearcoat=0.18)
    mat_ceramic = Material("#7e6148", roughness=0.35, metallic=0.05, grain=0.10)
    mat_silver = Material("#cfd6dc", roughness=0.18, metallic=0.95, grain=0.08)
    mat_cyan_glow = Material("#124854", roughness=0.15, metallic=0.0, emissive="#3ee7ff", emissive_strength=3.4)

    # Multilayer FR4 board
    scene.add(box(4.8, 3.2, 0.10), mat_mask, position=(0.0, 0.0, 0.05))
    # Gold edge perimeter bus & corner mounting fiducials
    for sx in (-2.22, 2.22):
        for sy in (-1.42, 1.42):
            scene.add(ring(0.14, 0.04, sides=28), mat_gold, position=(sx, sy, 0.155))

    # Central BGA SoC + brushed copper heat spreader
    scene.add(box(1.15, 1.15, 0.11), mat_silicon, position=(-0.45, 0.05, 0.15))
    scene.add(box(0.86, 0.86, 0.03), mat_copper, position=(-0.45, 0.05, 0.26))
    # Milled copper RF shield & heatsink fin block
    scene.add(box(1.10, 1.25, 0.18), mat_copper, position=(1.15, 0.12, 0.15))
    for i in range(-4, 5):
        scene.add(box(0.055, 1.18, 0.24), mat_copper, position=(1.15 + i * 0.11, 0.12, 0.33))

    # Gold serpentine differential pairs & fanout traces
    for lane in range(6):
        y = -0.95 + lane * 0.14
        scene.add(box(1.9, 0.028, 0.014), mat_gold, position=(-0.95, y, 0.151))
    for k in range(8):
        x = -1.65 + k * 0.16
        scene.add(box(0.035, 0.42, 0.014), mat_gold, position=(x, 0.92, 0.151))
        scene.add(cylinder(0.035, 0.115, sides=16), mat_gold, position=(x, 1.16, 0.15))

    # Gold SMA coaxial connectors along the front-left edge
    for idx in range(3):
        sy = -0.75 + idx * 0.72
        scene.add(box(0.28, 0.26, 0.24), mat_gold, position=(-2.35, sy, 0.15))
        scene.add(
            cylinder(0.11, 0.34, sides=24),
            mat_gold,
            position=(-2.62, sy, 0.27),
            rotation=(0.0, 90.0, 0.0),
        )

    # Decoupling SMD capacitors & crystal oscillator
    for idx in range(7):
        x = -1.15 + idx * 0.22
        scene.add(box(0.10, 0.06, 0.055), mat_ceramic, position=(x, -0.68, 0.151))
        scene.add(box(0.025, 0.062, 0.058), mat_silver, position=(x - 0.05, -0.68, 0.151))
        scene.add(box(0.025, 0.062, 0.058), mat_silver, position=(x + 0.05, -0.68, 0.151))

    # Subtle cyan optical metrology laser line sweeping across the board
    scene.add(box(4.78, 0.022, 0.016), mat_cyan_glow, position=(0.0, 0.08, 0.165), casts_shadow=False)
    return scene


def main() -> None:
    parser = argparse.ArgumentParser(description="Ashen Core PBR Studio Look-Dev & Flight Demo")
    parser.add_argument("--out", default="pbr_studio_out", help="Output directory")
    parser.add_argument("--pcb", default=None, help="Optional .kicad_pcb file to load")
    parser.add_argument("--glb", default=None, help="Optional .glb file to load")
    parser.add_argument("--width", type=int, default=1280)
    parser.add_argument("--height", type=int, default=720)
    parser.add_argument("--samples", type=int, default=4, choices=(1, 2, 4))
    parser.add_argument("--shadow-size", type=int, default=2048)
    parser.add_argument("--still", action="store_true", help="Render 1 hero look-dev still PNG")
    parser.add_argument("--flight", action="store_true", help="Render a full MP4 orbit flight")
    parser.add_argument("--fps", type=int, default=24)
    parser.add_argument("--seconds", type=float, default=6.0)
    args = parser.parse_args()

    out_dir = Path(args.out)
    out_dir.mkdir(parents=True, exist_ok=True)
    scene = build_reference_board_scene(pcb_path=args.pcb, glb_path=args.glb)

    with Renderer(args.width, args.height, shadow_size=args.shadow_size, samples=args.samples) as renderer:
        print("Device:", renderer.device, "Backend:", renderer.backend)
        if args.still or not args.flight:
            t0 = time.perf_counter()
            cam = Camera.orbit((0.0, 0.0, 0.12), radius=5.6, azimuth=-128.0, elevation=26.0, fov=36.0)
            frame = renderer.render(scene, cam)
            still_path = out_dir / "pbr_hero_still.png"
            save_png(still_path, frame)
            print(f"Saved still -> {still_path} in {time.perf_counter() - t0:.2f}s")

        if args.flight:
            total_frames = max(1, int(round(args.fps * args.seconds)))
            frames_dir = out_dir / "frames"

            def _camera_at(i: int) -> Camera:
                u = i / max(1, total_frames - 1)
                scene.surface_time = u * args.seconds
                az = -142.0 + 58.0 * u
                el = 22.0 + 10.0 * math.sin(math.pi * u)
                rad = 5.9 - 1.1 * math.sin(math.pi * u)
                return Camera.orbit((0.0, 0.0, 0.12), radius=rad, azimuth=az, elevation=el, fov=36.0)

            render_sequence(renderer, scene, (_camera_at(i) for i in range(total_frames)), frames_dir)
            mp4_path = out_dir / "pbr_studio_flight.mp4"
            encode_mp4(frames_dir, mp4_path, fps=args.fps, crf=17)
            print(f"Saved flight -> {mp4_path}")


if __name__ == "__main__":
    main()

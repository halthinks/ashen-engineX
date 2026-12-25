#!/usr/bin/env python3
"""Textured glTF 2.0 (.glb) -> 3-Point PBR Studio -> Zero-PNG 10-bit ProRes 422 (.mov) Streaming Example.

Loads any external `.glb` asset (or builds a self-contained multi-material binary `.glb` showcasing
embedded `baseColorTexture`, `metallicRoughnessTexture`, cotangent `normalTexture`, `occlusionTexture`,
`emissiveTexture`, `alphaMode: "MASK"` cutout shadow lattice, and `alphaMode: "BLEND"` clearcoat glass)
and streams rendered frames with camera `roll` banking and linear-light `subframes` motion blur directly
into a BT.709 10-bit 4:2:2 Apple ProRes 422 `.mov` (or H.264/HEVC `.mp4`) via `render_video()`.

Usage:
  # Self-contained textured GLB -> 10-bit ProRes 422 (.mov) + look-dev PNG still:
  ASHEN_GL_BACKEND=egl python3 examples/glb_prores_studio.py --out studio_prores_out --still

  # Bring your own .glb asset with 8x linear-light motion blur and camera banking:
  ASHEN_GL_BACKEND=egl python3 examples/glb_prores_studio.py --glb model.glb --subframes 8 --roll 10 --out studio_prores_out
"""
from __future__ import annotations

import argparse
import io
import json
import math
from pathlib import Path
import struct
import time

import numpy as np
from PIL import Image

from ashen_core import (
    Camera,
    Material,
    Renderer,
    Scene,
    Sun,
    box,
    cylinder,
    load_environment,
    load_glb,
    render_video,
    save_png,
)



def write_demo_studio_hdr(dest: Path, width: int = 256, height: int = 128) -> Path:
    """Write a Radiance RGBE (.hdr) equirectangular 3-point softbox HDR studio map."""
    v = (np.arange(height, dtype=np.float32) + 0.5) / height
    u = (np.arange(width, dtype=np.float32) + 0.5) / width
    theta = v[:, None] * math.pi
    phi = (u[None, :] - 0.5) * (2.0 * math.pi)
    dx = np.sin(theta) * np.cos(phi)
    dy = np.sin(theta) * np.sin(phi)
    dz = np.broadcast_to(np.cos(theta), (height, width))

    # Subtle dark studio cyclorama gradient + warm key softbox + cool cyan rim softbox
    sky_t = np.clip(0.5 + 0.5 * dz, 0.0, 1.0)
    rgb = np.stack((0.03 + 0.05 * sky_t, 0.04 + 0.07 * sky_t, 0.06 + 0.10 * sky_t), axis=-1)
    key_dot = np.maximum(-0.55 * dx - 0.50 * dy + 0.67 * dz, 0.0)
    rim_dot = np.maximum(0.62 * dx + 0.52 * dy + 0.58 * dz, 0.0)
    top_dot = np.maximum(dz, 0.0)
    rgb += (key_dot[:, :, None] ** 18.0) * np.array([7.5, 5.8, 4.0], dtype=np.float32)
    rgb += (rim_dot[:, :, None] ** 14.0) * np.array([0.8, 2.8, 5.2], dtype=np.float32)
    rgb += (top_dot[:, :, None] ** 24.0) * np.array([2.2, 2.5, 3.0], dtype=np.float32)

    max_c = np.max(rgb, axis=-1)
    mant, exp = np.frexp(np.where(max_c > 1e-32, max_c, 1.0))
    scale = np.where(max_c > 1e-32, mant * 256.0 / np.where(max_c > 1e-32, max_c, 1.0), 0.0)
    rgbe = np.zeros((height, width, 4), dtype=np.uint8)
    rgbe[:, :, :3] = np.clip(rgb * scale[:, :, None], 0, 255).astype(np.uint8)
    rgbe[:, :, 3] = np.where(max_c > 1e-32, np.clip(exp + 128, 1, 255), 0).astype(np.uint8)

    header = f"#?RADIANCE\nFORMAT=32-bit_rle_rgbe\n\n-Y {height} +X {width}\n".encode("ascii")
    dest.parent.mkdir(parents=True, exist_ok=True)
    dest.write_bytes(header + rgbe.tobytes())
    return dest


def _png_bytes(arr: np.ndarray, mode: str) -> bytes:
    buf = io.BytesIO()
    Image.fromarray(arr, mode).save(buf, format="PNG")
    return buf.getvalue()


def _uv_cylinder_gl_y_up(radius: float, y0: float, y1: float, segs: int = 48) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    positions = []
    normals = []
    uvs = []
    indices = []
    for i in range(segs + 1):
        u = i / segs
        ang = 2.0 * math.pi * u
        ca, sa = math.cos(ang), math.sin(ang)
        positions.append((radius * ca, y0, radius * sa))
        normals.append((ca, 0.0, sa))
        uvs.append((u, 1.0))
        positions.append((radius * ca, y1, radius * sa))
        normals.append((ca, 0.0, sa))
        uvs.append((u, 0.0))
    for i in range(segs):
        b = 2 * i
        indices.extend((b, b + 2, b + 3, b, b + 3, b + 1))
    return (
        np.asarray(positions, dtype=np.float32),
        np.asarray(normals, dtype=np.float32),
        np.asarray(uvs, dtype=np.float32),
        np.asarray(indices, dtype=np.uint16),
    )


def _uv_sphere_dome_gl_y_up(radius: float, y_base: float, rings: int = 20, segs: int = 48) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    positions = []
    normals = []
    uvs = []
    indices = []
    for r in range(rings + 1):
        v = r / rings
        phi = (math.pi * 0.52) * (1.0 - v)
        cp, sp = math.cos(phi), math.sin(phi)
        for s in range(segs + 1):
            u = s / segs
            theta = 2.0 * math.pi * u
            ct, st = math.cos(theta), math.sin(theta)
            nx, ny, nz = cp * ct, sp, cp * st
            positions.append((radius * nx, y_base + radius * ny, radius * nz))
            normals.append((nx, ny, nz))
            uvs.append((u, v))
    stride = segs + 1
    for r in range(rings):
        for s in range(segs):
            a = r * stride + s
            b = a + 1
            c = a + stride
            d = c + 1
            indices.extend((a, b, d, a, d, c))
    return (
        np.asarray(positions, dtype=np.float32),
        np.asarray(normals, dtype=np.float32),
        np.asarray(uvs, dtype=np.float32),
        np.asarray(indices, dtype=np.uint16),
    )


def write_demo_textured_glb(dest: Path) -> Path:
    """Generate a self-contained glTF 2.0 (.glb) showcasing PBR, normal, AO, emissive, MASK, and BLEND."""
    tex_size = 128
    yy, xx = np.mgrid[0:tex_size, 0:tex_size].astype(np.float32) / tex_size

    # 1) Brushed bronze/gold baseColor + metallicRoughness + cotangent normal + cavity occlusion textures
    stripes = 0.5 + 0.5 * np.sin(xx * 2.0 * math.pi * 12.0)
    base_rgb = np.zeros((tex_size, tex_size, 3), dtype=np.uint8)
    base_rgb[:, :, 0] = np.clip(185 + 52 * stripes, 0, 255).astype(np.uint8)
    base_rgb[:, :, 1] = np.clip(132 + 44 * stripes, 0, 255).astype(np.uint8)
    base_rgb[:, :, 2] = np.clip(58 + 26 * stripes, 0, 255).astype(np.uint8)

    mr_rgb = np.zeros((tex_size, tex_size, 3), dtype=np.uint8)
    mr_rgb[:, :, 1] = np.clip(42 + 70 * (1.0 - stripes), 0, 255).astype(np.uint8)  # G = roughness
    mr_rgb[:, :, 2] = 242                                                          # B = metallic

    nx = 0.42 * np.cos(xx * 2.0 * math.pi * 12.0)
    ny = 0.18 * np.sin(yy * 2.0 * math.pi * 6.0)
    nz = np.sqrt(np.maximum(1.0 - nx * nx - ny * ny, 0.05))
    norm_rgb = np.stack(((nx * 0.5 + 0.5) * 255.0, (ny * 0.5 + 0.5) * 255.0, (nz * 0.5 + 0.5) * 255.0), axis=-1).astype(np.uint8)

    cavity = np.clip(0.32 + 0.68 * np.sin(yy * math.pi) * (0.45 + 0.55 * stripes), 0.15, 1.0)
    ao_rgb = np.repeat((cavity * 255.0).astype(np.uint8)[:, :, None], 3, axis=2)

    # 2) Perforated precision brass collar texture (alphaMode="MASK")
    cell_u = np.abs(((xx * 16.0) % 1.0) - 0.5)
    cell_v = np.abs(((yy * 4.0) % 1.0) - 0.5)
    hole = (cell_u < 0.27) & (cell_v < 0.28)
    mask_rgba = np.zeros((tex_size, tex_size, 4), dtype=np.uint8)
    mask_rgba[:, :, 0] = 232
    mask_rgba[:, :, 1] = 186
    mask_rgba[:, :, 2] = 94
    mask_rgba[:, :, 3] = np.where(hole, 0, 255).astype(np.uint8)

    # 3) Emissive telemetry scale band
    tick = (np.abs(((xx * 32.0) % 1.0) - 0.5) < 0.14) & (np.abs(yy - 0.5) < 0.34)
    emis_rgb = np.zeros((64, 128, 3), dtype=np.uint8)
    emis_rgb[tick[::2, :]] = [58, 232, 255]

    pngs = [
        _png_bytes(base_rgb, "RGB"),
        _png_bytes(mr_rgb, "RGB"),
        _png_bytes(norm_rgb, "RGB"),
        _png_bytes(ao_rgb, "RGB"),
        _png_bytes(mask_rgba, "RGBA"),
        _png_bytes(emis_rgb, "RGB"),
    ]

    geoms = [
        _uv_cylinder_gl_y_up(0.72, 0.05, 0.92, segs=56),   # Fluted bronze core (AO + normal + MR)
        _uv_cylinder_gl_y_up(1.06, 0.22, 0.84, segs=56),   # Perforated MASK lattice sleeve
        _uv_cylinder_gl_y_up(0.75, 0.44, 0.58, segs=56),   # Emissive cyan telemetry band
        _uv_sphere_dome_gl_y_up(1.22, 0.06, rings=20, segs=56),  # Clearcoat BLEND sapphire canopy
    ]

    bvs = []
    accessors = []
    pieces = []
    cursor = 0

    def _push_bytes(raw: bytes) -> int:
        nonlocal cursor
        bv_idx = len(bvs)
        bvs.append({"buffer": 0, "byteOffset": cursor, "byteLength": len(raw)})
        pad = (4 - len(raw) % 4) % 4
        pieces.append(raw + (b"\x00" * pad))
        cursor += len(raw) + pad
        return bv_idx

    meshes_json = []
    for mat_idx, (pos, nrm, uv, idx) in enumerate(geoms):
        uv1 = np.clip(uv, 0.0, 1.0).astype(np.float32)
        bv_p = _push_bytes(pos.tobytes())
        bv_n = _push_bytes(nrm.tobytes())
        bv_u = _push_bytes(uv.tobytes())
        bv_u1 = _push_bytes(uv1.tobytes())
        bv_i = _push_bytes(idx.tobytes())
        acc_base = len(accessors)
        accessors.extend([
            {"bufferView": bv_p, "componentType": 5126, "count": len(pos), "type": "VEC3"},
            {"bufferView": bv_n, "componentType": 5126, "count": len(nrm), "type": "VEC3"},
            {"bufferView": bv_u, "componentType": 5126, "count": len(uv), "type": "VEC2"},
            {"bufferView": bv_u1, "componentType": 5126, "count": len(uv1), "type": "VEC2"},
            {"bufferView": bv_i, "componentType": 5123, "count": len(idx), "type": "SCALAR"},
        ])
        meshes_json.append({
            "primitives": [{
                "attributes": {"POSITION": acc_base, "NORMAL": acc_base + 1, "TEXCOORD_0": acc_base + 2, "TEXCOORD_1": acc_base + 3},
                "indices": acc_base + 4,
                "material": mat_idx,
            }]
        })

    images_json = []
    textures_json = []
    for ti, png_data in enumerate(pngs):
        bv_img = _push_bytes(png_data)
        images_json.append({"bufferView": bv_img, "mimeType": "image/png"})
        textures_json.append({"source": ti})

    bin_blob = b"".join(pieces)
    gltf = {
        "asset": {"version": "2.0", "generator": "ashen-engineX glb_prores_studio"},
        "extensionsUsed": [
            "KHR_texture_transform",
            "KHR_materials_clearcoat",
            "KHR_materials_emissive_strength",
            "KHR_lights_punctual",
        ],
        "extensions": {
            "KHR_lights_punctual": {
                "lights": [
                    {
                        "name": "WarmCrownSpot",
                        "type": "spot",
                        "color": [1.0, 0.86, 0.68],
                        "intensity": 14.0,
                        "range": 9.0,
                        "spot": {"innerConeAngle": 0.18, "outerConeAngle": 0.72},
                    },
                    {
                        "name": "CyanRimPoint",
                        "type": "point",
                        "color": [0.22, 0.82, 1.0],
                        "intensity": 6.5,
                        "range": 7.5,
                    },
                ]
            }
        },
        "scene": 0,
        "scenes": [{"nodes": [0, 1, 2, 3, 4, 5]}],
        "nodes": [
            {"mesh": 0},
            {"mesh": 1},
            {"mesh": 2},
            {"mesh": 3},
            {
                "translation": [0.0, 3.1, 0.0],
                "rotation": [-0.70710678, 0.0, 0.0, 0.70710678],
                "extensions": {"KHR_lights_punctual": {"light": 0}},
            },
            {
                "translation": [1.85, 1.35, -1.65],
                "extensions": {"KHR_lights_punctual": {"light": 1}},
            },
        ],
        "meshes": meshes_json,
        "images": images_json,
        "textures": textures_json,
        "materials": [
            {
                "name": "FlutedBronzeCore",
                "pbrMetallicRoughness": {
                    "baseColorTexture": {"index": 0, "extensions": {"KHR_texture_transform": {"scale": [2.0, 1.0], "offset": [0.125, 0.0]}}},
                    "metallicRoughnessTexture": {"index": 1},
                },
                "normalTexture": {"index": 2, "scale": 1.0, "extensions": {"KHR_texture_transform": {"scale": [2.0, 1.0], "offset": [0.125, 0.0]}}},
                "occlusionTexture": {"index": 3, "texCoord": 1, "strength": 0.95},
                "alphaMode": "OPAQUE",
            },
            {
                "name": "PerforatedLatticeMask",
                "pbrMetallicRoughness": {
                    "baseColorTexture": {"index": 4},
                    "metallicFactor": 0.92,
                    "roughnessFactor": 0.24,
                },
                "alphaMode": "MASK",
                "alphaCutoff": 0.5,
            },
            {
                "name": "TelemetryEmissiveBand",
                "pbrMetallicRoughness": {
                    "baseColorFactor": [0.06, 0.14, 0.18, 1.0],
                    "metallicFactor": 0.2,
                    "roughnessFactor": 0.3,
                },
                "emissiveTexture": {"index": 5},
                "emissiveFactor": [0.35, 0.78, 1.0],
                "extensions": {"KHR_materials_emissive_strength": {"emissiveStrength": 2.8}},
                "alphaMode": "OPAQUE",
            },
            {
                "name": "SapphireClearcoatCanopy",
                "pbrMetallicRoughness": {
                    "baseColorFactor": [0.52, 0.80, 1.0, 0.28],
                    "metallicFactor": 0.0,
                    "roughnessFactor": 0.08,
                },
                "extensions": {"KHR_materials_clearcoat": {"clearcoatFactor": 0.95, "clearcoatRoughnessFactor": 0.05}},
                "alphaMode": "BLEND",
            },
        ],
        "bufferViews": bvs,
        "accessors": accessors,
        "buffers": [{"byteLength": len(bin_blob)}],
    }

    jb = json.dumps(gltf).encode("utf-8")
    jb += b" " * ((4 - len(jb) % 4) % 4)
    dest.parent.mkdir(parents=True, exist_ok=True)
    dest.write_bytes(
        struct.pack("<4sII", b"glTF", 2, 12 + 8 + len(jb) + 8 + len(bin_blob))
        + struct.pack("<II", len(jb), 0x4E4F534A) + jb
        + struct.pack("<II", len(bin_blob), 0x004E4942) + bin_blob
    )
    return dest


def build_scene_from_glb(glb_path: Path, env_path: Path | None = None, *, env_intensity: float = 1.0, env_rotation: float = 0.0, env_background: bool = True) -> tuple[Scene, list]:
    parts = load_glb(glb_path, scale=1.0, center=False, y_up_to_z_up=True)
    env_map = load_environment(env_path) if env_path is not None else None
    scene = Scene(
        sun=Sun(direction=(-0.58, -0.50, 0.64), power=3.4, color=(1.0, 0.88, 0.72)),
        ambient=0.44,
        fog=0.008,
        horizon=(0.045, 0.060, 0.078),
        zenith=(0.015, 0.024, 0.040),
        reflection_z=0.0,
        pbr=True,
        exposure=1.18,
        fill_color=(0.28, 0.68, 0.96),
        fill_power=0.85,
        env_map=env_map,
        env_intensity=env_intensity,
        env_rotation=env_rotation,
        env_background=env_background,
    )
    floor_mat = Material("#0b0f14", roughness=0.14, metallic=0.12, grain=0.08, reflection=0.68, clearcoat=0.65)
    plinth_mat = Material("#141a22", roughness=0.28, metallic=0.35, grain=0.10, clearcoat=0.55)
    scene.add(box(26.0, 26.0, 0.12), floor_mat, position=(0.0, 0.0, -0.12), casts_shadow=False)
    scene.add(cylinder(1.55, 0.08, sides=64), plinth_mat, position=(0.0, 0.0, 0.0))
    instances = scene.add_asset(parts, position=(0.0, 0.0, 0.08))
    return scene, instances


def main() -> None:
    ap = argparse.ArgumentParser(description="Stream a textured glTF 2.0 (.glb) PBR studio shot directly to 10-bit ProRes 422 (.mov)")
    ap.add_argument("--glb", type=Path, default=None, help="Path to input .glb (generates a demo multi-texture .glb if omitted)")
    ap.add_argument("--env", type=Path, default=None, help="Optional .hdr or .exr equirectangular environment map (generates a studio .hdr dome if omitted)")
    ap.add_argument("--env-intensity", type=float, default=1.0, help="HDR environment radiance multiplier")
    ap.add_argument("--env-rotation", type=float, default=0.0, help="HDR environment azimuth rotation in degrees")
    ap.add_argument("--no-env-background", action="store_true", help="Light PBR surfaces with HDR IBL while keeping procedural sky background")
    ap.add_argument("--out", type=Path, default=Path("studio_prores_out"), help="Output directory")
    ap.add_argument("--codec", default="prores", choices=("prores", "hevc", "hevc_nvenc", "h264", "h264_nvenc"))
    ap.add_argument("--width", type=int, default=1920)
    ap.add_argument("--height", type=int, default=1080)
    ap.add_argument("--fps", type=int, default=24)
    ap.add_argument("--seconds", type=float, default=4.0)
    ap.add_argument("--subframes", type=int, default=4, help="Linear-light temporal motion-blur subframes (1..128)")
    ap.add_argument("--shutter", type=float, default=0.5, help="Shutter fraction in (0, 1]")
    ap.add_argument("--roll", type=float, default=8.0, help="Peak camera banking roll angle in degrees")
    ap.add_argument("--samples", type=int, default=4, choices=(1, 2, 4))
    ap.add_argument("--shadow-size", type=int, default=2048)
    ap.add_argument("--still", action="store_true", help="Also save a single look-dev keyframe PNG")
    args = ap.parse_args()

    if args.width <= 0 or args.height <= 0 or (args.width % 2) != 0 or (args.codec != "prores" and (args.height % 2) != 0):
        ap.error("--width (and --height for YUV420 codecs) must be positive and even")
    if args.fps <= 0 or not math.isfinite(args.seconds) or args.seconds <= 0:
        ap.error("--fps and --seconds must be finite and positive")

    args.out.mkdir(parents=True, exist_ok=True)
    glb_path = args.glb if args.glb is not None else write_demo_textured_glb(args.out / "studio_chronometer.glb")
    env_path = args.env if args.env is not None else write_demo_studio_hdr(args.out / "studio_dome.hdr")
    scene, _ = build_scene_from_glb(
        glb_path,
        env_path,
        env_intensity=args.env_intensity,
        env_rotation=args.env_rotation,
        env_background=not args.no_env_background,
    )

    total_frames = max(1, int(round(args.fps * args.seconds)))
    duration = max(args.seconds, 1.0 / args.fps)
    ext = ".mov" if args.codec == "prores" else ".mp4"
    video_path = args.out / f"glb_studio_master{ext}"

    with Renderer(args.width, args.height, shadow_size=args.shadow_size, samples=args.samples) as renderer:
        print(f"Device: {renderer.device['GL_RENDERER']} | Backend: {renderer.backend} | Asset: {glb_path.name}")
        if args.still:
            cam0 = Camera.orbit((0.0, 0.0, 0.62), radius=4.1, azimuth=-128.0, elevation=21.0, fov=35.0, roll=args.roll * 0.4)
            still_png = args.out / "glb_studio_still.png"
            save_png(still_png, renderer.render(scene, cam0))
            print(f"Saved still -> {still_png}")

        def frame_at(t: float) -> tuple[Scene, Camera]:
            u = min(1.0, max(0.0, t / duration))
            scene.surface_time = t
            az = -145.0 + 110.0 * u
            el = 18.0 + 11.0 * math.sin(math.pi * u)
            rad = 4.35 - 0.65 * math.sin(math.pi * u)
            bank = args.roll * math.sin(2.0 * math.pi * u)
            cam = Camera.orbit((0.0, 0.0, 0.62), radius=rad, azimuth=az, elevation=el, fov=35.0, roll=bank)
            return scene, cam

        t0 = time.perf_counter()
        render_video(
            renderer,
            frame_at,
            video_path,
            total_frames,
            fps=args.fps,
            subframes=args.subframes,
            shutter=args.shutter,
            codec=args.codec,
            crf=16,
            overwrite=True,
        )
        dt = max(time.perf_counter() - t0, 1e-6)
        size_mib = video_path.stat().st_size / (1024 * 1024)
        print(f"Streamed {total_frames} frames ({args.codec}) -> {video_path} ({size_mib:.2f} MiB) in {dt:.2f}s ({total_frames / dt:.2f} fps)")


if __name__ == "__main__":
    main()

#!/usr/bin/env python3
"""Render a 4K UHD (3840x2160) 10-bit Apple ProRes 422 & BT.709 H.264 showcase clip
demonstrating Khronos glTF 2.0 KHR_materials_emissive_strength (>1.0 linear HDR radiance)
coupled with Ashen Engine X v0.2.9's RGBA16F 5-mip Jimenez dual-filter HDR bloom pipeline:
  - Warm tungsten vacuum-tube helix (emissiveStrength=18.0) blooming through a dispersive
    borosilicate glass dome (KHR_materials_transmission + KHR_materials_dispersion),
  - Textured cyan-cerulean laser ring resonator (emissiveStrength=22.0 + KHR_texture_transform),
  - Brushed anisotropic titanium optical bench (KHR_materials_anisotropy) & clearcoat pedestals,
  - SDR (0.8x) vs HDR (6.0x, 18.0x) emissive calibration strip verifying soft-knee isolation.
"""
from __future__ import annotations

import argparse
import io
import json
import math
from pathlib import Path
import struct
import tempfile

import numpy as np
from PIL import Image

from ashen_core import (
    Camera,
    EnvironmentMap,
    Material,
    PunctualLight,
    Renderer,
    Scene,
    Sun,
    box,
    cylinder,
    load_glb,
    render_video,
    ring,
    save_png,
)


def _build_dark_observatory_hdr(width: int = 512, height: int = 256) -> EnvironmentMap:
    """Synthesize a low-key optical laboratory HDR environment map."""
    v = (np.arange(height, dtype=np.float32) + 0.5) / height
    u = (np.arange(width, dtype=np.float32) + 0.5) / width
    theta = v[:, None] * math.pi
    phi = (u[None, :] - 0.5) * (2.0 * math.pi)
    dx = np.sin(theta) * np.cos(phi)
    dy = np.sin(theta) * np.sin(phi)
    dz = np.broadcast_to(np.cos(theta), (height, width))

    sky = np.zeros((height, width, 3), dtype=np.float32)
    up = np.clip(dz, 0.0, 1.0)
    sky[:, :, 0] = 0.008 + 0.018 * up
    sky[:, :, 1] = 0.011 + 0.026 * up
    sky[:, :, 2] = 0.018 + 0.048 * up

    overhead = np.maximum(-0.15 * dx + 0.25 * dy + 0.95 * dz, 0.0) ** 32.0
    sky[:, :, 0] += 6.0 * overhead
    sky[:, :, 1] += 7.5 * overhead
    sky[:, :, 2] += 10.5 * overhead

    rim = np.maximum(0.65 * dx + 0.55 * dy + 0.52 * dz, 0.0) ** 28.0
    sky[:, :, 0] += 4.5 * rim
    sky[:, :, 1] += 8.0 * rim
    sky[:, :, 2] += 13.0 * rim
    return EnvironmentMap.from_array(sky)


def _png_bytes(arr: np.ndarray) -> bytes:
    buf = io.BytesIO()
    mode = "RGBA" if (arr.ndim == 3 and arr.shape[2] == 4) else "RGB"
    Image.fromarray(arr, mode=mode).save(buf, format="PNG")
    return buf.getvalue()


def _mesh_to_uv_bytes(mesh) -> tuple[bytes, bytes, bytes, int]:
    pos = np.ascontiguousarray(mesh.positions, dtype="<f4")
    nrm = np.ascontiguousarray(mesh.normals, dtype="<f4")
    p = pos
    u = np.arctan2(p[:, 1], p[:, 0]) / (2.0 * math.pi) + 0.5
    z_min = float(p[:, 2].min())
    z_span = max(float(p[:, 2].max() - z_min), 1e-4)
    v = (p[:, 2] - z_min) / z_span
    uv = np.ascontiguousarray(np.column_stack((u, v)), dtype="<f4")
    return pos.tobytes(), nrm.tobytes(), uv.tobytes(), int(len(pos))


def _write_emissive_bloom_glb(path: Path) -> Path:
    """Write a binary .glb exercising KHR_materials_emissive_strength + refractive glass + anisotropy."""
    # Emissive pulse stripe texture (64x64 sRGB)
    uu = np.linspace(0.0, 1.0, 64, endpoint=False, dtype=np.float32)[None, :]
    vv = np.linspace(0.0, 1.0, 64, endpoint=False, dtype=np.float32)[:, None]
    stripes = 0.45 + 0.55 * (0.5 + 0.5 * np.cos(2.0 * math.pi * (4.0 * uu + vv))) ** 3.0
    em_tex = np.zeros((64, 64, 3), dtype=np.uint8)
    em_tex[:, :, 0] = np.clip(stripes * 110.0, 0, 255).astype(np.uint8)
    em_tex[:, :, 1] = np.clip(stripes * 225.0, 0, 255).astype(np.uint8)
    em_tex[:, :, 2] = np.clip(stripes * 255.0, 0, 255).astype(np.uint8)
    em_png = _png_bytes(em_tex)

    filament_mesh = ring(0.32, 0.055, segments=64, sides=16)
    resonator_mesh = ring(0.58, 0.065, segments=80, sides=18)
    dome_mesh = cylinder(0.52, 1.18, sides=48)
    pedestal_mesh = cylinder(0.68, 0.16, sides=48)

    chunks = bytearray()
    views = []
    accessors = []

    def add_bytes(raw: bytes, target: int | None = None) -> int:
        while len(chunks) % 4 != 0:
            chunks.append(0)
        off = len(chunks)
        chunks.extend(raw)
        v = {"buffer": 0, "byteOffset": off, "byteLength": len(raw)}
        if target is not None:
            v["target"] = target
        views.append(v)
        return len(views) - 1

    def add_mesh_prims(m, mat_idx: int) -> int:
        pb, nb, uvb, cnt = _mesh_to_uv_bytes(m)
        pos_arr = np.frombuffer(pb, dtype="<f4").reshape(-1, 3)
        pv = add_bytes(pb, 34962)
        nv = add_bytes(nb, 34962)
        uv_v = add_bytes(uvb, 34962)
        pa = len(accessors)
        accessors.append({
            "bufferView": pv, "componentType": 5126, "count": cnt, "type": "VEC3",
            "min": pos_arr.min(axis=0).tolist(), "max": pos_arr.max(axis=0).tolist(),
        })
        na = len(accessors)
        accessors.append({"bufferView": nv, "componentType": 5126, "count": cnt, "type": "VEC3"})
        ua = len(accessors)
        accessors.append({"bufferView": uv_v, "componentType": 5126, "count": cnt, "type": "VEC2"})
        return {"primitives": [{"attributes": {"POSITION": pa, "NORMAL": na, "TEXCOORD_0": ua}, "material": mat_idx}]}

    m_filament = add_mesh_prims(filament_mesh, 0)
    m_resonator = add_mesh_prims(resonator_mesh, 1)
    m_dome = add_mesh_prims(dome_mesh, 2)
    m_pedestal = add_mesh_prims(pedestal_mesh, 3)
    img_view = add_bytes(em_png)

    gltf = {
        "asset": {"version": "2.0", "generator": "ashen-engineX-v0.2.9-emissive-hdr-bloom"},
        "extensionsUsed": [
            "KHR_materials_emissive_strength",
            "KHR_materials_transmission",
            "KHR_materials_ior",
            "KHR_materials_dispersion",
            "KHR_materials_volume",
            "KHR_materials_anisotropy",
            "KHR_materials_clearcoat",
            "KHR_texture_transform",
            "KHR_lights_punctual",
        ],
        "extensionsRequired": [
            "KHR_materials_emissive_strength",
            "KHR_materials_transmission",
            "KHR_materials_ior",
            "KHR_materials_dispersion",
        ],
        "scene": 0,
        "scenes": [{"nodes": [0, 1, 2, 3, 4, 5]}],
        "nodes": [
            {"name": "TungstenFilament", "mesh": 0, "translation": [-0.85, 0.0, 0.74], "rotation": [0.55, 0.0, 0.0, 0.8351646]},
            {"name": "BorosilicateEnvelope", "mesh": 2, "translation": [-0.85, 0.0, 0.16]},
            {"name": "FilamentPedestal", "mesh": 3, "translation": [-0.85, 0.0, 0.0]},
            {"name": "CyanLaserResonator", "mesh": 1, "translation": [0.88, 0.0, 0.76], "rotation": [0.48, 0.18, 0.0, 0.8586035]},
            {"name": "ResonatorPedestal", "mesh": 3, "translation": [0.88, 0.0, 0.0]},
            {
                "name": "OverheadKeyLight",
                "translation": [0.0, -1.8, 2.8],
                "extensions": {"KHR_lights_punctual": {"light": 0}},
            },
        ],
        "meshes": [m_filament, m_resonator, m_dome, m_pedestal],
        "images": [{"bufferView": img_view, "mimeType": "image/png"}],
        "textures": [{"source": 0}],
        "materials": [
            {
                "name": "WarmTungstenHDR18x",
                "pbrMetallicRoughness": {"baseColorFactor": [0.08, 0.04, 0.02, 1.0], "metallicFactor": 0.85, "roughnessFactor": 0.22},
                "emissiveFactor": [1.0, 0.42, 0.12],
                "extensions": {"KHR_materials_emissive_strength": {"emissiveStrength": 18.0}},
            },
            {
                "name": "CyanResonatorHDR22x",
                "pbrMetallicRoughness": {"baseColorFactor": [0.03, 0.06, 0.09, 1.0], "metallicFactor": 0.4, "roughnessFactor": 0.18},
                "emissiveFactor": [0.18, 0.82, 1.0],
                "emissiveTexture": {
                    "index": 0,
                    "extensions": {"KHR_texture_transform": {"scale": [3.0, 1.0], "offset": [0.0, 0.0]}},
                },
                "extensions": {"KHR_materials_emissive_strength": {"emissiveStrength": 22.0}},
            },
            {
                "name": "DispersiveBorosilicateDome",
                "alphaMode": "BLEND",
                "pbrMetallicRoughness": {"baseColorFactor": [0.96, 0.99, 1.0, 0.28], "metallicFactor": 0.0, "roughnessFactor": 0.05},
                "extensions": {
                    "KHR_materials_ior": {"ior": 1.53},
                    "KHR_materials_transmission": {"transmissionFactor": 0.94},
                    "KHR_materials_dispersion": {"dispersion": 0.42},
                    "KHR_materials_volume": {"thicknessFactor": 0.14, "attenuationDistance": 2.4, "attenuationColor": [0.92, 0.97, 1.0]},
                    "KHR_materials_clearcoat": {"clearcoatFactor": 0.65, "clearcoatRoughnessFactor": 0.04},
                },
            },
            {
                "name": "BrushedTitaniumPedestal",
                "pbrMetallicRoughness": {"baseColorFactor": [0.22, 0.24, 0.28, 1.0], "metallicFactor": 0.92, "roughnessFactor": 0.28},
                "extensions": {
                    "KHR_materials_anisotropy": {"anisotropyStrength": 0.82, "anisotropyRotation": 0.35},
                    "KHR_materials_clearcoat": {"clearcoatFactor": 0.35, "clearcoatRoughnessFactor": 0.12},
                },
            },
        ],
        "extensions": {
            "KHR_lights_punctual": {
                "lights": [
                    {"name": "KeyFill", "type": "point", "color": [0.85, 0.92, 1.0], "intensity": 5.5, "range": 9.0},
                ]
            }
        },
        "bufferViews": views,
        "accessors": accessors,
        "buffers": [{"byteLength": len(chunks)}],
    }

    jb = json.dumps(gltf).encode("utf-8")
    jb += b" " * ((4 - len(jb) % 4) % 4)
    while len(chunks) % 4 != 0:
        chunks.append(0)
    total = 12 + 8 + len(jb) + 8 + len(chunks)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_bytes(
        struct.pack("<4sII", b"glTF", 2, total)
        + struct.pack("<II", len(jb), 0x4E4F534A)
        + jb
        + struct.pack("<II", len(chunks), 0x004E4942)
        + bytes(chunks)
    )
    return path


def build_bloom_showcase_scene(
    glb_path: Path,
    *,
    bloom_strength: float = 0.24,
    bloom_threshold: float = 1.0,
    bloom_knee: float = 0.45,
    bloom_radius: float = 0.92,
) -> Scene:
    parts = load_glb(glb_path, y_up_to_z_up=False)
    env = _build_dark_observatory_hdr()
    scene = Scene(
        sun=Sun(direction=(-0.45, -0.55, 0.70), power=0.35, color=(0.88, 0.93, 1.0)),
        ambient=0.14,
        fog=0.004,
        horizon=(0.015, 0.020, 0.032),
        zenith=(0.006, 0.009, 0.018),
        reflection_z=0.0,
        pbr=True,
        exposure=1.05,
        fill_color=(0.24, 0.45, 0.76),
        fill_power=0.18,
        env_map=env,
        env_intensity=0.85,
        env_background=True,
        bloom_strength=bloom_strength,
        bloom_threshold=bloom_threshold,
        bloom_knee=bloom_knee,
        bloom_radius=bloom_radius,
    )
    # Dark specular optical bench slab
    scene.add(
        box(5.4, 3.8, 0.08),
        Material("#0b0e14", roughness=0.18, metallic=0.35, reflection=0.32, clearcoat=0.75, clearcoat_roughness=0.08),
        position=(0.0, 0.0, -0.08),
    )
    scene.add_asset(parts)

    # Front calibration reference strip: SDR 0.8x (no bloom) vs HDR 6.0x vs HDR 16.0x
    for idx, (x_pos, strength, col) in enumerate((
        (-0.55, 0.8, (0.20, 0.95, 0.55)),
        (0.0, 6.0, (0.20, 0.95, 0.55)),
        (0.55, 16.0, (1.0, 0.65, 0.16)),
    )):
        scene.add(
            box(0.32, 0.10, 0.10),
            Material("#080a0e", roughness=0.3, emissive="#ffffff", emissive_color=col, emissive_strength=strength),
            position=(x_pos, -1.08, 0.02 + idx * 0.001),
        )
    scene.add_light(PunctualLight.point(position=(-0.85, -0.35, 0.85), color=(1.0, 0.48, 0.16), intensity=3.2, range=4.0))
    scene.add_light(PunctualLight.point(position=(0.88, -0.35, 0.85), color=(0.18, 0.82, 1.0), intensity=3.4, range=4.0))
    return scene


def main() -> None:
    ap = argparse.ArgumentParser(description="Render 4K ProRes 422 KHR_materials_emissive_strength HDR Bloom showcase")
    ap.add_argument("--out", type=Path, required=True, help="Output directory")
    ap.add_argument("--width", type=int, default=3840)
    ap.add_argument("--height", type=int, default=2160)
    ap.add_argument("--fps", type=int, default=24)
    ap.add_argument("--seconds", type=float, default=2.0)
    ap.add_argument("--samples", type=int, default=2, choices=(1, 2, 4))
    ap.add_argument("--shadow-size", type=int, default=2048)
    ap.add_argument("--bloom-strength", type=float, default=0.24)
    ap.add_argument("--bloom-threshold", type=float, default=1.0)
    ap.add_argument("--codec", default="prores", choices=("prores", "prores_videotoolbox", "hevc", "hevc_nvenc", "hevc_videotoolbox", "h264", "h264_nvenc", "h264_videotoolbox"))
    args = ap.parse_args()

    out_dir = args.out.resolve()
    out_dir.mkdir(parents=True, exist_ok=True)
    glb_path = _write_emissive_bloom_glb(out_dir / "emissive_hdr_bloom_studio.glb")
    scene = build_bloom_showcase_scene(
        glb_path,
        bloom_strength=args.bloom_strength,
        bloom_threshold=args.bloom_threshold,
    )

    n_frames = max(1, int(round(args.fps * args.seconds)))
    ext = ".mov" if args.codec in ("prores", "prores_videotoolbox") else ".mp4"
    video_path = out_dir / f"emissive_hdr_bloom_showcase{ext}"
    hero_png = out_dir / "emissive_hdr_bloom_hero.png"

    with Renderer(args.width, args.height, shadow_size=args.shadow_size, samples=args.samples) as renderer:
        def frame_fn(t: float):
            u = t / max(args.seconds, 1e-3)
            scene.surface_time = t
            cam = Camera.orbit((0.0, 0.0, 0.56), radius=3.55, azimuth=-98.0 + 26.0 * u, elevation=15.5, fov=35.0)
            return scene, cam

        hero_scene, hero_cam = frame_fn(args.seconds * 0.35)
        hero_rgb = renderer.render(hero_scene, hero_cam)
        save_png(hero_png, hero_rgb)
        render_video(
            renderer,
            frame_fn,
            video_path,
            n_frames,
            fps=args.fps,
            codec=args.codec,
            crf=17,
            preset="p4" if "nvenc" in args.codec else "fast",
            overwrite=True,
        )
        dev = dict(renderer.device)

    receipt = {
        "version": "0.2.9",
        "glb": str(glb_path.name),
        "hero_png": str(hero_png.name),
        "video": str(video_path.name),
        "resolution": f"{args.width}x{args.height}",
        "frames": n_frames,
        "bloom_strength": args.bloom_strength,
        "bloom_threshold": args.bloom_threshold,
        "device": dev,
    }
    (out_dir / "receipt.json").write_text(json.dumps(receipt, indent=2) + "\n", encoding="utf-8")
    print(f"[DONE] Hero PNG: {hero_png} | Video: {video_path} ({video_path.stat().st_size:,} B)")


if __name__ == "__main__":
    main()

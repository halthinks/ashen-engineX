#!/usr/bin/env python3
"""Render a 4K UHD (3840x2160) 10-bit Apple ProRes 422 & BT.709 H.264 showcase clip
demonstrating Khronos glTF 2.0 KHR_materials_anisotropy brushed metals (radial lathe-turned
titanium & brushed rose-gold with RG tangent direction + B strength maps) and
KHR_materials_dispersion Abbe-number chromatic prism flint glass alongside volume,
iridescence, sheen, specular, clearcoat, and unlit calibration accents (13 glTF extensions).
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


def _build_optics_studio_hdr(width: int = 512, height: int = 256) -> EnvironmentMap:
    """Synthesize a high-contrast optical studio HDR environment map with crisp overhead & grazing strips."""
    v = (np.arange(height, dtype=np.float32) + 0.5) / height
    u = (np.arange(width, dtype=np.float32) + 0.5) / width
    theta = v[:, None] * math.pi
    phi = (u[None, :] - 0.5) * (2.0 * math.pi)
    dx = np.sin(theta) * np.cos(phi)
    dy = np.sin(theta) * np.sin(phi)
    dz = np.broadcast_to(np.cos(theta), (height, width))

    sky = np.zeros((height, width, 3), dtype=np.float32)
    up = np.clip(dz, 0.0, 1.0)
    sky[:, :, 0] = 0.015 + 0.045 * up
    sky[:, :, 1] = 0.020 + 0.070 * up
    sky[:, :, 2] = 0.036 + 0.130 * up

    # Narrow high-intensity warm key strip to reveal crisp anisotropic brush streaks
    key = np.maximum(0.48 * dx - 0.52 * dy + 0.71 * dz, 0.0) ** 34.0
    sky[:, :, 0] += 34.0 * key
    sky[:, :, 1] += 28.0 * key
    sky[:, :, 2] += 21.0 * key

    # Cool ice-blue rim strip
    rim = np.maximum(-0.62 * dx + 0.54 * dy + 0.57 * dz, 0.0) ** 38.0
    sky[:, :, 0] += 4.0 * rim
    sky[:, :, 1] += 19.0 * rim
    sky[:, :, 2] += 30.0 * rim

    # Warm gold counter kicker
    kick = np.maximum(0.75 * dx + 0.45 * dy + 0.48 * dz, 0.0) ** 40.0
    sky[:, :, 0] += 22.0 * kick
    sky[:, :, 1] += 12.0 * kick
    sky[:, :, 2] += 6.0 * kick
    return EnvironmentMap.from_array(sky)


def _write_anisotropy_dispersion_glb(glb_path: Path) -> None:
    """Build a 13-extension binary glTF 2.0 (.glb) showcase with radial anisotropy map and dispersive prism crystal."""
    yy, xx = np.mgrid[0:128, 0:128].astype(np.float32)
    # Radial lathe-turned anisotropy texture (128x128 linear RGB: .rg = circumferential tangent, .b = fine brush strength)
    cx = (xx - 63.5) / 63.5
    cy = (63.5 - yy) / 63.5
    rad = np.sqrt(cx * cx + cy * cy)
    inv_r = np.where(rad > 1e-4, 1.0 / np.maximum(rad, 1e-4), 0.0)
    # Circumferential tangent (-sin, cos) so anisotropic elongation forms a horology sunburst fan!
    dir_x = np.where(rad > 1e-4, -cy * inv_r, 1.0)
    dir_y = np.where(rad > 1e-4, cx * inv_r, 0.0)
    ring_mod = 0.82 + 0.18 * np.sin(rad * 44.0)
    aniso_rgb = np.empty((128, 128, 3), dtype=np.uint8)
    aniso_rgb[:, :, 0] = np.clip((dir_x * 0.5 + 0.5) * 255.0, 0, 255).astype(np.uint8)
    aniso_rgb[:, :, 1] = np.clip((dir_y * 0.5 + 0.5) * 255.0, 0, 255).astype(np.uint8)
    aniso_rgb[:, :, 2] = np.clip(ring_mod * 255.0, 0, 255).astype(np.uint8)
    a_buf = io.BytesIO()
    Image.fromarray(aniso_rgb, mode="RGB").save(a_buf, format="PNG")
    aniso_png = a_buf.getvalue()

    # ORM texture (64x64): .r = subtle radial AO vignette, .g = low base roughness, .b = metallic=255
    yy64, xx64 = np.mgrid[0:64, 0:64].astype(np.float32)
    r64 = np.sqrt(((xx64 - 31.5) / 31.5) ** 2 + ((yy64 - 31.5) / 31.5) ** 2)
    orm_rgb = np.empty((64, 64, 3), dtype=np.uint8)
    orm_rgb[:, :, 0] = np.clip((1.0 - 0.22 * np.clip(r64, 0.0, 1.0)) * 255.0, 160, 255).astype(np.uint8)
    orm_rgb[:, :, 1] = 48  # base roughness ~0.19
    orm_rgb[:, :, 2] = 255
    o_buf = io.BytesIO()
    Image.fromarray(orm_rgb, mode="RGB").save(o_buf, format="PNG")
    orm_png = o_buf.getvalue()

    def _sphere_geom(radius: float, n_lat: int = 32, n_lon: int = 56):
        pos_list, nrm_list, uv_list, tan_list, idx_list = [], [], [], [], []
        for i in range(n_lat + 1):
            v = i / n_lat
            theta = v * math.pi
            st, ct = math.sin(theta), math.cos(theta)
            for j in range(n_lon + 1):
                u = j / n_lon
                phi = u * 2.0 * math.pi
                cp, sp = math.cos(phi), math.sin(phi)
                nx_v, ny_v, nz_v = st * cp, ct, st * sp
                pos_list.append((radius * nx_v, radius * ny_v, radius * nz_v))
                nrm_list.append((nx_v, ny_v, nz_v))
                # Planar polar projection on front hemisphere so sunburst anisotropy texture maps cleanly
                uv_list.append((0.5 + 0.48 * nx_v, 0.5 - 0.48 * ny_v))
                tan_list.append((1.0 if abs(nz_v) > 0.2 else -sp, 0.0, 0.0 if abs(nz_v) > 0.2 else cp, 1.0))
        stride = n_lon + 1
        for i in range(n_lat):
            for j in range(n_lon):
                a = i * stride + j
                b = a + stride
                idx_list.extend([a, b, a + 1, a + 1, b, b + 1])
        t_arr = np.asarray(tan_list, dtype=np.float64)
        n_arr = np.asarray(nrm_list, dtype=np.float64)
        t_ortho = t_arr[:, :3] - n_arr * np.sum(n_arr * t_arr[:, :3], axis=1, keepdims=True)
        t_len = np.linalg.norm(t_ortho, axis=1, keepdims=True)
        fb = np.where(np.abs(n_arr[:, 1:2]) < 0.9, np.cross(np.array([[0.0, 1.0, 0.0]]), n_arr), np.cross(np.array([[1.0, 0.0, 0.0]]), n_arr))
        fb /= np.maximum(np.linalg.norm(fb, axis=1, keepdims=True), 1e-9)
        t_unit = np.where(t_len > 1e-6, t_ortho / np.maximum(t_len, 1e-6), fb)
        t_final = np.column_stack((t_unit, np.ones(len(n_arr)))).astype("<f4")
        return (
            np.asarray(pos_list, dtype="<f4"),
            np.asarray(nrm_list, dtype="<f4"),
            np.asarray(uv_list, dtype="<f4"),
            t_final,
            np.asarray(idx_list, dtype="<u4"),
        )

    p_b, n_b, u_b, t_b, i_b = _sphere_geom(0.76)
    chunks = []
    views = []

    def _push(raw_bytes: bytes) -> int:
        off = sum(len(c) for c in chunks)
        views.append({"buffer": 0, "byteOffset": off, "byteLength": len(raw_bytes)})
        pad = (4 - (len(raw_bytes) % 4)) % 4
        chunks.append(raw_bytes + (b"\x00" * pad))
        return len(views) - 1

    bv_p = _push(p_b.tobytes())
    bv_n = _push(n_b.tobytes())
    bv_u = _push(u_b.tobytes())
    bv_t = _push(t_b.tobytes())
    bv_i = _push(i_b.tobytes())
    bv_aniso = _push(aniso_png)
    bv_orm = _push(orm_png)
    bin_blob = b"".join(chunks)

    used_exts = [
        "KHR_texture_transform",
        "KHR_materials_clearcoat",
        "KHR_materials_emissive_strength",
        "KHR_materials_ior",
        "KHR_materials_transmission",
        "KHR_materials_sheen",
        "KHR_materials_specular",
        "KHR_materials_volume",
        "KHR_materials_unlit",
        "KHR_materials_iridescence",
        "KHR_materials_anisotropy",
        "KHR_materials_dispersion",
        "KHR_lights_punctual",
    ]

    gltf = {
        "asset": {"version": "2.0", "generator": "Ashen Engine X v0.2.7 Showcase"},
        "extensionsUsed": used_exts,
        "extensionsRequired": used_exts,
        "scene": 0,
        "scenes": [{"nodes": [0, 1, 2, 3, 4, 5]}],
        "nodes": [
            # Left: Sunburst Brushed Titanium Medallion (KHR_materials_anisotropy + ORM)
            {"mesh": 0, "translation": [-1.88, 0.78, 0.12], "scale": [1.0, 1.0, 0.42]},
            # Center: Dense Flint Chromatic Dispersion Crystal Orb (KHR_materials_dispersion + volume + transmission + ior)
            {"mesh": 1, "translation": [0.0, 0.84, 0.08]},
            # Right: Cross-Brushed Rose-Gold Clearcoat Sculpture (KHR_materials_anisotropy rotated + clearcoat + iridescence)
            {"mesh": 2, "translation": [1.88, 0.78, 0.12]},
            # Rear bright white optical slit bar (KHR_materials_unlit) behind the dispersive crystal to split into RGB rainbow fringes!
            {"mesh": 3, "translation": [0.0, 0.84, -1.35], "scale": [0.16, 1.35, 0.12]},
            {"translation": [-2.7, 3.3, 2.7], "extensions": {"KHR_lights_punctual": {"light": 0}}},
            {"translation": [2.8, 2.8, 2.1], "extensions": {"KHR_lights_punctual": {"light": 1}}},
        ],
        "extensions": {
            "KHR_lights_punctual": {
                "lights": [
                    {"name": "WarmAnisoKey", "type": "point", "color": [1.0, 0.94, 0.84], "intensity": 30.0, "range": 15.0},
                    {"name": "CoolDispersionRim", "type": "point", "color": [0.48, 0.84, 1.0], "intensity": 24.0, "range": 15.0},
                ]
            }
        },
        "textures": [{"source": 0}, {"source": 1}],
        "images": [
            {"bufferView": bv_aniso, "mimeType": "image/png"},
            {"bufferView": bv_orm, "mimeType": "image/png"},
        ],
        "materials": [
            {
                "name": "SunburstBrushedTitanium",
                "pbrMetallicRoughness": {
                    "baseColorFactor": [0.80, 0.83, 0.88, 1.0],
                    "metallicFactor": 1.0,
                    "roughnessFactor": 1.0,
                    "metallicRoughnessTexture": {"index": 1},
                },
                "occlusionTexture": {"index": 1, "strength": 0.9},
                "extensions": {
                    "KHR_materials_anisotropy": {
                        "anisotropyStrength": 0.90,
                        "anisotropyRotation": 0.0,
                        "anisotropyTexture": {"index": 0},
                    },
                },
            },
            {
                "name": "DenseFlintDispersiveCrystal",
                "pbrMetallicRoughness": {
                    "baseColorFactor": [1.0, 1.0, 1.0, 1.0],
                    "metallicFactor": 0.0,
                    "roughnessFactor": 0.045,
                },
                "extensions": {
                    "KHR_materials_ior": {"ior": 1.82},
                    "KHR_materials_transmission": {"transmissionFactor": 0.98},
                    "KHR_materials_volume": {
                        "thicknessFactor": 1.55,
                        "attenuationDistance": 4.2,
                        "attenuationColor": [0.92, 0.96, 1.0],
                    },
                    "KHR_materials_dispersion": {"dispersion": 1.55},
                    "KHR_materials_specular": {"specularFactor": 1.0, "specularColorFactor": [1.0, 1.0, 1.0]},
                },
            },
            {
                "name": "BrushedRoseGoldIridescentCoat",
                "pbrMetallicRoughness": {
                    "baseColorFactor": [0.94, 0.66, 0.50, 1.0],
                    "metallicFactor": 0.96,
                    "roughnessFactor": 0.22,
                },
                "extensions": {
                    "KHR_materials_anisotropy": {
                        "anisotropyStrength": 0.82,
                        "anisotropyRotation": 0.785398,
                        "anisotropyTexture": {
                            "index": 0,
                            "extensions": {"KHR_texture_transform": {"scale": [2.0, 2.0]}},
                        },
                    },
                    "KHR_materials_clearcoat": {"clearcoatFactor": 0.55, "clearcoatRoughnessFactor": 0.06},
                    "KHR_materials_iridescence": {
                        "iridescenceFactor": 0.35,
                        "iridescenceIor": 1.42,
                        "iridescenceThicknessMinimum": 180.0,
                        "iridescenceThicknessMaximum": 380.0,
                    },
                },
            },
            {
                "name": "OpticalWhiteSlitUnlit",
                "pbrMetallicRoughness": {"baseColorFactor": [1.0, 0.98, 0.95, 1.0]},
                "emissiveFactor": [1.0, 0.98, 0.95],
                "extensions": {
                    "KHR_materials_unlit": {},
                    "KHR_materials_emissive_strength": {"emissiveStrength": 2.0},
                    "KHR_materials_sheen": {"sheenColorFactor": [0.0, 0.0, 0.0]},
                },
            },
        ],
        "meshes": [
            {"primitives": [{"attributes": {"POSITION": 0, "NORMAL": 1, "TEXCOORD_0": 2, "TANGENT": 3}, "indices": 4, "material": m_i}]}
            for m_i in range(4)
        ],
        "bufferViews": views,
        "accessors": [
            {
                "bufferView": bv_p,
                "componentType": 5126,
                "count": len(p_b),
                "type": "VEC3",
                "min": p_b.min(axis=0).tolist(),
                "max": p_b.max(axis=0).tolist(),
            },
            {"bufferView": bv_n, "componentType": 5126, "count": len(n_b), "type": "VEC3"},
            {"bufferView": bv_u, "componentType": 5126, "count": len(u_b), "type": "VEC2"},
            {"bufferView": bv_t, "componentType": 5126, "count": len(t_b), "type": "VEC4"},
            {"bufferView": bv_i, "componentType": 5125, "count": len(i_b), "type": "SCALAR"},
        ],
        "buffers": [{"byteLength": len(bin_blob)}],
    }

    jb = json.dumps(gltf).encode("utf-8")
    jb += b" " * ((4 - (len(jb) % 4)) % 4)
    total_len = 12 + 8 + len(jb) + 8 + len(bin_blob)
    glb_path.write_bytes(
        struct.pack("<4sII", b"glTF", 2, total_len)
        + struct.pack("<II", len(jb), 0x4E4F534A)
        + jb
        + struct.pack("<II", len(bin_blob), 0x004E4942)
        + bin_blob
    )


def build_showcase_scene(asset, hdr_env: EnvironmentMap, t: float = 0.0) -> tuple[Scene, Camera]:
    sun = Sun(direction=(-0.40, -0.70, 0.59), power=2.5, color=(1.0, 0.96, 0.90))
    scene = Scene(
        sun=sun,
        ambient=0.16,
        fog=0.0,
        pbr=True,
        exposure=1.10,
        fill_power=0.32,
        fill_color=(0.66, 0.80, 1.0),
        env_map=hdr_env,
        env_intensity=1.18,
        env_rotation=15.0 + t * 24.0,
        env_background=True,
        reflection_z=0.0,
    )

    velvet_plinth = Material(
        "#0c0e16",
        roughness=0.82,
        metallic=0.0,
        sheen_color=(0.24, 0.45, 0.82),
        sheen_roughness=0.46,
    )
    aniso_ring = Material(
        "#d8a648",
        roughness=0.18,
        metallic=0.96,
        anisotropy=0.85,
        anisotropy_rotation=0.0,
        clearcoat=0.45,
        clearcoat_roughness=0.06,
    )
    scene.add(cylinder(3.5, 0.16, sides=72), velvet_plinth, position=(0.0, 0.0, -0.08))
    for x_off in (-1.88, 0.0, 1.88):
        scene.add(ring(0.78, 0.055, sides=64), aniso_ring, position=(x_off, -0.10, 0.04))

    # Dark charcoal & bright optical reference columns behind the dispersive flint crystal so chromatic fringes pop!
    dark_col = Material("#0b0d13", roughness=0.35, metallic=0.1)
    bright_col = Material("#f6f2ea", roughness=0.22, metallic=0.0, emissive="#fff8ee", emissive_strength=1.1)
    for k, px in enumerate((-0.84, -0.42, 0.42, 0.84)):
        scene.add(
            cylinder(0.085, 1.80, sides=32),
            bright_col if (k % 2 == 0) else dark_col,
            position=(px, 1.38, 0.90),
        )

    scene.add_asset(asset, include_lights=True)

    az_deg = -90.0 + 20.0 * math.sin(2.0 * math.pi * t * 0.25)
    el_deg = 17.0 + 3.0 * math.cos(2.0 * math.pi * t * 0.25)
    az = math.radians(az_deg)
    el = math.radians(el_deg)
    dist = 5.15
    target = (0.0, 0.05, 0.76)
    eye = (
        target[0] + dist * math.cos(el) * math.cos(az),
        target[1] + dist * math.cos(el) * math.sin(az),
        target[2] + dist * math.sin(el),
    )
    cam = Camera.look_at(eye, target, fov=38.0)
    return scene, cam


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--out", type=Path, required=True, help="Output directory for 4K hero PNG, ProRes 422 MOV, and optional H.264 MP4")
    ap.add_argument("--width", type=int, default=3840)
    ap.add_argument("--height", type=int, default=2160)
    ap.add_argument("--fps", type=int, default=24)
    ap.add_argument("--seconds", type=float, default=3.0)
    ap.add_argument("--samples", type=int, default=4)
    ap.add_argument("--shadow-size", type=int, default=2048)
    ap.add_argument("--also-h264", action="store_true", help="Also render a BT.709 H.264 .mp4 deliverable")
    args = ap.parse_args()

    args.out.mkdir(parents=True, exist_ok=True)
    hdr_env = _build_optics_studio_hdr()
    frames = max(1, int(round(args.fps * args.seconds)))

    with tempfile.TemporaryDirectory() as tmp:
        glb_path = Path(tmp) / "anisotropy_dispersion.glb"
        _write_anisotropy_dispersion_glb(glb_path)
        asset = load_glb(glb_path)

    with Renderer(args.width, args.height, shadow_size=args.shadow_size, samples=args.samples) as renderer:
        print(f"Device: {renderer.device.get('GL_RENDERER')} | Backend: {renderer.backend} | Platform: {args.width}x{args.height}")
        hero_scene, hero_cam = build_showcase_scene(asset, hdr_env, t=0.35)
        hero_png = args.out / "Ashen_Engine_X_v0.2.7_4K_Anisotropy_Dispersion_Hero.png"
        save_png(hero_png, renderer.render(hero_scene, hero_cam))
        print(f"Saved 4K hero PNG: {hero_png}")

        prores_mov = args.out / "Ashen_Engine_X_v0.2.7_4K_Anisotropy_Dispersion_ProRes422.mov"
        render_video(
            renderer,
            lambda t: build_showcase_scene(asset, hdr_env, t),
            prores_mov,
            count=frames,
            fps=args.fps,
            codec="prores",
            overwrite=True,
        )
        print(f"Saved 10-bit ProRes 422 MOV: {prores_mov}")

        if args.also_h264:
            h264_mp4 = args.out / "Ashen_Engine_X_v0.2.7_4K_Anisotropy_Dispersion_Showcase.mp4"
            render_video(
                renderer,
                lambda t: build_showcase_scene(asset, hdr_env, t),
                h264_mp4,
                count=frames,
                fps=args.fps,
                codec="h264",
                crf=16,
                preset="fast",
                overwrite=True,
            )
            print(f"Saved BT.709 H.264 MP4: {h264_mp4}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

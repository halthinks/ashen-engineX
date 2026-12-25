#!/usr/bin/env python3
"""Render a 4K UHD (3840x2160) 10-bit Apple ProRes 422 & BT.709 H.264 showcase clip
demonstrating Khronos glTF 2.0 KHR_materials_sheen velvet, KHR_materials_volume Beer-Lambert
absorption glass, KHR_materials_specular anti-reflective crystal, KHR_materials_iridescence
thin-film anodized titanium, KHR_materials_clearcoat brushed gold, and KHR_materials_unlit accents.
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
    TextureMap,
    UVTransform,
    box,
    cylinder,
    lathe,
    load_glb,
    render_video,
    ring,
    save_png,
)


def _build_gallery_hdr_env(width: int = 512, height: int = 256) -> EnvironmentMap:
    """Synthesize an HDR museum/studio equirectangular environment map with softboxes and rim strips."""
    v = (np.arange(height, dtype=np.float32) + 0.5) / height
    u = (np.arange(width, dtype=np.float32) + 0.5) / width
    theta = v[:, None] * math.pi
    phi = (u[None, :] - 0.5) * (2.0 * math.pi)
    dx = np.sin(theta) * np.cos(phi)
    dy = np.sin(theta) * np.sin(phi)
    dz = np.broadcast_to(np.cos(theta), (height, width))

    sky = np.zeros((height, width, 3), dtype=np.float32)
    up = np.clip(dz, 0.0, 1.0)
    sky[:, :, 0] = 0.018 + 0.055 * up
    sky[:, :, 1] = 0.024 + 0.085 * up
    sky[:, :, 2] = 0.042 + 0.160 * up

    # Overhead warm studio softbox
    key = np.maximum(0.45 * dx - 0.48 * dy + 0.75 * dz, 0.0) ** 24.0
    sky[:, :, 0] += 28.0 * key
    sky[:, :, 1] += 23.0 * key
    sky[:, :, 2] += 18.0 * key

    # Cyan-blue grazing rim strip
    rim = np.maximum(-0.58 * dx + 0.58 * dy + 0.57 * dz, 0.0) ** 32.0
    sky[:, :, 0] += 3.0 * rim
    sky[:, :, 1] += 17.5 * rim
    sky[:, :, 2] += 26.0 * rim

    # Amber-rose counter kicker
    kick = np.maximum(0.72 * dx + 0.52 * dy + 0.46 * dz, 0.0) ** 36.0
    sky[:, :, 0] += 20.0 * kick
    sky[:, :, 1] += 8.5 * kick
    sky[:, :, 2] += 12.0 * kick
    return EnvironmentMap.from_array(sky)


def _write_multi_extension_glb(glb_path: Path) -> None:
    """Build an embedded binary glTF 2.0 (.glb) asset exercising volume, sheen, specular, iridescence, clearcoat, and unlit."""
    # Woven microfiber normal + sheen roughness RGBA texture (64x64)
    yy, xx = np.mgrid[0:64, 0:64].astype(np.float32)
    weave_u = np.sin(xx * (2.0 * math.pi / 8.0))
    weave_v = np.cos(yy * (2.0 * math.pi / 8.0))
    sheen_rgba = np.empty((64, 64, 4), dtype=np.uint8)
    sheen_rgba[:, :, 0] = np.clip(65 + 45 * weave_u, 0, 255).astype(np.uint8)
    sheen_rgba[:, :, 1] = np.clip(185 + 55 * weave_v, 0, 255).astype(np.uint8)
    sheen_rgba[:, :, 2] = 250
    sheen_rgba[:, :, 3] = np.clip(145 + 50 * weave_u * weave_v, 40, 235).astype(np.uint8)
    s_buf = io.BytesIO()
    Image.fromarray(sheen_rgba, mode="RGBA").save(s_buf, format="PNG")
    sheen_png = s_buf.getvalue()

    # Volume thickness + transmission RG texture (64x64): thicker center lens, thinner bevel
    ny = (yy - 31.5) / 31.5
    nx = (xx - 31.5) / 31.5
    r2 = np.clip(1.0 - (nx * nx + ny * ny) * 0.65, 0.12, 1.0)
    vol_rgb = np.empty((64, 64, 3), dtype=np.uint8)
    vol_rgb[:, :, 0] = 248  # transmission .r
    vol_rgb[:, :, 1] = np.clip(r2 * 255.0, 25, 255).astype(np.uint8)  # thickness .g
    vol_rgb[:, :, 2] = 255
    v_buf = io.BytesIO()
    Image.fromarray(vol_rgb, mode="RGB").save(v_buf, format="PNG")
    vol_png = v_buf.getvalue()

    # Iridescence thickness gradient RG texture (64x64): 160nm -> 520nm spectral sweep
    irid_rgb = np.empty((64, 64, 3), dtype=np.uint8)
    irid_rgb[:, :, 0] = 255  # iridescenceFactor .r
    irid_rgb[:, :, 1] = np.clip(((xx + yy) / 126.0) * 255.0, 0, 255).astype(np.uint8)  # thickness .g
    irid_rgb[:, :, 2] = 128
    i_buf = io.BytesIO()
    Image.fromarray(irid_rgb, mode="RGB").save(i_buf, format="PNG")
    irid_png = i_buf.getvalue()

    # UV sphere generator for GLB primitives (with TANGENT VEC4)
    def _sphere_bytes(radius: float, n_lat: int = 28, n_lon: int = 48):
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
                uv_list.append((u, v))
                tan_list.append((-sp, 0.0, cp, 1.0))
        stride = n_lon + 1
        for i in range(n_lat):
            for j in range(n_lon):
                a = i * stride + j
                b = a + stride
                idx_list.extend([a, b, a + 1, a + 1, b, b + 1])
        p_b = np.asarray(pos_list, dtype="<f4")
        n_b = np.asarray(nrm_list, dtype="<f4")
        u_b = np.asarray(uv_list, dtype="<f4")
        t_b = np.asarray(tan_list, dtype="<f4")
        i_b = np.asarray(idx_list, dtype="<u4")
        return p_b, n_b, u_b, t_b, i_b

    p_b, n_b, u_b, t_b, i_b = _sphere_bytes(0.72)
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
    bv_sheen = _push(sheen_png)
    bv_vol = _push(vol_png)
    bv_irid = _push(irid_png)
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
        "KHR_lights_punctual",
    ]

    gltf = {
        "asset": {"version": "2.0", "generator": "Ashen Engine X v0.2.6 Showcase"},
        "extensionsUsed": used_exts,
        "extensionsRequired": used_exts,
        "scene": 0,
        "scenes": [{"nodes": [0, 1, 2, 3, 4, 5]}],
        "nodes": [
            # 0: Left orb — Royal Midnight Cyan-Violet Microfiber Velvet (KHR_materials_sheen)
            {"mesh": 0, "translation": [-1.85, 0.76, 0.15]},
            # 1: Center orb — Emerald Beer-Lambert Volume Crystal + Anti-Reflective Specular Mask
            {"mesh": 1, "translation": [0.0, 0.82, 0.05]},
            # 2: Right orb — Thin-Film Iridescent Titanium-Pearl + Clearcoat Topcoat
            {"mesh": 2, "translation": [1.85, 0.76, 0.15]},
            # 3: Rear luminous reference bar — KHR_materials_unlit calibration accent
            {"mesh": 3, "translation": [0.0, 0.34, -1.55], "scale": [2.2, 0.12, 0.12]},
            # 4 & 5: KHR_lights_punctual key & rim spots
            {"translation": [-2.8, 3.2, 2.6], "extensions": {"KHR_lights_punctual": {"light": 0}}},
            {"translation": [2.9, 2.6, -2.2], "extensions": {"KHR_lights_punctual": {"light": 1}}},
        ],
        "extensions": {
            "KHR_lights_punctual": {
                "lights": [
                    {"name": "WarmKeyPoint", "type": "point", "color": [1.0, 0.92, 0.82], "intensity": 26.0, "range": 14.0},
                    {"name": "CyanRimPoint", "type": "point", "color": [0.42, 0.82, 1.0], "intensity": 20.0, "range": 14.0},
                ]
            }
        },
        "textures": [{"source": 0}, {"source": 1}, {"source": 2}],
        "images": [
            {"bufferView": bv_sheen, "mimeType": "image/png"},
            {"bufferView": bv_vol, "mimeType": "image/png"},
            {"bufferView": bv_irid, "mimeType": "image/png"},
        ],
        "materials": [
            # Material 0: Royal Velvet (KHR_materials_sheen + KHR_texture_transform)
            {
                "name": "RoyalMicrofiberVelvet",
                "pbrMetallicRoughness": {
                    "baseColorFactor": [0.045, 0.025, 0.11, 1.0],
                    "metallicFactor": 0.0,
                    "roughnessFactor": 0.88,
                },
                "extensions": {
                    "KHR_materials_sheen": {
                        "sheenColorFactor": [0.38, 0.88, 1.0],
                        "sheenRoughnessFactor": 0.42,
                        "sheenColorTexture": {
                            "index": 0,
                            "extensions": {"KHR_texture_transform": {"scale": [4.0, 4.0]}},
                        },
                        "sheenRoughnessTexture": {
                            "index": 0,
                            "extensions": {"KHR_texture_transform": {"scale": [4.0, 4.0]}},
                        },
                    },
                    "KHR_materials_specular": {"specularFactor": 0.25},
                },
            },
            # Material 1: Beer-Lambert Emerald/Teal Optical Crystal (KHR_materials_volume + transmission + ior + specular)
            {
                "name": "EmeraldVolumeCrystal",
                "pbrMetallicRoughness": {
                    "baseColorFactor": [0.98, 1.0, 0.99, 1.0],
                    "metallicFactor": 0.0,
                    "roughnessFactor": 0.05,
                },
                "extensions": {
                    "KHR_materials_ior": {"ior": 1.62},
                    "KHR_materials_transmission": {
                        "transmissionFactor": 0.96,
                        "transmissionTexture": {"index": 1},
                    },
                    "KHR_materials_volume": {
                        "thicknessFactor": 1.45,
                        "thicknessTexture": {"index": 1},
                        "attenuationDistance": 0.85,
                        "attenuationColor": [0.08, 0.86, 0.58],
                    },
                    "KHR_materials_specular": {
                        "specularFactor": 0.85,
                        "specularColorFactor": [0.92, 1.0, 0.98],
                    },
                },
            },
            # Material 2: Thin-Film Iridescent Titanium-Pearl (KHR_materials_iridescence + clearcoat)
            {
                "name": "IridescentAnodizedTitanium",
                "pbrMetallicRoughness": {
                    "baseColorFactor": [0.78, 0.80, 0.86, 1.0],
                    "metallicFactor": 0.88,
                    "roughnessFactor": 0.14,
                },
                "extensions": {
                    "KHR_materials_iridescence": {
                        "iridescenceFactor": 1.0,
                        "iridescenceIor": 1.38,
                        "iridescenceThicknessMinimum": 160.0,
                        "iridescenceThicknessMaximum": 520.0,
                        "iridescenceTexture": {"index": 2},
                        "iridescenceThicknessTexture": {"index": 2},
                    },
                    "KHR_materials_clearcoat": {
                        "clearcoatFactor": 0.65,
                        "clearcoatRoughnessFactor": 0.06,
                    },
                },
            },
            # Material 3: Luminous Calibration Strip (KHR_materials_unlit)
            {
                "name": "UnlitWarmReferenceBar",
                "pbrMetallicRoughness": {
                    "baseColorFactor": [0.96, 0.78, 0.44, 1.0],
                    "metallicFactor": 0.0,
                    "roughnessFactor": 1.0,
                },
                "extensions": {"KHR_materials_unlit": {}},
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
    sun = Sun(direction=(-0.42, -0.68, 0.60), power=2.4, color=(1.0, 0.96, 0.90))
    scene = Scene(
        sun=sun,
        ambient=0.18,
        fog=0.0,
        pbr=True,
        exposure=1.08,
        fill_power=0.35,
        fill_color=(0.68, 0.80, 1.0),
        env_map=hdr_env,
        env_intensity=1.15,
        env_rotation=18.0 + t * 22.0,
        env_background=True,
        reflection_z=0.0,
    )

    # Dark specular obsidian plinth + brushed clearcoat gold trim rings + background columns for Beer-Lambert refraction
    plinth_mat = Material("#10131a", roughness=0.16, metallic=0.15, reflection=0.28, clearcoat=0.5, clearcoat_roughness=0.08)
    gold_coat = Material("#d9a441", roughness=0.20, metallic=0.95, clearcoat=0.85, clearcoat_roughness=0.06)
    scene.add(cylinder(3.4, 0.16, sides=72), plinth_mat, position=(0.0, 0.0, -0.08))
    for x_off in (-1.85, 0.0, 1.85):
        scene.add(ring(0.74, 0.06, sides=64), gold_coat, position=(x_off, -0.15 if x_off != 0.0 else -0.05, 0.04))

    # Striped warm/ivory backdrop pillars behind the Beer-Lambert emerald crystal sphere so refraction & depth absorption stand out clearly
    ivory_mat = Material("#ece6da", roughness=0.35, metallic=0.0)
    copper_mat = Material("#c96f3b", roughness=0.24, metallic=0.88, clearcoat=0.6)
    for k, px in enumerate((-0.95, -0.45, 0.0, 0.45, 0.95)):
        scene.add(
            cylinder(0.11, 1.75, sides=32),
            copper_mat if (k % 2 == 0) else ivory_mat,
            position=(px, 1.35, 0.875),
        )

    scene.add_asset(asset, include_lights=True)

    az_deg = -90.0 + 18.0 * math.sin(2.0 * math.pi * t * 0.25)
    el_deg = 17.5 + 3.0 * math.cos(2.0 * math.pi * t * 0.25)
    az = math.radians(az_deg)
    el = math.radians(el_deg)
    dist = 5.15
    target = (0.0, 0.05, 0.74)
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
    hdr_env = _build_gallery_hdr_env()
    frames = max(1, int(round(args.fps * args.seconds)))

    with tempfile.TemporaryDirectory() as tmp:
        glb_path = Path(tmp) / "velvet_volume_iridescence.glb"
        _write_multi_extension_glb(glb_path)
        asset = load_glb(glb_path)

    with Renderer(args.width, args.height, shadow_size=args.shadow_size, samples=args.samples) as renderer:
        print(f"Device: {renderer.device.get('GL_RENDERER')} | Backend: {renderer.backend} | Platform: {args.width}x{args.height}")
        hero_scene, hero_cam = build_showcase_scene(asset, hdr_env, t=0.35)
        hero_png = args.out / "Ashen_Engine_X_v0.2.6_4K_Velvet_Volume_Iridescence_Hero.png"
        save_png(hero_png, renderer.render(hero_scene, hero_cam))
        print(f"Saved 4K hero PNG: {hero_png}")

        prores_mov = args.out / "Ashen_Engine_X_v0.2.6_4K_Velvet_Volume_Iridescence_ProRes422.mov"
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
            h264_mp4 = args.out / "Ashen_Engine_X_v0.2.6_4K_Velvet_Volume_Iridescence_Showcase.mp4"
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

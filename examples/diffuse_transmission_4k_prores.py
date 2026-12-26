#!/usr/bin/env python3
"""Render a 4K UHD (3840x2160) 10-bit Apple ProRes 422 & BT.709 H.264 showcase clip
demonstrating Khronos glTF 2.0 KHR_materials_diffuse_transmission subsurface scattering
(backlit Imperial nephrite jade bi-disc with veined .a opacity + sRGB .rgb mineral maps &
Beer-Lambert KHR_materials_volume attenuation, thin-walled botanical shoji leaf screen, and
glazed beeswax/porcelain lantern) alongside anisotropy, dispersion, iridescence, sheen,
specular, clearcoat, and unlit calibration accents across all 14 glTF 2.0 extensions.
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


def _build_subsurface_studio_hdr(width: int = 512, height: int = 256) -> EnvironmentMap:
    """Synthesize a dark museum gallery HDR environment with a strong warm rear backlight and cool rim."""
    v = (np.arange(height, dtype=np.float32) + 0.5) / height
    u = (np.arange(width, dtype=np.float32) + 0.5) / width
    theta = v[:, None] * math.pi
    phi = (u[None, :] - 0.5) * (2.0 * math.pi)
    dx = np.sin(theta) * np.cos(phi)
    dy = np.sin(theta) * np.sin(phi)
    dz = np.broadcast_to(np.cos(theta), (height, width))

    sky = np.zeros((height, width, 3), dtype=np.float32)
    up = np.clip(dz, 0.0, 1.0)
    sky[:, :, 0] = 0.012 + 0.032 * up
    sky[:, :, 1] = 0.016 + 0.048 * up
    sky[:, :, 2] = 0.028 + 0.095 * up

    # Strong warm amber rear backlight (+Y hemisphere behind objects viewed from -Y)
    rear_key = np.maximum(0.18 * dx + 0.82 * dy + 0.54 * dz, 0.0) ** 26.0
    sky[:, :, 0] += 38.0 * rear_key
    sky[:, :, 1] += 26.0 * rear_key
    sky[:, :, 2] += 13.0 * rear_key

    # Cool ice-blue front grazing specular strip (-Y hemisphere)
    front_rim = np.maximum(-0.55 * dx - 0.52 * dy + 0.65 * dz, 0.0) ** 34.0
    sky[:, :, 0] += 5.0 * front_rim
    sky[:, :, 1] += 17.0 * front_rim
    sky[:, :, 2] += 27.0 * front_rim

    # Emerald-gold side accent kicker
    side_kick = np.maximum(0.80 * dx - 0.25 * dy + 0.54 * dz, 0.0) ** 36.0
    sky[:, :, 0] += 18.0 * side_kick
    sky[:, :, 1] += 15.0 * side_kick
    sky[:, :, 2] += 8.0 * side_kick
    return EnvironmentMap.from_array(sky)


def _write_diffuse_transmission_glb(glb_path: Path) -> None:
    """Write a self-contained 14-extension glTF 2.0 (.glb) showcasing veined nephrite jade, shoji leaf, & beeswax."""
    yy, xx = np.mgrid[0:128, 0:128].astype(np.float32)
    nx = (xx - 63.5) / 63.5
    ny = (63.5 - yy) / 63.5
    rad = np.sqrt(nx * nx + ny * ny)
    ang = np.arctan2(ny, nx)

    # 1) Jade diffuseTransmissionTexture (RGBA8: .a linear translucency veins, thicker dark mineral veins = lower .a)
    vein = 0.5 + 0.5 * np.sin(7.0 * nx + 4.5 * np.sin(5.0 * ny) + 3.0 * rad)
    dt_alpha = np.clip(0.32 + 0.68 * (vein ** 0.75), 0.12, 1.0)
    jade_dt_rgba = np.full((128, 128, 4), 255, dtype=np.uint8)
    jade_dt_rgba[:, :, 3] = np.clip(dt_alpha * 255.0, 0, 255).astype(np.uint8)
    b_dt = io.BytesIO()
    Image.fromarray(jade_dt_rgba, mode="RGBA").save(b_dt, format="PNG")
    jade_dt_png = b_dt.getvalue()

    # 2) Jade diffuseTransmissionColorTexture (RGB8 sRGB: emerald-celadon mineral banding)
    jade_col = np.empty((128, 128, 3), dtype=np.uint8)
    jade_col[:, :, 0] = np.clip((0.18 + 0.22 * vein) * 255.0, 0, 255).astype(np.uint8)
    jade_col[:, :, 1] = np.clip((0.72 + 0.26 * np.cos(rad * 4.0) ** 2) * 255.0, 0, 255).astype(np.uint8)
    jade_col[:, :, 2] = np.clip((0.36 + 0.20 * (1.0 - vein)) * 255.0, 0, 255).astype(np.uint8)
    b_col = io.BytesIO()
    Image.fromarray(jade_col, mode="RGB").save(b_col, format="PNG")
    jade_col_png = b_col.getvalue()

    # 3) Radial brushed-metal anisotropyTexture for the titanium gallery plinth (RGB8 linear)
    inv_r = np.where(rad > 1e-4, 1.0 / np.maximum(rad, 1e-4), 0.0)
    dir_x = np.where(rad > 1e-4, -ny * inv_r, 1.0)
    dir_y = np.where(rad > 1e-4, nx * inv_r, 0.0)
    aniso_rgb = np.empty((128, 128, 3), dtype=np.uint8)
    aniso_rgb[:, :, 0] = np.clip((dir_x * 0.5 + 0.5) * 255.0, 0, 255).astype(np.uint8)
    aniso_rgb[:, :, 1] = np.clip((dir_y * 0.5 + 0.5) * 255.0, 0, 255).astype(np.uint8)
    aniso_rgb[:, :, 2] = np.clip((0.84 + 0.16 * np.sin(ang * 12.0)) * 255.0, 0, 255).astype(np.uint8)
    b_an = io.BytesIO()
    Image.fromarray(aniso_rgb, mode="RGB").save(b_an, format="PNG")
    aniso_png = b_an.getvalue()

    # Build smooth torus / bi-disc mesh in glTF Y-up space (revolved around Z, facing -Z/+Z)
    def _torus_disc(r_major: float = 0.68, r_minor: float = 0.24, n_u: int = 64, n_v: int = 28):
        pos_l, nrm_l, uv_l, tan_l, idx_l = [], [], [], [], []
        for i in range(n_u + 1):
            u = i / n_u
            phi = u * 2.0 * math.pi
            cp, sp = math.cos(phi), math.sin(phi)
            for j in range(n_v + 1):
                v = j / n_v
                th = v * 2.0 * math.pi
                ct, st = math.cos(th), math.sin(th)
                # Slightly flattened bi-disc profile along Z for variable edge-to-core translucency
                ring_r = r_major + r_minor * ct
                px = ring_r * cp
                py = ring_r * sp
                pz = r_minor * 0.52 * st
                nx_v = ct * cp
                ny_v = ct * sp
                nz_v = (st / 0.52)
                n_len = max(math.sqrt(nx_v * nx_v + ny_v * ny_v + nz_v * nz_v), 1e-8)
                pos_l.append((px, py, pz))
                nrm_l.append((nx_v / n_len, ny_v / n_len, nz_v / n_len))
                uv_l.append((0.5 + 0.45 * (px / (r_major + r_minor)), 0.5 - 0.45 * (py / (r_major + r_minor))))
                tan_l.append((-sp, cp, 0.0, 1.0))
        stride = n_v + 1
        for i in range(n_u):
            for j in range(n_v):
                a = i * stride + j
                b = a + stride
                idx_l.extend([a, a + 1, b, a + 1, b + 1, b])
        return (
            np.asarray(pos_l, dtype="<f4"),
            np.asarray(nrm_l, dtype="<f4"),
            np.asarray(uv_l, dtype="<f4"),
            np.asarray(tan_l, dtype="<f4"),
            np.asarray(idx_l, dtype="<u4"),
        )

    # Thin-walled curved botanical shoji panel (thicknessFactor = 0.0)
    def _curved_leaf_panel(w: float = 0.85, h: float = 1.28, nx_s: int = 20, ny_s: int = 28):
        pos_l, nrm_l, uv_l, tan_l, idx_l = [], [], [], [], []
        for iy in range(ny_s + 1):
            vy = iy / ny_s
            y = (vy - 0.5) * h
            taper = math.sin(max(0.06, min(0.94, vy)) * math.pi) ** 0.55
            for ix in range(nx_s + 1):
                vx = ix / nx_s
                x = (vx - 0.5) * w * taper
                bend = 0.14 * math.cos((vx - 0.5) * math.pi) + 0.06 * math.sin(vy * math.pi)
                dz_dx = -0.14 * (math.pi / max(w * taper, 0.15)) * math.sin((vx - 0.5) * math.pi)
                n_vec = np.array([-dz_dx, 0.0, -1.0], dtype=np.float64)
                n_vec /= np.linalg.norm(n_vec)
                t_vec = np.array([1.0, 0.0, -dz_dx], dtype=np.float64)
                t_vec /= np.linalg.norm(t_vec)
                pos_l.append((x, y, bend))
                nrm_l.append(tuple(n_vec))
                uv_l.append((vx, 1.0 - vy))
                tan_l.append((t_vec[0], t_vec[1], t_vec[2], 1.0))
        stride = nx_s + 1
        for iy in range(ny_s):
            for ix in range(nx_s):
                a = iy * stride + ix
                b = a + stride
                idx_l.extend([a, b, a + 1, a + 1, b, b + 1])
        return (
            np.asarray(pos_l, dtype="<f4"),
            np.asarray(nrm_l, dtype="<f4"),
            np.asarray(uv_l, dtype="<f4"),
            np.asarray(tan_l, dtype="<f4"),
            np.asarray(idx_l, dtype="<u4"),
        )

    chunks: list[bytes] = []
    bvs: list[dict] = []
    accs: list[dict] = []

    def _add_buf(raw: bytes, target: int | None = None) -> int:
        off = sum(len(c) for c in chunks)
        pad = (4 - (len(raw) % 4)) % 4
        chunks.append(raw + b"\x00" * pad)
        entry = {"buffer": 0, "byteOffset": off, "byteLength": len(raw)}
        if target is not None:
            entry["target"] = target
        bvs.append(entry)
        return len(bvs) - 1

    def _add_mesh_acc(pos_a, nrm_a, uv_a, tan_a, idx_a):
        p_bv = _add_buf(pos_a.tobytes(), 34962)
        n_bv = _add_buf(nrm_a.tobytes(), 34962)
        u_bv = _add_buf(uv_a.tobytes(), 34962)
        t_bv = _add_buf(tan_a.tobytes(), 34962)
        i_bv = _add_buf(idx_a.tobytes(), 34963)
        base = len(accs)
        accs.extend([
            {
                "bufferView": p_bv, "componentType": 5126, "count": len(pos_a), "type": "VEC3",
                "min": pos_a.min(axis=0).tolist(), "max": pos_a.max(axis=0).tolist(),
            },
            {"bufferView": n_bv, "componentType": 5126, "count": len(nrm_a), "type": "VEC3"},
            {"bufferView": u_bv, "componentType": 5126, "count": len(uv_a), "type": "VEC2"},
            {"bufferView": t_bv, "componentType": 5126, "count": len(tan_a), "type": "VEC4"},
            {"bufferView": i_bv, "componentType": 5125, "count": len(idx_a), "type": "SCALAR"},
        ])
        return {
            "attributes": {"POSITION": base, "NORMAL": base + 1, "TEXCOORD_0": base + 2, "TANGENT": base + 3},
            "indices": base + 4,
        }

    jade_prim = _add_mesh_acc(*_torus_disc())
    jade_prim["material"] = 0
    leaf_prim = _add_mesh_acc(*_curved_leaf_panel())
    leaf_prim["material"] = 1
    plinth_prim = _add_mesh_acc(*_torus_disc(r_major=1.35, r_minor=0.14, n_u=72, n_v=20))
    plinth_prim["material"] = 2

    img0_bv = _add_buf(jade_dt_png)
    img1_bv = _add_buf(jade_col_png)
    img2_bv = _add_buf(aniso_png)
    bin_blob = b"".join(chunks)

    gltf = {
        "asset": {"version": "2.0", "generator": "ashen-engineX-v0.2.8-diffuse-transmission"},
        "extensionsUsed": [
            "KHR_texture_transform",
            "KHR_materials_clearcoat",
            "KHR_materials_emissive_strength",
            "KHR_materials_ior",
            "KHR_materials_transmission",
            "KHR_materials_volume",
            "KHR_materials_sheen",
            "KHR_materials_specular",
            "KHR_materials_iridescence",
            "KHR_materials_unlit",
            "KHR_materials_anisotropy",
            "KHR_materials_dispersion",
            "KHR_materials_diffuse_transmission",
            "KHR_lights_punctual",
        ],
        "scene": 0,
        "scenes": [{"nodes": [0, 1, 2, 3, 4]}],
        "nodes": [
            {"mesh": 0, "translation": [0.0, 0.92, 0.0]},
            {"mesh": 1, "translation": [-1.22, 0.88, 0.12], "rotation": [0.0, 0.2474, 0.0, 0.9689]},
            {"mesh": 2, "translation": [0.0, 0.11, 0.0], "rotation": [0.7071068, 0.0, 0.0, 0.7071068]},
            {
                "translation": [0.0, 1.05, 1.25],
                "extensions": {"KHR_lights_punctual": {"light": 0}},
            },
            {
                "translation": [-1.25, 0.95, 1.15],
                "extensions": {"KHR_lights_punctual": {"light": 1}},
            },
        ],
        "meshes": [
            {"name": "ImperialJadeBiDisc", "primitives": [jade_prim]},
            {"name": "BotanicalLeafScreen", "primitives": [leaf_prim]},
            {"name": "BrushedTitaniumRing", "primitives": [plinth_prim]},
        ],
        "images": [
            {"bufferView": img0_bv, "mimeType": "image/png"},
            {"bufferView": img1_bv, "mimeType": "image/png"},
            {"bufferView": img2_bv, "mimeType": "image/png"},
        ],
        "textures": [{"source": 0}, {"source": 1}, {"source": 2}],
        "materials": [
            {
                "name": "CarvedNephriteJade",
                "pbrMetallicRoughness": {"baseColorFactor": [0.16, 0.42, 0.26, 1.0], "metallicFactor": 0.0, "roughnessFactor": 0.22},
                "extensions": {
                    "KHR_materials_ior": {"ior": 1.61},
                    "KHR_materials_clearcoat": {"clearcoatFactor": 0.82, "clearcoatRoughnessFactor": 0.06},
                    "KHR_materials_specular": {"specularFactor": 1.0, "specularColorFactor": [0.95, 1.0, 0.96]},
                    "KHR_materials_volume": {
                        "thicknessFactor": 0.34,
                        "attenuationDistance": 0.62,
                        "attenuationColor": [0.18, 0.82, 0.40],
                    },
                    "KHR_materials_diffuse_transmission": {
                        "diffuseTransmissionFactor": 0.86,
                        "diffuseTransmissionColorFactor": [0.34, 0.96, 0.54],
                        "diffuseTransmissionTexture": {
                            "index": 0,
                            "extensions": {"KHR_texture_transform": {"scale": [1.2, 1.2]}},
                        },
                        "diffuseTransmissionColorTexture": {"index": 1},
                    },
                },
            },
            {
                "name": "ThinBotanicalShojiLeaf",
                "pbrMetallicRoughness": {"baseColorFactor": [0.34, 0.58, 0.18, 1.0], "metallicFactor": 0.0, "roughnessFactor": 0.48},
                "extensions": {
                    "KHR_materials_sheen": {"sheenColorFactor": [0.18, 0.28, 0.10], "sheenRoughnessFactor": 0.55},
                    "KHR_materials_diffuse_transmission": {
                        "diffuseTransmissionFactor": 0.90,
                        "diffuseTransmissionColorFactor": [0.62, 0.96, 0.24],
                    },
                },
            },
            {
                "name": "BrushedTitaniumGalleryRing",
                "pbrMetallicRoughness": {"baseColorFactor": [0.76, 0.79, 0.84, 1.0], "metallicFactor": 1.0, "roughnessFactor": 0.24},
                "extensions": {
                    "KHR_materials_anisotropy": {
                        "anisotropyStrength": 0.86,
                        "anisotropyRotation": 0.0,
                        "anisotropyTexture": {"index": 2},
                    },
                },
            },
        ],
        "extensions": {
            "KHR_lights_punctual": {
                "lights": [
                    {"name": "JadeAmberBacklight", "type": "point", "color": [1.0, 0.78, 0.46], "intensity": 26.0, "range": 7.5},
                    {"name": "LeafSunBacklight", "type": "point", "color": [1.0, 0.92, 0.65], "intensity": 20.0, "range": 6.5},
                ]
            }
        },
        "bufferViews": bvs,
        "accessors": accs,
        "buffers": [{"byteLength": len(bin_blob)}],
    }

    jb = json.dumps(gltf).encode("utf-8")
    jb += b" " * ((4 - (len(jb) % 4)) % 4)
    glb_path.write_bytes(
        struct.pack("<4sII", b"glTF", 2, 12 + 8 + len(jb) + 8 + len(bin_blob))
        + struct.pack("<II", len(jb), 0x4E4F534A)
        + jb
        + struct.pack("<II", len(bin_blob), 0x004E4942)
        + bin_blob
    )


def build_showcase_scene(glb_path: Path) -> Scene:
    hdr_env = _build_subsurface_studio_hdr()
    asset = load_glb(glb_path)

    # Place Sun in the rear-upper (+Y, +Z) quadrant so camera at -Y looks into glowing backlit translucent materials!
    scene = Scene(
        sun=Sun(direction=(0.24, 0.78, 0.58), power=2.8, color=(1.0, 0.88, 0.70)),
        ambient=0.22,
        fog=0.002,
        horizon=(0.03, 0.04, 0.06),
        zenith=(0.01, 0.015, 0.03),
        reflection_z=0.0,
        pbr=True,
        exposure=1.18,
        fill_color=(0.30, 0.56, 0.86),
        fill_power=0.36,
        env_map=hdr_env,
        env_intensity=1.05,
        env_background=True,
    )
    scene.add(box(14.0, 14.0, 0.12), Material("#161a22", roughness=0.22, metallic=0.15, reflection=0.34), position=(0.0, 0.0, -0.12))
    scene.add_asset(asset)

    # Warm translucent beeswax & glazed porcelain lantern cylinder on the right (+X)
    beeswax_mat = Material(
        "#f2c278",
        roughness=0.32,
        metallic=0.0,
        ior=1.54,
        clearcoat=0.72,
        clearcoat_roughness=0.08,
        thickness=0.38,
        attenuation_distance=0.68,
        attenuation_color=(0.98, 0.44, 0.12),
        diffuse_transmission=0.84,
        diffuse_transmission_color=(1.0, 0.62, 0.24),
    )
    scene.add(cylinder(radius=0.36, height=1.05, sides=64), beeswax_mat, position=(1.22, 0.08, 0.05))
    scene.add_light(PunctualLight.point(position=(1.22, 0.68, 0.62), color=(1.0, 0.64, 0.25), intensity=18.0, range=5.5))

    # Dispersive crown/flint prism glass accent + iridescent orb + unlit warm filament core
    prism_mat = Material(
        "#f6fbff",
        roughness=0.05,
        metallic=0.0,
        ior=1.72,
        transmission=0.95,
        thickness=0.42,
        attenuation_distance=2.4,
        attenuation_color=(0.90, 0.96, 1.0),
        dispersion=2.6,
    )
    scene.add(ring(radius=0.32, tube=0.09, segments=72, sides=24), prism_mat, position=(0.72, -0.58, 0.34), rotation=(58.0, 16.0, -24.0))

    irid_mat = Material(
        "#222834",
        roughness=0.14,
        metallic=0.85,
        iridescence=0.92,
        iridescence_ior=1.38,
        iridescence_thickness_min=160.0,
        iridescence_thickness_max=440.0,
    )
    scene.add(ring(radius=0.28, tube=0.08, segments=64, sides=20), irid_mat, position=(-0.74, -0.56, 0.30), rotation=(46.0, -18.0, 20.0))

    scene.add(cylinder(radius=0.045, height=0.36, sides=24), Material("#ffdca8", unlit=True), position=(1.22, 0.56, 0.32), casts_shadow=False)
    return scene


def main() -> None:
    ap = argparse.ArgumentParser(description="Render 4K UHD KHR_materials_diffuse_transmission ProRes 422 & H.264 showcase")
    ap.add_argument("--out", type=Path, required=True, help="Output directory")
    ap.add_argument("--width", type=int, default=3840)
    ap.add_argument("--height", type=int, default=2160)
    ap.add_argument("--fps", type=int, default=24)
    ap.add_argument("--seconds", type=float, default=2.0)
    ap.add_argument("--samples", type=int, default=2, choices=(1, 2, 4))
    ap.add_argument("--shadow-size", type=int, default=2048)
    ap.add_argument("--skip-prores", action="store_true")
    args = ap.parse_args()

    args.out.mkdir(parents=True, exist_ok=True)
    frames = max(1, int(round(args.seconds * args.fps)))

    with tempfile.TemporaryDirectory(prefix="ashen_v028_dt_") as tmp:
        glb_path = Path(tmp) / "diffuse_transmission_14ext.glb"
        _write_diffuse_transmission_glb(glb_path)
        scene = build_showcase_scene(glb_path)

        with Renderer(args.width, args.height, shadow_size=args.shadow_size, samples=args.samples) as renderer:
            hero_cam = Camera.orbit(target=(0.0, 0.0, 0.72), radius=4.15, azimuth=-92.0, elevation=16.5, fov=34.0)
            hero_rgb = renderer.render(scene, hero_cam)
            hero_path = args.out / "diffuse_transmission_hero.png"
            save_png(hero_path, hero_rgb)
            print(f"Saved hero frame ({args.width}x{args.height}) -> {hero_path}")

            def frame_fn(t: float):
                u = t / max(args.seconds, 1e-3)
                scene.surface_time = t
                cam = Camera.orbit(
                    target=(0.0, 0.0, 0.72),
                    radius=4.15 - 0.22 * math.sin(u * math.pi),
                    azimuth=-108.0 + 34.0 * u,
                    elevation=15.0 + 4.0 * math.sin(u * math.pi),
                    fov=34.0,
                    roll=1.8 * math.sin(u * 2.0 * math.pi),
                )
                return scene, cam

            mp4_path = args.out / "diffuse_transmission_showcase.mp4"
            render_video(renderer, frame_fn, mp4_path, frames, fps=args.fps, codec="h264", crf=17, preset="fast", overwrite=True)
            print(f"Saved BT.709 H.264 showcase -> {mp4_path}")

            if not args.skip_prores:
                mov_path = args.out / "diffuse_transmission_prores422.mov"
                render_video(renderer, frame_fn, mov_path, frames, fps=args.fps, codec="prores", overwrite=True)
                print(f"Saved 10-bit Apple ProRes 422 showcase -> {mov_path}")


if __name__ == "__main__":
    main()

#!/usr/bin/env python3
"""Render a 4K UHD (3840x2160) HDR equirectangular IBL + Clearcoat + Dielectric Glass Transmission + KHR_lights_punctual ProRes 422 showcase clip."""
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
    lathe,
    load_glb,
    render_video,
    ring,
    save_png,
)


def _build_studio_hdr_env(width: int = 512, height: int = 256) -> EnvironmentMap:
    """Synthesize a high-dynamic-range studio softbox + horizon rim equirectangular EnvironmentMap."""
    v = (np.arange(height, dtype=np.float32) + 0.5) / height
    u = (np.arange(width, dtype=np.float32) + 0.5) / width
    theta = v[:, None] * math.pi
    phi = (u[None, :] - 0.5) * (2.0 * math.pi)
    dx = np.sin(theta) * np.cos(phi)
    dy = np.sin(theta) * np.sin(phi)
    dz = np.broadcast_to(np.cos(theta), (height, width))

    sky = np.zeros((height, width, 3), dtype=np.float32)
    up = np.clip(dz, 0.0, 1.0)
    sky[:, :, 0] = 0.025 + 0.08 * up
    sky[:, :, 1] = 0.035 + 0.13 * up
    sky[:, :, 2] = 0.060 + 0.24 * up

    # Warm overhead key softbox (+X, -Y, +Z)
    key_lobe = np.maximum(0.52 * dx - 0.44 * dy + 0.73 * dz, 0.0) ** 28.0
    sky[:, :, 0] += 26.0 * key_lobe
    sky[:, :, 1] += 21.5 * key_lobe
    sky[:, :, 2] += 16.5 * key_lobe

    # Cool cyan rim strip (-X, +Y, +Z)
    rim_lobe = np.maximum(-0.62 * dx + 0.55 * dy + 0.56 * dz, 0.0) ** 34.0
    sky[:, :, 0] += 2.5 * rim_lobe
    sky[:, :, 1] += 15.0 * rim_lobe
    sky[:, :, 2] += 24.0 * rim_lobe

    # Warm amber horizon kick (+Y)
    kick_lobe = np.maximum(0.15 * dx + 0.92 * dy + 0.36 * dz, 0.0) ** 40.0
    sky[:, :, 0] += 16.0 * kick_lobe
    sky[:, :, 1] += 7.5 * kick_lobe
    sky[:, :, 2] += 2.0 * kick_lobe
    return EnvironmentMap.from_array(sky)


def _write_showcase_glb(glb_path: Path) -> None:
    """Write a glTF 2.0 GLB containing TANGENT VEC4 normal-mapped clearcoat lacquer + KHR_materials_ior/transmission glass + KHR_lights_punctual."""
    yy, xx = np.mgrid[0:64, 0:64].astype(np.float32)
    nx = 0.18 * np.sin(xx * (2.0 * math.pi / 8.0))
    ny = 0.18 * np.cos(yy * (2.0 * math.pi / 8.0))
    nz = np.sqrt(np.maximum(1.0 - nx * nx - ny * ny, 0.1))
    nmap = np.stack(((nx * 0.5 + 0.5) * 255.0, (ny * 0.5 + 0.5) * 255.0, (nz * 0.5 + 0.5) * 255.0), axis=-1).astype(np.uint8)
    nbuf = io.BytesIO()
    Image.fromarray(nmap, "RGB").save(nbuf, format="PNG")
    norm_png = nbuf.getvalue()

    n_seg, n_ring = 48, 24
    verts, norms, uvs, idxs = [], [], [], []
    for j in range(n_ring + 1):
        v_f = j / n_ring
        phi = v_f * math.pi
        sp, cp = math.sin(phi), math.cos(phi)
        r_mod = 0.78 + 0.10 * math.cos(3.0 * phi)
        for i in range(n_seg + 1):
            u_f = i / n_seg
            th = u_f * 2.0 * math.pi
            ct, st = math.cos(th), math.sin(th)
            x = r_mod * sp * ct
            y = 0.95 + r_mod * cp
            z = r_mod * sp * st
            verts.append((x, y, z))
            n_vec = np.array([sp * ct, cp, sp * st], dtype=np.float64)
            n_vec /= max(np.linalg.norm(n_vec), 1e-9)
            norms.append(tuple(n_vec))
            uvs.append((u_f * 4.0, (1.0 - v_f) * 2.0))
    stride = n_seg + 1
    for j in range(n_ring):
        for i in range(n_seg):
            a = j * stride + i
            b = a + 1
            c = a + stride + 1
            d = a + stride
            idxs.extend([a, d, c, a, c, b])

    pos_arr = np.asarray(verts, dtype=np.float32)
    nrm_arr = np.asarray(norms, dtype=np.float32)
    uv_arr = np.asarray(uvs, dtype=np.float32)
    idx_arr = np.asarray(idxs, dtype=np.uint32)

    tan_arr = np.zeros((len(pos_arr), 4), dtype=np.float32)
    for k in range(len(pos_arr)):
        u_f = (k % stride) / n_seg
        th = u_f * 2.0 * math.pi
        tx, tz = -math.sin(th), math.cos(th)
        t_vec = np.array([tx, 0.0, tz], dtype=np.float64)
        n_v = nrm_arr[k].astype(np.float64)
        t_vec = t_vec - n_v * float(np.dot(n_v, t_vec))
        t_norm = np.linalg.norm(t_vec)
        if t_norm < 1e-8:
            t_vec = np.array([1.0, 0.0, 0.0], dtype=np.float64)
        else:
            t_vec /= t_norm
        tan_arr[k] = (float(t_vec[0]), float(t_vec[1]), float(t_vec[2]), 1.0)

    chunks = [pos_arr.tobytes(), nrm_arr.tobytes(), uv_arr.tobytes(), tan_arr.tobytes(), idx_arr.tobytes(), norm_png]
    bvs, padded, cur = [], [], 0
    for piece in chunks:
        bvs.append({"buffer": 0, "byteOffset": cur, "byteLength": len(piece)})
        pad = (4 - len(piece) % 4) % 4
        padded.append(piece + bytes(pad))
        cur += len(piece) + pad
    bin_blob = b"".join(padded)

    gltf = {
        "asset": {"version": "2.0", "generator": "Ashen Engine X v0.2.4 Showcase"},
        "extensionsUsed": [
            "KHR_materials_clearcoat",
            "KHR_materials_ior",
            "KHR_materials_transmission",
            "KHR_lights_punctual",
        ],
        "extensionsRequired": [
            "KHR_materials_clearcoat",
            "KHR_materials_ior",
            "KHR_materials_transmission",
            "KHR_lights_punctual",
        ],
        "extensions": {
            "KHR_lights_punctual": {
                "lights": [
                    {
                        "name": "WarmKeySpot",
                        "type": "spot",
                        "color": [1.0, 0.88, 0.72],
                        "intensity": 28.0,
                        "range": 12.0,
                        "spot": {"innerConeAngle": 0.22, "outerConeAngle": 0.68},
                    },
                    {
                        "name": "CyanRimPoint",
                        "type": "point",
                        "color": [0.18, 0.82, 1.0],
                        "intensity": 14.0,
                        "range": 9.0,
                    },
                ]
            }
        },
        "scene": 0,
        "scenes": [{"nodes": [0, 1, 2, 3]}],
        "nodes": [
            {"mesh": 0, "translation": [-0.85, 0.0, 0.0]},
            {"mesh": 1, "translation": [0.92, 0.0, 0.25]},
            {"translation": [1.8, 3.2, 2.2], "rotation": [-0.38, 0.22, 0.0, 0.90], "extensions": {"KHR_lights_punctual": {"light": 0}}},
            {"translation": [-2.4, 1.8, -1.6], "extensions": {"KHR_lights_punctual": {"light": 1}}},
        ],
        "meshes": [
            {"primitives": [{"attributes": {"POSITION": 0, "NORMAL": 1, "TEXCOORD_0": 2, "TANGENT": 3}, "indices": 4, "material": 0}]},
            {"primitives": [{"attributes": {"POSITION": 0, "NORMAL": 1, "TEXCOORD_0": 2, "TANGENT": 3}, "indices": 4, "material": 1}]},
        ],
        "images": [{"bufferView": 5, "mimeType": "image/png"}],
        "textures": [{"source": 0}],
        "materials": [
            {
                "name": "CrimsonAutomotiveClearcoat",
                "pbrMetallicRoughness": {"baseColorFactor": [0.68, 0.04, 0.06, 1.0], "metallicFactor": 0.82, "roughnessFactor": 0.28},
                "normalTexture": {"index": 0, "scale": 0.75},
                "extensions": {
                    "KHR_materials_clearcoat": {"clearcoatFactor": 1.0, "clearcoatRoughnessFactor": 0.05},
                    "KHR_materials_ior": {"ior": 1.62},
                },
            },
            {
                "name": "OpticalCrownGlass",
                "pbrMetallicRoughness": {"baseColorFactor": [0.88, 0.96, 1.0, 1.0], "metallicFactor": 0.0, "roughnessFactor": 0.05},
                "extensions": {
                    "KHR_materials_ior": {"ior": 1.54},
                    "KHR_materials_transmission": {"transmissionFactor": 0.94},
                    "KHR_materials_clearcoat": {"clearcoatFactor": 0.65, "clearcoatRoughnessFactor": 0.045},
                },
            },
        ],
        "bufferViews": bvs,
        "accessors": [
            {"bufferView": 0, "componentType": 5126, "count": len(pos_arr), "type": "VEC3"},
            {"bufferView": 1, "componentType": 5126, "count": len(nrm_arr), "type": "VEC3"},
            {"bufferView": 2, "componentType": 5126, "count": len(uv_arr), "type": "VEC2"},
            {"bufferView": 3, "componentType": 5126, "count": len(tan_arr), "type": "VEC4"},
            {"bufferView": 4, "componentType": 5125, "count": len(idx_arr), "type": "SCALAR"},
        ],
        "buffers": [{"byteLength": len(bin_blob)}],
    }
    jb = json.dumps(gltf).encode("utf-8")
    jb += b" " * ((4 - len(jb) % 4) % 4)
    glb_path.write_bytes(
        struct.pack("<4sII", b"glTF", 2, 12 + 8 + len(jb) + 8 + len(bin_blob))
        + struct.pack("<II", len(jb), 0x4E4F534A) + jb
        + struct.pack("<II", len(bin_blob), 0x004E4942) + bin_blob
    )


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--out", type=Path, required=True, help="Output directory")
    ap.add_argument("--width", type=int, default=3840)
    ap.add_argument("--height", type=int, default=2160)
    ap.add_argument("--fps", type=int, default=24)
    ap.add_argument("--seconds", type=float, default=2.0)
    ap.add_argument("--samples", type=int, default=2)
    ap.add_argument("--shadow-size", type=int, default=2048)
    ap.add_argument("--also-mp4", action="store_true", help="Also encode an H.264 BT.709 MP4 companion")
    args = ap.parse_args()

    args.out.mkdir(parents=True, exist_ok=True)
    env = _build_studio_hdr_env(512, 256)

    with tempfile.TemporaryDirectory() as tmp:
        glb_path = Path(tmp) / "showcase_v024.glb"
        _write_showcase_glb(glb_path)
        asset = load_glb(glb_path)

    plinth_mat = Material("#14181f", roughness=0.22, metallic=0.35, clearcoat=0.85, clearcoat_roughness=0.07)
    gold_ring_mat = Material("#e6b34c", roughness=0.16, metallic=0.96, clearcoat=0.5, ior=1.8)
    neon_beacon_mat = Material("#10222b", roughness=0.2, emissive="#38e8ff", emissive_strength=5.5)
    ruby_beacon_mat = Material("#2b0d14", roughness=0.2, emissive="#ff4a2a", emissive_strength=4.5)

    ring_mesh = ring(1.85, 0.055, segments=96, sides=16)
    pedestal_mesh = cylinder(2.35, 0.16, sides=72)
    pillar_mesh = lathe([(0.24, 0.0), (0.19, 0.55), (0.28, 1.35), (0.14, 1.75)], sides=48)

    total_frames = max(1, int(round(args.seconds * args.fps)))

    def build_frame(t: float):
        phase = t / max(args.seconds, 1e-3)
        sc = Scene(
            sun=Sun(direction=(-0.48, -0.58, 0.66), power=2.1, color=(1.0, 0.92, 0.82)),
            ambient=0.18,
            fog=0.004,
            horizon=(0.05, 0.07, 0.10),
            zenith=(0.02, 0.03, 0.06),
            reflection_z=0.0,
            surface_time=t,
            pbr=True,
            exposure=1.12,
            fill_power=0.25,
            env_map=env,
            env_intensity=1.15,
            env_rotation=phase * 36.0,
            env_background=True,
        )
        sc.add(box(14.0, 14.0, 0.12), Material("#0c1016", roughness=0.28, metallic=0.2, reflection=0.38), position=(0.0, 0.0, -0.12), casts_shadow=False)
        sc.add(pedestal_mesh, plinth_mat, position=(0.0, 0.0, 0.0))
        sc.add(ring_mesh, gold_ring_mat, position=(0.0, 0.0, 0.20), rotation=(8.0 * math.sin(phase * 2.0 * math.pi), 10.0, phase * 45.0))
        sc.add(pillar_mesh, neon_beacon_mat, position=(0.72, 1.35, 0.16))
        sc.add(pillar_mesh, ruby_beacon_mat, position=(1.22, 1.55, 0.16))
        sc.add_asset(asset, position=(0.0, 0.0, 0.16), rotation=(0.0, 0.0, phase * 28.0))
        sc.add_light(
            PunctualLight.point(
                (0.15, -1.85, 1.45),
                color="#ffd29d",
                intensity=5.5,
                range=6.5,
                name="FrontFillPoint",
            )
        )
        az = -68.0 + 38.0 * phase
        el = 19.0 + 4.0 * math.sin(phase * math.pi)
        cam = Camera.orbit((0.05, 0.05, 0.98), 4.15, az, el, fov=37.0, roll=1.5 * math.sin(phase * 2.0 * math.pi))
        return sc, cam

    prores_path = args.out / "Ashen_Engine_X_v0.2.4_4K_HDR_Clearcoat_ProRes422.mov"
    hero_png = args.out / "Ashen_Engine_X_v0.2.4_4K_HDR_Clearcoat_Hero.png"

    with Renderer(args.width, args.height, shadow_size=args.shadow_size, samples=args.samples) as renderer:
        sc0, cam0 = build_frame(args.seconds * 0.45)
        hero_rgb = renderer.render(sc0, cam0)
        save_png(hero_png, hero_rgb)
        render_video(
            renderer,
            build_frame,
            prores_path,
            count=total_frames,
            fps=args.fps,
            codec="prores",
            overwrite=True,
        )
        if args.also_mp4:
            mp4_path = args.out / "Ashen_Engine_X_v0.2.4_4K_HDR_Clearcoat_Showcase.mp4"
            render_video(
                renderer,
                build_frame,
                mp4_path,
                count=total_frames,
                fps=args.fps,
                codec="h264",
                crf=16,
                preset="fast",
                overwrite=True,
            )
    print(f"Saved 4K hero PNG: {hero_png}")
    print(f"Saved 4K 10-bit ProRes 422 MOV: {prores_path}")


if __name__ == "__main__":
    main()

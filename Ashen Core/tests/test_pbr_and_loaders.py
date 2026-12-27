"""Tests for Ashen Core PBR pipeline (GGX, clearcoat, emissive, ACES) and 3D loaders."""
import json
import struct
from pathlib import Path
import tempfile
import unittest

import numpy as np

import io
from PIL import Image
import math
import zlib
import ashen_core
from ashen_core import (
    Camera,
    EnvironmentMap,
    GlbAsset,
    MAX_PUNCTUAL_LIGHTS,
    PunctualLight,
    UVTransform,
    load_environment,
    load_exr,
    load_hdr,
    Material,
    Renderer,
    Mesh,
    Scene,
    Sun,
    TextureMap,
    box,
    cylinder,
    load_glb,
    load_obj,
    load_stl,
)


def _write_minimal_glb(path: Path) -> None:
    positions = np.array([
        [0.0, 0.0, 0.0],
        [1.0, 0.0, 0.0],
        [0.0, 1.0, 0.0],
    ], dtype=np.float32)
    indices = np.array([0, 1, 2], dtype=np.uint16)
    pos_bytes = positions.tobytes()
    idx_bytes = indices.tobytes()
    pad_idx = b"\x00" * ((4 - len(idx_bytes) % 4) % 4)
    bin_blob = pos_bytes + idx_bytes + pad_idx

    gltf = {
        "asset": {"version": "2.0"},
        "scene": 0,
        "scenes": [{"nodes": [0]}],
        "nodes": [{"mesh": 0}],
        "meshes": [{
            "primitives": [{
                "attributes": {"POSITION": 0},
                "indices": 1,
                "material": 0,
            }]
        }],
        "materials": [{
            "pbrMetallicRoughness": {
                "baseColorFactor": [0.85, 0.65, 0.25, 1.0],
                "metallicFactor": 0.9,
                "roughnessFactor": 0.2,
            },
            "emissiveFactor": [0.0, 0.5, 0.8],
        }],
        "bufferViews": [
            {"buffer": 0, "byteOffset": 0, "byteLength": len(pos_bytes)},
            {"buffer": 0, "byteOffset": len(pos_bytes), "byteLength": len(idx_bytes)},
        ],
        "accessors": [
            {"bufferView": 0, "componentType": 5126, "count": 3, "type": "VEC3"},
            {"bufferView": 1, "componentType": 5123, "count": 3, "type": "SCALAR"},
        ],
        "buffers": [{"byteLength": len(bin_blob)}],
    }
    json_bytes = json.dumps(gltf).encode("utf-8")
    json_pad = b" " * ((4 - len(json_bytes) % 4) % 4)
    json_chunk = json_bytes + json_pad
    total_len = 12 + 8 + len(json_chunk) + 8 + len(bin_blob)
    header = struct.pack("<4sII", b"glTF", 2, total_len)
    j_hdr = struct.pack("<II", len(json_chunk), 0x4E4F534A)
    b_hdr = struct.pack("<II", len(bin_blob), 0x004E4942)
    path.write_bytes(header + j_hdr + json_chunk + b_hdr + bin_blob)


class PbrAndLoaderTests(unittest.TestCase):
    def test_material_pbr_validation(self):
        m = Material("#0e4a34", roughness=0.25, metallic=0.1, clearcoat=0.85, emissive="#3ee7ff", emissive_strength=2.5)
        self.assertAlmostEqual(m.clearcoat, 0.85)
        self.assertGreater(m.emissive_linear_rgb()[2], 2.0)
        with self.assertRaises(ValueError):
            Material("#ffffff", clearcoat=1.5)
        with self.assertRaises(ValueError):
            Material("#ffffff", emissive="nothex")
        with self.assertRaises(ValueError):
            Material("#ffffff", emissive_strength=-1.0)

    def test_pbr_and_emissive_render(self):
        with Renderer(160, 120, shadow_size=256, samples=1) as renderer:
            cam = Camera.look_at((0.0, -3.5, 1.8), (0.0, 0.0, 0.0), fov=40)

            s_dark = Scene(
                sun=Sun(direction=(-0.6, -0.4, 0.8), power=0.0),
                ambient=0.01,
                fog=0.0,
                horizon=(0.01, 0.01, 0.01),
                zenith=(0.01, 0.01, 0.01),
                pbr=True,
                exposure=1.2,
                fill_power=0.0,
            )
            s_dark.add(box(1.5, 1.5, 0.2), Material("#080a0c", roughness=0.2, clearcoat=0.9))
            s_dark.add(
                cylinder(0.45, 0.15, sides=24),
                Material("#0a2a33", roughness=0.2, emissive="#3ee7ff", emissive_strength=3.0),
                position=(0.0, 0.0, 0.18),
            )
            img = renderer.render(s_dark, cam)
            self.assertEqual(img.shape, (120, 160, 3))
            center = img[60, 80]
            self.assertGreater(int(center[2]), 140)
            self.assertGreater(int(center[2]), int(center[0]) + 40)

    def test_load_obj_and_stl(self):
        with tempfile.TemporaryDirectory() as tmp:
            obj_path = Path(tmp) / "tri.obj"
            obj_path.write_text("v 0 0 0\nv 2 0 0\nv 2 2 0\nv 0 2 0\nf 1 2 3 4\n", encoding="utf-8")
            m_obj = load_obj(obj_path, center=True)
            self.assertEqual(len(m_obj.positions), 6)

            stl_path = Path(tmp) / "tri.stl"
            stl_path.write_text(
                "solid s\nfacet normal 0 0 1\nouter loop\n"
                "vertex 0 0 0\nvertex 1 0 0\nvertex 0 1 0\n"
                "endloop\nendfacet\nendsolid s\n",
                encoding="utf-8",
            )
            m_stl = load_stl(stl_path, scale=2.0)
            self.assertEqual(len(m_stl.positions), 3)
            self.assertAlmostEqual(float(m_stl.positions[:, 0].max()), 2.0, places=5)

    def test_load_glb(self):
        with tempfile.TemporaryDirectory() as tmp:
            glb_path = Path(tmp) / "gold_emissive.glb"
            _write_minimal_glb(glb_path)
            parts = load_glb(glb_path, scale=1.0, center=True)
            self.assertEqual(len(parts), 1)
            mesh, mat = parts[0]
            self.assertEqual(len(mesh.positions), 3)
            self.assertAlmostEqual(mat.metallic, 0.9, places=3)
            self.assertAlmostEqual(mat.roughness, 0.2, places=3)
            self.assertGreater(mat.emissive_strength, 0.5)
            scene = Scene(pbr=True)
            scene.add_asset(parts)
            with Renderer(128, 96, shadow_size=256, samples=1) as renderer:
                img = renderer.render(scene, Camera.orbit((0, 0, 0), 3.0, -45, 35))
            self.assertEqual(img.shape, (96, 128, 3))

    def test_version_and_pbr_sequence(self):
        import ashen_core
        from ashen_core import render_sequence
        self.assertEqual(ashen_core.__version__, "0.3.0")
        scene = Scene(pbr=True, exposure=1.1)
        scene.add(box(1.0, 1.0, 1.0), Material("#d6a856", roughness=0.25, metallic=0.9, clearcoat=0.5))
        with tempfile.TemporaryDirectory() as tmp, Renderer(96, 64, shadow_size=128, samples=1) as renderer:
            frames = render_sequence(
                renderer,
                lambda t: (scene, Camera.orbit((0.0, 0.0, 0.5), 3.2, -120.0 + 30.0 * t, 22.0, 36.0)),
                Path(tmp) / "seq",
                count=2,
                fps=8,
            )
            self.assertEqual(len(frames), 2)
            self.assertTrue(all(p.is_file() for p in frames))


    def test_load_glb_embedded_textures_and_normal_maps(self):
        with tempfile.TemporaryDirectory() as tmp:
            # Left half pure red, right half pure blue baseColorTexture (16x16)
            base_arr = np.zeros((16, 16, 3), dtype=np.uint8)
            base_arr[:, :8] = [255, 20, 10]
            base_arr[:, 8:] = [10, 40, 255]
            base_buf = io.BytesIO()
            Image.fromarray(base_arr, "RGB").save(base_buf, format="PNG")
            base_png = base_buf.getvalue()

            # Metallic-roughness texture: G=roughness (0.15 -> 38), B=metallic (0.9 -> 230)
            mr_arr = np.zeros((8, 8, 3), dtype=np.uint8)
            mr_arr[:, :, 1] = 38
            mr_arr[:, :, 2] = 230
            mr_buf = io.BytesIO()
            Image.fromarray(mr_arr, "RGB").save(mr_buf, format="PNG")
            mr_png = mr_buf.getvalue()

            # Normal map with tilted normal on left half vs flat normal on right half
            norm_arr = np.zeros((8, 8, 3), dtype=np.uint8)
            norm_arr[:, :4] = [210, 128, 180]
            norm_arr[:, 4:] = [128, 128, 255]
            norm_buf = io.BytesIO()
            Image.fromarray(norm_arr, "RGB").save(norm_buf, format="PNG")
            norm_png = norm_buf.getvalue()

            # Quad in glTF Y-up XZ/XY -> set y_up_to_z_up=False so quad lies in Z=0 plane facing +Z
            positions = np.array([
                [-1.0, -1.0, 0.0],
                [1.0, -1.0, 0.0],
                [1.0, 1.0, 0.0],
                [-1.0, 1.0, 0.0],
            ], dtype=np.float32)
            normals = np.array([[0.0, 0.0, 1.0]] * 4, dtype=np.float32)
            uvs = np.array([
                [0.0, 1.0],
                [1.0, 1.0],
                [1.0, 0.0],
                [0.0, 0.0],
            ], dtype=np.float32)
            indices = np.array([0, 1, 2, 0, 2, 3], dtype=np.uint16)

            chunks_raw = [positions.tobytes(), normals.tobytes(), uvs.tobytes(), indices.tobytes(), base_png, mr_png, norm_png]
            bvs = []
            cursor = 0
            padded_pieces = []
            for piece in chunks_raw:
                bvs.append({"buffer": 0, "byteOffset": cursor, "byteLength": len(piece)})
                pad = (4 - len(piece) % 4) % 4
                padded_pieces.append(piece + (b"\x00" * pad))
                cursor += len(piece) + pad
            bin_blob = b"".join(padded_pieces)

            gltf = {
                "asset": {"version": "2.0"},
                "scene": 0,
                "scenes": [{"nodes": [0]}],
                "nodes": [{"mesh": 0}],
                "meshes": [{
                    "primitives": [{
                        "attributes": {"POSITION": 0, "NORMAL": 1, "TEXCOORD_0": 2},
                        "indices": 3,
                        "material": 0,
                    }]
                }],
                "images": [
                    {"bufferView": 4, "mimeType": "image/png"},
                    {"bufferView": 5, "mimeType": "image/png"},
                    {"bufferView": 6, "mimeType": "image/png"},
                ],
                "textures": [{"source": 0}, {"source": 1}, {"source": 2}],
                "materials": [{
                    "pbrMetallicRoughness": {
                        "baseColorTexture": {"index": 0},
                        "metallicRoughnessTexture": {"index": 1},
                    },
                    "normalTexture": {"index": 2, "scale": 1.0},
                }],
                "bufferViews": bvs,
                "accessors": [
                    {"bufferView": 0, "componentType": 5126, "count": 4, "type": "VEC3"},
                    {"bufferView": 1, "componentType": 5126, "count": 4, "type": "VEC3"},
                    {"bufferView": 2, "componentType": 5126, "count": 4, "type": "VEC2"},
                    {"bufferView": 3, "componentType": 5123, "count": 6, "type": "SCALAR"},
                ],
                "buffers": [{"byteLength": len(bin_blob)}],
            }
            jb = json.dumps(gltf).encode("utf-8")
            jb += b" " * ((4 - len(jb) % 4) % 4)
            glb_path = Path(tmp) / "textured_quad.glb"
            glb_path.write_bytes(
                struct.pack("<4sII", b"glTF", 2, 12 + 8 + len(jb) + 8 + len(bin_blob))
                + struct.pack("<II", len(jb), 0x4E4F534A) + jb
                + struct.pack("<II", len(bin_blob), 0x004E4942) + bin_blob
            )

            parts = load_glb(glb_path, y_up_to_z_up=False)
            self.assertEqual(len(parts), 1)
            mesh, mat = parts[0]
            self.assertIsNotNone(mesh.uvs)
            self.assertEqual(mesh.uvs.shape, (6, 2))
            self.assertIsNotNone(mat.base_texture)
            self.assertIsNotNone(mat.metallic_roughness_texture)
            self.assertIsNotNone(mat.normal_texture)

            scene = Scene(sun=Sun(direction=(0.3, -0.2, 0.9), power=3.0, color=(1.0, 1.0, 1.0)), ambient=0.5, fog=0.0, pbr=True)
            scene.add_asset(parts)
            # Also add an odd-width (17x13, 3-channel RGB) textured mesh to verify unpack alignment=1
            odd_tex = TextureMap.from_array(np.full((13, 17, 3), [20, 240, 40], dtype=np.uint8))
            quad_m = Mesh(mesh.positions, mesh.normals, mesh.uvs)
            scene.add(quad_m, Material("#ffffff", roughness=0.5, base_texture=odd_tex), position=(0.0, 0.0, -2.0))

            with Renderer(128, 128, shadow_size=256, samples=1) as renderer:
                cam = Camera.look_at((0.0, -0.01, 2.4), (0.0, 0.0, 0.0), fov=45.0)
                rgb = renderer.render(scene, cam)
            left_px = rgb[64, 44]
            right_px = rgb[64, 84]
            self.assertGreater(int(left_px[0]), int(left_px[2]) + 40)
            self.assertGreater(int(right_px[2]), int(right_px[0]) + 40)


    def test_load_glb_occlusion_texture_and_alpha_modes(self):
        with tempfile.TemporaryDirectory() as tmp:
            # 1) Occlusion texture: left half dark AO (R=20 -> ~0.078), right half unoccluded (R=255 -> 1.0)
            ao_arr = np.full((16, 16, 3), 255, dtype=np.uint8)
            ao_arr[:, :8, 0] = 20
            ao_buf = io.BytesIO()
            Image.fromarray(ao_arr, "RGB").save(ao_buf, format="PNG")
            ao_png = ao_buf.getvalue()

            # 2) RGBA cutout texture for MASK: left half alpha=0 (cutout hole), right half alpha=255 (solid)
            mask_arr = np.zeros((16, 16, 4), dtype=np.uint8)
            mask_arr[:, :8] = [240, 200, 40, 0]
            mask_arr[:, 8:] = [240, 200, 40, 255]
            mask_buf = io.BytesIO()
            Image.fromarray(mask_arr, "RGBA").save(mask_buf, format="PNG")
            mask_png = mask_buf.getvalue()

            positions = np.array([
                [-1.0, -1.0, 0.0],
                [1.0, -1.0, 0.0],
                [1.0, 1.0, 0.0],
                [-1.0, 1.0, 0.0],
            ], dtype=np.float32)
            normals = np.array([[0.0, 0.0, 1.0]] * 4, dtype=np.float32)
            uvs = np.array([
                [0.0, 1.0],
                [1.0, 1.0],
                [1.0, 0.0],
                [0.0, 0.0],
            ], dtype=np.float32)
            indices = np.array([0, 1, 2, 0, 2, 3], dtype=np.uint16)

            chunks_raw = [positions.tobytes(), normals.tobytes(), uvs.tobytes(), indices.tobytes(), ao_png, mask_png]
            bvs = []
            cursor = 0
            padded = []
            for piece in chunks_raw:
                bvs.append({"buffer": 0, "byteOffset": cursor, "byteLength": len(piece)})
                pad = (4 - len(piece) % 4) % 4
                padded.append(piece + (b"\x00" * pad))
                cursor += len(piece) + pad
            bin_blob = b"".join(padded)

            gltf = {
                "asset": {"version": "2.0"},
                "scene": 0,
                "scenes": [{"nodes": [0, 1, 2]}],
                "nodes": [
                    {"mesh": 0, "translation": [0.0, 0.0, -1.0]},
                    {"mesh": 1, "translation": [0.0, 0.0, 0.0]},
                    {"mesh": 2, "translation": [0.0, 0.0, 0.6]},
                ],
                "meshes": [
                    {"primitives": [{"attributes": {"POSITION": 0, "NORMAL": 1, "TEXCOORD_0": 2}, "indices": 3, "material": 0}]},
                    {"primitives": [{"attributes": {"POSITION": 0, "NORMAL": 1, "TEXCOORD_0": 2}, "indices": 3, "material": 1}]},
                    {"primitives": [{"attributes": {"POSITION": 0, "NORMAL": 1, "TEXCOORD_0": 2}, "indices": 3, "material": 2}]},
                ],
                "images": [
                    {"bufferView": 4, "mimeType": "image/png"},
                    {"bufferView": 5, "mimeType": "image/png"},
                ],
                "textures": [{"source": 0}, {"source": 1}],
                "materials": [
                    {
                        "pbrMetallicRoughness": {"baseColorFactor": [0.9, 0.9, 0.9, 1.0], "metallicFactor": 0.0, "roughnessFactor": 0.8},
                        "occlusionTexture": {"index": 0, "strength": 1.0},
                        "alphaMode": "OPAQUE",
                    },
                    {
                        "pbrMetallicRoughness": {"baseColorTexture": {"index": 1}, "metallicFactor": 0.1, "roughnessFactor": 0.5},
                        "alphaMode": "MASK",
                        "alphaCutoff": 0.5,
                    },
                    {
                        "pbrMetallicRoughness": {"baseColorFactor": [0.1, 0.4, 1.0, 0.35], "metallicFactor": 0.0, "roughnessFactor": 0.2},
                        "alphaMode": "BLEND",
                    },
                ],
                "bufferViews": bvs,
                "accessors": [
                    {"bufferView": 0, "componentType": 5126, "count": 4, "type": "VEC3"},
                    {"bufferView": 1, "componentType": 5126, "count": 4, "type": "VEC3"},
                    {"bufferView": 2, "componentType": 5126, "count": 4, "type": "VEC2"},
                    {"bufferView": 3, "componentType": 5123, "count": 6, "type": "SCALAR"},
                ],
                "buffers": [{"byteLength": len(bin_blob)}],
            }
            jb = json.dumps(gltf).encode("utf-8")
            jb += b" " * ((4 - len(jb) % 4) % 4)
            glb_path = Path(tmp) / "ao_alpha.glb"
            glb_path.write_bytes(
                struct.pack("<4sII", b"glTF", 2, 12 + 8 + len(jb) + 8 + len(bin_blob))
                + struct.pack("<II", len(jb), 0x4E4F534A) + jb
                + struct.pack("<II", len(bin_blob), 0x004E4942) + bin_blob
            )

            parts = load_glb(glb_path, y_up_to_z_up=False)
            self.assertEqual(len(parts), 3)
            (ao_mesh, ao_mat), (mask_mesh, mask_mat), (blend_mesh, blend_mat) = parts
            self.assertIsNotNone(ao_mat.occlusion_texture)
            self.assertAlmostEqual(ao_mat.occlusion_strength, 1.0)
            self.assertEqual(ao_mat.alpha_mode, "OPAQUE")
            self.assertEqual(mask_mat.alpha_mode, "MASK")
            self.assertAlmostEqual(mask_mat.alpha_cutoff, 0.5)
            self.assertEqual(blend_mat.alpha_mode, "BLEND")
            self.assertAlmostEqual(blend_mat.alpha, 0.35, places=5)

            with Renderer(128, 128, shadow_size=512, samples=1) as renderer:
                cam = Camera.look_at((0.0, -0.01, 2.8), (0.0, 0.0, 0.0), fov=45.0)

                # Test 1: Ambient-only PBR scene verifies occlusionTexture darkens left half (R=20) vs right half (R=255)
                sc_ao = Scene(
                    sun=Sun(direction=(0.0, 0.0, 1.0), power=0.0),
                    ambient=0.85, fog=0.0, horizon=(0.8, 0.8, 0.8), zenith=(0.8, 0.8, 0.8),
                    pbr=True, fill_power=0.0,
                )
                sc_ao.add(ao_mesh, ao_mat, position=(0.0, 0.0, 1.0))
                img_ao = renderer.render(sc_ao, cam)
                self.assertGreater(int(img_ao[64, 88].mean()), int(img_ao[64, 40].mean()) + 35)

                # Test 2: MASK alpha cutout + alpha-tested shadow casting
                sc_mask = Scene(
                    sun=Sun(direction=(0.45, -0.35, 0.82), power=3.0, color=(1.0, 1.0, 1.0)),
                    ambient=0.35, fog=0.0, horizon=(0.05, 0.05, 0.05), zenith=(0.05, 0.05, 0.05),
                    pbr=True, fill_power=0.0,
                )
                sc_mask.add(box(4.0, 4.0, 0.1), Material("#1045ff", roughness=0.9), position=(0.0, 0.0, -0.6), casts_shadow=False)
                sc_mask.add(mask_mesh, mask_mat, position=(0.0, 0.0, 0.4))
                img_mask_top = renderer.render(sc_mask, cam)
                # Left half sees blue floor through the MASK hole; right half sees warm gold MASK surface
                self.assertGreater(int(img_mask_top[64, 40, 2]), int(img_mask_top[64, 40, 0]) + 80)
                self.assertGreater(int(img_mask_top[64, 88, 0]), int(img_mask_top[64, 88, 2]) + 80)

                # Also verify cutout shadow directly on the floor by moving mask_mesh higher and viewing floor under it
                cam_angle = Camera.look_at((0.0, -2.6, 1.2), (0.0, 0.0, -0.5), fov=45.0)
                sc_shadow = Scene(
                    sun=Sun(direction=(0.0, 0.0, 1.0), power=3.5, color=(1.0, 1.0, 1.0)),
                    ambient=0.20, fog=0.0, horizon=(0.1, 0.1, 0.1), zenith=(0.1, 0.1, 0.1),
                    pbr=True, fill_power=0.0,
                )
                sc_shadow.add(box(4.0, 4.0, 0.1), Material("#ffffff", roughness=0.9), position=(0.0, 0.0, -0.6))
                sc_shadow.add(mask_mesh, mask_mat, position=(0.0, 0.0, 1.8))
                img_sh = renderer.render(sc_shadow, cam_angle)
                # Floor left of x=0 (under alpha=0 cutout) receives full sun; floor right of x=0 (under alpha=255) is in shadow
                self.assertGreater(int(img_sh[70, 42].mean()), int(img_sh[70, 86].mean()) + 40)

                # Test 3: BLEND order-independence & light transmission onto red backdrop
                # Insert near blue BLEND quad BEFORE opaque red backdrop and far green BLEND quad to prove back-to-front sorting
                sc_blend = Scene(
                    sun=Sun(direction=(0.0, 0.0, 1.0), power=2.8, color=(1.0, 1.0, 1.0)),
                    ambient=0.45, fog=0.0, horizon=(0.0, 0.0, 0.0), zenith=(0.0, 0.0, 0.0),
                    pbr=True, fill_power=0.0,
                )
                quad_unit = Mesh(ao_mesh.positions + np.array([0.0, 0.0, 1.0], dtype=np.float32), ao_mesh.normals, ao_mesh.uvs)
                sc_blend.add(quad_unit, Material("#1040ff", roughness=0.3, alpha=0.45, alpha_mode="BLEND"), position=(0.0, 0.0, 0.6))
                sc_blend.add(quad_unit, Material("#ff1810", roughness=0.7), position=(0.0, 0.0, -0.5))
                img_blend = renderer.render(sc_blend, cam)
                px = img_blend[64, 64]
                # Both red backdrop (R) and blue foreground glass (B) contribute substantially
                self.assertGreater(int(px[0]), 90)
                self.assertGreater(int(px[2]), 80)

    def test_load_hdr_rle_and_uncompressed_orientation(self):
        def _float_to_rgbe(rgb_f32: np.ndarray) -> np.ndarray:
            max_c = np.max(rgb_f32, axis=-1)
            mant, exp = np.frexp(np.where(max_c > 1e-32, max_c, 1.0))
            scale = np.where(max_c > 1e-32, mant * 256.0 / np.where(max_c > 1e-32, max_c, 1.0), 0.0)
            out = np.zeros(rgb_f32.shape[:2] + (4,), dtype=np.uint8)
            out[:, :, :3] = np.clip(rgb_f32 * scale[:, :, None], 0, 255).astype(np.uint8)
            out[:, :, 3] = np.where(max_c > 1e-32, np.clip(exp + 128, 1, 255), 0).astype(np.uint8)
            return out

        def _encode_rle_hdr(rgbe: np.ndarray) -> bytes:
            h, w, _ = rgbe.shape
            buf = bytearray(f"#?RADIANCE\nFORMAT=32-bit_rle_rgbe\n\n-Y {h} +X {w}\n".encode("ascii"))
            for y in range(h):
                buf.extend(bytes([2, 2, (w >> 8) & 0x7F, w & 0xFF]))
                for ch in range(4):
                    row = rgbe[y, :, ch]
                    # First half as RLE run if constant, second half as literal span
                    half = w // 2
                    if np.all(row[:half] == row[0]) and half <= 127:
                        buf.extend(bytes([128 + half, int(row[0])]))
                    else:
                        buf.append(half)
                        buf.extend(row[:half].tobytes())
                    rem = w - half
                    buf.append(rem)
                    buf.extend(row[half:].tobytes())
            return bytes(buf)

        with tempfile.TemporaryDirectory() as tmp:
            src = np.zeros((16, 32, 3), dtype=np.float32)
            src[:, :16] = [12.0, 3.5, 0.25]
            src[:8, 16:] = [0.2, 6.0, 1.5]
            src[8:, 16:] = [0.0, 0.0, 0.0]
            rgbe = _float_to_rgbe(src)

            rle_path = Path(tmp) / "studio_rle.hdr"
            rle_path.write_bytes(_encode_rle_hdr(rgbe))
            em_rle = load_hdr(rle_path)
            self.assertEqual((em_rle.width, em_rle.height), (32, 16))
            arr_rle = em_rle.to_array()
            self.assertTrue(np.allclose(arr_rle[:, :16], src[:, :16], rtol=0.02, atol=0.05))
            self.assertTrue(np.allclose(arr_rle[8:, 16:], 0.0, atol=1e-6))

            # Uncompressed bottom-up (+Y) & right-to-left (-X) orientation check via load_environment
            flipped_rgbe = rgbe[::-1, ::-1].copy()
            flat_path = Path(tmp) / "flat_flipped.hdr"
            flat_path.write_bytes(
                f"#?RGBE\nFORMAT=32-bit_rle_rgbe\n\n+Y 16 -X 32\n".encode("ascii") + flipped_rgbe.tobytes()
            )
            em_flat = load_environment(flat_path)
            self.assertTrue(np.allclose(em_flat.to_array(), arr_rle, atol=1e-6))

    def test_load_exr_uncompressed_rle_zips_and_zip(self):
        def _exr_predict_and_interleave(raw: bytes) -> bytes:
            src = np.frombuffer(raw, dtype=np.uint8)
            half = (len(src) + 1) // 2
            inter = np.empty_like(src)
            inter[:half] = src[0::2]
            inter[half:] = src[1::2]
            out = np.empty_like(inter)
            out[0] = inter[0]
            if len(inter) > 1:
                out[1:] = ((inter[1:].astype(np.int32) - inter[:-1].astype(np.int32) + 128) & 0xFF).astype(np.uint8)
            return out.tobytes()

        def _packbits_encode(data: bytes) -> bytes:
            # Simple literal chunks of <= 128 bytes
            out = bytearray()
            for i in range(0, len(data), 120):
                seg = data[i:i + 120]
                out.extend(struct.pack("<b", -len(seg)))
                out.extend(seg)
            return bytes(out)

        def _write_exr(path: Path, channels_spec: list[tuple[str, int, np.ndarray]], compression: int) -> None:
            h, w = channels_spec[0][2].shape
            hdr = bytearray(struct.pack("<II", 20000630, 2))
            def _attr(name: str, atype: str, payload: bytes) -> None:
                hdr.extend(name.encode("ascii") + b"\x00" + atype.encode("ascii") + b"\x00")
                hdr.extend(struct.pack("<i", len(payload)) + payload)

            ch_payload = bytearray()
            for cname, ptype, _ in channels_spec:
                ch_payload.extend(cname.encode("ascii") + b"\x00")
                ch_payload.extend(struct.pack("<iB3xii", ptype, 0, 1, 1))
            ch_payload.append(0)
            _attr("channels", "chlist", bytes(ch_payload))
            _attr("compression", "compression", bytes([compression]))
            _attr("dataWindow", "box2i", struct.pack("<iiii", 0, 0, w - 1, h - 1))
            _attr("lineOrder", "lineOrder", b"\x00")
            hdr.append(0)

            lpb = 16 if compression == 3 else 1
            blocks = []
            for y0 in range(0, h, lpb):
                y1 = min(h, y0 + lpb)
                raw_parts = []
                for y in range(y0, y1):
                    for _cname, ptype, arr in channels_spec:
                        dt = "<f4" if ptype == 2 else "<f2"
                        raw_parts.append(np.asarray(arr[y], dtype=dt).tobytes())
                raw_blk = b"".join(raw_parts)
                if compression == 0:
                    comp_blk = raw_blk
                elif compression in (2, 3):
                    pred = _exr_predict_and_interleave(raw_blk)
                    z = zlib.compress(pred, level=6)
                    comp_blk = z if len(z) < len(raw_blk) else raw_blk
                else:
                    pred = _exr_predict_and_interleave(raw_blk)
                    r = _packbits_encode(pred)
                    comp_blk = r if len(r) < len(raw_blk) else raw_blk
                blocks.append(struct.pack("<ii", y0, len(comp_blk)) + comp_blk)

            table_start = len(hdr) + len(blocks) * 8
            offsets = []
            cur = table_start
            for b in blocks:
                offsets.append(cur)
                cur += len(b)
            path.write_bytes(bytes(hdr) + struct.pack(f"<{len(offsets)}Q", *offsets) + b"".join(blocks))

        with tempfile.TemporaryDirectory() as tmp:
            h, w = 36, 40
            yy, xx = np.mgrid[0:h, 0:w].astype(np.float32)
            r_ch = 0.25 + 10.0 * (xx / w)
            g_ch = 0.5 + 4.0 * (yy / h)
            b_ch = 2.25 * np.ones((h, w), dtype=np.float32)
            a_ch = np.ones((h, w), dtype=np.float32)
            expected = np.stack((r_ch, g_ch, b_ch), axis=-1)

            # 1) NO_COMPRESSION FLOAT
            p_no = Path(tmp) / "no_f32.exr"
            _write_exr(p_no, [("B", 2, b_ch), ("G", 2, g_ch), ("R", 2, r_ch)], compression=0)
            self.assertTrue(np.allclose(load_exr(p_no).to_array(), expected, atol=1e-6))

            # 2) ZIPS_COMPRESSION HALF with alpha channel
            p_zips = Path(tmp) / "zips_f16.exr"
            _write_exr(p_zips, [("A", 1, a_ch), ("B", 1, b_ch), ("G", 1, g_ch), ("R", 1, r_ch)], compression=2)
            self.assertTrue(np.allclose(load_environment(p_zips).to_array(), expected, rtol=2e-3, atol=5e-3))

            # 3) ZIP_COMPRESSION (16-line blocks: 16 + 16 + 4 rows) HALF
            p_zip = Path(tmp) / "zip16_f16.exr"
            _write_exr(p_zip, [("B", 1, b_ch), ("G", 1, g_ch), ("R", 1, r_ch)], compression=3)
            self.assertTrue(np.allclose(load_exr(p_zip).to_array(), expected, rtol=2e-3, atol=5e-3))

            # 4) RLE_COMPRESSION HALF single luminance channel Y
            y_lum = np.full((12, 32), 3.5, dtype=np.float32)
            p_rle = Path(tmp) / "rle_y.exr"
            _write_exr(p_rle, [("Y", 1, y_lum)], compression=1)
            self.assertTrue(np.allclose(load_exr(p_rle).to_array(), 3.5, atol=1e-3))

    def test_hdr_environment_skybox_rotation_and_pbr_ibl(self):
        # Equirectangular map: +X center (u ~ 0.5) = intense warm orange (14, 2, 0.1), -X seam (u ~ 0/1) = cool blue (0.1, 1.5, 12)
        w, h = 64, 32
        hdr_arr = np.zeros((h, w, 3), dtype=np.float32)
        hdr_arr[:, 16:48] = [14.0, 1.8, 0.1]
        hdr_arr[:, :16] = [0.1, 1.5, 12.0]
        hdr_arr[:, 48:] = [0.1, 1.5, 12.0]
        env = EnvironmentMap.from_array(hdr_arr)

        with Renderer(128, 96, shadow_size=256, samples=1) as renderer:
            # 1) Skybox looking toward +X vs rotated 180 deg
            cam_px = Camera.look_at((0.0, 0.0, 0.0), (5.0, 0.0, 0.0), fov=45.0)
            s_sky0 = Scene(pbr=True, fog=0.0, env_map=env, env_intensity=1.0, env_rotation=0.0, env_background=True)
            img0 = renderer.render(s_sky0, cam_px)
            self.assertGreater(int(img0[48, 64, 0]), int(img0[48, 64, 2]) + 100)

            s_sky180 = Scene(pbr=True, fog=0.0, env_map=env, env_intensity=1.0, env_rotation=180.0, env_background=True)
            img180 = renderer.render(s_sky180, cam_px)
            self.assertGreater(int(img180[48, 64, 2]), int(img180[48, 64, 0]) + 100)

            # 2) Pure IBL lighting (Sun power=0, fill_power=0, env_background=False keeps dark backdrop)
            s_ibl = Scene(
                sun=Sun(direction=(0.0, 0.0, 1.0), power=0.0),
                ambient=0.0,
                fog=0.0,
                horizon=(0.02, 0.02, 0.02),
                zenith=(0.02, 0.02, 0.02),
                pbr=True,
                fill_power=0.0,
                env_map=env,
                env_intensity=1.0,
                env_background=False,
            )
            # Two chrome plates tilted so left plate reflects -X (blue) and right plate reflects +X (orange) toward camera at (0, -4, 0.5)
            chrome = Material("#ffffff", roughness=0.06, metallic=1.0, clearcoat=0.6)
            s_ibl.add(box(1.1, 0.15, 1.1), chrome, position=(-0.8, 0.0, 0.0), rotation=(0.0, 0.0, -45.0))
            s_ibl.add(box(1.1, 0.15, 1.1), chrome, position=(0.8, 0.0, 0.0), rotation=(0.0, 0.0, 45.0))
            cam_front = Camera.look_at((0.0, -3.6, 0.55), (0.0, 0.0, 0.55), fov=42.0)
            img_ibl = renderer.render(s_ibl, cam_front)
            # Corner pixel shows dark procedural studio background (env_background=False)
            self.assertLess(int(img_ibl[4, 4].max()), 20)
            left_plate = img_ibl[48, 38]
            right_plate = img_ibl[48, 90]
            self.assertGreater(int(left_plate[2]), int(left_plate[0]) + 60)
            self.assertGreater(int(right_plate[0]), int(right_plate[2]) + 60)

    def test_khr_texture_transform_scale_rotation_offset_and_mask_shadow(self):
        # Verify Khronos spec UV matrix math: (1, 0) rotated +pi/2 CCW around (0,0) -> (0, -1) + offset
        xf = UVTransform(offset=(0.25, 1.0), rotation=math.pi / 2.0, scale=(2.0, 1.0))
        mapped = xf.apply([0.5, 0.0])
        self.assertAlmostEqual(float(mapped[0]), 0.25, places=5)
        self.assertAlmostEqual(float(mapped[1]), 0.0, places=5)

        with tempfile.TemporaryDirectory() as tmp:
            # RGBA texture: left half (u < 0.5) transparent red hole (alpha=0), right half (u >= 0.5) opaque gold (alpha=255)
            mask_arr = np.zeros((16, 16, 4), dtype=np.uint8)
            mask_arr[:, :8] = [255, 30, 20, 0]
            mask_arr[:, 8:] = [245, 205, 45, 255]
            mbuf = io.BytesIO()
            Image.fromarray(mask_arr, "RGBA").save(mbuf, format="PNG")
            mask_png = mbuf.getvalue()

            # Horizontal split RGB texture: top half (v < 0.5) pure red, bottom half (v >= 0.5) pure green
            rot_arr = np.zeros((16, 16, 3), dtype=np.uint8)
            rot_arr[:8, :] = [250, 20, 20]
            rot_arr[8:, :] = [20, 245, 30]
            rbuf = io.BytesIO()
            Image.fromarray(rot_arr, "RGB").save(rbuf, format="PNG")
            rot_png = rbuf.getvalue()

            positions = np.array([[-1.0, -1.0, 0.0], [1.0, -1.0, 0.0], [1.0, 1.0, 0.0], [-1.0, 1.0, 0.0]], dtype=np.float32)
            normals = np.array([[0.0, 0.0, 1.0]] * 4, dtype=np.float32)
            uvs = np.array([[0.0, 1.0], [1.0, 1.0], [1.0, 0.0], [0.0, 0.0]], dtype=np.float32)
            indices = np.array([0, 1, 2, 0, 2, 3], dtype=np.uint16)

            chunks = [positions.tobytes(), normals.tobytes(), uvs.tobytes(), indices.tobytes(), mask_png, rot_png]
            bvs, padded, cur = [], [], 0
            for piece in chunks:
                bvs.append({"buffer": 0, "byteOffset": cur, "byteLength": len(piece)})
                pad = (4 - len(piece) % 4) % 4
                padded.append(piece + (b"\x00" * pad))
                cur += len(piece) + pad
            bin_blob = b"".join(padded)

            gltf = {
                "asset": {"version": "2.0"},
                "extensionsUsed": ["KHR_texture_transform"],
                "scene": 0,
                "scenes": [{"nodes": [0, 1]}],
                "nodes": [{"mesh": 0}, {"mesh": 1}],
                "meshes": [
                    {"primitives": [{"attributes": {"POSITION": 0, "NORMAL": 1, "TEXCOORD_0": 2}, "indices": 3, "material": 0}]},
                    {"primitives": [{"attributes": {"POSITION": 0, "NORMAL": 1, "TEXCOORD_0": 2}, "indices": 3, "material": 1}]},
                ],
                "images": [{"bufferView": 4, "mimeType": "image/png"}, {"bufferView": 5, "mimeType": "image/png"}],
                "textures": [{"source": 0}, {"source": 1}],
                "materials": [
                    {
                        # texCoord=1 on base info overridden back to texCoord=0 by KHR_texture_transform + offset=[0.5, 0.0]
                        # shifting u by +0.5 wraps opaque right half onto left half (x<0) and transparent hole onto right half (x>0)!
                        "pbrMetallicRoughness": {
                            "baseColorTexture": {
                                "index": 0,
                                "texCoord": 1,
                                "extensions": {"KHR_texture_transform": {"offset": [0.5, 0.0], "scale": [1.0, 1.0], "texCoord": 0}},
                            },
                            "metallicFactor": 0.1,
                            "roughnessFactor": 0.5,
                        },
                        "alphaMode": "MASK",
                        "alphaCutoff": 0.5,
                    },
                    {
                        # Rotate top/bottom red/green texture by -pi/2 around (0,0) with offset [0, 1] -> left half red, right half green!
                        "pbrMetallicRoughness": {
                            "baseColorTexture": {
                                "index": 1,
                                "extensions": {"KHR_texture_transform": {"offset": [0.0, 0.0], "rotation": -math.pi / 2.0, "scale": [1.0, 1.0]}},
                            },
                            "metallicFactor": 0.0,
                            "roughnessFactor": 0.8,
                        },
                    },
                ],
                "bufferViews": bvs,
                "accessors": [
                    {"bufferView": 0, "componentType": 5126, "count": 4, "type": "VEC3"},
                    {"bufferView": 1, "componentType": 5126, "count": 4, "type": "VEC3"},
                    {"bufferView": 2, "componentType": 5126, "count": 4, "type": "VEC2"},
                    {"bufferView": 3, "componentType": 5123, "count": 6, "type": "SCALAR"},
                ],
                "buffers": [{"byteLength": len(bin_blob)}],
            }
            jb = json.dumps(gltf).encode("utf-8")
            jb += b" " * ((4 - len(jb) % 4) % 4)
            glb_path = Path(tmp) / "khr_uv.glb"
            glb_path.write_bytes(
                struct.pack("<4sII", b"glTF", 2, 12 + 8 + len(jb) + 8 + len(bin_blob))
                + struct.pack("<II", len(jb), 0x4E4F534A) + jb
                + struct.pack("<II", len(bin_blob), 0x004E4942) + bin_blob
            )

            parts = load_glb(glb_path, y_up_to_z_up=False)
            (mask_mesh, mask_mat), (rot_mesh, rot_mat) = parts
            self.assertEqual(mask_mat.uv_transform.offset, (0.5, 0.0))
            self.assertAlmostEqual(rot_mat.uv_transform.rotation, -math.pi / 2.0, places=5)

            with Renderer(128, 128, shadow_size=512, samples=1) as renderer:
                cam = Camera.look_at((0.0, -0.01, 2.8), (0.0, 0.0, 0.0), fov=45.0)

                # 1) Rotated texture: u' = cos(-pi/2)*u + sin(-pi/2)*v = -v, v' = -sin(-pi/2)*u + cos(-pi/2)*v = u
                # So left half (u < 0.5 -> v' < 0.5) samples RED top half; right half (u > 0.5 -> v' > 0.5) samples GREEN bottom half!
                sc_rot = Scene(sun=Sun(direction=(0.0, 0.0, 1.0), power=2.5, color=(1.0, 1.0, 1.0)), ambient=0.4, fog=0.0, pbr=True)
                sc_rot.add(rot_mesh, rot_mat)
                img_rot = renderer.render(sc_rot, cam)
                self.assertGreater(int(img_rot[64, 40, 0]), int(img_rot[64, 40, 1]) + 80)
                self.assertGreater(int(img_rot[64, 88, 1]), int(img_rot[64, 88, 0]) + 80)

                # 2) Transformed MASK cutout + shadow casting: offset=[0.5, 0.0] puts opaque gold on LEFT (x<0) and hole on RIGHT (x>0)!
                cam_angle = Camera.look_at((0.0, -2.6, 1.2), (0.0, 0.0, -0.5), fov=45.0)
                sc_sh = Scene(
                    sun=Sun(direction=(0.0, 0.0, 1.0), power=3.5, color=(1.0, 1.0, 1.0)),
                    ambient=0.20, fog=0.0, horizon=(0.1, 0.1, 0.1), zenith=(0.1, 0.1, 0.1),
                    pbr=True, fill_power=0.0,
                )
                sc_sh.add(box(4.0, 4.0, 0.1), Material("#ffffff", roughness=0.9), position=(0.0, 0.0, -0.6))
                sc_sh.add(mask_mesh, mask_mat, position=(0.0, 0.0, 1.8))
                img_sh = renderer.render(sc_sh, cam_angle)
                # Floor right of x=0 (under shifted alpha=0 hole) is lit; floor left of x=0 (under shifted opaque gold) is shadowed!
                self.assertGreater(int(img_sh[70, 86].mean()), int(img_sh[70, 42].mean()) + 40)


    def test_khr_materials_clearcoat_textures_roughness_and_dual_normals(self):
        with tempfile.TemporaryDirectory() as tmp:
            # Clearcoat factor map: left half r=0 (no coat), right half r=255 (full coat)
            cc_arr = np.zeros((16, 16, 3), dtype=np.uint8)
            cc_arr[:, 8:, 0] = 255
            # Clearcoat roughness map: top half g=10 (glossy ~0.04), bottom half g=245 (rough ~0.96)
            ccr_arr = np.zeros((16, 16, 3), dtype=np.uint8)
            ccr_arr[:8, :, 1] = 10
            ccr_arr[8:, :, 1] = 245
            # Clearcoat normal map tilted strongly along +X in tangent space so reflection aims toward +X HDR lobe
            ccn_arr = np.empty((16, 16, 3), dtype=np.uint8)
            ccn_arr[:, :] = [169, 128, 248]

            pngs = []
            for arr in (cc_arr, ccr_arr, ccn_arr):
                buf = io.BytesIO()
                Image.fromarray(arr, "RGB").save(buf, format="PNG")
                pngs.append(buf.getvalue())

            positions = np.array([[-1.0, -1.0, 0.0], [1.0, -1.0, 0.0], [1.0, 1.0, 0.0], [-1.0, 1.0, 0.0]], dtype=np.float32)
            normals = np.array([[0.0, 0.0, 1.0]] * 4, dtype=np.float32)
            uvs = np.array([[0.0, 1.0], [1.0, 1.0], [1.0, 0.0], [0.0, 0.0]], dtype=np.float32)
            indices = np.array([0, 1, 2, 0, 2, 3], dtype=np.uint16)

            chunks = [positions.tobytes(), normals.tobytes(), uvs.tobytes(), indices.tobytes(), *pngs]
            bvs, padded, cur = [], [], 0
            for piece in chunks:
                bvs.append({"buffer": 0, "byteOffset": cur, "byteLength": len(piece)})
                pad = (4 - len(piece) % 4) % 4
                padded.append(piece + (b"\x00" * pad))
                cur += len(piece) + pad
            bin_blob = b"".join(padded)

            gltf = {
                "asset": {"version": "2.0"},
                "extensionsUsed": ["KHR_materials_clearcoat"],
                "extensionsRequired": ["KHR_materials_clearcoat"],
                "scene": 0,
                "scenes": [{"nodes": [0]}],
                "nodes": [{"mesh": 0}],
                "meshes": [{"primitives": [{"attributes": {"POSITION": 0, "NORMAL": 1, "TEXCOORD_0": 2}, "indices": 3, "material": 0}]}],
                "images": [{"bufferView": 4, "mimeType": "image/png"}, {"bufferView": 5, "mimeType": "image/png"}, {"bufferView": 6, "mimeType": "image/png"}],
                "textures": [{"source": 0}, {"source": 1}, {"source": 2}],
                "materials": [{
                    "pbrMetallicRoughness": {
                        "baseColorFactor": [0.02, 0.02, 0.03, 1.0],
                        "metallicFactor": 0.0,
                        "roughnessFactor": 0.95,
                    },
                    "extensions": {
                        "KHR_materials_clearcoat": {
                            "clearcoatFactor": 1.0,
                            "clearcoatRoughnessFactor": 1.0,
                            "clearcoatTexture": {"index": 0},
                            "clearcoatRoughnessTexture": {"index": 1},
                            "clearcoatNormalTexture": {"index": 2, "scale": 1.0},
                        }
                    },
                }],
                "bufferViews": bvs,
                "accessors": [
                    {"bufferView": 0, "componentType": 5126, "count": 4, "type": "VEC3"},
                    {"bufferView": 1, "componentType": 5126, "count": 4, "type": "VEC3"},
                    {"bufferView": 2, "componentType": 5126, "count": 4, "type": "VEC2"},
                    {"bufferView": 3, "componentType": 5123, "count": 6, "type": "SCALAR"},
                ],
                "buffers": [{"byteLength": len(bin_blob)}],
            }
            jb = json.dumps(gltf).encode("utf-8")
            jb += b" " * ((4 - len(jb) % 4) % 4)
            glb_path = Path(tmp) / "clearcoat_full.glb"
            glb_path.write_bytes(
                struct.pack("<4sII", b"glTF", 2, 12 + 8 + len(jb) + 8 + len(bin_blob))
                + struct.pack("<II", len(jb), 0x4E4F534A) + jb
                + struct.pack("<II", len(bin_blob), 0x004E4942) + bin_blob
            )

            parts = load_glb(glb_path, y_up_to_z_up=False)
            self.assertEqual(len(parts), 1)
            mesh, mat = parts[0]
            self.assertAlmostEqual(mat.clearcoat, 1.0)
            self.assertAlmostEqual(mat.clearcoat_roughness, 1.0)
            self.assertAlmostEqual(mat.clearcoat_normal_scale, 1.0)
            self.assertIsNotNone(mat.clearcoat_texture)
            self.assertIsNotNone(mat.clearcoat_roughness_texture)
            self.assertIsNotNone(mat.clearcoat_normal_texture)

            # Build an HDR environment map with a concentrated crimson studio emitter toward +X,+Z
            h_env, w_env = 64, 128
            v = (np.arange(h_env, dtype=np.float32) + 0.5) / h_env
            u = (np.arange(w_env, dtype=np.float32) + 0.5) / w_env
            theta = v[:, None] * math.pi
            phi = (u[None, :] - 0.5) * (2.0 * math.pi)
            dx = np.sin(theta) * np.cos(phi)
            dz = np.broadcast_to(np.cos(theta), (h_env, w_env))
            lobe = np.maximum(0.77 * dx + 0.64 * dz, 0.0) ** 36.0
            env_arr = np.zeros((h_env, w_env, 3), dtype=np.float32)
            env_arr[:, :, 0] = 0.005 + 85.0 * lobe
            env_arr[:, :, 1] = 0.02 + 2.0 * lobe
            env_arr[:, :, 2] = 0.04 + 2.0 * lobe
            emap = EnvironmentMap.from_array(env_arr)

            with Renderer(128, 128, shadow_size=256, samples=1) as renderer:
                cam = Camera.look_at((0.0, -0.01, 2.5), (0.0, 0.0, 0.0), fov=45.0)
                sc = Scene(
                    sun=Sun(direction=(0.0, 0.0, 1.0), power=0.0),
                    ambient=0.0, fog=0.0, pbr=True, fill_power=0.0,
                    env_map=emap, env_intensity=1.5, env_background=False,
                )
                sc.add(mesh, mat)
                img = renderer.render(sc, cam)
                uncoated_left = int(img[40, 38, 0])
                glossy_coat_top_right = int(img[38, 90, 0])
                rough_coat_bottom_right = int(img[90, 90, 0])
                self.assertGreater(glossy_coat_top_right, uncoated_left + 70)
                self.assertGreater(glossy_coat_top_right, rough_coat_bottom_right + 35)

    def test_khr_materials_emissive_strength_hdr_scaling(self):
        with tempfile.TemporaryDirectory() as tmp:
            positions = np.array([[-0.9, -0.9, 0.0], [0.9, -0.9, 0.0], [0.9, 0.9, 0.0], [-0.9, 0.9, 0.0]], dtype=np.float32)
            normals = np.array([[0.0, 0.0, 1.0]] * 4, dtype=np.float32)
            indices = np.array([0, 1, 2, 0, 2, 3], dtype=np.uint16)
            pos_b, nrm_b, idx_b = positions.tobytes(), normals.tobytes(), indices.tobytes()
            pad = b"\x00" * ((4 - len(idx_b) % 4) % 4)
            bin_blob = pos_b + nrm_b + idx_b + pad

            gltf = {
                "asset": {"version": "2.0"},
                "extensionsUsed": ["KHR_materials_emissive_strength"],
                "extensionsRequired": ["KHR_materials_emissive_strength"],
                "scene": 0,
                "scenes": [{"nodes": [0, 1, 2]}],
                "nodes": [
                    {"mesh": 0, "translation": [-1.2, 0.0, 0.0]},
                    {"mesh": 1, "translation": [1.2, 0.0, 0.0]},
                    {"mesh": 2, "translation": [0.0, 2.5, 0.0]},
                ],
                "meshes": [
                    {"primitives": [{"attributes": {"POSITION": 0, "NORMAL": 1}, "indices": 2, "material": 0}]},
                    {"primitives": [{"attributes": {"POSITION": 0, "NORMAL": 1}, "indices": 2, "material": 1}]},
                    {"primitives": [{"attributes": {"POSITION": 0, "NORMAL": 1}, "indices": 2, "material": 2}]},
                ],
                "materials": [
                    {
                        "pbrMetallicRoughness": {"baseColorFactor": [0.02, 0.02, 0.02, 1.0]},
                        "emissiveFactor": [0.12, 0.04, 0.02],
                        "extensions": {"KHR_materials_emissive_strength": {"emissiveStrength": 0.5}},
                    },
                    {
                        "pbrMetallicRoughness": {"baseColorFactor": [0.02, 0.02, 0.02, 1.0]},
                        "emissiveFactor": [0.12, 0.04, 0.02],
                        "extensions": {"KHR_materials_emissive_strength": {"emissiveStrength": 25.0}},
                    },
                    {
                        "pbrMetallicRoughness": {"baseColorFactor": [0.02, 0.02, 0.02, 1.0]},
                        "emissiveFactor": [0.8, 0.8, 0.8],
                        "extensions": {"KHR_materials_emissive_strength": {"emissiveStrength": 0.0}},
                    },
                ],
                "bufferViews": [
                    {"buffer": 0, "byteOffset": 0, "byteLength": len(pos_b)},
                    {"buffer": 0, "byteOffset": len(pos_b), "byteLength": len(nrm_b)},
                    {"buffer": 0, "byteOffset": len(pos_b) + len(nrm_b), "byteLength": len(idx_b)},
                ],
                "accessors": [
                    {"bufferView": 0, "componentType": 5126, "count": 4, "type": "VEC3"},
                    {"bufferView": 1, "componentType": 5126, "count": 4, "type": "VEC3"},
                    {"bufferView": 2, "componentType": 5123, "count": 6, "type": "SCALAR"},
                ],
                "buffers": [{"byteLength": len(bin_blob)}],
            }
            jb = json.dumps(gltf).encode("utf-8")
            jb += b" " * ((4 - len(jb) % 4) % 4)
            glb_path = Path(tmp) / "emissive_strength.glb"
            glb_path.write_bytes(
                struct.pack("<4sII", b"glTF", 2, 12 + 8 + len(jb) + 8 + len(bin_blob))
                + struct.pack("<II", len(jb), 0x4E4F534A) + jb
                + struct.pack("<II", len(bin_blob), 0x004E4942) + bin_blob
            )

            parts = load_glb(glb_path, y_up_to_z_up=False)
            (_, mat_dim), (_, mat_hdr), (_, mat_off) = parts
            self.assertAlmostEqual(mat_dim.emissive_strength, 0.06, places=5)
            self.assertAlmostEqual(mat_hdr.emissive_strength, 3.0, places=5)
            self.assertAlmostEqual(mat_off.emissive_strength, 0.0, places=6)

            with Renderer(160, 96, shadow_size=256, samples=1) as renderer:
                cam = Camera.look_at((0.0, -0.01, 4.2), (0.0, 0.0, 0.0), fov=45.0)
                sc = Scene(
                    sun=Sun(direction=(0.0, 0.0, 1.0), power=0.0),
                    ambient=0.0, fog=0.0, horizon=(0.0, 0.0, 0.0), zenith=(0.0, 0.0, 0.0),
                    pbr=True, fill_power=0.0, exposure=1.0,
                )
                sc.add(parts[0][0], mat_dim)
                sc.add(parts[1][0], mat_hdr)
                img = renderer.render(sc, cam)
                left_dim = int(img[48, 44, 0])
                right_hdr = int(img[48, 116, 0])
                self.assertGreater(right_hdr, left_dim + 120)

    def test_multi_texcoord_1_ao_lightmap_and_mask_shadow(self):
        with tempfile.TemporaryDirectory() as tmp:
            # Tiled baseColorTexture on TEXCOORD_0: warm ivory tile
            base_arr = np.full((16, 16, 3), [235, 225, 210], dtype=np.uint8)
            base_arr[:2, :] = [180, 170, 155]
            bbuf = io.BytesIO()
            Image.fromarray(base_arr, "RGB").save(bbuf, format="PNG")
            base_png = bbuf.getvalue()

            # Non-overlapping baked AO lightmap on TEXCOORD_1: left half dark (r=8), right half bright (r=255)
            ao_arr = np.zeros((16, 16, 3), dtype=np.uint8)
            ao_arr[:, :8, 0] = 8
            ao_arr[:, 8:, 0] = 255
            abuf = io.BytesIO()
            Image.fromarray(ao_arr, "RGB").save(abuf, format="PNG")
            ao_png = abuf.getvalue()

            # Cutout MASK texture sampled via TEXCOORD_1: left half opaque, right half alpha=0 hole
            mask_arr = np.zeros((16, 16, 4), dtype=np.uint8)
            mask_arr[:, :8] = [220, 180, 60, 255]
            mask_arr[:, 8:] = [220, 180, 60, 0]
            mbuf = io.BytesIO()
            Image.fromarray(mask_arr, "RGBA").save(mbuf, format="PNG")
            mask_png = mbuf.getvalue()

            positions = np.array([[-1.0, -1.0, 0.0], [1.0, -1.0, 0.0], [1.0, 1.0, 0.0], [-1.0, 1.0, 0.0]], dtype=np.float32)
            normals = np.array([[0.0, 0.0, 1.0]] * 4, dtype=np.float32)
            # TEXCOORD_0 tiles 4x4 across the quad (so a naive 0..1 AO read on TEXCOORD_0 would stripe 4 times!)
            uv0 = np.array([[0.0, 4.0], [4.0, 4.0], [4.0, 0.0], [0.0, 0.0]], dtype=np.float32)
            # TEXCOORD_1 uses normalized UNSIGNED_SHORT (5123) 0..65535 spanning the quad once (non-overlapping lightmap)
            uv1_u16 = np.array([[0, 65535], [65535, 65535], [65535, 0], [0, 0]], dtype=np.uint16)
            indices = np.array([0, 1, 2, 0, 2, 3], dtype=np.uint16)

            chunks = [positions.tobytes(), normals.tobytes(), uv0.tobytes(), uv1_u16.tobytes(), indices.tobytes(), base_png, ao_png, mask_png]
            bvs, padded, cur = [], [], 0
            for piece in chunks:
                bvs.append({"buffer": 0, "byteOffset": cur, "byteLength": len(piece)})
                pad = (4 - len(piece) % 4) % 4
                padded.append(piece + (b"\x00" * pad))
                cur += len(piece) + pad
            bin_blob = b"".join(padded)

            gltf = {
                "asset": {"version": "2.0"},
                "scene": 0,
                "scenes": [{"nodes": [0, 1]}],
                "nodes": [{"mesh": 0}, {"mesh": 1}],
                "meshes": [
                    {"primitives": [{"attributes": {"POSITION": 0, "NORMAL": 1, "TEXCOORD_0": 2, "TEXCOORD_1": 3}, "indices": 4, "material": 0}]},
                    {"primitives": [{"attributes": {"POSITION": 0, "NORMAL": 1, "TEXCOORD_0": 2, "TEXCOORD_1": 3}, "indices": 4, "material": 1}]},
                ],
                "images": [
                    {"bufferView": 5, "mimeType": "image/png"},
                    {"bufferView": 6, "mimeType": "image/png"},
                    {"bufferView": 7, "mimeType": "image/png"},
                ],
                "textures": [{"source": 0}, {"source": 1}, {"source": 2}],
                "materials": [
                    {
                        "pbrMetallicRoughness": {
                            "baseColorTexture": {"index": 0, "texCoord": 0},
                            "metallicFactor": 0.0,
                            "roughnessFactor": 0.85,
                        },
                        "occlusionTexture": {"index": 1, "texCoord": 1, "strength": 1.0},
                    },
                    {
                        "pbrMetallicRoughness": {
                            "baseColorTexture": {"index": 2, "texCoord": 1},
                            "metallicFactor": 0.1,
                            "roughnessFactor": 0.5,
                        },
                        "alphaMode": "MASK",
                        "alphaCutoff": 0.5,
                    },
                ],
                "bufferViews": bvs,
                "accessors": [
                    {"bufferView": 0, "componentType": 5126, "count": 4, "type": "VEC3"},
                    {"bufferView": 1, "componentType": 5126, "count": 4, "type": "VEC3"},
                    {"bufferView": 2, "componentType": 5126, "count": 4, "type": "VEC2"},
                    {"bufferView": 3, "componentType": 5123, "count": 4, "type": "VEC2", "normalized": True},
                    {"bufferView": 4, "componentType": 5123, "count": 6, "type": "SCALAR"},
                ],
                "buffers": [{"byteLength": len(bin_blob)}],
            }
            jb = json.dumps(gltf).encode("utf-8")
            jb += b" " * ((4 - len(jb) % 4) % 4)
            glb_path = Path(tmp) / "texcoord1_ao_lightmap.glb"
            glb_path.write_bytes(
                struct.pack("<4sII", b"glTF", 2, 12 + 8 + len(jb) + 8 + len(bin_blob))
                + struct.pack("<II", len(jb), 0x4E4F534A) + jb
                + struct.pack("<II", len(bin_blob), 0x004E4942) + bin_blob
            )

            (ao_mesh, ao_mat), (mask_mesh, mask_mat) = load_glb(glb_path, y_up_to_z_up=False)
            self.assertIsNotNone(ao_mesh.uvs)
            self.assertIsNotNone(ao_mesh.uvs1)
            self.assertEqual(ao_mesh.uvs1.shape, (6, 2))
            self.assertEqual(ao_mat.base_uv_set, 0)
            self.assertEqual(ao_mat.occlusion_uv_set, 1)
            self.assertEqual(mask_mat.base_uv_set, 1)

            with Renderer(128, 128, shadow_size=512, samples=1) as renderer:
                # 1) Pure IBL lighting: left half (u1 < 0.5, including u1=0.35 where tiled u0 wraps to >0.5!) must stay dark from TEXCOORD_1 AO!
                cam = Camera.look_at((0.0, -0.01, 2.6), (0.0, 0.0, 0.0), fov=45.0)
                sc_ao = Scene(
                    sun=Sun(direction=(0.0, 0.0, 1.0), power=0.0),
                    ambient=0.85, fog=0.0, horizon=(0.8, 0.85, 0.9), zenith=(0.9, 0.95, 1.0),
                    pbr=True, fill_power=0.0, exposure=1.2,
                )
                sc_ao.add(ao_mesh, ao_mat)
                img_ao = renderer.render(sc_ao, cam)
                # Column 50 corresponds to u1 ~= 0.35 (where 4x tiled u0 = 1.4 -> frac 0.4, and col 46 is u1 ~= 0.30 -> 4x u0 = 1.2; col 54 is u1 ~= 0.40 -> 4x u0 = 1.6 > 0.5!)
                occluded_left_at_u0_gt_half = int(img_ao[64, 54].mean())
                unoccluded_right = int(img_ao[64, 88].mean())
                self.assertGreater(unoccluded_right, occluded_left_at_u0_gt_half + 70)

                # 2) TEXCOORD_1 MASK cutout shadow casting onto receiver floor
                cam_sh = Camera.look_at((0.0, -2.6, 1.2), (0.0, 0.0, -0.5), fov=45.0)
                sc_sh = Scene(
                    sun=Sun(direction=(0.0, 0.0, 1.0), power=3.5, color=(1.0, 1.0, 1.0)),
                    ambient=0.18, fog=0.0, horizon=(0.1, 0.1, 0.1), zenith=(0.1, 0.1, 0.1),
                    pbr=True, fill_power=0.0,
                )
                sc_sh.add(box(4.0, 4.0, 0.1), Material("#ffffff", roughness=0.9), position=(0.0, 0.0, -0.6))
                sc_sh.add(mask_mesh, mask_mat, position=(0.0, 0.0, 1.8))
                img_sh = renderer.render(sc_sh, cam_sh)
                # Floor right of x=0 (under TEXCOORD_1 alpha=0 hole) is lit; floor left of x=0 is shadowed
                self.assertGreater(int(img_sh[70, 86].mean()), int(img_sh[70, 42].mean()) + 40)

    def test_punctual_lights_directional_point_and_spot_pbr_and_classic(self):
        # Matte white receiver floor spanning [-3, 3] x [-3, 3] at z=0 (top at z=0.0) with zero-radiance HDR env map
        floor_mesh = box(6.0, 6.0, 0.2)
        floor_mat = Material("#f2f2f2", roughness=0.75, metallic=0.0, clearcoat=0.45, clearcoat_roughness=0.1)
        dark_env = EnvironmentMap.from_array(np.zeros((4, 8, 3), dtype=np.float32))
        cam = Camera.look_at((0.0, -0.02, 5.2), (0.0, 0.0, 0.0), fov=56.0)

        with Renderer(128, 128, shadow_size=256, samples=1) as renderer:
            # 1) Point light on left (-1.4, 0, 0.9) with finite range=2.1m: left side bright red, right side outside range -> strictly 0!
            sc_pt = Scene(
                sun=Sun(direction=(0.0, 0.0, 1.0), power=0.0),
                ambient=0.0, fog=0.0, horizon=(0.0, 0.0, 0.0), zenith=(0.0, 0.0, 0.0),
                pbr=True, fill_power=0.0, env_map=dark_env, env_background=False,
                lights=[PunctualLight.point((-1.4, 0.0, 0.9), color=(1.0, 0.08, 0.05), intensity=10.0, range=2.1)],
            )
            sc_pt.add(floor_mesh, floor_mat, position=(0.0, 0.0, -0.2))
            img_pt = renderer.render(sc_pt, cam)
            left_red = int(img_pt[64, 34, 0])
            right_out_of_range = int(img_pt[64, 102, 0])
            self.assertGreater(left_red, 120)
            self.assertEqual(right_out_of_range, 0)

            # 2) Tight Spot light at (1.3, 0.0, 1.6) aiming straight down (0, 0, -1) with outerConeAngle=0.34 rad:
            #    spot pool radius on z=0 is 1.6 * tan(0.34) ~= 0.57m around x=+1.3, leaving center/left strictly 0!
            sc_sp = Scene(
                sun=Sun(direction=(0.0, 0.0, 1.0), power=0.0),
                ambient=0.0, fog=0.0, horizon=(0.0, 0.0, 0.0), zenith=(0.0, 0.0, 0.0),
                pbr=True, fill_power=0.0, env_map=dark_env, env_background=False,
                lights=[
                    PunctualLight.spot(
                        (1.3, 0.0, 1.6),
                        (0.0, 0.0, -1.0),
                        color=(0.05, 1.0, 0.15),
                        intensity=18.0,
                        inner_cone_angle=0.10,
                        outer_cone_angle=0.34,
                    )
                ],
            )
            sc_sp.add(floor_mesh, floor_mat, position=(0.0, 0.0, -0.2))
            img_sp = renderer.render(sc_sp, cam)
            spot_center_green = int(img_sp[64, 92, 1])
            outside_cone_left = int(img_sp[64, 36, 1])
            self.assertGreater(spot_center_green, 130)
            self.assertEqual(outside_cone_left, 0)

            # 3) Directional PunctualLight shining downward-right (0.6, 0.0, -0.8) in BOTH PBR and classic (pbr=False) modes
            dir_light = PunctualLight.directional((0.6, 0.0, -0.8), color="#3388ff", intensity=3.5)
            for use_pbr in (True, False):
                sc_dir = Scene(
                    sun=Sun(direction=(0.0, 0.0, 1.0), power=0.0),
                    ambient=0.0, fog=0.0, horizon=(0.0, 0.0, 0.0), zenith=(0.0, 0.0, 0.0),
                    pbr=use_pbr, fill_power=0.0,
                    lights=[dir_light],
                )
                sc_dir.add(floor_mesh, floor_mat, position=(0.0, 0.0, -0.2))
                img_dir = renderer.render(sc_dir, cam)
                self.assertGreater(int(img_dir[64, 64, 2]), int(img_dir[64, 64, 0]) + 60)

    def test_load_glb_khr_lights_punctual_transforms_y_up_and_add_asset(self):
        with tempfile.TemporaryDirectory() as tmp:
            # Build a Y-up glTF 2.0 scene with a floor mesh (XZ plane at y=0 -> Z-up XY plane at z=0)
            # and three KHR_lights_punctual nodes:
            #   - Light 0 (directional): rotated -90 deg about +X so local -Z (0, 0, -1) points along -Y in glTF -> -Z in Ashen Z-up!
            #   - Light 1 (point): at glTF (-1.5, 1.1, 0.0) -> Ashen Z-up (-1.5, 0.0, 1.1)
            #   - Light 2 (spot): at glTF (1.5, 1.5, 0.0), rotated -90 deg about +X -> Ashen Z-up (1.5, 0.0, 1.5) aiming (0, 0, -1)
            positions = np.array(
                [[-3.0, 0.0, -3.0], [3.0, 0.0, -3.0], [3.0, 0.0, 3.0], [-3.0, 0.0, 3.0]],
                dtype=np.float32,
            )
            normals = np.array([[0.0, 1.0, 0.0]] * 4, dtype=np.float32)
            # Winding in Y-up: (0, 2, 1), (0, 3, 2) has +Y normal -> +Z normal after y_up_to_z_up
            indices = np.array([0, 2, 1, 0, 3, 2], dtype=np.uint16)
            pos_b, nrm_b, idx_b = positions.tobytes(), normals.tobytes(), indices.tobytes()
            pad = b"\x00" * ((4 - len(idx_b) % 4) % 4)
            bin_blob = pos_b + nrm_b + idx_b + pad

            s45 = math.sqrt(0.5)
            gltf = {
                "asset": {"version": "2.0"},
                "extensionsUsed": ["KHR_lights_punctual"],
                "extensionsRequired": ["KHR_lights_punctual"],
                "extensions": {
                    "KHR_lights_punctual": {
                        "lights": [
                            {"name": "KeyDir", "type": "directional", "color": [0.1, 0.1, 1.0], "intensity": 0.6},
                            {"name": "LeftRedPoint", "type": "point", "color": [1.0, 0.05, 0.05], "intensity": 12.0, "range": 2.3},
                            {
                                "name": "RightGreenSpot",
                                "type": "spot",
                                "color": [0.05, 1.0, 0.1],
                                "intensity": 20.0,
                                "range": 4.0,
                                "spot": {"innerConeAngle": 0.12, "outerConeAngle": 0.42},
                            },
                        ]
                    }
                },
                "scene": 0,
                "scenes": [{"nodes": [0, 1, 2, 3]}],
                "nodes": [
                    {"mesh": 0},
                    {"rotation": [-s45, 0.0, 0.0, s45], "extensions": {"KHR_lights_punctual": {"light": 0}}},
                    {"translation": [-1.5, 1.1, 0.0], "extensions": {"KHR_lights_punctual": {"light": 1}}},
                    {
                        "translation": [1.5, 1.5, 0.0],
                        "rotation": [-s45, 0.0, 0.0, s45],
                        "extensions": {"KHR_lights_punctual": {"light": 2}},
                    },
                ],
                "meshes": [{"primitives": [{"attributes": {"POSITION": 0, "NORMAL": 1}, "indices": 2, "material": 0}]}],
                "materials": [{"pbrMetallicRoughness": {"baseColorFactor": [0.92, 0.92, 0.92, 1.0], "metallicFactor": 0.0, "roughnessFactor": 0.7}}],
                "bufferViews": [
                    {"buffer": 0, "byteOffset": 0, "byteLength": len(pos_b)},
                    {"buffer": 0, "byteOffset": len(pos_b), "byteLength": len(nrm_b)},
                    {"buffer": 0, "byteOffset": len(pos_b) + len(nrm_b), "byteLength": len(idx_b)},
                ],
                "accessors": [
                    {"bufferView": 0, "componentType": 5126, "count": 4, "type": "VEC3"},
                    {"bufferView": 1, "componentType": 5126, "count": 4, "type": "VEC3"},
                    {"bufferView": 2, "componentType": 5123, "count": 6, "type": "SCALAR"},
                ],
                "buffers": [{"byteLength": len(bin_blob)}],
            }
            jb = json.dumps(gltf).encode("utf-8")
            jb += b" " * ((4 - len(jb) % 4) % 4)
            glb_path = Path(tmp) / "punctual_lights.glb"
            glb_path.write_bytes(
                struct.pack("<4sII", b"glTF", 2, 12 + 8 + len(jb) + 8 + len(bin_blob))
                + struct.pack("<II", len(jb), 0x4E4F534A) + jb
                + struct.pack("<II", len(bin_blob), 0x004E4942) + bin_blob
            )

            parts = load_glb(glb_path, y_up_to_z_up=True)
            self.assertIsInstance(parts, list)
            self.assertIsInstance(parts, GlbAsset)
            self.assertEqual(len(parts), 1)
            self.assertEqual(len(parts.lights), 3)

            l_dir, l_pt, l_sp = parts.lights
            self.assertEqual(l_dir.type, "directional")
            self.assertTrue(np.allclose(l_dir.direction, (0.0, 0.0, -1.0), atol=1e-5))
            self.assertEqual(l_pt.type, "point")
            self.assertTrue(np.allclose(l_pt.position, (-1.5, 0.0, 1.1), atol=1e-5))
            self.assertAlmostEqual(l_pt.range, 2.3, places=5)
            self.assertEqual(l_sp.type, "spot")
            self.assertTrue(np.allclose(l_sp.position, (1.5, 0.0, 1.5), atol=1e-5))
            self.assertTrue(np.allclose(l_sp.direction, (0.0, 0.0, -1.0), atol=1e-5))

            # Verify return_lights=True and center+scale propagation
            parts_scaled, lights_scaled = load_glb(glb_path, scale=0.5, center=True, return_lights=True)
            self.assertEqual(len(parts_scaled), 1)
            self.assertEqual(len(lights_scaled), 3)
            self.assertTrue(np.allclose(lights_scaled[1].position, (-0.75, 0.0, 0.55), atol=1e-5))
            self.assertAlmostEqual(lights_scaled[1].range, 1.15, places=5)

            # Render via scene.add_asset(..., rotation=(0,0,180)) which rotates left red (-X) to (+X) and right green (+X) to (-X)!
            with Renderer(128, 128, shadow_size=256, samples=1) as renderer:
                cam = Camera.look_at((0.0, -0.02, 5.2), (0.0, 0.0, 0.0), fov=56.0)
                sc = Scene(
                    sun=Sun(direction=(0.0, 0.0, 1.0), power=0.0),
                    ambient=0.0, fog=0.0, horizon=(0.0, 0.0, 0.0), zenith=(0.0, 0.0, 0.0),
                    pbr=True, fill_power=0.0,
                )
                sc.add_asset(parts, rotation=(0.0, 0.0, 180.0))
                self.assertEqual(len(sc.lights), 3)
                img = renderer.render(sc, cam)
                # After 180 deg Z rotation: left side (-X, col ~34) has green spotlight; right side (+X, col ~94) has red point light; middle has blue directional!
                self.assertGreater(int(img[64, 34, 1]), int(img[64, 34, 0]) + 70)
                self.assertGreater(int(img[64, 94, 0]), int(img[64, 94, 1]) + 70)
                self.assertGreater(int(img[64, 64, 2]), 35)


    def test_gltf_tangent_vec4_mikktspace_and_mirrored_handedness(self):
        with tempfile.TemporaryDirectory() as tmp:
            # Normal map with strong +Y (green=245 -> upward normal tilt) and +X (red=195 -> rightward tilt)
            nmap = np.full((8, 8, 3), [195, 245, 185], dtype=np.uint8)
            nbuf = io.BytesIO()
            Image.fromarray(nmap, "RGB").save(nbuf, format="PNG")
            norm_png = nbuf.getvalue()

            # Two coplanar quads in XY plane facing +Z:
            # Quad 0 (left, x in [-2.2, -0.2]): standard UVs u: 0->1 (+X), v: 1->0 (+Y), tangent=(+1, 0, 0, +1)
            # Quad 1 (right, x in [0.2, 2.2]): mirrored UVs u: 1->0 (+X -> dP/du = -X!), v: 1->0 (+Y), tangent=(-1, 0, 0, -1)
            positions = np.array([
                [-2.2, -1.0, 0.0], [-0.2, -1.0, 0.0], [-0.2, 1.0, 0.0], [-2.2, 1.0, 0.0],
                [0.2, -1.0, 0.0], [2.2, -1.0, 0.0], [2.2, 1.0, 0.0], [0.2, 1.0, 0.0],
            ], dtype=np.float32)
            normals = np.array([[0.0, 0.0, 1.0]] * 8, dtype=np.float32)
            uvs = np.array([
                [0.0, 1.0], [1.0, 1.0], [1.0, 0.0], [0.0, 0.0],
                [1.0, 1.0], [0.0, 1.0], [0.0, 0.0], [1.0, 0.0],
            ], dtype=np.float32)
            tangents = np.array([
                [1.0, 0.0, 0.0, 1.0], [1.0, 0.0, 0.0, 1.0], [1.0, 0.0, 0.0, 1.0], [1.0, 0.0, 0.0, 1.0],
                [-1.0, 0.0, 0.0, -1.0], [-1.0, 0.0, 0.0, -1.0], [-1.0, 0.0, 0.0, -1.0], [-1.0, 0.0, 0.0, -1.0],
            ], dtype=np.float32)
            indices = np.array([0, 1, 2, 0, 2, 3, 4, 5, 6, 4, 6, 7], dtype=np.uint16)

            chunks = [positions.tobytes(), normals.tobytes(), uvs.tobytes(), tangents.tobytes(), indices.tobytes(), norm_png]
            bvs, padded, cur = [], [], 0
            for piece in chunks:
                bvs.append({"buffer": 0, "byteOffset": cur, "byteLength": len(piece)})
                pad = (4 - len(piece) % 4) % 4
                padded.append(piece + (b"\x00" * pad))
                cur += len(piece) + pad
            bin_blob = b"".join(padded)

            gltf = {
                "asset": {"version": "2.0"},
                "scene": 0,
                "scenes": [{"nodes": [0]}],
                "nodes": [{"mesh": 0}],
                "meshes": [{
                    "primitives": [{
                        "attributes": {"POSITION": 0, "NORMAL": 1, "TEXCOORD_0": 2, "TANGENT": 3},
                        "indices": 4,
                        "material": 0,
                    }]
                }],
                "images": [{"bufferView": 5, "mimeType": "image/png"}],
                "textures": [{"source": 0}],
                "materials": [{
                    "pbrMetallicRoughness": {"baseColorFactor": [0.85, 0.85, 0.85, 1.0], "metallicFactor": 0.0, "roughnessFactor": 0.45},
                    "normalTexture": {"index": 0, "scale": 1.0},
                }],
                "bufferViews": bvs,
                "accessors": [
                    {"bufferView": 0, "componentType": 5126, "count": 8, "type": "VEC3"},
                    {"bufferView": 1, "componentType": 5126, "count": 8, "type": "VEC3"},
                    {"bufferView": 2, "componentType": 5126, "count": 8, "type": "VEC2"},
                    {"bufferView": 3, "componentType": 5126, "count": 8, "type": "VEC4"},
                    {"bufferView": 4, "componentType": 5123, "count": 12, "type": "SCALAR"},
                ],
                "buffers": [{"byteLength": len(bin_blob)}],
            }
            jb = json.dumps(gltf).encode("utf-8")
            jb += b" " * ((4 - len(jb) % 4) % 4)
            glb_path = Path(tmp) / "tangent_mikkt.glb"
            glb_path.write_bytes(
                struct.pack("<4sII", b"glTF", 2, 12 + 8 + len(jb) + 8 + len(bin_blob))
                + struct.pack("<II", len(jb), 0x4E4F534A) + jb
                + struct.pack("<II", len(bin_blob), 0x004E4942) + bin_blob
            )

            parts = load_glb(glb_path, y_up_to_z_up=False)
            mesh, mat = parts[0]
            self.assertIsNotNone(mesh.tangents)
            self.assertEqual(mesh.tangents.shape, (12, 4))
            self.assertTrue(np.allclose(mesh.tangents[:6, 3], 1.0))
            self.assertTrue(np.allclose(mesh.tangents[6:, 3], -1.0))

            # Verify Mesh.compute_tangents() reproduces identical handedness (+1 on unmirrored quad, -1 on mirrored quad)
            recomputed = Mesh(mesh.positions, mesh.normals, mesh.uvs).compute_tangents()
            self.assertTrue(np.allclose(recomputed.tangents, mesh.tangents, atol=1e-5))

            # Light coming from +Y (top): both quads have +G (upward) normal tilt, so BOTH must catch bright +Y light!
            with Renderer(160, 96, shadow_size=256, samples=1) as renderer:
                cam = Camera.look_at((0.0, -0.01, 4.2), (0.0, 0.0, 0.0), fov=45.0)
                sc_top = Scene(
                    sun=Sun(direction=(0.0, 0.88, 0.47), power=3.2, color=(1.0, 1.0, 1.0)),
                    ambient=0.0, fog=0.0, horizon=(0.0, 0.0, 0.0), zenith=(0.0, 0.0, 0.0),
                    pbr=True, fill_power=0.0,
                )
                sc_top.add(mesh, mat)
                img_top = renderer.render(sc_top, cam)

                sc_bot = Scene(
                    sun=Sun(direction=(0.0, -0.88, 0.47), power=3.2, color=(1.0, 1.0, 1.0)),
                    ambient=0.0, fog=0.0, horizon=(0.0, 0.0, 0.0), zenith=(0.0, 0.0, 0.0),
                    pbr=True, fill_power=0.0,
                )
                sc_bot.add(mesh, mat)
                img_bot = renderer.render(sc_bot, cam)

                # Both unmirrored left quad (col 44) and mirrored right quad (col 116) tilt toward +Y, so +Y sun >> -Y sun on BOTH!
                self.assertGreater(int(img_top[48, 44].mean()), int(img_bot[48, 44].mean()) + 55)
                self.assertGreater(int(img_top[48, 116].mean()), int(img_bot[48, 116].mean()) + 55)

    def test_khr_materials_ior_and_transmission_dielectric_glass(self):
        # Verify Khronos KHR_materials_ior F0 formula including ior=0.0 infinite-IOR compatibility mode
        self.assertAlmostEqual(Material("#ffffff", ior=1.5).dielectric_f0(), 0.04, places=6)
        self.assertAlmostEqual(Material("#ffffff", ior=1.0).dielectric_f0(), 0.0, places=6)
        self.assertAlmostEqual(Material("#ffffff", ior=0.0).dielectric_f0(), 1.0, places=6)
        self.assertAlmostEqual(Material("#ffffff", ior=2.42).dielectric_f0(), (1.42 / 3.42) ** 2, places=6)

        with tempfile.TemporaryDirectory() as tmp:
            # Transmission mask texture: left half R=255 (clear transmissive glass), right half R=0 (opaque white ceramic)
            tr_arr = np.zeros((16, 16, 3), dtype=np.uint8)
            tr_arr[:, :8, 0] = 255
            tbuf = io.BytesIO()
            Image.fromarray(tr_arr, "RGB").save(tbuf, format="PNG")
            tr_png = tbuf.getvalue()

            positions = np.array([[-1.2, -1.2, 0.0], [1.2, -1.2, 0.0], [1.2, 1.2, 0.0], [-1.2, 1.2, 0.0]], dtype=np.float32)
            normals = np.array([[0.0, 0.0, 1.0]] * 4, dtype=np.float32)
            uvs = np.array([[0.0, 1.0], [1.0, 1.0], [1.0, 0.0], [0.0, 0.0]], dtype=np.float32)
            indices = np.array([0, 1, 2, 0, 2, 3], dtype=np.uint16)

            chunks = [positions.tobytes(), normals.tobytes(), uvs.tobytes(), indices.tobytes(), tr_png]
            bvs, padded, cur = [], [], 0
            for piece in chunks:
                bvs.append({"buffer": 0, "byteOffset": cur, "byteLength": len(piece)})
                pad = (4 - len(piece) % 4) % 4
                padded.append(piece + (b"\x00" * pad))
                cur += len(piece) + pad
            bin_blob = b"".join(padded)

            gltf = {
                "asset": {"version": "2.0"},
                "extensionsUsed": ["KHR_materials_ior", "KHR_materials_transmission"],
                "extensionsRequired": ["KHR_materials_ior", "KHR_materials_transmission"],
                "scene": 0,
                "scenes": [{"nodes": [0]}],
                "nodes": [{"mesh": 0}],
                "meshes": [{"primitives": [{"attributes": {"POSITION": 0, "NORMAL": 1, "TEXCOORD_0": 2}, "indices": 3, "material": 0}]}],
                "images": [{"bufferView": 4, "mimeType": "image/png"}],
                "textures": [{"source": 0}],
                "materials": [{
                    "pbrMetallicRoughness": {"baseColorFactor": [1.0, 1.0, 1.0, 1.0], "metallicFactor": 0.0, "roughnessFactor": 0.06},
                    "extensions": {
                        "KHR_materials_ior": {"ior": 1.52},
                        "KHR_materials_transmission": {"transmissionFactor": 0.96, "transmissionTexture": {"index": 0}},
                    },
                }],
                "bufferViews": bvs,
                "accessors": [
                    {"bufferView": 0, "componentType": 5126, "count": 4, "type": "VEC3"},
                    {"bufferView": 1, "componentType": 5126, "count": 4, "type": "VEC3"},
                    {"bufferView": 2, "componentType": 5126, "count": 4, "type": "VEC2"},
                    {"bufferView": 3, "componentType": 5123, "count": 6, "type": "SCALAR"},
                ],
                "buffers": [{"byteLength": len(bin_blob)}],
            }
            jb = json.dumps(gltf).encode("utf-8")
            jb += b" " * ((4 - len(jb) % 4) % 4)
            glb_path = Path(tmp) / "glass_transmission.glb"
            glb_path.write_bytes(
                struct.pack("<4sII", b"glTF", 2, 12 + 8 + len(jb) + 8 + len(bin_blob))
                + struct.pack("<II", len(jb), 0x4E4F534A) + jb
                + struct.pack("<II", len(bin_blob), 0x004E4942) + bin_blob
            )

            parts = load_glb(glb_path, y_up_to_z_up=False)
            glass_mesh, glass_mat = parts[0]
            self.assertAlmostEqual(glass_mat.ior, 1.52, places=5)
            self.assertAlmostEqual(glass_mat.transmission, 0.96, places=5)
            self.assertIsNotNone(glass_mat.transmission_texture)

            with Renderer(128, 128, shadow_size=256, samples=2) as renderer:
                cam = Camera.look_at((0.0, -0.01, 3.2), (0.0, 0.0, 0.0), fov=45.0)
                # Place a vivid crimson emissive backdrop behind the glass pane (z = -0.8) and keep front lighting dark:
                # Left half (transmissive R=255) transmits the bright crimson backdrop; right half (opaque R=0) blocks it!
                sc = Scene(
                    sun=Sun(direction=(0.0, 0.0, 1.0), power=0.15, color=(1.0, 1.0, 1.0)),
                    ambient=0.02, fog=0.0, horizon=(0.01, 0.01, 0.01), zenith=(0.01, 0.01, 0.01),
                    pbr=True, fill_power=0.0,
                )
                sc.add(
                    box(3.0, 3.0, 0.1),
                    Material("#200000", roughness=0.5, emissive="#ff1410", emissive_strength=3.5),
                    position=(0.0, 0.0, -0.9),
                    casts_shadow=False,
                )
                sc.add(glass_mesh, glass_mat, position=(0.0, 0.0, 0.2))
                img = renderer.render(sc, cam)
                left_transmitted = img[64, 42]
                right_opaque = img[64, 86]
                self.assertGreater(int(left_transmitted[0]), int(left_transmitted[2]) + 110)
                self.assertGreater(int(left_transmitted[0]), int(right_opaque[0]) + 100)

                # Also verify high-IOR (2.42) vs unit-IOR (1.0) normal-incidence Fresnel specular reflection of an HDR emitter at +Z
                hdr_z = np.zeros((32, 64, 3), dtype=np.float32)
                hdr_z[:6, :] = [18.0, 18.0, 18.0]  # bright zenith cap around +Z
                emap = EnvironmentMap.from_array(hdr_z)
                dark_dielectric_10 = Material("#010101", roughness=0.05, metallic=0.0, ior=1.0)
                dark_dielectric_24 = Material("#010101", roughness=0.05, metallic=0.0, ior=2.42)
                sc_10 = Scene(sun=Sun(power=0.0), ambient=0.0, fog=0.0, pbr=True, fill_power=0.0, env_map=emap, env_background=False)
                sc_10.add(glass_mesh, dark_dielectric_10)
                sc_24 = Scene(sun=Sun(power=0.0), ambient=0.0, fog=0.0, pbr=True, fill_power=0.0, env_map=emap, env_background=False)
                sc_24.add(glass_mesh, dark_dielectric_24)
                px_10 = int(renderer.render(sc_10, cam)[64, 64].mean())
                px_24 = int(renderer.render(sc_24, cam)[64, 64].mean())
                self.assertGreater(px_24, px_10 + 70)


    def test_khr_materials_sheen_charlie_cloth_and_textures(self):
        from PIL import Image
        import io as _io

        with tempfile.TemporaryDirectory() as tmp:
            # Left half bright cyan sheen color (alpha=210 -> rough), right half magenta sheen color (alpha=40 -> sharper rim)
            tex_arr = np.zeros((16, 16, 4), dtype=np.uint8)
            tex_arr[:, :8, :] = [20, 245, 255, 210]
            tex_arr[:, 8:, :] = [255, 30, 220, 45]
            png_buf = _io.BytesIO()
            Image.fromarray(tex_arr, mode="RGBA").save(png_buf, format="PNG")
            png_bytes = png_buf.getvalue()

            pos = np.array([[-1.0, -1.0, 0.0], [1.0, -1.0, 0.0], [1.0, 1.0, 0.0], [-1.0, 1.0, 0.0]], dtype="<f4").tobytes()
            nrm = np.array([[0.0, 0.0, 1.0]] * 4, dtype="<f4").tobytes()
            uvs = np.array([[0.0, 1.0], [1.0, 1.0], [1.0, 0.0], [0.0, 0.0]], dtype="<f4").tobytes()
            idx = np.array([0, 1, 2, 0, 2, 3], dtype="<u2").tobytes()
            idx_pad = idx + b"\x00" * ((4 - len(idx) % 4) % 4)
            png_off = len(pos) + len(nrm) + len(uvs) + len(idx_pad)
            bin_blob = pos + nrm + uvs + idx_pad + png_bytes
            bin_blob += b"\x00" * ((4 - len(bin_blob) % 4) % 4)

            gltf = {
                "asset": {"version": "2.0"},
                "extensionsUsed": ["KHR_materials_sheen", "KHR_texture_transform"],
                "extensionsRequired": ["KHR_materials_sheen", "KHR_texture_transform"],
                "scene": 0,
                "scenes": [{"nodes": [0]}],
                "nodes": [{"mesh": 0}],
                "materials": [{
                    "pbrMetallicRoughness": {
                        "baseColorFactor": [0.03, 0.03, 0.03, 1.0],
                        "metallicFactor": 0.0,
                        "roughnessFactor": 0.9,
                    },
                    "extensions": {
                        "KHR_materials_sheen": {
                            "sheenColorFactor": [0.95, 0.95, 1.0],
                            "sheenRoughnessFactor": 0.85,
                            "sheenColorTexture": {
                                "index": 0,
                                "extensions": {"KHR_texture_transform": {"scale": [1.0, 1.0], "offset": [0.0, 0.0]}},
                            },
                            "sheenRoughnessTexture": {"index": 0},
                        }
                    },
                }],
                "textures": [{"source": 0}],
                "images": [{"bufferView": 4, "mimeType": "image/png"}],
                "meshes": [{"primitives": [{"attributes": {"POSITION": 0, "NORMAL": 1, "TEXCOORD_0": 2}, "indices": 3, "material": 0}]}],
                "bufferViews": [
                    {"buffer": 0, "byteOffset": 0, "byteLength": len(pos)},
                    {"buffer": 0, "byteOffset": len(pos), "byteLength": len(nrm)},
                    {"buffer": 0, "byteOffset": len(pos) + len(nrm), "byteLength": len(uvs)},
                    {"buffer": 0, "byteOffset": len(pos) + len(nrm) + len(uvs), "byteLength": len(idx)},
                    {"buffer": 0, "byteOffset": png_off, "byteLength": len(png_bytes)},
                ],
                "accessors": [
                    {"bufferView": 0, "componentType": 5126, "count": 4, "type": "VEC3", "min": [-1.0, -1.0, 0.0], "max": [1.0, 1.0, 0.0]},
                    {"bufferView": 1, "componentType": 5126, "count": 4, "type": "VEC3"},
                    {"bufferView": 2, "componentType": 5126, "count": 4, "type": "VEC2"},
                    {"bufferView": 3, "componentType": 5123, "count": 6, "type": "SCALAR"},
                ],
                "buffers": [{"byteLength": len(bin_blob)}],
            }
            jb = json.dumps(gltf).encode("utf-8")
            jb += b" " * ((4 - len(jb) % 4) % 4)
            glb_path = Path(tmp) / "velvet_sheen.glb"
            glb_path.write_bytes(
                struct.pack("<4sII", b"glTF", 2, 12 + 8 + len(jb) + 8 + len(bin_blob))
                + struct.pack("<II", len(jb), 0x4E4F534A) + jb
                + struct.pack("<II", len(bin_blob), 0x004E4942) + bin_blob
            )

            parts = load_glb(glb_path, y_up_to_z_up=False)
            quad_mesh, velvet_mat = parts[0]
            self.assertIn("KHR_materials_sheen", ashen_core.SUPPORTED_GLTF_EXTENSIONS)
            self.assertAlmostEqual(velvet_mat.sheen_color[0], 0.95, places=5)
            self.assertAlmostEqual(velvet_mat.sheen_roughness, 0.85, places=5)
            self.assertIsNotNone(velvet_mat.sheen_color_texture)
            self.assertIsNotNone(velvet_mat.sheen_roughness_texture)

            with Renderer(128, 128, shadow_size=256, samples=2) as renderer:
                # Grazing retro-reflection angle (same-side V & L so sin(theta_H) -> 0.96) to accentuate Charlie microfiber sheen
                cam = Camera.look_at((0.0, -2.0, 0.65), (0.0, 0.0, 0.0), fov=42.0)
                sun = Sun(direction=(0.0, -0.92, 0.39), power=4.5, color=(1.0, 1.0, 1.0))
                sc_sheen = Scene(sun=sun, ambient=0.04, fog=0.0, pbr=True, fill_power=0.0)
                sc_sheen.add(quad_mesh, velvet_mat)
                sc_plain = Scene(sun=sun, ambient=0.04, fog=0.0, pbr=True, fill_power=0.0)
                sc_plain.add(quad_mesh, Material("#080808", roughness=0.9, metallic=0.0, specular=0.0))

                img_sheen = renderer.render(sc_sheen, cam)
                img_plain = renderer.render(sc_plain, cam)
                left_px = img_sheen[64, 42]
                right_px = img_sheen[64, 86]
                plain_px = img_plain[64, 42]
                # Left half is cyan-dominated (G/B >> R); right half is magenta-dominated (R/B >> G); both brighter than plain dark cloth
                self.assertGreater(int(left_px[1]), int(left_px[0]) + 40)
                self.assertGreater(int(right_px[0]), int(right_px[1]) + 40)
                self.assertGreater(int(left_px[2]), int(plain_px[2]) + 35)

    def test_khr_materials_specular_factor_tint_and_distinct_textures(self):
        from PIL import Image
        import io as _io

        with tempfile.TemporaryDirectory() as tmp:
            # Distinct dimensions to exercise packed RGBA resampling:
            # specularColorTexture (8x8 RGB): warm gold [255, 110, 15]
            col_arr = np.full((8, 8, 3), [255, 110, 15], dtype=np.uint8)
            col_buf = _io.BytesIO()
            Image.fromarray(col_arr, mode="RGB").save(col_buf, format="PNG")
            col_png = col_buf.getvalue()

            # specularTexture (16x16 RGBA): left half alpha=255 (reflective), right half alpha=0 (anti-reflective coated!)
            fac_arr = np.full((16, 16, 4), 255, dtype=np.uint8)
            fac_arr[:, 8:, 3] = 0
            fac_buf = _io.BytesIO()
            Image.fromarray(fac_arr, mode="RGBA").save(fac_buf, format="PNG")
            fac_png = fac_buf.getvalue()

            pos = np.array([[-1.0, -1.0, 0.0], [1.0, -1.0, 0.0], [1.0, 1.0, 0.0], [-1.0, 1.0, 0.0]], dtype="<f4").tobytes()
            nrm = np.array([[0.0, 0.0, 1.0]] * 4, dtype="<f4").tobytes()
            uvs = np.array([[0.0, 1.0], [1.0, 1.0], [1.0, 0.0], [0.0, 0.0]], dtype="<f4").tobytes()
            idx = np.array([0, 1, 2, 0, 2, 3], dtype="<u2").tobytes()
            idx_pad = idx + b"\x00" * ((4 - len(idx) % 4) % 4)
            col_off = len(pos) + len(nrm) + len(uvs) + len(idx_pad)
            col_pad = col_png + b"\x00" * ((4 - len(col_png) % 4) % 4)
            fac_off = col_off + len(col_pad)
            bin_blob = pos + nrm + uvs + idx_pad + col_pad + fac_png
            bin_blob += b"\x00" * ((4 - len(bin_blob) % 4) % 4)

            gltf = {
                "asset": {"version": "2.0"},
                "extensionsUsed": ["KHR_materials_specular"],
                "extensionsRequired": ["KHR_materials_specular"],
                "scene": 0,
                "scenes": [{"nodes": [0]}],
                "nodes": [{"mesh": 0}],
                "materials": [{
                    "pbrMetallicRoughness": {
                        "baseColorFactor": [0.0, 0.0, 0.0, 1.0],
                        "metallicFactor": 0.0,
                        "roughnessFactor": 0.05,
                    },
                    "extensions": {
                        "KHR_materials_specular": {
                            "specularFactor": 1.0,
                            "specularColorFactor": [1.8, 1.2, 0.5],
                            "specularColorTexture": {"index": 0},
                            "specularTexture": {"index": 1},
                        }
                    },
                }],
                "textures": [{"source": 0}, {"source": 1}],
                "images": [
                    {"bufferView": 4, "mimeType": "image/png"},
                    {"bufferView": 5, "mimeType": "image/png"},
                ],
                "meshes": [{"primitives": [{"attributes": {"POSITION": 0, "NORMAL": 1, "TEXCOORD_0": 2}, "indices": 3, "material": 0}]}],
                "bufferViews": [
                    {"buffer": 0, "byteOffset": 0, "byteLength": len(pos)},
                    {"buffer": 0, "byteOffset": len(pos), "byteLength": len(nrm)},
                    {"buffer": 0, "byteOffset": len(pos) + len(nrm), "byteLength": len(uvs)},
                    {"buffer": 0, "byteOffset": len(pos) + len(nrm) + len(uvs), "byteLength": len(idx)},
                    {"buffer": 0, "byteOffset": col_off, "byteLength": len(col_png)},
                    {"buffer": 0, "byteOffset": fac_off, "byteLength": len(fac_png)},
                ],
                "accessors": [
                    {"bufferView": 0, "componentType": 5126, "count": 4, "type": "VEC3", "min": [-1.0, -1.0, 0.0], "max": [1.0, 1.0, 0.0]},
                    {"bufferView": 1, "componentType": 5126, "count": 4, "type": "VEC3"},
                    {"bufferView": 2, "componentType": 5126, "count": 4, "type": "VEC2"},
                    {"bufferView": 3, "componentType": 5123, "count": 6, "type": "SCALAR"},
                ],
                "buffers": [{"byteLength": len(bin_blob)}],
            }
            jb = json.dumps(gltf).encode("utf-8")
            jb += b" " * ((4 - len(jb) % 4) % 4)
            glb_path = Path(tmp) / "coated_specular.glb"
            glb_path.write_bytes(
                struct.pack("<4sII", b"glTF", 2, 12 + 8 + len(jb) + 8 + len(bin_blob))
                + struct.pack("<II", len(jb), 0x4E4F534A) + jb
                + struct.pack("<II", len(bin_blob), 0x004E4942) + bin_blob
            )

            parts = load_glb(glb_path, y_up_to_z_up=False)
            pane_mesh, spec_mat = parts[0]
            self.assertIn("KHR_materials_specular", ashen_core.SUPPORTED_GLTF_EXTENSIONS)
            self.assertAlmostEqual(spec_mat.specular, 1.0, places=5)
            self.assertAlmostEqual(spec_mat.specular_color[0], 1.8, places=5)
            self.assertIsNotNone(spec_mat.specular_color_texture)
            self.assertIsNotNone(spec_mat.specular_texture)

            with Renderer(128, 128, shadow_size=256, samples=2) as renderer:
                hdr_z = np.full((32, 64, 3), 24.0, dtype=np.float32)
                emap = EnvironmentMap.from_array(hdr_z)
                cam = Camera.look_at((0.0, -0.01, 3.0), (0.0, 0.0, 0.0), fov=45.0)
                sc = Scene(sun=Sun(power=0.0), ambient=0.0, fog=0.0, pbr=True, fill_power=0.0, env_map=emap, env_background=False)
                sc.add(pane_mesh, spec_mat)
                img = renderer.render(sc, cam)
                left_spec = img[64, 42]   # specularTexture alpha=255 -> strong warm gold specular reflection
                right_ar = img[64, 86]    # specularTexture alpha=0   -> anti-reflective zero specular
                self.assertGreater(int(left_spec[0]), int(left_spec[2]) + 85)
                self.assertGreater(int(left_spec[0]), int(right_ar[0]) + 100)
                self.assertLess(int(right_ar.max()), 30)


    def test_khr_materials_volume_beer_lambert_and_thickness_texture(self):
        from PIL import Image
        import io as _io

        with tempfile.TemporaryDirectory() as tmp:
            # Left half thin (.g = 10 -> near-zero absorption), right half thick (.g = 255 -> strong Beer-Lambert emerald absorption)
            vol_arr = np.zeros((16, 16, 3), dtype=np.uint8)
            vol_arr[:, :, 0] = 255
            vol_arr[:, :8, 1] = 10
            vol_arr[:, 8:, 1] = 255
            vbuf = _io.BytesIO()
            Image.fromarray(vol_arr, mode="RGB").save(vbuf, format="PNG")
            vol_png = vbuf.getvalue()

            pos = np.array([[-1.2, -1.2, 0.0], [1.2, -1.2, 0.0], [1.2, 1.2, 0.0], [-1.2, 1.2, 0.0]], dtype="<f4").tobytes()
            nrm = np.array([[0.0, 0.0, 1.0]] * 4, dtype="<f4").tobytes()
            uvs = np.array([[0.0, 1.0], [1.0, 1.0], [1.0, 0.0], [0.0, 0.0]], dtype="<f4").tobytes()
            idx = np.array([0, 1, 2, 0, 2, 3], dtype="<u2").tobytes()
            idx_pad = idx + b"\x00" * ((4 - len(idx) % 4) % 4)
            png_off = len(pos) + len(nrm) + len(uvs) + len(idx_pad)
            bin_blob = pos + nrm + uvs + idx_pad + vol_png
            bin_blob += b"\x00" * ((4 - len(bin_blob) % 4) % 4)

            gltf = {
                "asset": {"version": "2.0"},
                "extensionsUsed": ["KHR_materials_transmission", "KHR_materials_volume", "KHR_materials_ior"],
                "extensionsRequired": ["KHR_materials_transmission", "KHR_materials_volume", "KHR_materials_ior"],
                "scene": 0,
                "scenes": [{"nodes": [0]}],
                "nodes": [{"mesh": 0, "scale": [1.0, 1.0, 1.0]}],
                "materials": [{
                    "pbrMetallicRoughness": {"baseColorFactor": [1.0, 1.0, 1.0, 1.0], "metallicFactor": 0.0, "roughnessFactor": 0.05},
                    "extensions": {
                        "KHR_materials_ior": {"ior": 1.52},
                        "KHR_materials_transmission": {"transmissionFactor": 1.0, "transmissionTexture": {"index": 0}},
                        "KHR_materials_volume": {
                            "thicknessFactor": 2.0,
                            "thicknessTexture": {"index": 0},
                            "attenuationDistance": 0.5,
                            "attenuationColor": [0.02, 0.92, 0.15],
                        },
                    },
                }],
                "textures": [{"source": 0}],
                "images": [{"bufferView": 4, "mimeType": "image/png"}],
                "meshes": [{"primitives": [{"attributes": {"POSITION": 0, "NORMAL": 1, "TEXCOORD_0": 2}, "indices": 3, "material": 0}]}],
                "bufferViews": [
                    {"buffer": 0, "byteOffset": 0, "byteLength": len(pos)},
                    {"buffer": 0, "byteOffset": len(pos), "byteLength": len(nrm)},
                    {"buffer": 0, "byteOffset": len(pos) + len(nrm), "byteLength": len(uvs)},
                    {"buffer": 0, "byteOffset": len(pos) + len(nrm) + len(uvs), "byteLength": len(idx)},
                    {"buffer": 0, "byteOffset": png_off, "byteLength": len(vol_png)},
                ],
                "accessors": [
                    {"bufferView": 0, "componentType": 5126, "count": 4, "type": "VEC3", "min": [-1.2, -1.2, 0.0], "max": [1.2, 1.2, 0.0]},
                    {"bufferView": 1, "componentType": 5126, "count": 4, "type": "VEC3"},
                    {"bufferView": 2, "componentType": 5126, "count": 4, "type": "VEC2"},
                    {"bufferView": 3, "componentType": 5123, "count": 6, "type": "SCALAR"},
                ],
                "buffers": [{"byteLength": len(bin_blob)}],
            }
            jb = json.dumps(gltf).encode("utf-8")
            jb += b" " * ((4 - len(jb) % 4) % 4)
            glb_path = Path(tmp) / "volume_glass.glb"
            glb_path.write_bytes(
                struct.pack("<4sII", b"glTF", 2, 12 + 8 + len(jb) + 8 + len(bin_blob))
                + struct.pack("<II", len(jb), 0x4E4F534A) + jb
                + struct.pack("<II", len(bin_blob), 0x004E4942) + bin_blob
            )

            parts = load_glb(glb_path, y_up_to_z_up=False)
            pane_mesh, vol_mat = parts[0]
            self.assertIn("KHR_materials_volume", ashen_core.SUPPORTED_GLTF_EXTENSIONS)
            self.assertAlmostEqual(vol_mat.thickness, 2.0, places=5)
            self.assertAlmostEqual(vol_mat.attenuation_distance, 0.5, places=5)
            self.assertAlmostEqual(vol_mat.attenuation_color[1], 0.92, places=5)

            with Renderer(128, 128, shadow_size=256, samples=2) as renderer:
                cam = Camera.look_at((0.0, -0.01, 2.8), (0.0, 0.0, 0.0), fov=45.0)
                sc = Scene(sun=Sun(direction=(0.0, -0.2, 0.98), power=3.2, color=(1.0, 1.0, 1.0)), ambient=0.4, fog=0.0, pbr=True, fill_power=0.0)
                # Bright white backdrop behind z=0 glass pane
                sc.add(box(4.0, 4.0, 0.2), Material("#ffffff", roughness=0.8, metallic=0.0), position=(0.0, 0.0, -0.8))
                sc.add(pane_mesh, vol_mat, position=(0.0, 0.0, 0.0))
                img = renderer.render(sc, cam)
                thin_left = img[64, 40]   # .g = 10 -> minimal absorption -> bright neutral white
                thick_right = img[64, 88] # .g = 255 -> strong Beer-Lambert red/blue absorption -> vivid emerald green (G >> R)
                self.assertGreater(int(thin_left[0]), int(thick_right[0]) + 80)
                self.assertGreater(int(thick_right[1]), int(thick_right[0]) + 80)

    def test_khr_materials_unlit_and_iridescence_thin_film(self):
        from PIL import Image
        import io as _io

        with tempfile.TemporaryDirectory() as tmp:
            # Iridescence thickness map (16x16): left half .g = 40 (~210nm), right half .g = 220 (~465nm) -> distinct interference hues!
            ir_arr = np.full((16, 16, 3), 255, dtype=np.uint8)
            ir_arr[:, :8, 1] = 40
            ir_arr[:, 8:, 1] = 220
            ibuf = _io.BytesIO()
            Image.fromarray(ir_arr, mode="RGB").save(ibuf, format="PNG")
            ir_png = ibuf.getvalue()

            pos = np.array([[-1.0, -1.0, 0.0], [1.0, -1.0, 0.0], [1.0, 1.0, 0.0], [-1.0, 1.0, 0.0]], dtype="<f4").tobytes()
            nrm = np.array([[0.0, 0.0, 1.0]] * 4, dtype="<f4").tobytes()
            uvs = np.array([[0.0, 1.0], [1.0, 1.0], [1.0, 0.0], [0.0, 0.0]], dtype="<f4").tobytes()
            idx = np.array([0, 1, 2, 0, 2, 3], dtype="<u2").tobytes()
            idx_pad = idx + b"\x00" * ((4 - len(idx) % 4) % 4)
            png_off = len(pos) + len(nrm) + len(uvs) + len(idx_pad)
            bin_blob = pos + nrm + uvs + idx_pad + ir_png
            bin_blob += b"\x00" * ((4 - len(bin_blob) % 4) % 4)

            gltf = {
                "asset": {"version": "2.0"},
                "extensionsUsed": ["KHR_materials_unlit", "KHR_materials_iridescence"],
                "extensionsRequired": ["KHR_materials_unlit", "KHR_materials_iridescence"],
                "scene": 0,
                "scenes": [{"nodes": [0, 1]}],
                "nodes": [{"mesh": 0}, {"mesh": 1}],
                "materials": [
                    {
                        "pbrMetallicRoughness": {"baseColorFactor": [0.85, 0.12, 0.25, 1.0]},
                        "extensions": {"KHR_materials_unlit": {}},
                    },
                    {
                        "pbrMetallicRoughness": {"baseColorFactor": [0.55, 0.55, 0.58, 1.0], "metallicFactor": 0.90, "roughnessFactor": 0.05},
                        "extensions": {
                            "KHR_materials_iridescence": {
                                "iridescenceFactor": 1.0,
                                "iridescenceIor": 1.65,
                                "iridescenceThicknessMinimum": 150.0,
                                "iridescenceThicknessMaximum": 500.0,
                                "iridescenceTexture": {"index": 0},
                                "iridescenceThicknessTexture": {"index": 0},
                            }
                        },
                    },
                ],
                "textures": [{"source": 0}],
                "images": [{"bufferView": 4, "mimeType": "image/png"}],
                "meshes": [
                    {"primitives": [{"attributes": {"POSITION": 0, "NORMAL": 1, "TEXCOORD_0": 2}, "indices": 3, "material": 0}]},
                    {"primitives": [{"attributes": {"POSITION": 0, "NORMAL": 1, "TEXCOORD_0": 2}, "indices": 3, "material": 1}]},
                ],
                "bufferViews": [
                    {"buffer": 0, "byteOffset": 0, "byteLength": len(pos)},
                    {"buffer": 0, "byteOffset": len(pos), "byteLength": len(nrm)},
                    {"buffer": 0, "byteOffset": len(pos) + len(nrm), "byteLength": len(uvs)},
                    {"buffer": 0, "byteOffset": len(pos) + len(nrm) + len(uvs), "byteLength": len(idx)},
                    {"buffer": 0, "byteOffset": png_off, "byteLength": len(ir_png)},
                ],
                "accessors": [
                    {"bufferView": 0, "componentType": 5126, "count": 4, "type": "VEC3", "min": [-1.0, -1.0, 0.0], "max": [1.0, 1.0, 0.0]},
                    {"bufferView": 1, "componentType": 5126, "count": 4, "type": "VEC3"},
                    {"bufferView": 2, "componentType": 5126, "count": 4, "type": "VEC2"},
                    {"bufferView": 3, "componentType": 5123, "count": 6, "type": "SCALAR"},
                ],
                "buffers": [{"byteLength": len(bin_blob)}],
            }
            jb = json.dumps(gltf).encode("utf-8")
            jb += b" " * ((4 - len(jb) % 4) % 4)
            glb_path = Path(tmp) / "unlit_irid.glb"
            glb_path.write_bytes(
                struct.pack("<4sII", b"glTF", 2, 12 + 8 + len(jb) + 8 + len(bin_blob))
                + struct.pack("<II", len(jb), 0x4E4F534A) + jb
                + struct.pack("<II", len(bin_blob), 0x004E4942) + bin_blob
            )

            parts = load_glb(glb_path, y_up_to_z_up=False)
            unlit_mesh, unlit_mat = parts[0]
            irid_mesh, irid_mat = parts[1]
            self.assertIn("KHR_materials_unlit", ashen_core.SUPPORTED_GLTF_EXTENSIONS)
            self.assertIn("KHR_materials_iridescence", ashen_core.SUPPORTED_GLTF_EXTENSIONS)
            self.assertTrue(unlit_mat.unlit)
            self.assertAlmostEqual(irid_mat.iridescence, 1.0, places=5)
            self.assertAlmostEqual(irid_mat.iridescence_ior, 1.65, places=5)

            with Renderer(128, 128, shadow_size=256, samples=2) as renderer:
                cam = Camera.look_at((0.0, -0.01, 2.4), (0.0, 0.0, 0.0), fov=45.0)
                # 1. Pitch-black zero-light scene: unlit material still emits exact vivid crimson sRGB!
                sc_dark = Scene(sun=Sun(power=0.0), ambient=0.0, fog=0.0, pbr=True, fill_power=0.0)
                sc_dark.add(unlit_mesh, unlit_mat)
                px_unlit = renderer.render(sc_dark, cam)[64, 64]
                self.assertGreater(int(px_unlit[0]), 210)
                self.assertLess(int(px_unlit[1]), 115)

                # 2. Neutral white HDR environment: thin-film iridescence splits left vs right thickness bands into distinct spectral colors!
                emap = EnvironmentMap.from_array(np.full((32, 64, 3), 2.2, dtype=np.float32))
                sc_irid = Scene(sun=Sun(power=0.0), ambient=0.0, fog=0.0, pbr=True, fill_power=0.0, env_map=emap, env_background=False)
                sc_irid.add(irid_mesh, irid_mat)
                img_irid = renderer.render(sc_irid, cam)
                left_film = img_irid[64, 42].astype(int)
                right_film = img_irid[64, 86].astype(int)
                # Non-neutral chromatic interference (R, G, B diverge strongly) AND left vs right thickness bands differ significantly!
                self.assertGreater(int(np.ptp(left_film)) + int(np.ptp(right_film)), 45)
                self.assertGreater(int(np.abs(left_film - right_film).max()), 35)


    def test_khr_materials_anisotropy_brushed_metal_rotation_and_texture(self):
        from PIL import Image
        import io as _io

        with tempfile.TemporaryDirectory() as tmp:
            # 16x16 linear anisotropyTexture:
            # Left half (.rg = (255, 128) -> +X tangent, .b = 255 -> strength 1.0)
            # Right half (.rg = (128, 255) -> +Y bitangent, .b = 255 -> strength 1.0)
            an_arr = np.zeros((16, 16, 3), dtype=np.uint8)
            an_arr[:, :8, :] = [255, 128, 255]
            an_arr[:, 8:, :] = [128, 255, 255]
            abuf = _io.BytesIO()
            Image.fromarray(an_arr, mode="RGB").save(abuf, format="PNG")
            an_png = abuf.getvalue()

            pos = np.array([[-1.2, -1.2, 0.0], [1.2, -1.2, 0.0], [1.2, 1.2, 0.0], [-1.2, 1.2, 0.0]], dtype="<f4").tobytes()
            nrm = np.array([[0.0, 0.0, 1.0]] * 4, dtype="<f4").tobytes()
            uvs = np.array([[0.0, 1.0], [1.0, 1.0], [1.0, 0.0], [0.0, 0.0]], dtype="<f4").tobytes()
            tan = np.array([[1.0, 0.0, 0.0, 1.0]] * 4, dtype="<f4").tobytes()
            idx = np.array([0, 1, 2, 0, 2, 3], dtype="<u2").tobytes()
            idx_pad = idx + b"\x00" * ((4 - len(idx) % 4) % 4)
            png_off = len(pos) + len(nrm) + len(uvs) + len(tan) + len(idx_pad)
            bin_blob = pos + nrm + uvs + tan + idx_pad + an_png
            bin_blob += b"\x00" * ((4 - len(bin_blob) % 4) % 4)

            gltf = {
                "asset": {"version": "2.0"},
                "extensionsUsed": ["KHR_materials_anisotropy"],
                "extensionsRequired": ["KHR_materials_anisotropy"],
                "scene": 0,
                "scenes": [{"nodes": [0]}],
                "nodes": [{"mesh": 0}],
                "materials": [{
                    "pbrMetallicRoughness": {
                        "baseColorFactor": [0.90, 0.90, 0.92, 1.0],
                        "metallicFactor": 1.0,
                        "roughnessFactor": 0.14,
                    },
                    "extensions": {
                        "KHR_materials_anisotropy": {
                            "anisotropyStrength": 0.92,
                            "anisotropyRotation": 0.0,
                            "anisotropyTexture": {"index": 0},
                        }
                    },
                }],
                "textures": [{"source": 0}],
                "images": [{"bufferView": 5, "mimeType": "image/png"}],
                "meshes": [{"primitives": [{"attributes": {"POSITION": 0, "NORMAL": 1, "TEXCOORD_0": 2, "TANGENT": 3}, "indices": 4, "material": 0}]}],
                "bufferViews": [
                    {"buffer": 0, "byteOffset": 0, "byteLength": len(pos)},
                    {"buffer": 0, "byteOffset": len(pos), "byteLength": len(nrm)},
                    {"buffer": 0, "byteOffset": len(pos) + len(nrm), "byteLength": len(uvs)},
                    {"buffer": 0, "byteOffset": len(pos) + len(nrm) + len(uvs), "byteLength": len(tan)},
                    {"buffer": 0, "byteOffset": len(pos) + len(nrm) + len(uvs) + len(tan), "byteLength": len(idx)},
                    {"buffer": 0, "byteOffset": png_off, "byteLength": len(an_png)},
                ],
                "accessors": [
                    {"bufferView": 0, "componentType": 5126, "count": 4, "type": "VEC3", "min": [-1.2, -1.2, 0.0], "max": [1.2, 1.2, 0.0]},
                    {"bufferView": 1, "componentType": 5126, "count": 4, "type": "VEC3"},
                    {"bufferView": 2, "componentType": 5126, "count": 4, "type": "VEC2"},
                    {"bufferView": 3, "componentType": 5126, "count": 4, "type": "VEC4"},
                    {"bufferView": 4, "componentType": 5123, "count": 6, "type": "SCALAR"},
                ],
                "buffers": [{"byteLength": len(bin_blob)}],
            }
            jb = json.dumps(gltf).encode("utf-8")
            jb += b" " * ((4 - len(jb) % 4) % 4)
            glb_path = Path(tmp) / "anisotropy_metal.glb"
            glb_path.write_bytes(
                struct.pack("<4sII", b"glTF", 2, 12 + 8 + len(jb) + 8 + len(bin_blob))
                + struct.pack("<II", len(jb), 0x4E4F534A) + jb
                + struct.pack("<II", len(bin_blob), 0x004E4942) + bin_blob
            )

            parts = load_glb(glb_path, y_up_to_z_up=False)
            quad_mesh, aniso_mat = parts[0]
            self.assertIn("KHR_materials_anisotropy", ashen_core.SUPPORTED_GLTF_EXTENSIONS)
            self.assertAlmostEqual(aniso_mat.anisotropy, 0.92, places=5)
            self.assertAlmostEqual(aniso_mat.anisotropy_rotation, 0.0, places=5)
            self.assertIsNotNone(aniso_mat.anisotropy_texture)

            with Renderer(128, 128, shadow_size=256, samples=1) as renderer:
                # Place camera on +Z and sun tilted along +Y (so H has strong +Y component, BdotH != 0, TdotH ~ 0):
                # Left half (aniso T = +X, so at along +X, ab=0.02 along +Y): ab*TdotH ~ 0, at*BdotH = big -> wide streak along X, dim at +Y tilt?
                # Wait: D_GGX_anisotropic has f = (ab * TdotH, at * BdotH, a2 * NdotH).
                # When H tilts along +Y (TdotH = 0, BdotH = 0.45):
                #   Left half (aniso T = +X -> at=0.85, ab=0.02): f.y = 0.85 * 0.45 = 0.382 -> w2 = a2 / f^2 is SMALL (narrow along +Y, wide along +X)!
                #   Right half (aniso T = +Y -> anisotropicT = +Y, anisotropicB = -X): TdotH = 0.45, BdotH = 0 -> f.x = ab * 0.45 = 0.009 -> w2 is HUGE (elongated highlight stretches along +Y)!
                cam = Camera.look_at((0.0, -0.01, 2.8), (0.0, 0.0, 0.0), fov=45.0)
                sun_y = Sun(direction=(0.0, 0.72, 0.69), power=6.0, color=(1.0, 1.0, 1.0))
                sc0 = Scene(sun=sun_y, ambient=0.0, fog=0.0, horizon=(0.0, 0.0, 0.0), zenith=(0.0, 0.0, 0.0), pbr=True, fill_power=0.0)
                sc0.add(quad_mesh, aniso_mat)
                img0 = renderer.render(sc0, cam)
                left0 = int(img0[46, 52].mean())
                right0 = int(img0[46, 76].mean())
                self.assertGreater(right0, left0 + 75)

                # Rotate anisotropy by pi/2 radians counter-clockwise: left and right orientations swap!
                from dataclasses import replace as _replace
                mat_rot = _replace(aniso_mat, anisotropy_rotation=math.pi * 0.5)
                sc_rot = Scene(sun=sun_y, ambient=0.0, fog=0.0, horizon=(0.0, 0.0, 0.0), zenith=(0.0, 0.0, 0.0), pbr=True, fill_power=0.0)
                sc_rot.add(quad_mesh, mat_rot)
                img_rot = renderer.render(sc_rot, cam)
                left_rot = int(img_rot[46, 52].mean())
                right_rot = int(img_rot[46, 76].mean())
                self.assertGreater(left_rot, right_rot + 75)

                # Untangented procedural cylinder with anisotropy renders finite non-NaN brushed highlights
                sc_cyl = Scene(sun=Sun(direction=(0.5, -0.6, 0.62), power=3.5), ambient=0.15, fog=0.0, pbr=True)
                sc_cyl.add(cylinder(0.8, 1.4, sides=36), Material("#cccccc", roughness=0.18, metallic=1.0, anisotropy=0.85))
                img_cyl = renderer.render(sc_cyl, Camera.look_at((0.0, -2.8, 1.1), (0.0, 0.0, 0.7), fov=40.0))
                self.assertTrue(np.isfinite(img_cyl).all())
                self.assertGreater(int(img_cyl.max()), 150)

    def test_khr_materials_dispersion_chromatic_refraction_and_volume(self):
        # Verify Khronos Fraunhofer RGB IOR formula halfSpread = (ior - 1.0) * 0.025 * dispersion
        m_disp = Material("#ffffff", ior=1.8, transmission=1.0, dispersion=1.6)
        r_ior, g_ior, b_ior = m_disp.dispersive_iors()
        # halfSpread = 0.8 * 0.025 * 1.6 = 0.032
        self.assertAlmostEqual(r_ior, 1.8 - 0.032, places=6)
        self.assertAlmostEqual(g_ior, 1.8, places=6)
        self.assertAlmostEqual(b_ior, 1.8 + 0.032, places=6)
        # Extreme dispersion clamps Red IOR >= 1.0 per Khronos spec
        self.assertEqual(Material("#ffffff", ior=1.1, dispersion=500.0).dispersive_iors()[0], 1.0)

        with tempfile.TemporaryDirectory() as tmp:
            # Tilted refractive glass wedge/pane in front of a bright vertical white slit on pitch-black background
            pos = np.array([[-1.2, -1.2, 0.0], [1.2, -1.2, 0.0], [1.2, 1.2, 0.0], [-1.2, 1.2, 0.0]], dtype="<f4").tobytes()
            # Tilted normal pointing toward (-0.60, 0.0, 0.80) so rays refract horizontally in +X with Blue bending further than Red!
            nrm = np.array([[-0.60, 0.0, 0.80]] * 4, dtype="<f4").tobytes()
            idx = np.array([0, 1, 2, 0, 2, 3], dtype="<u2").tobytes()
            bin_blob = pos + nrm + idx + b"\x00" * ((4 - len(idx) % 4) % 4)

            gltf = {
                "asset": {"version": "2.0"},
                "extensionsUsed": [
                    "KHR_materials_ior",
                    "KHR_materials_transmission",
                    "KHR_materials_volume",
                    "KHR_materials_dispersion",
                ],
                "extensionsRequired": [
                    "KHR_materials_ior",
                    "KHR_materials_transmission",
                    "KHR_materials_volume",
                    "KHR_materials_dispersion",
                ],
                "scene": 0,
                "scenes": [{"nodes": [0]}],
                "nodes": [{"mesh": 0}],
                "materials": [{
                    "pbrMetallicRoughness": {"baseColorFactor": [1.0, 1.0, 1.0, 1.0], "metallicFactor": 0.0, "roughnessFactor": 0.045},
                    "extensions": {
                        "KHR_materials_ior": {"ior": 1.90},
                        "KHR_materials_transmission": {"transmissionFactor": 1.0},
                        "KHR_materials_volume": {"thicknessFactor": 1.4},
                        "KHR_materials_dispersion": {"dispersion": 4.0},
                    },
                }],
                "meshes": [{"primitives": [{"attributes": {"POSITION": 0, "NORMAL": 1}, "indices": 2, "material": 0}]}],
                "bufferViews": [
                    {"buffer": 0, "byteOffset": 0, "byteLength": len(pos)},
                    {"buffer": 0, "byteOffset": len(pos), "byteLength": len(nrm)},
                    {"buffer": 0, "byteOffset": len(pos) + len(nrm), "byteLength": len(idx)},
                ],
                "accessors": [
                    {"bufferView": 0, "componentType": 5126, "count": 4, "type": "VEC3", "min": [-1.2, -1.2, 0.0], "max": [1.2, 1.2, 0.0]},
                    {"bufferView": 1, "componentType": 5126, "count": 4, "type": "VEC3"},
                    {"bufferView": 2, "componentType": 5123, "count": 6, "type": "SCALAR"},
                ],
                "buffers": [{"byteLength": len(bin_blob)}],
            }
            jb = json.dumps(gltf).encode("utf-8")
            jb += b" " * ((4 - len(jb) % 4) % 4)
            glb_path = Path(tmp) / "prism_dispersion.glb"
            glb_path.write_bytes(
                struct.pack("<4sII", b"glTF", 2, 12 + 8 + len(jb) + 8 + len(bin_blob))
                + struct.pack("<II", len(jb), 0x4E4F534A) + jb
                + struct.pack("<II", len(bin_blob), 0x004E4942) + bin_blob
            )

            parts = load_glb(glb_path, y_up_to_z_up=False)
            prism_mesh, prism_mat = parts[0]
            self.assertIn("KHR_materials_dispersion", ashen_core.SUPPORTED_GLTF_EXTENSIONS)
            self.assertAlmostEqual(prism_mat.dispersion, 4.0, places=5)

            from dataclasses import replace as _replace
            achromatic_mat = _replace(prism_mat, dispersion=0.0)

            with Renderer(160, 96, shadow_size=256, samples=1) as renderer:
                cam = Camera.look_at((0.0, -0.01, 2.8), (0.0, 0.0, 0.0), fov=45.0)
                slit_mat = Material("#ffffff", unlit=True)

                sc_disp = Scene(sun=Sun(power=0.0), ambient=0.0, fog=0.0, horizon=(0.0, 0.0, 0.0), zenith=(0.0, 0.0, 0.0), pbr=True, fill_power=0.0)
                sc_disp.add(box(0.22, 2.2, 0.08), slit_mat, position=(0.35, 0.0, -1.0), casts_shadow=False)
                sc_disp.add(prism_mesh, prism_mat, position=(0.0, 0.0, 0.0))
                row_disp = renderer.render(sc_disp, cam)[48].astype(int)

                sc_achrom = Scene(sun=Sun(power=0.0), ambient=0.0, fog=0.0, horizon=(0.0, 0.0, 0.0), zenith=(0.0, 0.0, 0.0), pbr=True, fill_power=0.0)
                sc_achrom.add(box(0.22, 2.2, 0.08), slit_mat, position=(0.35, 0.0, -1.0), casts_shadow=False)
                sc_achrom.add(prism_mesh, achromatic_mat, position=(0.0, 0.0, 0.0))
                row_achrom = renderer.render(sc_achrom, cam)[48].astype(int)

                # Dispersive prism splits the white slit into strong Red-dominant (R - B > 90) and Blue-dominant (B - R > 90) fringes,
                # whereas dispersion=0.0 stays achromatic across the entire scanline (|R - B| < 5)!
                rb_diff_disp = row_disp[:, 0] - row_disp[:, 2]
                rb_diff_achrom = np.abs(row_achrom[:, 0] - row_achrom[:, 2])
                self.assertGreater(int(rb_diff_disp.max()), 90)
                self.assertLess(int(rb_diff_disp.min()), -90)
                self.assertLess(int(rb_diff_achrom.max()), 5)

    def test_16_sampler_opengl_core_ceiling_and_orm_packing(self):
        import re as _re
        from importlib.resources import files as _pkg_files

        frag_src = _pkg_files("ashen_core").joinpath("shaders/surface.frag").read_text(encoding="utf-8")
        samplers = _re.findall(r"^\s*uniform\s+sampler2D\s+(\w+)\s*;", frag_src, flags=_re.MULTILINE)
        self.assertLessEqual(len(samplers), 16, f"OpenGL 3.3 / macOS 4.1 Core strictly caps fragment samplers at 16; found {len(samplers)}: {samplers}")
        self.assertEqual(len(ashen_core.SUPPORTED_GLTF_EXTENSIONS), 14)

        # Verify distinct occlusion_texture (8x8) + metallic_roughness_texture (16x16) + anisotropy_texture (16x16) coexist without crosstalk
        occ_px = np.zeros((8, 8, 3), dtype=np.uint8)
        occ_px[:, :4, 0] = 20    # left half occluded (.r = 20)
        occ_px[:, 4:, 0] = 255   # right half unoccluded (.r = 255)
        mr_px = np.zeros((16, 16, 3), dtype=np.uint8)
        mr_px[:, :, 1] = 220     # high roughness (.g = 220)
        mr_px[:, :, 2] = 0       # dielectric (.b = 0)
        an_px = np.full((16, 16, 3), [255, 128, 255], dtype=np.uint8)

        occ_tm = TextureMap(8, 8, 3, occ_px.tobytes())
        mr_tm = TextureMap(16, 16, 3, mr_px.tobytes())
        an_tm = TextureMap(16, 16, 3, an_px.tobytes())
        pos = np.array([
            [-1.0, -1.0, 0.0], [1.0, -1.0, 0.0], [1.0, 1.0, 0.0],
            [-1.0, -1.0, 0.0], [1.0, 1.0, 0.0], [-1.0, 1.0, 0.0],
        ], dtype=np.float32)
        nrm = np.array([[0.0, 0.0, 1.0]] * 6, dtype=np.float32)
        uv0 = np.array([[0.0, 1.0], [1.0, 1.0], [1.0, 0.0], [0.0, 1.0], [1.0, 0.0], [0.0, 0.0]], dtype=np.float32)
        mesh = Mesh(pos, nrm, uvs=uv0).compute_tangents()
        mat = Material(
            "#e8e8e8",
            roughness=1.0,
            metallic=0.0,
            occlusion_texture=occ_tm,
            occlusion_strength=1.0,
            metallic_roughness_texture=mr_tm,
            anisotropy=0.75,
            anisotropy_texture=an_tm,
        )
        with Renderer(96, 96, shadow_size=128, samples=1) as renderer:
            sc = Scene(sun=Sun(power=0.0), ambient=0.85, fog=0.0, pbr=True, fill_power=0.0)
            sc.add(mesh, mat)
            img = renderer.render(sc, Camera.look_at((0.0, -0.01, 2.5), (0.0, 0.0, 0.0), fov=45.0))
            self.assertGreater(int(img[48, 68].mean()), int(img[48, 28].mean()) + 55)


    def test_khr_materials_diffuse_transmission_backlit_and_energy_conservation(self):
        from ashen_core import PunctualLight

        pos = np.array([
            [-1.0, -1.0, 0.0], [1.0, -1.0, 0.0], [1.0, 1.0, 0.0],
            [-1.0, -1.0, 0.0], [1.0, 1.0, 0.0], [-1.0, 1.0, 0.0],
        ], dtype=np.float32)
        nrm = np.array([[0.0, 0.0, 1.0]] * 6, dtype=np.float32)
        uv0 = np.array([[0.0, 1.0], [1.0, 1.0], [1.0, 0.0], [0.0, 1.0], [1.0, 0.0], [0.0, 0.0]], dtype=np.float32)
        quad = Mesh(pos, nrm, uvs=uv0)

        opaque_mat = Material("#3ca862", roughness=0.5, metallic=0.0, diffuse_transmission=0.0)
        translucent_mat = Material(
            "#3ca862",
            roughness=0.5,
            metallic=0.0,
            diffuse_transmission=0.88,
            diffuse_transmission_color=(0.18, 0.95, 0.36),
        )
        unlit_dt_mat = Material(
            "#101010",
            unlit=True,
            diffuse_transmission=1.0,
            diffuse_transmission_color=(1.0, 1.0, 1.0),
        )

        with Renderer(96, 96, shadow_size=128, samples=1) as renderer:
            cam = Camera.look_at((0.0, -0.01, 2.4), (0.0, 0.0, 0.0), fov=45.0)
            rear_light = PunctualLight.point(position=(0.0, 0.0, -1.2), color=(1.0, 0.9, 0.7), intensity=5.0, range=6.0)

            # 1) Back-lit opposite-hemisphere (-N) test: opaque stays dark, diffuse-transmissive glows strongly green!
            sc_op = Scene(sun=Sun(power=0.0), ambient=0.0, fog=0.0, horizon=(0, 0, 0), zenith=(0, 0, 0), pbr=True, fill_power=0.0, lights=(rear_light,))
            sc_op.add(quad, opaque_mat)
            px_op = renderer.render(sc_op, cam)[48, 48].astype(int)

            sc_dt = Scene(sun=Sun(power=0.0), ambient=0.0, fog=0.0, horizon=(0, 0, 0), zenith=(0, 0, 0), pbr=True, fill_power=0.0, lights=(rear_light,))
            sc_dt.add(quad, translucent_mat)
            px_dt = renderer.render(sc_dt, cam)[48, 48].astype(int)

            self.assertLessEqual(int(px_op.max()), 24)
            self.assertGreater(int(px_dt[1]), 120)
            self.assertGreater(int(px_dt[1]), int(px_dt[0]) + 40)

            # 2) KHR_materials_unlit exclusion: intense rear light must NOT alter unlit baseColor!
            sc_unlit = Scene(sun=Sun(power=0.0), ambient=0.0, fog=0.0, horizon=(0, 0, 0), zenith=(0, 0, 0), pbr=True, fill_power=0.0, lights=(rear_light,))
            sc_unlit.add(quad, unlit_dt_mat)
            px_unlit = renderer.render(sc_unlit, cam)[48, 48].astype(int)
            self.assertLess(int(px_unlit.max()), 25)

            # 3) Front-lit energy conservation: diffuse_transmission=0.88 scales front diffuse reflection down by (1 - 0.88)
            front_light = PunctualLight.directional(direction=(0.25, 0.0, -0.968), color=(1.0, 1.0, 1.0), intensity=2.6)
            sc_front_op = Scene(sun=Sun(power=0.0), ambient=0.0, fog=0.0, horizon=(0, 0, 0), zenith=(0, 0, 0), pbr=True, fill_power=0.0, lights=(front_light,))
            sc_front_op.add(quad, opaque_mat)
            px_front_op = renderer.render(sc_front_op, cam)[48, 48].astype(int)

            sc_front_dt = Scene(sun=Sun(power=0.0), ambient=0.0, fog=0.0, horizon=(0, 0, 0), zenith=(0, 0, 0), pbr=True, fill_power=0.0, lights=(front_light,))
            sc_front_dt.add(quad, translucent_mat)
            px_front_dt = renderer.render(sc_front_dt, cam)[48, 48].astype(int)
            self.assertGreater(int(px_front_op[1]), int(px_front_dt[1]) + 45)

    def test_khr_materials_diffuse_transmission_glb_roundtrip_and_volume_attenuation(self):
        # Left half of .a texture = 32 (low translucency), right half of .a texture = 255 (high translucency)
        dt_rgba = np.full((16, 16, 4), 255, dtype=np.uint8)
        dt_rgba[:, :8, 3] = 28
        dt_rgba[:, 8:, 3] = 255
        b0 = io.BytesIO()
        Image.fromarray(dt_rgba, mode="RGBA").save(b0, format="PNG")
        dt_png = b0.getvalue()

        # sRGB diffuseTransmissionColorTexture: pure warm amber-emerald [40, 245, 90]
        col_rgb = np.full((16, 16, 3), [40, 245, 90], dtype=np.uint8)
        b1 = io.BytesIO()
        Image.fromarray(col_rgb, mode="RGB").save(b1, format="PNG")
        col_png = b1.getvalue()

        pos = np.array([[-1.0, -1.0, 0.0], [1.0, -1.0, 0.0], [1.0, 1.0, 0.0], [-1.0, 1.0, 0.0]], dtype="<f4")
        nrm = np.array([[0.0, 0.0, 1.0]] * 4, dtype="<f4")
        uv0 = np.array([[0.0, 0.0], [0.0, 0.0], [0.0, 0.0], [0.0, 0.0]], dtype="<f4")
        uv1 = np.array([[0.0, 1.0], [1.0, 1.0], [1.0, 0.0], [0.0, 0.0]], dtype="<f4")
        idx = np.array([0, 1, 2, 0, 2, 3], dtype="<u2")

        parts_raw = [pos.tobytes(), nrm.tobytes(), uv0.tobytes(), uv1.tobytes(), idx.tobytes(), dt_png, col_png]
        chunks, bvs = [], []
        for raw in parts_raw:
            off = sum(len(c) for c in chunks)
            chunks.append(raw + b"\x00" * ((4 - len(raw) % 4) % 4))
            bvs.append({"buffer": 0, "byteOffset": off, "byteLength": len(raw)})
        bin_blob = b"".join(chunks)

        gltf = {
            "asset": {"version": "2.0"},
            "extensionsUsed": ["KHR_materials_diffuse_transmission", "KHR_materials_volume", "KHR_texture_transform"],
            "scene": 0,
            "scenes": [{"nodes": [0]}],
            "nodes": [{"mesh": 0}],
            "images": [{"bufferView": 5, "mimeType": "image/png"}, {"bufferView": 6, "mimeType": "image/png"}],
            "textures": [{"source": 0}, {"source": 1}],
            "materials": [{
                "pbrMetallicRoughness": {"baseColorFactor": [0.2, 0.2, 0.2, 1.0], "metallicFactor": 0.0, "roughnessFactor": 0.45},
                "extensions": {
                    "KHR_materials_diffuse_transmission": {
                        "diffuseTransmissionFactor": 0.92,
                        "diffuseTransmissionColorFactor": [0.9, 1.0, 0.8],
                        "diffuseTransmissionTexture": {
                            "index": 0,
                            "texCoord": 1,
                            "extensions": {"KHR_texture_transform": {"scale": [1.0, 1.0]}},
                        },
                        "diffuseTransmissionColorTexture": {"index": 1, "texCoord": 1},
                    },
                    "KHR_materials_volume": {
                        "thicknessFactor": 0.0,
                        "attenuationDistance": 0.5,
                        "attenuationColor": [0.15, 0.55, 0.25],
                    },
                },
            }],
            "meshes": [{"primitives": [{
                "attributes": {"POSITION": 0, "NORMAL": 1, "TEXCOORD_0": 2, "TEXCOORD_1": 3},
                "indices": 4,
                "material": 0,
            }]}],
            "bufferViews": bvs,
            "accessors": [
                {"bufferView": 0, "componentType": 5126, "count": 4, "type": "VEC3", "min": [-1, -1, 0], "max": [1, 1, 0]},
                {"bufferView": 1, "componentType": 5126, "count": 4, "type": "VEC3"},
                {"bufferView": 2, "componentType": 5126, "count": 4, "type": "VEC2"},
                {"bufferView": 3, "componentType": 5126, "count": 4, "type": "VEC2"},
                {"bufferView": 4, "componentType": 5123, "count": 6, "type": "SCALAR"},
            ],
            "buffers": [{"byteLength": len(bin_blob)}],
        }
        jb = json.dumps(gltf).encode("utf-8")
        jb += b" " * ((4 - len(jb) % 4) % 4)

        with tempfile.TemporaryDirectory() as tmp:
            glb_path = Path(tmp) / "dt_volume.glb"
            glb_path.write_bytes(
                struct.pack("<4sII", b"glTF", 2, 12 + 8 + len(jb) + 8 + len(bin_blob))
                + struct.pack("<II", len(jb), 0x4E4F534A) + jb
                + struct.pack("<II", len(bin_blob), 0x004E4942) + bin_blob
            )
            loaded = load_glb(glb_path, y_up_to_z_up=False)
            mesh, mat_thin = loaded[0]
            self.assertIn("KHR_materials_diffuse_transmission", ashen_core.SUPPORTED_GLTF_EXTENSIONS)
            self.assertAlmostEqual(mat_thin.diffuse_transmission, 0.92, places=5)
            self.assertEqual(mat_thin.diffuse_transmission_uv_set, 1)
            self.assertEqual(mat_thin.diffuse_transmission_color_uv_set, 1)

            from dataclasses import replace as _replace
            from ashen_core import PunctualLight
            mat_thick = _replace(mat_thin, thickness=1.1)

            with Renderer(128, 64, shadow_size=128, samples=1) as renderer:
                cam = Camera.look_at((0.0, -0.01, 2.4), (0.0, 0.0, 0.0), fov=45.0)
                rear = PunctualLight.directional(direction=(0.0, 0.0, 1.0), color=(1.0, 1.0, 1.0), intensity=2.8)

                sc_thin = Scene(sun=Sun(power=0.0), ambient=0.0, fog=0.0, horizon=(0, 0, 0), zenith=(0, 0, 0), pbr=True, fill_power=0.0, lights=(rear,))
                sc_thin.add(mesh, mat_thin)
                img_thin = renderer.render(sc_thin, cam)

                # Right half (.a=255 on TEXCOORD_1) transmits dramatically more green light than left half (.a=28)
                self.assertGreater(int(img_thin[32, 80, 1]), int(img_thin[32, 48, 1]) + 75)

                # Volumetric Beer-Lambert thickness=1.1 absorbs strongly compared to thin-walled thickness=0.0
                sc_thick = Scene(sun=Sun(power=0.0), ambient=0.0, fog=0.0, horizon=(0, 0, 0), zenith=(0, 0, 0), pbr=True, fill_power=0.0, lights=(rear,))
                sc_thick.add(mesh, mat_thick)
                img_thick = renderer.render(sc_thick, cam)
                self.assertGreater(int(img_thin[32, 80, 0]), int(img_thick[32, 80, 0]) + 15)
                self.assertGreater(int(img_thin[32, 80, 1]), int(img_thick[32, 80, 1]) + 8)

    def test_14_extensions_16_sampler_zero_crosstalk_matrix(self):
        from ashen_core import PunctualLight

        # Simultaneous independent textures on units 9 (.rgb), 10 (.rgb), and 12 (.rgba) with mismatched dimensions!
        cc_tm = TextureMap(8, 8, 3, np.full((8, 8, 3), [200, 0, 0], dtype=np.uint8).tobytes())
        cc_r_tm = TextureMap(12, 12, 3, np.full((12, 12, 3), [0, 60, 0], dtype=np.uint8).tobytes())
        ir_tm = TextureMap(10, 10, 3, np.full((10, 10, 3), [180, 0, 0], dtype=np.uint8).tobytes())
        ir_th_tm = TextureMap(16, 16, 3, np.full((16, 16, 3), [0, 190, 0], dtype=np.uint8).tobytes())
        tr_tm = TextureMap(8, 8, 3, np.full((8, 8, 3), [0, 0, 0], dtype=np.uint8).tobytes())
        th_tm = TextureMap(14, 14, 3, np.full((14, 14, 3), [0, 128, 0], dtype=np.uint8).tobytes())

        # dt_col_tm splits R->unit9.b (20), G->unit10.b (30), B->unit12.b (250 => pure cobalt blue transmission!)
        dt_col_px = np.full((20, 20, 3), [20, 30, 250], dtype=np.uint8)
        dt_col_tm = TextureMap(20, 20, 3, dt_col_px.tobytes())
        dt_fac_px = np.full((24, 24, 4), 255, dtype=np.uint8)
        dt_fac_px[:, :12, 3] = 0
        dt_fac_px[:, 12:, 3] = 255
        dt_fac_tm = TextureMap(24, 24, 4, dt_fac_px.tobytes())

        pos = np.array([
            [-1.0, -1.0, 0.0], [1.0, -1.0, 0.0], [1.0, 1.0, 0.0],
            [-1.0, -1.0, 0.0], [1.0, 1.0, 0.0], [-1.0, 1.0, 0.0],
        ], dtype=np.float32)
        nrm = np.array([[0.0, 0.0, 1.0]] * 6, dtype=np.float32)
        uv0 = np.array([[0.0, 1.0], [1.0, 1.0], [1.0, 0.0], [0.0, 1.0], [1.0, 0.0], [0.0, 0.0]], dtype=np.float32)
        mesh = Mesh(pos, nrm, uvs=uv0).compute_tangents()

        mat = Material(
            "#202020",
            roughness=0.4,
            metallic=0.0,
            clearcoat=0.5,
            clearcoat_roughness=0.2,
            clearcoat_texture=cc_tm,
            clearcoat_roughness_texture=cc_r_tm,
            iridescence=0.25,
            iridescence_texture=ir_tm,
            iridescence_thickness_texture=ir_th_tm,
            transmission=0.5,
            transmission_texture=tr_tm,  # .r = 0 -> effective transmission = 0.0!
            thickness=0.1,
            thickness_texture=th_tm,
            diffuse_transmission=0.95,
            diffuse_transmission_texture=dt_fac_tm,
            diffuse_transmission_color=(1.0, 1.0, 1.0),
            diffuse_transmission_color_texture=dt_col_tm,
        )
        with Renderer(96, 64, shadow_size=128, samples=1) as renderer:
            rear = PunctualLight.directional(direction=(0.0, 0.0, 1.0), color=(1.0, 1.0, 1.0), intensity=6.0)
            sc = Scene(sun=Sun(power=0.0), ambient=0.0, fog=0.0, horizon=(0, 0, 0), zenith=(0, 0, 0), pbr=True, fill_power=0.0, lights=(rear,))
            sc.add(mesh, mat)
            img = renderer.render(sc, Camera.look_at((0.0, -0.01, 2.4), (0.0, 0.0, 0.0), fov=45.0))
            # Left half has dt_fac_tm.a == 0 -> dark; right half has dt_fac_tm.a == 255 & dt_col=(20,30,250) -> strong Blue!
            self.assertLessEqual(int(img[32, 36].max()), 18)
            self.assertGreater(int(img[32, 60, 2]), 110)
            self.assertGreater(int(img[32, 60, 2]), int(img[32, 60, 0]) + 70)

    def test_khr_materials_emissive_strength_linear_factor_fidelity(self):
        """Verify GLB emissiveFactor * emissiveStrength preserves exact IEEE-754 linear RGB ratios."""
        with tempfile.TemporaryDirectory() as tmp:
            pos = np.array([[-0.8, -0.8, 0.0], [0.8, -0.8, 0.0], [0.0, 0.9, 0.0]], dtype="<f4").tobytes()
            bin_blob = pos + b"\x00" * ((4 - len(pos) % 4) % 4)
            gltf = {
                "asset": {"version": "2.0"},
                "extensionsUsed": ["KHR_materials_emissive_strength"],
                "extensionsRequired": ["KHR_materials_emissive_strength"],
                "scene": 0,
                "scenes": [{"nodes": [0]}],
                "nodes": [{"mesh": 0}],
                "meshes": [{"primitives": [{"attributes": {"POSITION": 0}, "material": 0}]}],
                "materials": [{
                    "pbrMetallicRoughness": {"baseColorFactor": [0.02, 0.02, 0.02, 1.0]},
                    "emissiveFactor": [0.12, 0.04, 0.02],
                    "extensions": {"KHR_materials_emissive_strength": {"emissiveStrength": 25.0}},
                }],
                "bufferViews": [{"buffer": 0, "byteOffset": 0, "byteLength": len(pos)}],
                "accessors": [{"bufferView": 0, "componentType": 5126, "count": 3, "type": "VEC3"}],
                "buffers": [{"byteLength": len(bin_blob)}],
            }
            jb = json.dumps(gltf).encode("utf-8")
            jb += b" " * ((4 - len(jb) % 4) % 4)
            p_glb = Path(tmp) / "exact_linear_emissive.glb"
            p_glb.write_bytes(
                struct.pack("<4sII", b"glTF", 2, 12 + 8 + len(jb) + 8 + len(bin_blob))
                + struct.pack("<II", len(jb), 0x4E4F534A) + jb
                + struct.pack("<II", len(bin_blob), 0x004E4942) + bin_blob
            )
            _, mat = load_glb(p_glb, y_up_to_z_up=False)[0]
            lin_rgb = mat.emissive_linear_rgb()
            np.testing.assert_allclose(lin_rgb, [3.0, 1.0, 0.5], rtol=1e-6, atol=1e-6)

    def test_hdr_bloom_pyramid_monotonic_and_subthreshold_isolation(self):
        """Verify sub-threshold SDR emitters stay crisp while HDR emissiveStrength produces monotonic multi-mip halos."""
        cam = Camera.look_at((0.0, -3.2, 0.0), (0.0, 0.0, 0.0), fov=40.0)

        def _make(strength: float, bloom: float) -> Scene:
            sc = Scene(
                sun=Sun(direction=(0.0, 0.0, 1.0), power=0.0),
                ambient=0.0, fog=0.0, horizon=(0.0, 0.0, 0.0), zenith=(0.0, 0.0, 0.0),
                pbr=True, fill_power=0.0, exposure=1.0,
                bloom_strength=bloom, bloom_threshold=1.0, bloom_knee=0.25, bloom_radius=1.0,
            )
            sc.add(
                cylinder(0.16, 0.9, sides=24),
                Material("#050505", roughness=0.4, emissive="#ff661a", emissive_color=(1.0, 0.35, 0.08), emissive_strength=strength),
                position=(0.0, 0.0, -0.45),
            )
            return sc

        for msaa in (1, 2):
            with Renderer(180, 120, shadow_size=256, samples=msaa) as renderer:
                img_off = renderer.render(_make(20.0, 0.0), cam)
                img_sdr = renderer.render(_make(0.4, 0.35), cam)
                img_hdr6 = renderer.render(_make(6.0, 0.35), cam)
                img_hdr24 = renderer.render(_make(24.0, 0.35), cam)
                halo_off = float(img_off[60, 56:72, 0].mean())
                halo_sdr = float(img_sdr[60, 56:72, 0].mean())
                halo_hdr6 = float(img_hdr6[60, 56:72, 0].mean())
                halo_hdr24 = float(img_hdr24[60, 56:72, 0].mean())
                self.assertLess(halo_off, 1.0)
                self.assertLess(halo_sdr, 1.5)
                self.assertGreater(halo_hdr6, halo_sdr + 40.0)
                self.assertGreater(halo_hdr24, halo_hdr6 + 20.0)

    def test_hdr_bloom_through_transmissive_dispersive_glass(self):
        """Verify an HDR filament seen through refractive BLEND glass preserves >1.0 RGBA16F grab radiance and blooms."""
        cam = Camera.look_at((0.0, -3.2, 0.0), (0.0, 0.0, 0.0), fov=40.0)

        def _glass_bloom_scene(bloom: float) -> Scene:
            sc = Scene(
                sun=Sun(direction=(0.0, 0.0, 1.0), power=0.0),
                ambient=0.0, fog=0.0, horizon=(0.0, 0.0, 0.0), zenith=(0.0, 0.0, 0.0),
                pbr=True, fill_power=0.0, exposure=1.0,
                bloom_strength=bloom, bloom_threshold=1.0, bloom_knee=0.3, bloom_radius=1.0,
            )
            sc.add(
                cylinder(0.15, 0.85, sides=24),
                Material("#040404", roughness=0.3, emissive="#22ccff", emissive_color=(0.12, 0.78, 1.0), emissive_strength=22.0),
                position=(0.0, 0.45, -0.42),
            )
            sc.add(
                box(1.8, 0.08, 1.4),
                Material(
                    "#f8fcff", roughness=0.04, metallic=0.0, alpha=0.25, alpha_mode="BLEND",
                    ior=1.52, transmission=0.95, dispersion=0.35,
                ),
                position=(0.0, -0.25, -0.70),
                casts_shadow=False,
            )
            return sc

        with Renderer(180, 120, shadow_size=256, samples=1) as renderer:
            no_b = renderer.render(_glass_bloom_scene(0.0), cam)
            with_b = renderer.render(_glass_bloom_scene(0.38), cam)
            # Halo outside the refracted filament silhouette inside the dark glass window
            halo_before = float(no_b[60, 52:68, 2].mean())
            halo_after = float(with_b[60, 52:68, 2].mean())
            self.assertLess(halo_before, 12.0)
            self.assertGreater(halo_after, halo_before + 120.0)

    def test_videotoolbox_codec_cli_and_output_args(self):
        """Verify VideoToolbox hardware encoder argument construction and suffix contracts."""
        from ashen_core.output import _codec_output_args, _resolve_codec_and_preset
        c_hevc, _ = _resolve_codec_and_preset("hevc_videotoolbox", 17, "fast")
        self.assertEqual(c_hevc, "hevc_videotoolbox")
        args_hevc = _codec_output_args(c_hevc, "fast", 17, Path("/tmp/test_vt.mp4"))
        self.assertIn("hevc_videotoolbox", args_hevc)
        self.assertIn("hvc1", args_hevc)
        c_pr, _ = _resolve_codec_and_preset("prores_videotoolbox", 17, "medium")
        self.assertEqual(c_pr, "prores_videotoolbox")
        args_pr = _codec_output_args(c_pr, "medium", 17, Path("/tmp/test_vt.mov"))
        self.assertIn("prores_videotoolbox", args_pr)
        self.assertIn("apl0", args_pr)


if __name__ == "__main__":
    unittest.main()

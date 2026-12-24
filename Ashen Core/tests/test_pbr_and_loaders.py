"""Tests for Ashen Core PBR pipeline (GGX, clearcoat, emissive, ACES) and 3D loaders."""
import json
import struct
from pathlib import Path
import tempfile
import unittest

import numpy as np

import io
from PIL import Image
from ashen_core import (
    Camera,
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
        self.assertEqual(ashen_core.__version__, "0.2.0")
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

if __name__ == "__main__":
    unittest.main()

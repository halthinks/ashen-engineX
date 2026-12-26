import io
"""Adversarial regression tests for 3D parsers, renderer/shaders, output/CLI, and setup checks."""
import importlib.util
import json
from pathlib import Path
import struct
import tempfile
import unittest
from unittest.mock import patch

import numpy as np

import zlib
from ashen_core import (
    EnvironmentMap,
    MAX_PUNCTUAL_LIGHTS,
    PunctualLight,
    UVTransform,
    load_environment,
    load_exr,
    load_hdr,
    Camera,
    Material,
    Mesh,
    Renderer,
    Scene,
    Sun,
    TextureMap,
    box,
    cylinder,
    encode_mp4,
    lathe,
    load_glb,
    load_obj,
    load_stl,
    render_sequence,
    ring,
    save_png,
    triangles,
)
from ashen_core.loaders import _mesh_from_indexed, _node_matrix
from ashen_core.renderer import _create_context, _geometry, _parse_device_index, _sun_matrix


def _pack_glb(gltf_obj, bin_blob: bytes = b"") -> bytes:
    jb = json.dumps(gltf_obj).encode("utf-8")
    jb += b" " * ((4 - len(jb) % 4) % 4)
    bb = bin_blob + (b"\x00" * ((4 - len(bin_blob) % 4) % 4))
    chunks = struct.pack("<II", len(jb), 0x4E4F534A) + jb
    if bin_blob:
        chunks += struct.pack("<II", len(bb), 0x004E4942) + bb
    return struct.pack("<4sII", b"glTF", 2, 12 + len(chunks)) + chunks


class ParserHardeningTests(unittest.TestCase):
    def test_glb_rejects_cycles_and_excess_depth(self):
        with tempfile.TemporaryDirectory() as tmp:
            cyc = Path(tmp) / "cycle.glb"
            cyc.write_bytes(_pack_glb({
                "asset": {"version": "2.0"},
                "scene": 0, "scenes": [{"nodes": [0]}],
                "nodes": [{"children": [1]}, {"children": [0]}],
            }))
            with self.assertRaises(ValueError):
                load_glb(cyc)

            deep = Path(tmp) / "deep.glb"
            nodes = [{"children": [i + 1]} for i in range(80)] + [{}]
            deep.write_bytes(_pack_glb({
                "asset": {"version": "2.0"},
                "scene": 0, "scenes": [{"nodes": [0]}],
                "nodes": nodes,
            }))
            with self.assertRaises(ValueError):
                load_glb(deep)

    def test_glb_rejects_negative_indices_bad_bounds_and_float_indices(self):
        with tempfile.TemporaryDirectory() as tmp:
            neg_scene = Path(tmp) / "neg_scene.glb"
            neg_scene.write_bytes(_pack_glb({
                "asset": {"version": "2.0"},
                "scene": -1, "scenes": [{"nodes": [0]}], "nodes": [{}],
            }))
            with self.assertRaises(ValueError):
                load_glb(neg_scene)

            pos = np.array([[0, 0, 0], [1, 0, 0], [0, 1, 0]], dtype=np.float32).tobytes()
            neg_mat = Path(tmp) / "neg_mat.glb"
            neg_mat.write_bytes(_pack_glb({
                "asset": {"version": "2.0"},
                "scene": 0, "scenes": [{"nodes": [0]}], "nodes": [{"mesh": 0}],
                "materials": [{"pbrMetallicRoughness": {"baseColorFactor": [1, 0, 0, 1]}}],
                "meshes": [{"primitives": [{"attributes": {"POSITION": 0}, "material": -1}]}],
                "bufferViews": [{"buffer": 0, "byteOffset": 0, "byteLength": len(pos)}],
                "accessors": [{"bufferView": 0, "componentType": 5126, "count": 3, "type": "VEC3"}],
            }, pos))
            with self.assertRaises(ValueError):
                load_glb(neg_mat)

            oob = Path(tmp) / "oob.glb"
            oob.write_bytes(_pack_glb({
                "asset": {"version": "2.0"},
                "scene": 0, "scenes": [{"nodes": [0]}], "nodes": [{"mesh": 0}],
                "meshes": [{"primitives": [{"attributes": {"POSITION": 0}}]}],
                "bufferViews": [{"buffer": 0, "byteOffset": 0, "byteLength": 12, "byteStride": 4}],
                "accessors": [{"bufferView": 0, "componentType": 5126, "count": 9_000_000, "type": "VEC3"}],
            }, b"\x00" * 12))
            with self.assertRaises(ValueError):
                load_glb(oob)

            fidx_bytes = np.array([0.0, 1.0, 2.0], dtype=np.float32).tobytes()
            fidx = Path(tmp) / "float_idx.glb"
            fidx.write_bytes(_pack_glb({
                "asset": {"version": "2.0"},
                "scene": 0, "scenes": [{"nodes": [0]}], "nodes": [{"mesh": 0}],
                "meshes": [{"primitives": [{"attributes": {"POSITION": 0}, "indices": 1}]}],
                "bufferViews": [
                    {"buffer": 0, "byteOffset": 0, "byteLength": len(pos)},
                    {"buffer": 0, "byteOffset": len(pos), "byteLength": len(fidx_bytes)},
                ],
                "accessors": [
                    {"bufferView": 0, "componentType": 5126, "count": 3, "type": "VEC3"},
                    {"bufferView": 1, "componentType": 5126, "count": 3, "type": "SCALAR"},
                ],
            }, pos + fidx_bytes))
            with self.assertRaises(ValueError):
                load_glb(fidx)

    def test_glb_rejects_truncated_duplicate_and_singular_normals(self):
        with tempfile.TemporaryDirectory() as tmp:
            trunc = Path(tmp) / "trunc.glb"
            trunc.write_bytes(struct.pack("<4sII", b"glTF", 2, 24) + struct.pack("<II", 64, 0x4E4F534A) + b"{}  ")
            with self.assertRaises(ValueError):
                load_glb(trunc)

            j1 = b"{}  "
            dup = Path(tmp) / "dup.glb"
            dup.write_bytes(
                struct.pack("<4sII", b"glTF", 2, 12 + 2 * (8 + len(j1)))
                + struct.pack("<II", len(j1), 0x4E4F534A) + j1
                + struct.pack("<II", len(j1), 0x4E4F534A) + j1
            )
            with self.assertRaises(ValueError):
                load_glb(dup)

            pos = np.array([[0, 0, 0], [1, 0, 0], [0, 1, 0]], dtype=np.float32).tobytes()
            nrm = np.array([[0, 0, 1], [0, 0, 1], [0, 0, 1]], dtype=np.float32).tobytes()
            sing = Path(tmp) / "sing.glb"
            sing.write_bytes(_pack_glb({
                "asset": {"version": "2.0"},
                "scene": 0, "scenes": [{"nodes": [0]}],
                "nodes": [{"mesh": 0, "scale": [0.0, 1.0, 1.0]}],
                "meshes": [{"primitives": [{"attributes": {"POSITION": 0, "NORMAL": 1}}]}],
                "bufferViews": [
                    {"buffer": 0, "byteOffset": 0, "byteLength": len(pos)},
                    {"buffer": 0, "byteOffset": len(pos), "byteLength": len(nrm)},
                ],
                "accessors": [
                    {"bufferView": 0, "componentType": 5126, "count": 3, "type": "VEC3"},
                    {"bufferView": 1, "componentType": 5126, "count": 3, "type": "VEC3"},
                ],
            }, pos + nrm))
            with self.assertRaises(ValueError):
                load_glb(sing)

    def test_node_matrix_and_obj_stl_guards(self):
        with self.assertRaises(ValueError):
            _node_matrix({"rotation": [0.0, 0.0, 0.0, 0.0]})
        with self.assertRaises(ValueError):
            _node_matrix({"translation": [float("nan"), 0.0, 0.0]})
        with self.assertRaises(ValueError):
            _node_matrix({"matrix": [1.0] * 15})

        pos = np.array([[0, 0, 0], [1, 0, 0], [0, 1, 0]], dtype=np.float32)
        with self.assertRaises(ValueError):
            _mesh_from_indexed(pos, np.array([-1, 0, 1], dtype=np.int64))
        with self.assertRaises(ValueError):
            _mesh_from_indexed(pos, None, scale=0.0)

        with tempfile.TemporaryDirectory() as tmp:
            bad_obj = Path(tmp) / "zero_idx.obj"
            bad_obj.write_text("v 0 0 0\nv 1 0 0\nv 0 1 0\nf 0 1 2\n", encoding="utf-8")
            with self.assertRaises(ValueError):
                load_obj(bad_obj)

            oob_obj = Path(tmp) / "oob.obj"
            oob_obj.write_text("v 0 0 0\nv 1 0 0\nv 0 1 0\nf 1 2 99\n", encoding="utf-8")
            with self.assertRaises(ValueError):
                load_obj(oob_obj)

            nan_stl = Path(tmp) / "nan.stl"
            nan_stl.write_text(
                "solid s\nfacet normal 0 0 1\nouter loop\nvertex nan 0 0\nvertex 1 0 0\nvertex 0 1 0\nendloop\nendfacet\nendsolid s\n",
                encoding="utf-8",
            )
            with self.assertRaises(ValueError):
                load_stl(nan_stl)


    def test_glb_rejects_external_image_uris_oversized_textures_and_bad_texcoords(self):
        with tempfile.TemporaryDirectory() as tmp:
            pos = np.array([[0, 0, 0], [1, 0, 0], [0, 1, 0]], dtype=np.float32).tobytes()
            ext_uri = Path(tmp) / "ext_uri.glb"
            ext_uri.write_bytes(_pack_glb({
                "asset": {"version": "2.0"},
                "scene": 0, "scenes": [{"nodes": [0]}], "nodes": [{"mesh": 0}],
                "images": [{"uri": "https://evil.example/steal.png"}],
                "textures": [{"source": 0}],
                "materials": [{"pbrMetallicRoughness": {"baseColorTexture": {"index": 0}}}],
                "meshes": [{"primitives": [{"attributes": {"POSITION": 0}, "material": 0}]}],
                "bufferViews": [{"buffer": 0, "byteOffset": 0, "byteLength": len(pos)}],
                "accessors": [{"bufferView": 0, "componentType": 5126, "count": 3, "type": "VEC3"}],
            }, pos))
            with self.assertRaisesRegex(ValueError, "External image URIs"):
                load_glb(ext_uri)

            local_uri = Path(tmp) / "local_uri.glb"
            local_uri.write_bytes(_pack_glb({
                "asset": {"version": "2.0"},
                "scene": 0, "scenes": [{"nodes": [0]}], "nodes": [{"mesh": 0}],
                "images": [{"uri": "../../../etc/passwd"}],
                "textures": [{"source": 0}],
                "materials": [{"pbrMetallicRoughness": {"baseColorTexture": {"index": 0}}}],
                "meshes": [{"primitives": [{"attributes": {"POSITION": 0}, "material": 0}]}],
                "bufferViews": [{"buffer": 0, "byteOffset": 0, "byteLength": len(pos)}],
                "accessors": [{"bufferView": 0, "componentType": 5126, "count": 3, "type": "VEC3"}],
            }, pos))
            with self.assertRaisesRegex(ValueError, "External image URIs"):
                load_glb(local_uri)

            # Craft minimal PNG IHDR with 8192x8192 (> 4096 cap) without allocating 8192^2 pixels
            import zlib
            ihdr_data = struct.pack(">IIBBBBB", 8192, 8192, 8, 2, 0, 0, 0)
            ihdr_chunk = struct.pack(">I", 13) + b"IHDR" + ihdr_data + struct.pack(">I", zlib.crc32(b"IHDR" + ihdr_data) & 0xFFFFFFFF)
            iend_chunk = struct.pack(">I", 0) + b"IEND" + struct.pack(">I", zlib.crc32(b"IEND") & 0xFFFFFFFF)
            fake_huge_png = b"\x89PNG\r\n\x1a\n" + ihdr_chunk + iend_chunk
            blob = pos + fake_huge_png
            bomb_glb = Path(tmp) / "bomb.glb"
            bomb_glb.write_bytes(_pack_glb({
                "asset": {"version": "2.0"},
                "scene": 0, "scenes": [{"nodes": [0]}], "nodes": [{"mesh": 0}],
                "images": [{"bufferView": 1, "mimeType": "image/png"}],
                "textures": [{"source": 0}],
                "materials": [{"pbrMetallicRoughness": {"baseColorTexture": {"index": 0}}}],
                "meshes": [{"primitives": [{"attributes": {"POSITION": 0}, "material": 0}]}],
                "bufferViews": [
                    {"buffer": 0, "byteOffset": 0, "byteLength": len(pos)},
                    {"buffer": 0, "byteOffset": len(pos), "byteLength": len(fake_huge_png)},
                ],
                "accessors": [{"bufferView": 0, "componentType": 5126, "count": 3, "type": "VEC3"}],
            }, blob))
            with self.assertRaises(ValueError):
                load_glb(bomb_glb)

            with self.assertRaises(ValueError):
                TextureMap(5000, 16, 3, b"\x00" * (5000 * 16 * 3))

            with self.assertRaises(ValueError):
                Material("#ffffff", alpha_mode="ADDITIVE")
            with self.assertRaises(ValueError):
                Material("#ffffff", alpha=1.2)
            with self.assertRaises(ValueError):
                Material("#ffffff", alpha=True)
            with self.assertRaises(ValueError):
                Material("#ffffff", alpha_cutoff=-0.1)
            with self.assertRaises(ValueError):
                Material("#ffffff", occlusion_strength=1.5)

            for bad_mat in (
                {"alphaMode": "MULTIPLY"},
                {"alphaMode": "MASK", "alphaCutoff": -0.2},
                {"alphaMode": "MASK", "alphaCutoff": 2.0},
                {"alphaMode": "BLEND", "pbrMetallicRoughness": {"baseColorFactor": [1.0, 1.0, 1.0, -0.1]}},
                {"occlusionTexture": {"index": 0, "strength": 1.8}},
            ):
                png_1x1 = io.BytesIO()
                from PIL import Image as _PILImage
                _PILImage.new("RGB", (1, 1), (255, 255, 255)).save(png_1x1, format="PNG")
                pbytes = png_1x1.getvalue()
                bad_glb = Path(tmp) / "bad_alpha_ao.glb"
                bad_glb.write_bytes(_pack_glb({
                    "asset": {"version": "2.0"},
                    "scene": 0, "scenes": [{"nodes": [0]}], "nodes": [{"mesh": 0}],
                    "images": [{"bufferView": 1, "mimeType": "image/png"}],
                    "textures": [{"source": 0}],
                    "materials": [bad_mat],
                    "meshes": [{"primitives": [{"attributes": {"POSITION": 0}, "material": 0}]}],
                    "bufferViews": [
                        {"buffer": 0, "byteOffset": 0, "byteLength": len(pos)},
                        {"buffer": 0, "byteOffset": len(pos), "byteLength": len(pbytes)},
                    ],
                    "accessors": [{"bufferView": 0, "componentType": 5126, "count": 3, "type": "VEC3"}],
                }, pos + pbytes))
                with self.assertRaises(ValueError):
                    load_glb(bad_glb)


    def test_hdr_and_exr_malformed_and_bomb_rejection(self):
        with tempfile.TemporaryDirectory() as tmp:
            tdir = Path(tmp)
            # 1) Malformed Radiance HDR files
            bad_hdrs = [
                b"#?RADIANCE\nFORMAT=32-bit_rle_xyze\n\n-Y 4 +X 4\n" + bytes(64),
                b"#?RADIANCE\nFORMAT=32-bit_rle_rgbe\n\n-Y 5000 +X 5000\n" + bytes(64),
                b"#?RADIANCE\nFORMAT=32-bit_rle_rgbe\n\n-Y 1 +X 8\n\x02\x02\x00\x08\x00" + bytes(32),  # code==0 RLE zero-run bomb
                b"#?RADIANCE\nFORMAT=32-bit_rle_rgbe\n\n-Y 1 +X 8\n\x02\x02\x00\x08\x90\xff" + bytes(32),  # run=16 > width=8
                b"#?RADIANCE\nFORMAT=32-bit_rle_rgbe\n\n-Y 2 +X 4\n" + bytes(12),  # truncated flat RGBE
            ]
            for idx, payload in enumerate(bad_hdrs):
                p = tdir / f"bad_{idx}.hdr"
                p.write_bytes(payload)
                with self.assertRaises(ValueError):
                    load_hdr(p)

            # 2) Malformed OpenEXR files (bad magic, tiled/deep/multipart flags, oversized window, zlib bomb, NaN, negative)
            for flags in (0x200, 0x800, 0x1000):
                p = tdir / f"bad_flags_{flags}.exr"
                p.write_bytes(struct.pack("<II", 20000630, 2 | flags) + bytes(40))
                with self.assertRaises(ValueError):
                    load_exr(p)

            def _raw_exr_bytes(w: int, h: int, comp: int, ch_name: str, pix_type: int, blk_payload: bytes) -> bytes:
                hdr = bytearray(struct.pack("<II", 20000630, 2))
                ch = ch_name.encode("ascii") + b"\x00" + struct.pack("<iB3xii", pix_type, 0, 1, 1) + b"\x00"
                for nm, tp, pl in (
                    ("channels", "chlist", ch),
                    ("compression", "compression", bytes([comp])),
                    ("dataWindow", "box2i", struct.pack("<iiii", 0, 0, w - 1, h - 1)),
                ):
                    hdr.extend(nm.encode("ascii") + b"\x00" + tp.encode("ascii") + b"\x00" + struct.pack("<i", len(pl)) + pl)
                hdr.append(0)
                off = len(hdr) + 8
                return bytes(hdr) + struct.pack("<Q", off) + struct.pack("<ii", 0, len(blk_payload)) + blk_payload

            # Oversized dataWindow (5000x5000)
            p_big = tdir / "big.exr"
            p_big.write_bytes(_raw_exr_bytes(5000, 5000, 0, "Y", 1, bytes(16)))
            with self.assertRaises(ValueError):
                load_exr(p_big)

            # Zlib expansion bomb (packed < raw_size, but decompresses to 10x raw_size)
            bomb_z = zlib.compress(bytes(400), level=9)
            p_bomb = tdir / "bomb.exr"
            p_bomb.write_bytes(_raw_exr_bytes(16, 1, 2, "Y", 1, bomb_z))
            with self.assertRaises(ValueError):
                load_exr(p_bomb)

            # NaN pixel in uncompressed FLOAT Y channel
            nan_blk = np.array([float("nan"), 1.0], dtype="<f4").tobytes()
            p_nan = tdir / "nan.exr"
            p_nan.write_bytes(_raw_exr_bytes(2, 1, 0, "Y", 2, nan_blk))
            with self.assertRaises(ValueError):
                load_exr(p_nan)

            # Strongly negative (-5.0) radiance in FLOAT Y channel
            neg_blk = np.array([-5.0, 1.0], dtype="<f4").tobytes()
            p_neg = tdir / "neg.exr"
            p_neg.write_bytes(_raw_exr_bytes(2, 1, 0, "Y", 2, neg_blk))
            with self.assertRaises(ValueError):
                load_exr(p_neg)

            # Unsupported file extension / header in load_environment
            p_txt = tdir / "unknown.bin"
            p_txt.write_bytes(b"not an hdr or exr environment file")
            with self.assertRaises(ValueError):
                load_environment(p_txt)

    def test_uv_transform_and_scene_env_validation_guards(self):
        for bad_kwargs in (
            {"rotation": True},
            {"rotation": float("nan")},
            {"offset": (True, 0.0)},
            {"offset": (0.0, float("inf"))},
            {"offset": (1.0, 2.0, 3.0)},
            {"scale": "1,1"},
        ):
            with self.assertRaises(ValueError):
                UVTransform(**bad_kwargs)

        with self.assertRaises(ValueError):
            EnvironmentMap.from_array(np.array([[[-0.5, 0.0, 0.0]]], dtype=np.float32))
        with self.assertRaises(ValueError):
            EnvironmentMap.from_array(np.array([[[float("nan"), 0.0, 0.0]]], dtype=np.float32))
        with self.assertRaises(TypeError):
            Material("#ffffff", uv_transform="not_a_transform")

        with tempfile.TemporaryDirectory() as tmp:
            pos = np.array([[0.0, 0.0, 0.0], [1.0, 0.0, 0.0], [0.0, 1.0, 0.0]], dtype=np.float32).tobytes()
            buf = io.BytesIO()
            from PIL import Image as _PILImage
            _PILImage.new("RGB", (2, 2), (255, 255, 255)).save(buf, format="PNG")
            pbytes = buf.getvalue()
            for bad_ext in (
                "not_a_dict",
                {"offset": [1.0]},
                {"scale": [1.0, 2.0, 3.0]},
                {"rotation": True},
                {"texCoord": -1},
                {"texCoord": True},
            ):
                bad_glb = Path(tmp) / "bad_khr_uv.glb"
                bad_glb.write_bytes(_pack_glb({
                    "asset": {"version": "2.0"},
                    "scene": 0, "scenes": [{"nodes": [0]}], "nodes": [{"mesh": 0}],
                    "images": [{"bufferView": 1, "mimeType": "image/png"}],
                    "textures": [{"source": 0}],
                    "materials": [{
                        "pbrMetallicRoughness": {
                            "baseColorTexture": {"index": 0, "extensions": {"KHR_texture_transform": bad_ext}}
                        }
                    }],
                    "meshes": [{"primitives": [{"attributes": {"POSITION": 0}, "material": 0}]}],
                    "bufferViews": [
                        {"buffer": 0, "byteOffset": 0, "byteLength": len(pos)},
                        {"buffer": 0, "byteOffset": len(pos), "byteLength": len(pbytes)},
                    ],
                    "accessors": [{"bufferView": 0, "componentType": 5126, "count": 3, "type": "VEC3"}],
                }, pos + pbytes))
                with self.assertRaises(ValueError):
                    load_glb(bad_glb)

        with Renderer(64, 48, shadow_size=128, samples=1) as r:
            cam = Camera.look_at((0.0, -3.0, 1.0), (0.0, 0.0, 0.0))
            with self.assertRaises(TypeError):
                r.render(Scene(env_map="bad"), cam)
            with self.assertRaises(ValueError):
                r.render(Scene(env_intensity=-0.1), cam)
            with self.assertRaises(ValueError):
                r.render(Scene(env_intensity=True), cam)
            with self.assertRaises(ValueError):
                r.render(Scene(env_rotation=float("nan")), cam)
            with self.assertRaises(ValueError):
                r.render(Scene(env_background="yes"), cam)


    def test_khr_clearcoat_emissive_strength_texcoord1_and_extensions_required_guards(self):
        p = np.array([[0.0, 0.0, 0.0], [1.0, 0.0, 0.0], [0.0, 1.0, 0.0]], dtype=np.float32)
        n = np.array([[0.0, 0.0, 1.0]] * 3, dtype=np.float32)
        with self.assertRaises(ValueError):
            Mesh(p, n, uvs1=np.zeros((2, 2), dtype=np.float32))
        with self.assertRaises(ValueError):
            Mesh(p, n, uvs1=np.array([[0.0, 0.0], [float("nan"), 0.0], [1.0, 1.0]], dtype=np.float32))
        with self.assertRaises(ValueError):
            Material("#ffffff", clearcoat_roughness=1.2)
        with self.assertRaises(ValueError):
            Material("#ffffff", clearcoat_roughness=True)
        with self.assertRaises(ValueError):
            Material("#ffffff", clearcoat_normal_scale=-0.1)
        with self.assertRaises(ValueError):
            Material("#ffffff", occlusion_uv_set=2)
        with self.assertRaises(ValueError):
            Material("#ffffff", clearcoat_uv_set=True)

        pos = p.tobytes()
        with tempfile.TemporaryDirectory() as tmp:
            # Unsupported extensionsRequired must fail closed
            for bad_root in (
                {"extensionsRequired": ["KHR_draco_mesh_compression"]},
                {"extensionsRequired": "KHR_texture_transform"},
                {"extensionsRequired": [123]},
                {"extensionsUsed": "KHR_texture_transform"},
            ):
                p_glb = Path(tmp) / "bad_req.glb"
                doc = {
                    "asset": {"version": "2.0"},
                    "scene": 0, "scenes": [{"nodes": [0]}], "nodes": [{"mesh": 0}],
                    "meshes": [{"primitives": [{"attributes": {"POSITION": 0}}]}],
                    "bufferViews": [{"buffer": 0, "byteOffset": 0, "byteLength": len(pos)}],
                    "accessors": [{"bufferView": 0, "componentType": 5126, "count": 3, "type": "VEC3"}],
                }
                doc.update(bad_root)
                p_glb.write_bytes(_pack_glb(doc, pos))
                with self.assertRaises(ValueError):
                    load_glb(p_glb)

            # Malformed KHR_materials_clearcoat and KHR_materials_emissive_strength payloads
            for bad_mat_ext in (
                "not_an_object",
                {"KHR_materials_clearcoat": "bad"},
                {"KHR_materials_clearcoat": {"clearcoatFactor": -0.1}},
                {"KHR_materials_clearcoat": {"clearcoatFactor": 1.2}},
                {"KHR_materials_clearcoat": {"clearcoatFactor": True}},
                {"KHR_materials_clearcoat": {"clearcoatRoughnessFactor": -0.05}},
                {"KHR_materials_clearcoat": {"clearcoatRoughnessFactor": 1.5}},
                {"KHR_materials_clearcoat": {"clearcoatRoughnessFactor": float("nan")}},
                {"KHR_materials_emissive_strength": "bad"},
                {"KHR_materials_emissive_strength": {"emissiveStrength": -1.0}},
                {"KHR_materials_emissive_strength": {"emissiveStrength": True}},
                {"KHR_materials_emissive_strength": {"emissiveStrength": float("inf")}},
            ):
                p_glb = Path(tmp) / "bad_mat_ext.glb"
                p_glb.write_bytes(_pack_glb({
                    "asset": {"version": "2.0"},
                    "scene": 0, "scenes": [{"nodes": [0]}], "nodes": [{"mesh": 0}],
                    "materials": [{"extensions": bad_mat_ext}],
                    "meshes": [{"primitives": [{"attributes": {"POSITION": 0}, "material": 0}]}],
                    "bufferViews": [{"buffer": 0, "byteOffset": 0, "byteLength": len(pos)}],
                    "accessors": [{"bufferView": 0, "componentType": 5126, "count": 3, "type": "VEC3"}],
                }, pos))
                with self.assertRaises(ValueError):
                    load_glb(p_glb)

            # Malformed TEXCOORD_1 count mismatch and invalid signed int8 componentType
            uv_short = np.zeros((2, 2), dtype=np.float32).tobytes()
            p_uv = Path(tmp) / "bad_uv1.glb"
            p_uv.write_bytes(_pack_glb({
                "asset": {"version": "2.0"},
                "scene": 0, "scenes": [{"nodes": [0]}], "nodes": [{"mesh": 0}],
                "meshes": [{"primitives": [{"attributes": {"POSITION": 0, "TEXCOORD_1": 1}}]}],
                "bufferViews": [
                    {"buffer": 0, "byteOffset": 0, "byteLength": len(pos)},
                    {"buffer": 0, "byteOffset": len(pos), "byteLength": len(uv_short)},
                ],
                "accessors": [
                    {"bufferView": 0, "componentType": 5126, "count": 3, "type": "VEC3"},
                    {"bufferView": 1, "componentType": 5126, "count": 2, "type": "VEC2"},
                ],
            }, pos + uv_short))
            with self.assertRaises(ValueError):
                load_glb(p_uv)

    def test_khr_lights_punctual_and_scene_light_validation_guards(self):
        for bad_kwargs in (
            {"type": "area"},
            {"type": "point", "intensity": -0.5},
            {"type": "point", "intensity": True},
            {"type": "point", "intensity": float("nan")},
            {"type": "point", "range": 0.0},
            {"type": "point", "range": -2.0},
            {"type": "point", "range": True},
            {"type": "point", "color": (-0.1, 0.5, 0.5)},
            {"type": "point", "color": (True, 0.5, 0.5)},
            {"type": "directional", "direction": (0.0, 0.0, 0.0)},
            {"type": "spot", "inner_cone_angle": -0.1, "outer_cone_angle": 0.5},
            {"type": "spot", "inner_cone_angle": 0.6, "outer_cone_angle": 0.5},
            {"type": "spot", "inner_cone_angle": 0.2, "outer_cone_angle": 1.8},
            {"type": "point", "name": 123},
        ):
            with self.assertRaises(ValueError):
                PunctualLight(**bad_kwargs)

        with self.assertRaises(TypeError):
            Scene(lights=["not_a_light"])
        with self.assertRaises(ValueError):
            Scene(lights=[PunctualLight.point() for _ in range(MAX_PUNCTUAL_LIGHTS + 1)])

        p = np.array([[0.0, 0.0, 0.0], [1.0, 0.0, 0.0], [0.0, 1.0, 0.0]], dtype=np.float32)
        pos = p.tobytes()
        with tempfile.TemporaryDirectory() as tmp:
            base_doc = {
                "asset": {"version": "2.0"},
                "scene": 0,
                "scenes": [{"nodes": [0]}],
                "meshes": [{"primitives": [{"attributes": {"POSITION": 0}}]}],
                "bufferViews": [{"buffer": 0, "byteOffset": 0, "byteLength": len(pos)}],
                "accessors": [{"bufferView": 0, "componentType": 5126, "count": 3, "type": "VEC3"}],
            }
            bad_docs = [
                {"extensions": "bad", "nodes": [{"mesh": 0}]},
                {"extensions": {"KHR_lights_punctual": "bad"}, "nodes": [{"mesh": 0}]},
                {"extensions": {"KHR_lights_punctual": {"lights": "bad"}}, "nodes": [{"mesh": 0}]},
                {"extensions": {"KHR_lights_punctual": {"lights": [{"type": "laser"}]}}, "nodes": [{"mesh": 0}]},
                {"extensions": {"KHR_lights_punctual": {"lights": [{"type": "point", "intensity": -1.0}]}}, "nodes": [{"mesh": 0}]},
                {"extensions": {"KHR_lights_punctual": {"lights": [{"type": "point", "intensity": True}]}}, "nodes": [{"mesh": 0}]},
                {"extensions": {"KHR_lights_punctual": {"lights": [{"type": "point", "range": 0.0}]}}, "nodes": [{"mesh": 0}]},
                {"extensions": {"KHR_lights_punctual": {"lights": [{"type": "point", "color": [1.0, -0.1, 0.0]}]}}, "nodes": [{"mesh": 0}]},
                {"extensions": {"KHR_lights_punctual": {"lights": [{"type": "spot"}]}}, "nodes": [{"mesh": 0}]},
                {
                    "extensions": {"KHR_lights_punctual": {"lights": [{"type": "spot", "spot": {"innerConeAngle": 0.8, "outerConeAngle": 0.4}}]}},
                    "nodes": [{"mesh": 0}],
                },
                {"nodes": [{"mesh": 0, "extensions": {"KHR_lights_punctual": {"light": 0}}}]},
                {
                    "extensions": {"KHR_lights_punctual": {"lights": [{"type": "directional"}]}},
                    "nodes": [{"mesh": 0, "scale": [1.0, 1.0, 0.0], "extensions": {"KHR_lights_punctual": {"light": 0}}}],
                },
            ]
            for idx, patch_doc in enumerate(bad_docs):
                doc = dict(base_doc)
                doc.update(patch_doc)
                p_glb = Path(tmp) / f"bad_light_{idx}.glb"
                p_glb.write_bytes(_pack_glb(doc, pos))
                with self.assertRaises(ValueError):
                    load_glb(p_glb)


class RendererAndPipelineHardeningTests(unittest.TestCase):
    def test_renderer_geometry_and_backend_guards(self):
        with self.assertRaises(ValueError):
            _parse_device_index(True)
        with self.assertRaises(ValueError):
            _create_context(backend="vulkan_unknown")

        s = Scene()
        inst = s.add(box(1, 1, 1), Material("#8899aa"))
        object.__setattr__(inst, "transform", np.diag([1.0, 0.0, 1.0]))
        with self.assertRaises(ValueError):
            _geometry(s)

        mat_sun = _sun_matrix(np.array([[1e16, 0.0, 0.0]], dtype=np.float64), np.array([0.0, 0.0, 1.0]))
        self.assertTrue(np.isfinite(mat_sun).all())

        p = np.array([[0, 0, 0], [1, 0, 0], [0, 1, 0]], dtype=np.float32)
        n = np.array([[0, 0, 1], [0, 0, 1], [0, 0, 1]], dtype=np.float32)
        mesh = Mesh(p, n)
        p[0, 0] = np.nan
        self.assertTrue(np.isfinite(mesh.positions).all())

        with self.assertRaises(ValueError):
            Camera.look_at((0, 0, 5), (0, 0, 0)).matrix(0.0)
        with self.assertRaises(ValueError):
            cylinder(height=float("nan"))
        with self.assertRaises(ValueError):
            lathe([(float("nan"), 0.0), (1.0, 1.0)])
        with self.assertRaises(ValueError):
            ring(float("inf"), 0.5)
        with self.assertRaises(ValueError):
            triangles([[float("nan"), 0, 0], [1, 0, 0], [0, 1, 0]], [[0, 1, 2]])

    def test_antiparallel_light_closed_renderer_and_negative_colors(self):
        with Renderer(64, 48, shadow_size=128, samples=1) as r:
            cam = Camera.look_at((0.0, 0.0, 4.0), (0.0, 0.0, 0.0), fov=40)
            s_pbr = Scene(sun=Sun(direction=(0.0, 0.0, -1.0), power=2.5), pbr=True, reflection_z=-0.5)
            s_pbr.add(box(2.0, 2.0, 0.2), Material("#aabbcc", roughness=0.2, metallic=0.8, reflection=0.5, clearcoat=0.8))
            rgb = r.render(s_pbr, cam)
            self.assertEqual(rgb.shape, (48, 64, 3))

            s_bad = Scene(fill_color=(-0.2, 0.5, 0.5))
            with self.assertRaises(ValueError):
                r.render(s_bad, cam)
        with self.assertRaises(RuntimeError):
            r.render(Scene(), Camera.look_at((0, 0, 4), (0, 0, 0)))

    def test_output_strict_bool_and_encode_mp4_validation(self):
        with tempfile.TemporaryDirectory() as tmp:
            with self.assertRaises(ValueError):
                render_sequence(None, lambda t: None, tmp, count=True)
            with self.assertRaises(ValueError):
                encode_mp4(tmp, Path(tmp) / "a.mp4", fps=True)
            with self.assertRaises(ValueError):
                encode_mp4(tmp, Path(tmp) / "a.mp4", crf=99)
            with self.assertRaises(ValueError):
                encode_mp4(tmp, Path(tmp) / "a.mp4", preset="-evil")
            odd_png = Path(tmp) / "frame_000000.png"
            save_png(odd_png, np.zeros((31, 33, 3), dtype=np.uint8))
            with self.assertRaises(ValueError):
                encode_mp4(tmp, Path(tmp) / "a.mp4")

    def test_safe_setup_linux_wheelhouse_validation(self):
        core_dir = Path(__file__).resolve().parents[1]
        spec = importlib.util.spec_from_file_location("safe_setup", core_dir / "safe_setup.py")
        ss = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(ss)
        with tempfile.TemporaryDirectory() as tmp:
            work = Path(tmp) / "work"
            work.mkdir()
            with patch.object(ss.sys, "platform", "linux"), patch.object(ss, "preflight", return_value=({"platform": "linux"}, None)):
                with self.assertRaises(ValueError):
                    ss.prepare(work, None, [], Path(tmp) / "missing_wheels", download=False)
                empty_w = Path(tmp) / "empty_wheels"
                empty_w.mkdir()
                with self.assertRaises(ValueError):
                    ss.prepare(work, None, [], empty_w, download=False)


    def test_tangent_ior_and_transmission_redteam_validation(self):
        p = np.array([[0.0, 0.0, 0.0], [1.0, 0.0, 0.0], [0.0, 1.0, 0.0]], dtype=np.float32)
        n = np.array([[0.0, 0.0, 1.0]] * 3, dtype=np.float32)
        # Missing UVs rejected by compute_tangents()
        with self.assertRaises(ValueError):
            Mesh(p, n).compute_tangents()
        # Invalid tangent shape, NaN, invalid handedness w=0.5, and zero-length xyz with w=1.0
        with self.assertRaises(ValueError):
            Mesh(p, n, tangents=np.ones((3, 3), dtype=np.float32))
        with self.assertRaises(ValueError):
            Mesh(p, n, tangents=np.array([[1.0, 0.0, 0.0, 0.5]] * 3, dtype=np.float32))
        with self.assertRaises(ValueError):
            Mesh(p, n, tangents=np.array([[0.0, 0.0, 0.0, 1.0]] * 3, dtype=np.float32))
        with self.assertRaises(ValueError):
            Mesh(p, n, tangents=np.array([[float("nan"), 0.0, 0.0, 1.0]] * 3, dtype=np.float32))

        # Material IOR & transmission validation
        for bad_ior in (True, -1.0, 0.5, 0.99, float("nan"), float("inf")):
            with self.assertRaises(ValueError):
                Material("#ffffff", ior=bad_ior)
        for bad_tr in (True, -0.05, 1.05, float("nan")):
            with self.assertRaises(ValueError):
                Material("#ffffff", transmission=bad_tr)


    def test_sheen_and_specular_redteam_validation(self):
        # Material sheen & specular bounds
        for bad_scalar in (True, -0.01, 1.01, float("nan"), float("inf")):
            with self.assertRaises(ValueError):
                Material("#ffffff", sheen_roughness=bad_scalar)
            with self.assertRaises(ValueError):
                Material("#ffffff", specular=bad_scalar)
        for bad_sheen_col in ("#zzzzzz", (1.2, 0.0, 0.0), (-0.1, 0.0, 0.0), (1.0, 1.0), (True, 0.0, 0.0), (float("nan"), 0.0, 0.0)):
            with self.assertRaises(ValueError):
                Material("#ffffff", sheen_color=bad_sheen_col)
        for bad_spec_col in ("#12345", (-0.01, 1.0, 1.0), (1.0, 1.0, 1.0, 1.0), (False, 1.0, 1.0), (float("inf"), 1.0, 1.0)):
            with self.assertRaises(ValueError):
                Material("#ffffff", specular_color=bad_spec_col)
        # Valid HDR specular_color > 1.0 and hex sheen_color are accepted
        m_ok = Material("#222222", sheen_color="#3388ff", sheen_roughness=0.4, specular=0.8, specular_color=(2.0, 1.5, 1.0))
        self.assertEqual(len(m_ok.effective_uv_transforms()), 19)
        self.assertEqual(len(m_ok.effective_uv_sets()), 19)

        # GLB extension parser fail-closed checks
        pos = np.array([[0.0, 0.0, 0.0], [1.0, 0.0, 0.0], [0.0, 1.0, 0.0]], dtype="<f4").tobytes()
        bin_blob = pos + b"\x00" * ((4 - len(pos) % 4) % 4)

        def _make_glb(ext_dict):
            g = {
                "asset": {"version": "2.0"},
                "scene": 0,
                "scenes": [{"nodes": [0]}],
                "nodes": [{"mesh": 0}],
                "materials": [{"extensions": ext_dict}],
                "meshes": [{"primitives": [{"attributes": {"POSITION": 0}, "material": 0}]}],
                "bufferViews": [{"buffer": 0, "byteOffset": 0, "byteLength": len(pos)}],
                "accessors": [{"bufferView": 0, "componentType": 5126, "count": 3, "type": "VEC3", "min": [0, 0, 0], "max": [1, 1, 0]}],
                "buffers": [{"byteLength": len(bin_blob)}],
            }
            jb = json.dumps(g).encode("utf-8")
            jb += b" " * ((4 - len(jb) % 4) % 4)
            return (
                struct.pack("<4sII", b"glTF", 2, 12 + 8 + len(jb) + 8 + len(bin_blob))
                + struct.pack("<II", len(jb), 0x4E4F534A) + jb
                + struct.pack("<II", len(bin_blob), 0x004E4942) + bin_blob
            )

        with tempfile.TemporaryDirectory() as tmp:
            for idx_bad, bad_ext in enumerate([
                {"KHR_materials_sheen": "not-an-object"},
                {"KHR_materials_sheen": {"sheenColorFactor": [1.5, 0.0, 0.0]}},
                {"KHR_materials_sheen": {"sheenColorFactor": [0.5, 0.5]}},
                {"KHR_materials_sheen": {"sheenRoughnessFactor": -0.2}},
                {"KHR_materials_specular": []},
                {"KHR_materials_specular": {"specularFactor": 1.2}},
                {"KHR_materials_specular": {"specularColorFactor": [-0.1, 1.0, 1.0]}},
                {"KHR_materials_specular": {"specularColorFactor": [True, 1.0, 1.0]}},
            ]):
                p_bad = Path(tmp) / f"bad_{idx_bad}.glb"
                p_bad.write_bytes(_make_glb(bad_ext))
                with self.assertRaises(ValueError):
                    load_glb(p_bad)


    def test_volume_unlit_iridescence_and_macos_redteam_validation(self):
        import importlib.util
        from unittest.mock import patch

        # Material fail-closed guards for volume, unlit, and iridescence
        with self.assertRaises(ValueError):
            Material("#ffffff", thickness=-0.1)
        with self.assertRaises(ValueError):
            Material("#ffffff", attenuation_distance=0.0)
        with self.assertRaises(ValueError):
            Material("#ffffff", attenuation_distance=-2.0)
        with self.assertRaises(ValueError):
            Material("#ffffff", attenuation_distance=True)
        with self.assertRaises(ValueError):
            Material("#ffffff", attenuation_color=(1.2, 0.5, 0.5))
        with self.assertRaises(ValueError):
            Material("#ffffff", unlit=1)
        with self.assertRaises(ValueError):
            Material("#ffffff", iridescence=1.1)
        with self.assertRaises(ValueError):
            Material("#ffffff", iridescence_ior=0.95)
        with self.assertRaises(ValueError):
            Material("#ffffff", iridescence_thickness_min=-1.0)
        with self.assertRaises(ValueError):
            Material("#ffffff", iridescence_thickness_max=float("nan"))

        # macOS safe_setup local_folder accepts /private/tmp or /tmp real directories while rejecting leaf symlinks
        core_dir = Path(__file__).resolve().parents[1]
        spec = importlib.util.spec_from_file_location("safe_setup_mac", core_dir / "safe_setup.py")
        ss = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(ss)
        with tempfile.TemporaryDirectory() as tmp:
            real_d = Path(tmp) / "wheels_real"
            real_d.mkdir()
            sym_d = Path(tmp) / "wheels_link"
            sym_d.symlink_to(real_d)
            self.assertTrue(ss.local_folder(real_d).is_dir())
            with self.assertRaises(ValueError):
                ss.local_folder(sym_d)


    def test_anisotropy_and_dispersion_redteam_validation(self):
        # Material fail-closed guards for anisotropy, anisotropy_rotation, and dispersion
        for bad_aniso in (True, -0.01, 1.01, float("nan"), float("inf"), "0.5"):
            with self.assertRaises(ValueError):
                Material("#ffffff", anisotropy=bad_aniso)
        for bad_rot in (False, float("nan"), float("inf"), float("-inf"), "1.0"):
            with self.assertRaises(ValueError):
                Material("#ffffff", anisotropy_rotation=bad_rot)
        for bad_disp in (True, -0.001, float("nan"), float("inf"), "0.3"):
            with self.assertRaises(ValueError):
                Material("#ffffff", dispersion=bad_disp)

        # Negative and >2*pi finite radian rotations are valid per Khronos spec
        m_valid = Material("#cccccc", anisotropy=0.8, anisotropy_rotation=-4.5, dispersion=1.25)
        self.assertAlmostEqual(m_valid.anisotropy_rotation, -4.5)
        self.assertAlmostEqual(m_valid.dispersion, 1.25)

        pos = np.array([[0.0, 0.0, 0.0], [1.0, 0.0, 0.0], [0.0, 1.0, 0.0]], dtype="<f4").tobytes()
        bin_blob = pos + b"\x00" * ((4 - len(pos) % 4) % 4)

        def _make_glb(ext_dict):
            g = {
                "asset": {"version": "2.0"},
                "scene": 0,
                "scenes": [{"nodes": [0]}],
                "nodes": [{"mesh": 0}],
                "materials": [{"extensions": ext_dict}],
                "meshes": [{"primitives": [{"attributes": {"POSITION": 0}, "material": 0}]}],
                "bufferViews": [{"buffer": 0, "byteOffset": 0, "byteLength": len(pos)}],
                "accessors": [{"bufferView": 0, "componentType": 5126, "count": 3, "type": "VEC3", "min": [0, 0, 0], "max": [1, 1, 0]}],
                "buffers": [{"byteLength": len(bin_blob)}],
            }
            jb = json.dumps(g).encode("utf-8")
            jb += b" " * ((4 - len(jb) % 4) % 4)
            return (
                struct.pack("<4sII", b"glTF", 2, 12 + 8 + len(jb) + 8 + len(bin_blob))
                + struct.pack("<II", len(jb), 0x4E4F534A) + jb
                + struct.pack("<II", len(bin_blob), 0x004E4942) + bin_blob
            )

        with tempfile.TemporaryDirectory() as tmp:
            for idx_bad, bad_ext in enumerate([
                {"KHR_materials_anisotropy": "bad"},
                {"KHR_materials_anisotropy": {"anisotropyStrength": -0.1}},
                {"KHR_materials_anisotropy": {"anisotropyStrength": 1.2}},
                {"KHR_materials_anisotropy": {"anisotropyStrength": True}},
                {"KHR_materials_anisotropy": {"anisotropyRotation": False}},
                {"KHR_materials_dispersion": []},
                {"KHR_materials_dispersion": {"dispersion": -0.05}},
                {"KHR_materials_dispersion": {"dispersion": True}},
            ]):
                p_bad = Path(tmp) / f"bad_v027_{idx_bad}.glb"
                p_bad.write_bytes(_make_glb(bad_ext))
                with self.assertRaises(ValueError):
                    load_glb(p_bad)


    def test_diffuse_transmission_redteam_validation(self):
        for bad_dt in (True, False, -0.01, 1.01, float("nan"), float("inf"), "0.5"):
            with self.assertRaises(ValueError):
                Material("#ffffff", diffuse_transmission=bad_dt)
        for bad_col in (
            "#12345",
            (1.0, 0.5),
            (1.0, 0.5, -0.01),
            (True, 0.5, 0.5),
            (float("nan"), 0.5, 0.5),
            (float("inf"), 0.5, 0.5),
        ):
            with self.assertRaises(ValueError):
                Material("#ffffff", diffuse_transmission_color=bad_col)

        m_hex = Material("#ffffff", diffuse_transmission=0.75, diffuse_transmission_color="#44cc88")
        self.assertEqual(len(m_hex.diffuse_transmission_color), 3)
        self.assertGreater(m_hex.diffuse_transmission_color[1], m_hex.diffuse_transmission_color[0])

        pos = np.array([[0.0, 0.0, 0.0], [1.0, 0.0, 0.0], [0.0, 1.0, 0.0]], dtype="<f4").tobytes()
        bin_blob = pos + b"\x00" * ((4 - len(pos) % 4) % 4)

        def _make_glb(ext_dict):
            g = {
                "asset": {"version": "2.0"},
                "scene": 0,
                "scenes": [{"nodes": [0]}],
                "nodes": [{"mesh": 0}],
                "materials": [{"extensions": ext_dict}],
                "meshes": [{"primitives": [{"attributes": {"POSITION": 0}, "material": 0}]}],
                "bufferViews": [{"buffer": 0, "byteOffset": 0, "byteLength": len(pos)}],
                "accessors": [{"bufferView": 0, "componentType": 5126, "count": 3, "type": "VEC3", "min": [0, 0, 0], "max": [1, 1, 0]}],
                "buffers": [{"byteLength": len(bin_blob)}],
            }
            jb = json.dumps(g).encode("utf-8")
            jb += b" " * ((4 - len(jb) % 4) % 4)
            return (
                struct.pack("<4sII", b"glTF", 2, 12 + 8 + len(jb) + 8 + len(bin_blob))
                + struct.pack("<II", len(jb), 0x4E4F534A) + jb
                + struct.pack("<II", len(bin_blob), 0x004E4942) + bin_blob
            )

        with tempfile.TemporaryDirectory() as tmp:
            for idx_bad, bad_ext in enumerate([
                {"KHR_materials_diffuse_transmission": "invalid"},
                {"KHR_materials_diffuse_transmission": []},
                {"KHR_materials_diffuse_transmission": {"diffuseTransmissionFactor": -0.05}},
                {"KHR_materials_diffuse_transmission": {"diffuseTransmissionFactor": 1.05}},
                {"KHR_materials_diffuse_transmission": {"diffuseTransmissionFactor": True}},
                {"KHR_materials_diffuse_transmission": {"diffuseTransmissionColorFactor": [1.0, 0.5]}},
                {"KHR_materials_diffuse_transmission": {"diffuseTransmissionColorFactor": [1.0, -0.1, 0.5]}},
                {"KHR_materials_diffuse_transmission": {"diffuseTransmissionColorFactor": [1.0, 1.2, 0.5]}},
                {"KHR_materials_diffuse_transmission": {"diffuseTransmissionColorFactor": [False, 0.5, 0.5]}},
            ]):
                p_bad = Path(tmp) / f"bad_v028_{idx_bad}.glb"
                p_bad.write_bytes(_make_glb(bad_ext))
                with self.assertRaises(ValueError):
                    load_glb(p_bad)

    def test_v029_hdr_bloom_and_emissive_factor_redteam_guards(self):
        """Verify fail-closed validation on Scene HDR bloom parameters, Material.emissive_color, and GLB emissiveFactor."""
        for bad_kw in (
            {"bloom_strength": -0.01},
            {"bloom_strength": True},
            {"bloom_strength": float("nan")},
            {"bloom_strength": float("inf")},
            {"bloom_threshold": -0.1},
            {"bloom_threshold": False},
            {"bloom_knee": -0.5},
            {"bloom_knee": float("inf")},
            {"bloom_radius": -0.01},
            {"bloom_radius": 1.55},
            {"bloom_radius": True},
        ):
            with self.assertRaises(ValueError):
                Scene(**bad_kw)

        for bad_em_col in (
            (1.0, 0.5),
            (1.0, 1.2, 0.5),
            (-0.1, 0.5, 0.5),
            (True, 0.5, 0.5),
            (float("nan"), 0.5, 0.5),
            "#nothex",
        ):
            with self.assertRaises(ValueError):
                Material("#ffffff", emissive_color=bad_em_col)

        # Mutating non-frozen Scene attributes after construction must also fail closed inside Renderer.render()
        with Renderer(64, 48, shadow_size=128, samples=1) as r:
            cam = Camera.look_at((0.0, -3.0, 1.0), (0.0, 0.0, 0.0))
            sc_mut = Scene(pbr=True)
            sc_mut.bloom_strength = -1.0
            with self.assertRaises(ValueError):
                r.render(sc_mut, cam)
            sc_mut.bloom_strength = 0.2
            sc_mut.bloom_radius = 2.5
            with self.assertRaises(ValueError):
                r.render(sc_mut, cam)

        pos = np.array([[0.0, 0.0, 0.0], [1.0, 0.0, 0.0], [0.0, 1.0, 0.0]], dtype="<f4").tobytes()
        bin_blob = pos + b"\x00" * ((4 - len(pos) % 4) % 4)
        with tempfile.TemporaryDirectory() as tmp:
            for idx_bad, bad_ef in enumerate((
                [-0.01, 0.5, 0.5],
                [0.5, 1.05, 0.5],
                [0.5, 0.5],
                [0.5, 0.5, 0.5, 1.0],
                [True, 0.5, 0.5],
                [float("nan"), 0.5, 0.5],
            )):
                g = {
                    "asset": {"version": "2.0"},
                    "scene": 0, "scenes": [{"nodes": [0]}], "nodes": [{"mesh": 0}],
                    "materials": [{"emissiveFactor": bad_ef}],
                    "meshes": [{"primitives": [{"attributes": {"POSITION": 0}, "material": 0}]}],
                    "bufferViews": [{"buffer": 0, "byteOffset": 0, "byteLength": len(pos)}],
                    "accessors": [{"bufferView": 0, "componentType": 5126, "count": 3, "type": "VEC3"}],
                    "buffers": [{"byteLength": len(bin_blob)}],
                }
                jb = json.dumps(g).encode("utf-8")
                jb += b" " * ((4 - len(jb) % 4) % 4)
                p_bad = Path(tmp) / f"bad_ef_{idx_bad}.glb"
                p_bad.write_bytes(
                    struct.pack("<4sII", b"glTF", 2, 12 + 8 + len(jb) + 8 + len(bin_blob))
                    + struct.pack("<II", len(jb), 0x4E4F534A) + jb
                    + struct.pack("<II", len(bin_blob), 0x004E4942) + bin_blob
                )
                with self.assertRaises(ValueError):
                    load_glb(p_bad)


if __name__ == "__main__":
    unittest.main()

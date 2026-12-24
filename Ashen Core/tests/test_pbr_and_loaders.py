"""Tests for Ashen Core PBR pipeline (GGX, clearcoat, emissive, ACES) and 3D/PCB loaders."""
import json
import struct
from pathlib import Path
import tempfile
import unittest

import numpy as np

from ashen_core import (
    Camera,
    Material,
    Renderer,
    Scene,
    Sun,
    box,
    cylinder,
    load_glb,
    load_kicad_pcb,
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

            # Dark studio scene with a bright cyan emissive pad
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
            # Center pixel should show bright cyan emissive glow even with zero sun/fill
            center = img[60, 80]
            self.assertGreater(int(center[2]), 140)
            self.assertGreater(int(center[2]), int(center[0]) + 40)

    def test_load_obj_and_stl(self):
        with tempfile.TemporaryDirectory() as tmp:
            obj_path = Path(tmp) / "tri.obj"
            obj_path.write_text("v 0 0 0\nv 2 0 0\nv 2 2 0\nv 0 2 0\nf 1 2 3 4\n", encoding="utf-8")
            m_obj = load_obj(obj_path, center=True)
            self.assertEqual(len(m_obj.positions), 6)  # quad triangulated to 2 tris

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

    def test_load_kicad_pcb(self):
        pcb_text = """
        (kicad_pcb (version 20240108) (generator pcbnew)
          (gr_rect (start 0 0) (end 40 30) (layer "Edge.Cuts"))
          (segment (start 5 15) (end 35 15) (width 0.5) (layer "F.Cu"))
          (via (at 20 15) (size 0.8) (drill 0.4))
          (footprint "Package_QFP:TQFP-32" (at 20 15 0)
            (pad "1" smd rect (at -4 -4) (size 1.0 0.5) (layers "F.Cu"))
            (pad "2" smd rect (at 4 4) (size 1.0 0.5) (layers "F.Cu"))
          )
        )
        """
        with tempfile.TemporaryDirectory() as tmp:
            pcb_path = Path(tmp) / "board.kicad_pcb"
            pcb_path.write_text(pcb_text, encoding="utf-8")
            parts = load_kicad_pcb(pcb_path)
            self.assertGreaterEqual(len(parts), 3)
            scene = Scene(pbr=True)
            scene.add_asset(parts)
            with Renderer(128, 96, shadow_size=256, samples=1) as renderer:
                img = renderer.render(scene, Camera.orbit((0, 0, 0), 4.0, -45, 35))
            self.assertEqual(img.shape, (96, 128, 3))
            self.assertGreater(int(img.std()), 5)


if __name__ == "__main__":
    unittest.main()

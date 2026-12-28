"""Unit tests for glTF 2.0 skeletal animation (skins + animations)."""
from __future__ import annotations

import json
import math
import struct
import tempfile
import unittest
from pathlib import Path

import numpy as np

from ashen_core import (
    AnimatedGlbAsset,
    Camera,
    Material,
    Renderer,
    Scene,
    load_animated_glb,
)


def _build_synthetic_skinned_glb(path: Path) -> None:
    """Create a minimal valid 2-bone skinned + animated GLB with a 90-deg bending arm."""
    positions = np.array(
        [
            [-0.4, 0.0, 0.0],
            [0.4, 0.0, 0.0],
            [0.0, 2.0, 0.0],
        ],
        dtype=np.float32,
    )
    normals = np.array(
        [
            [0.0, 0.0, 1.0],
            [0.0, 0.0, 1.0],
            [0.0, 0.0, 1.0],
        ],
        dtype=np.float32,
    )
    joints = np.array(
        [
            [0, 0, 0, 0],
            [0, 0, 0, 0],
            [1, 0, 0, 0],
        ],
        dtype=np.uint8,
    )
    weights = np.array(
        [
            [1.0, 0.0, 0.0, 0.0],
            [1.0, 0.0, 0.0, 0.0],
            [1.0, 0.0, 0.0, 0.0],
        ],
        dtype=np.float32,
    )
    indices = np.array([0, 1, 2], dtype=np.uint16)

    ibm0 = np.eye(4, dtype=np.float32)
    ibm1 = np.eye(4, dtype=np.float32)
    ibm1[1, 3] = -1.0
    ibms_col = np.stack([ibm0.T, ibm1.T], axis=0).astype(np.float32)

    times = np.array([0.0, 1.0], dtype=np.float32)
    ang = math.pi / 2.0
    rotations = np.array(
        [
            [0.0, 0.0, 0.0, 1.0],
            [0.0, 0.0, math.sin(ang / 2.0), math.cos(ang / 2.0)],
        ],
        dtype=np.float32,
    )

    chunks = [
        positions.tobytes(),
        normals.tobytes(),
        joints.tobytes(),
        weights.tobytes(),
        indices.tobytes(),
        ibms_col.tobytes(),
        times.tobytes(),
        rotations.tobytes(),
    ]
    bvs = []
    bin_buf = bytearray()
    for blob in chunks:
        while len(bin_buf) % 4 != 0:
            bin_buf.append(0)
        off = len(bin_buf)
        bin_buf.extend(blob)
        bvs.append({"buffer": 0, "byteOffset": off, "byteLength": len(blob)})
    while len(bin_buf) % 4 != 0:
        bin_buf.append(0)

    gltf = {
        "asset": {"version": "2.0"},
        "scene": 0,
        "scenes": [{"nodes": [0, 1]}],
        "nodes": [
            {"name": "RootJoint", "children": [2], "translation": [0.0, 0.0, 0.0]},
            {"name": "ArmMesh", "mesh": 0, "skin": 0},
            {"name": "TipJoint", "translation": [0.0, 1.0, 0.0]},
        ],
        "skins": [{"joints": [0, 2], "inverseBindMatrices": 5}],
        "materials": [
            {
                "name": "Steel",
                "pbrMetallicRoughness": {
                    "baseColorFactor": [0.8, 0.82, 0.85, 1.0],
                    "metallicFactor": 0.9,
                    "roughnessFactor": 0.25,
                },
            }
        ],
        "meshes": [
            {
                "primitives": [
                    {
                        "attributes": {
                            "POSITION": 0,
                            "NORMAL": 1,
                            "JOINTS_0": 2,
                            "WEIGHTS_0": 3,
                        },
                        "indices": 4,
                        "material": 0,
                    }
                ]
            }
        ],
        "animations": [
            {
                "name": "Swing",
                "samplers": [{"input": 6, "output": 7, "interpolation": "LINEAR"}],
                "channels": [{"sampler": 0, "target": {"node": 2, "path": "rotation"}}],
            }
        ],
        "buffers": [{"byteLength": len(bin_buf)}],
        "bufferViews": bvs,
        "accessors": [
            {
                "bufferView": 0,
                "componentType": 5126,
                "count": 3,
                "type": "VEC3",
                "min": [-0.4, 0.0, 0.0],
                "max": [0.4, 2.0, 0.0],
            },
            {"bufferView": 1, "componentType": 5126, "count": 3, "type": "VEC3"},
            {"bufferView": 2, "componentType": 5121, "count": 3, "type": "VEC4"},
            {"bufferView": 3, "componentType": 5126, "count": 3, "type": "VEC4"},
            {"bufferView": 4, "componentType": 5123, "count": 3, "type": "SCALAR"},
            {"bufferView": 5, "componentType": 5126, "count": 2, "type": "MAT4"},
            {
                "bufferView": 6,
                "componentType": 5126,
                "count": 2,
                "type": "SCALAR",
                "min": [0.0],
                "max": [1.0],
            },
            {"bufferView": 7, "componentType": 5126, "count": 2, "type": "VEC4"},
        ],
    }

    json_bytes = json.dumps(gltf, separators=(",", ":")).encode("utf-8")
    while len(json_bytes) % 4 != 0:
        json_bytes += b" "
    total_len = 12 + 8 + len(json_bytes) + 8 + len(bin_buf)
    header = struct.pack("<4sII", b"glTF", 2, total_len)
    j_hdr = struct.pack("<II", len(json_bytes), 0x4E4F534A)
    b_hdr = struct.pack("<II", len(bin_buf), 0x004E4942)
    path.write_bytes(header + j_hdr + json_bytes + b_hdr + bytes(bin_buf))


class TestSkeletalAnimation(unittest.TestCase):
    def test_load_skinning_slerp_bone_matrix_and_render(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            glb_path = Path(td) / "skinned_arm.glb"
            _build_synthetic_skinned_glb(glb_path)

            # Default y_up_to_z_up=True matches load_glb(): Y=2 -> Z=2
            asset_zup = load_animated_glb(glb_path)
            mz0, _ = asset_zup.pose_meshes("Swing", t=0.0, loop=False)[0]
            np.testing.assert_allclose(mz0.positions[2], [0.0, 0.0, 2.0], atol=1e-4)

            asset = load_animated_glb(glb_path, y_up_to_z_up=False)
            self.assertIsInstance(asset, AnimatedGlbAsset)
            self.assertEqual(asset.num_skins, 1)
            self.assertEqual(asset.clip_names, ["Swing"])
            self.assertAlmostEqual(asset.clip_duration("Swing"), 1.0, places=5)
            self.assertIn("TipJoint", asset.joint_names)
            self.assertIn("Steel", asset.material_names)

            m0, _ = asset.pose_meshes("Swing", t=0.0, loop=False)[0]
            np.testing.assert_allclose(m0.positions[2], [0.0, 2.0, 0.0], atol=1e-4)

            m1, _ = asset.pose_meshes("Swing", t=1.0, loop=False)[0]
            np.testing.assert_allclose(m1.positions[2], [-1.0, 1.0, 0.0], atol=1e-4)

            m_mid, _ = asset.pose_meshes("Swing", t=0.5, loop=False)[0]
            expected_mid = [-math.sin(math.pi / 4.0), 1.0 + math.cos(math.pi / 4.0), 0.0]
            np.testing.assert_allclose(m_mid.positions[2], expected_mid, atol=1e-4)

            m_wrap, _ = asset.pose_meshes("Swing", t=1.5, loop=True)[0]
            np.testing.assert_allclose(m_wrap.positions, m_mid.positions, atol=1e-4)

            crimson = Material("#CC1A1A", roughness=0.3)
            _, mat_ov = asset.pose_meshes(
                "Swing", t=0.5, material_overrides={"Steel": crimson}
            )[0]
            self.assertIs(mat_ov, crimson)

            bm = asset.node_world_matrix("TipJoint", "Swing", t=1.0, loop=False, position=(3.0, 0.0, -2.0))
            np.testing.assert_allclose(bm[:3, 3], [3.0, 1.0, -2.0], atol=1e-4)

            with Renderer(128, 128, samples=1) as ren:
                imgs = []
                for ts in (0.0, 1.0):
                    sc = Scene()
                    asset.add_to_scene(sc, "Swing", t=ts, loop=False)
                    cam = Camera((0.0, 1.0, 4.0), (0.0, 1.0, 0.0), fov=45.0)
                    imgs.append(ren.render(sc, cam))
                diff = np.abs(imgs[0].astype(np.float32) - imgs[1].astype(np.float32)).mean()
                self.assertGreater(diff, 1.0)


if __name__ == "__main__":
    unittest.main()

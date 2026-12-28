"""Tests for EXT_meshopt_compression, KHR_draco_mesh_compression, glTF 2.0 morph targets, and animation-only GLB attachment."""
from __future__ import annotations

import json
import math
import struct
import sys
from pathlib import Path

import numpy as np
import pytest

from ashen_core import (
    SUPPORTED_GLTF_EXTENSIONS,
    load_animated_glb,
    load_animation_clips,
    load_glb,
)
from ashen_core._gltf_codecs import (
    _apply_filter_exponential,
    _apply_filter_octahedral,
    _apply_filter_quaternion,
    decode_meshopt_index_buffer,
    decode_meshopt_index_sequence,
    decode_meshopt_vertex_buffer,
)


def _pack_glb(gltf: dict, bin_blob: bytes) -> bytes:
    json_bytes = json.dumps(gltf, separators=(",", ":")).encode("utf-8")
    while len(json_bytes) % 4 != 0:
        json_bytes += b" "
    bin_padded = bin_blob
    while len(bin_padded) % 4 != 0:
        bin_padded += b"\x00"
    total_len = 12 + 8 + len(json_bytes) + 8 + len(bin_padded)
    header = struct.pack("<III", 0x46546C67, 2, total_len)
    jchunk = struct.pack("<II", len(json_bytes), 0x4E4F534A) + json_bytes
    bchunk = struct.pack("<II", len(bin_padded), 0x004E4942) + bin_padded
    return header + jchunk + bchunk


def _encode_meshopt_vertex_v0(raw: bytes, count: int, stride: int) -> bytes:
    """Minimal spec-compliant meshopt v0 encoder for tests (exercises 0/2/4/8-bit groups + escapes)."""
    assert len(raw) == count * stride
    out = bytearray([0xA0])
    block_max = min(max((8192 // stride) & ~15, 16), 256)
    last_v = bytearray(stride)
    offset = 0
    while offset < count:
        bs = min(count - offset, block_max)
        aligned = (bs + 15) & ~15
        groups = aligned // 16
        hsize = (groups + 3) // 4
        for k in range(stride):
            # Compute zigzag deltas for column k
            deltas = bytearray(aligned)
            acc = last_v[k]
            for i in range(bs):
                cur = raw[(offset + i) * stride + k]
                d = (cur - acc) & 0xFF
                # signed 8-bit delta -> zigzag8
                sd = d - 256 if d >= 128 else d
                deltas[i] = ((sd << 1) ^ (-1 if sd < 0 else 0)) & 0xFF
                acc = cur
            last_v[k] = acc

            hdr = bytearray(hsize)
            payload = bytearray()
            for g in range(groups):
                grp = deltas[g * 16 : (g + 1) * 16]
                if all(v == 0 for v in grp):
                    bl = 0
                elif sum(1 for v in grp if v >= 3) <= 2:
                    bl = 1
                    packed = bytearray(4)
                    escapes = bytearray()
                    for j in range(4):
                        b = 0
                        for sub in range(4):
                            v = grp[j * 4 + sub]
                            if v >= 3:
                                b |= 3 << (6 - sub * 2)
                                escapes.append(v)
                            else:
                                b |= v << (6 - sub * 2)
                        packed[j] = b
                    payload.extend(packed)
                    payload.extend(escapes)
                elif sum(1 for v in grp if v >= 15) <= 2:
                    bl = 2
                    packed = bytearray(8)
                    escapes = bytearray()
                    for j in range(8):
                        v0, v1 = grp[j * 2], grp[j * 2 + 1]
                        hi = 15 if v0 >= 15 else v0
                        lo = 15 if v1 >= 15 else v1
                        if v0 >= 15:
                            escapes.append(v0)
                        if v1 >= 15:
                            escapes.append(v1)
                        packed[j] = (hi << 4) | lo
                    payload.extend(packed)
                    payload.extend(escapes)
                else:
                    bl = 3
                    payload.extend(grp)
                hdr[g >> 2] |= bl << ((g & 3) * 2)
            out.extend(hdr)
            out.extend(payload)
        offset += bs
    tail_size = max(stride, 32)
    out.extend(bytes(tail_size))
    return bytes(out)


def _encode_vbyte(v: int) -> bytes:
    res = bytearray()
    while True:
        b = v & 127
        v >>= 7
        if v:
            res.append(b | 128)
        else:
            res.append(b)
            break
    return bytes(res)


# ---------------------------------------------------------------------------
# 1. EXT_meshopt_compression unit & GLB integration tests
# ---------------------------------------------------------------------------

def test_supported_extensions_include_meshopt_and_draco():
    assert "EXT_meshopt_compression" in SUPPORTED_GLTF_EXTENSIONS
    assert "KHR_draco_mesh_compression" in SUPPORTED_GLTF_EXTENSIONS


def test_meshopt_vertex_roundtrip_multi_block_and_all_bit_modes():
    rng = np.random.default_rng(42)
    # 300 vertices (>256 -> multiple blocks), stride=12
    pts = rng.uniform(-5.0, 5.0, size=(300, 3)).astype(np.float32)
    # Include a constant zero block to exercise bitslog2=0 and small deltas for bitslog2=1/2
    pts[16:48] = 0.0
    raw = pts.tobytes()
    enc = _encode_meshopt_vertex_v0(raw, 300, 12)
    dec = decode_meshopt_vertex_buffer(enc, 300, 12)
    assert bytes(dec) == raw


def test_meshopt_triangles_v1_decode():
    # Two triangles forming a quad: (0, 1, 2) and (2, 1, 3)
    # Tri 0: code=0xf0 -> codeaux_table[0]=0x00 (feb=0, fec=0) -> a=0, b=1, c=2
    #        pushes edges (1,0), (2,1), (0,2); most recent edge is (0,2), second is (2,1) (fe=1)
    # Tri 1: code=(1<<4)|0 = 0x10 -> edge fe=1 -> (2,1), fec=0 -> c=next=3 -> emits (2, 1, 3)
    codeaux_table = bytes([0x00] + [0x00] * 15)
    encoded = bytes([0xE1, 0xF0, 0x10]) + codeaux_table
    dec16 = decode_meshopt_index_buffer(encoded, 6, 2)
    assert np.frombuffer(dec16, dtype=np.uint16).tolist() == [0, 1, 2, 2, 1, 3]
    dec32 = decode_meshopt_index_buffer(encoded, 6, 4)
    assert np.frombuffer(dec32, dtype=np.uint32).tolist() == [0, 1, 2, 2, 1, 3]


def test_meshopt_index_sequence_v1_decode():
    # Sequence [0, 1, 2, 5] with op=0 (stay on slot 0), deltas: 0, +1, +1, +3
    # zigzag32(d): 0->0, 1->2, 3->6; shifted left 1 with op=0: 0, 4, 4, 12
    encoded = bytearray([0xD1])
    for d in (0, 1, 1, 3):
        zz = (d << 1) ^ (-1 if d < 0 else 0)
        encoded.extend(_encode_vbyte(zz << 1))
    encoded.extend(struct.pack("<I", 0))
    dec = decode_meshopt_index_sequence(bytes(encoded), 4, 4)
    assert np.frombuffer(dec, dtype=np.uint32).tolist() == [0, 1, 2, 5]


def test_meshopt_filters_octahedral_quaternion_exponential():
    # OCTAHEDRAL (stride 4 int8): (0, 0, 127, 1) -> normal (0, 0, 1), w=1
    oct_in = np.array([[0, 0, 127, 1], [63, 0, 127, -1]], dtype=np.int8)
    oct_out = np.frombuffer(_apply_filter_octahedral(bytearray(oct_in.tobytes()), 2, 4), dtype=np.int8).reshape(2, 4)
    assert oct_out[0].tolist() == [0, 0, 127, 1]
    assert oct_out[1, 3] == -1
    n1 = oct_out[1, :3].astype(np.float32) / 127.0
    assert abs(float(np.linalg.norm(n1)) - 1.0) < 0.02

    # QUATERNION (stride 8 int16): test all 4 qc largest-component slots
    # Encoded with x=0, y=0, z=0, w=(32764 | qc) -> unit quaternion with 1.0 at index qc
    q_in = np.array([[0, 0, 0, 32764 | qc] for qc in range(4)], dtype=np.int16)
    q_out = np.frombuffer(_apply_filter_quaternion(bytearray(q_in.tobytes()), 4, 8), dtype=np.int16).reshape(4, 4)
    for qc in range(4):
        expected = [0, 0, 0, 0]
        expected[qc] = 32767
        assert q_out[qc].tolist() == expected

    # EXPONENTIAL: mantissa=3, exp=-1 -> 1.5; mantissa=-5, exp=2 -> -20.0
    def _pack_exp(mant: int, exp: int) -> int:
        return ((exp & 0xFF) << 24) | (mant & 0x00FFFFFF)

    exp_in = np.array([_pack_exp(3, -1), _pack_exp(-5, 2), _pack_exp(1, 0)], dtype=np.uint32)
    exp_out = np.frombuffer(_apply_filter_exponential(bytearray(exp_in.tobytes()), 1, 12), dtype=np.float32)
    np.testing.assert_allclose(exp_out, [1.5, -20.0, 1.0], atol=1e-6)


def test_load_glb_with_ext_meshopt_compression(tmp_path: Path):
    pos = np.array([[0.0, 0.0, 0.0], [1.0, 0.0, 0.0], [0.0, 1.0, 0.0]], dtype=np.float32)
    enc_pos = _encode_meshopt_vertex_v0(pos.tobytes(), 3, 12)
    # 1 triangle (0, 1, 2) via TRIANGLES v1
    enc_idx = bytes([0xE1, 0xF0]) + bytes(16)
    bin_blob = enc_pos + enc_idx
    gltf = {
        "asset": {"version": "2.0"},
        "extensionsUsed": ["EXT_meshopt_compression"],
        "extensionsRequired": ["EXT_meshopt_compression"],
        "buffers": [
            {"byteLength": len(bin_blob)},
            {"byteLength": 42, "extensions": {"EXT_meshopt_compression": {"fallback": True}}},
        ],
        "bufferViews": [
            {
                "buffer": 1,
                "byteOffset": 0,
                "byteLength": 36,
                "extensions": {
                    "EXT_meshopt_compression": {
                        "buffer": 0,
                        "byteOffset": 0,
                        "byteLength": len(enc_pos),
                        "byteStride": 12,
                        "count": 3,
                        "mode": "ATTRIBUTES",
                    }
                },
            },
            {
                "buffer": 1,
                "byteOffset": 36,
                "byteLength": 6,
                "extensions": {
                    "EXT_meshopt_compression": {
                        "buffer": 0,
                        "byteOffset": len(enc_pos),
                        "byteLength": len(enc_idx),
                        "byteStride": 2,
                        "count": 3,
                        "mode": "TRIANGLES",
                    }
                },
            },
        ],
        "accessors": [
            {"bufferView": 0, "componentType": 5126, "count": 3, "type": "VEC3"},
            {"bufferView": 1, "componentType": 5123, "count": 3, "type": "SCALAR"},
        ],
        "meshes": [{"primitives": [{"attributes": {"POSITION": 0}, "indices": 1}]}],
        "nodes": [{"mesh": 0}],
        "scenes": [{"nodes": [0]}],
        "scene": 0,
    }
    glb_path = tmp_path / "meshopt_tri.glb"
    glb_path.write_bytes(_pack_glb(gltf, bin_blob))

    asset = load_glb(str(glb_path), y_up_to_z_up=False)
    assert len(asset) == 1
    np.testing.assert_allclose(asset[0][0].positions, pos, atol=1e-6)

    anim = load_animated_glb(str(glb_path), y_up_to_z_up=False)
    posed = anim.pose_meshes()
    np.testing.assert_allclose(posed[0][0].positions, pos, atol=1e-6)


# ---------------------------------------------------------------------------
# 2. KHR_draco_mesh_compression tests
# ---------------------------------------------------------------------------

def _build_draco_glb(tmp_path: Path) -> tuple[Path, np.ndarray]:
    DracoPy = pytest.importorskip("DracoPy")
    pts = np.array(
        [[0.0, 0.0, 0.0], [2.0, 0.0, 0.0], [0.0, 3.0, 0.0]],
        dtype=np.float32,
    )
    faces = np.array([[0, 1, 2]], dtype=np.uint32)
    encoded = DracoPy.encode(pts, faces=faces, quantization_bits=14)
    gltf = {
        "asset": {"version": "2.0"},
        "extensionsUsed": ["KHR_draco_mesh_compression"],
        "extensionsRequired": ["KHR_draco_mesh_compression"],
        "buffers": [{"byteLength": len(encoded)}],
        "bufferViews": [{"buffer": 0, "byteOffset": 0, "byteLength": len(encoded)}],
        "accessors": [
            {"componentType": 5126, "count": 3, "type": "VEC3"},
            {"componentType": 5125, "count": 3, "type": "SCALAR"},
        ],
        "meshes": [
            {
                "primitives": [
                    {
                        "attributes": {"POSITION": 0},
                        "indices": 1,
                        "extensions": {
                            "KHR_draco_mesh_compression": {
                                "bufferView": 0,
                                "attributes": {"POSITION": 0},
                            }
                        },
                    }
                ]
            }
        ],
        "nodes": [{"mesh": 0}],
        "scenes": [{"nodes": [0]}],
        "scene": 0,
    }
    glb_path = tmp_path / "draco_tri.glb"
    glb_path.write_bytes(_pack_glb(gltf, encoded))
    return glb_path, pts


def test_load_glb_and_animated_glb_with_draco(tmp_path: Path):
    glb_path, pts = _build_draco_glb(tmp_path)

    asset = load_glb(str(glb_path), y_up_to_z_up=False)
    assert len(asset) == 1
    assert asset[0][0].positions.shape == (3, 3)
    # Draco quantization introduces tiny rounding error; sort vertices for order invariance
    np.testing.assert_allclose(
        np.sort(asset[0][0].positions, axis=0), np.sort(pts, axis=0), atol=1e-3
    )

    anim = load_animated_glb(str(glb_path), y_up_to_z_up=False)
    posed = anim.pose_meshes()
    np.testing.assert_allclose(
        np.sort(posed[0][0].positions, axis=0), np.sort(pts, axis=0), atol=1e-3
    )


def test_draco_missing_dependency_raises_helpful_import_error(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
):
    glb_path, _ = _build_draco_glb(tmp_path)
    monkeypatch.setitem(sys.modules, "DracoPy", None)
    with pytest.raises(ImportError, match="ashen-core\\[draco\\]"):
        load_glb(str(glb_path))


# ---------------------------------------------------------------------------
# 3. glTF 2.0 Morph Targets (static + animated LINEAR/STEP/CUBICSPLINE + skinning)
# ---------------------------------------------------------------------------

def _build_morph_glb(
    tmp_path: Path,
    *,
    mesh_weights: list[float] | None = None,
    node_weights: list[float] | None = None,
    interpolation: str = "LINEAR",
    with_skin_90deg_z: bool = False,
) -> Path:
    base_pos = np.array([[0.0, 0.0, 0.0], [1.0, 0.0, 0.0], [0.0, 1.0, 0.0]], dtype=np.float32)
    base_nrm = np.array([[0.0, 0.0, 1.0], [0.0, 0.0, 1.0], [0.0, 0.0, 1.0]], dtype=np.float32)
    delta0_pos = np.array([[0.0, 0.0, 2.0], [0.0, 0.0, 2.0], [0.0, 0.0, 2.0]], dtype=np.float32)
    delta1_pos = np.array([[0.0, 4.0, 0.0], [0.0, 4.0, 0.0], [0.0, 4.0, 0.0]], dtype=np.float32)
    delta0_nrm = np.array([[1.0, 0.0, 0.0], [1.0, 0.0, 0.0], [1.0, 0.0, 0.0]], dtype=np.float32)
    times = np.array([0.0, 1.0], dtype=np.float32)
    if interpolation == "CUBICSPLINE":
        # (in_tangent, value, out_tangent) * 2 targets * 2 keyframes = 12 scalars
        w_vals = np.array(
            [
                0.0, 0.0,  0.0, 0.0,  0.0, 0.0,
                0.0, 0.0,  1.0, 0.5,  0.0, 0.0,
            ],
            dtype=np.float32,
        )
    else:
        w_vals = np.array([0.0, 0.0, 1.0, 0.5], dtype=np.float32)

    chunks: list[bytes] = []
    bvs: list[dict] = []
    accs: list[dict] = []

    def _add(arr: np.ndarray, comp_type: int, acc_type: str) -> int:
        raw = arr.tobytes()
        off = sum(len(c) for c in chunks)
        chunks.append(raw)
        bv_i = len(bvs)
        bvs.append({"buffer": 0, "byteOffset": off, "byteLength": len(raw)})
        acc_i = len(accs)
        accs.append({"bufferView": bv_i, "componentType": comp_type, "count": len(arr), "type": acc_type})
        return acc_i

    a_pos = _add(base_pos, 5126, "VEC3")
    a_nrm = _add(base_nrm, 5126, "VEC3")
    a_dp0 = _add(delta0_pos, 5126, "VEC3")
    a_dp1 = _add(delta1_pos, 5126, "VEC3")
    a_dn0 = _add(delta0_nrm, 5126, "VEC3")
    a_t = _add(times, 5126, "SCALAR")
    a_w = _add(w_vals, 5126, "SCALAR")

    prim: dict = {
        "attributes": {"POSITION": a_pos, "NORMAL": a_nrm},
        "targets": [
            {"POSITION": a_dp0, "NORMAL": a_dn0},
            {"POSITION": a_dp1},
        ],
    }
    mesh_def: dict = {"primitives": [prim]}
    if mesh_weights is not None:
        mesh_def["weights"] = mesh_weights

    node0: dict = {"name": "MorphMesh", "mesh": 0}
    if node_weights is not None:
        node0["weights"] = node_weights

    nodes = [node0]
    skins = []
    if with_skin_90deg_z:
        joints = np.zeros((3, 4), dtype=np.uint16)
        weights = np.array([[1, 0, 0, 0]] * 3, dtype=np.float32)
        ibm = np.eye(4, dtype=np.float32).reshape(1, 16)
        prim["attributes"]["JOINTS_0"] = _add(joints, 5123, "VEC4")
        prim["attributes"]["WEIGHTS_0"] = _add(weights, 5126, "VEC4")
        a_ibm = _add(ibm, 5126, "MAT4")
        # Joint node rotated +90 deg around Z: (x, y, z) -> (-y, x, z)
        q90 = [0.0, 0.0, math.sin(math.pi / 4.0), math.cos(math.pi / 4.0)]
        nodes.append({"name": "RootJoint", "rotation": q90})
        node0["skin"] = 0
        skins.append({"joints": [1], "inverseBindMatrices": a_ibm})

    bin_blob = b"".join(chunks)
    gltf = {
        "asset": {"version": "2.0"},
        "buffers": [{"byteLength": len(bin_blob)}],
        "bufferViews": bvs,
        "accessors": accs,
        "meshes": [mesh_def],
        "nodes": nodes,
        "scenes": [{"nodes": list(range(len(nodes)))}],
        "scene": 0,
        "animations": [
            {
                "name": "MorphAnim",
                "samplers": [{"input": a_t, "output": a_w, "interpolation": interpolation}],
                "channels": [{"sampler": 0, "target": {"node": 0, "path": "weights"}}],
            }
        ],
    }
    if skins:
        gltf["skins"] = skins

    out_path = tmp_path / f"morph_{interpolation}_{with_skin_90deg_z}.glb"
    out_path.write_bytes(_pack_glb(gltf, bin_blob))
    return out_path


def test_static_morph_targets_mesh_and_node_weights(tmp_path: Path):
    # mesh.weights = [0.5, 0.25] -> pos += (0, 1.0, 1.0), normal = normalize(0.5, 0, 1.0)
    p1 = _build_morph_glb(tmp_path, mesh_weights=[0.5, 0.25])
    a1 = load_glb(str(p1), y_up_to_z_up=False)
    expected_pos = np.array([[0.0, 1.0, 1.0], [1.0, 1.0, 1.0], [0.0, 2.0, 1.0]], dtype=np.float32)
    np.testing.assert_allclose(a1[0][0].positions, expected_pos, atol=1e-5)
    expected_nrm = np.array([0.5, 0.0, 1.0], dtype=np.float32)
    expected_nrm /= np.linalg.norm(expected_nrm)
    np.testing.assert_allclose(a1[0][0].normals[0], expected_nrm, atol=1e-5)

    # node.weights overrides mesh.weights
    p2 = _build_morph_glb(tmp_path, mesh_weights=[0.5, 0.25], node_weights=[1.0, 0.0])
    a2 = load_glb(str(p2), y_up_to_z_up=False)
    expected_pos2 = np.array([[0.0, 0.0, 2.0], [1.0, 0.0, 2.0], [0.0, 1.0, 2.0]], dtype=np.float32)
    np.testing.assert_allclose(a2[0][0].positions, expected_pos2, atol=1e-5)


@pytest.mark.parametrize("interp", ["LINEAR", "STEP", "CUBICSPLINE"])
def test_animated_morph_targets_all_interpolations(tmp_path: Path, interp: str):
    p = _build_morph_glb(tmp_path, mesh_weights=[0.0, 0.0], interpolation=interp)
    anim = load_animated_glb(str(p), y_up_to_z_up=False)
    p_mid = anim.pose_meshes(clip="MorphAnim", t=0.5, loop=False)[0][0].positions
    if interp == "STEP":
        # STEP holds keyframe 0 (weights=[0, 0]) until t=1.0
        np.testing.assert_allclose(p_mid[0], [0.0, 0.0, 0.0], atol=1e-5)
    else:
        # Both LINEAR and zero-tangent CUBICSPLINE reach midpoint weights=[0.5, 0.25] at t=0.5
        np.testing.assert_allclose(p_mid[0], [0.0, 1.0, 1.0], atol=1e-5)
    p_end = anim.pose_meshes(clip="MorphAnim", t=1.0, loop=False)[0][0].positions
    np.testing.assert_allclose(p_end[0], [0.0, 2.0, 2.0], atol=1e-5)


def test_morph_applied_before_skinning(tmp_path: Path):
    # Morph at t=1.0 adds (0, 2.0, 2.0) to v0=(0,0,0) -> (0, 2.0, 2.0) in bind space.
    # Then +90 deg Z joint rotation transforms (0, 2.0, 2.0) -> (-2.0, 0.0, 2.0).
    p = _build_morph_glb(tmp_path, mesh_weights=[0.0, 0.0], with_skin_90deg_z=True)
    anim = load_animated_glb(str(p), y_up_to_z_up=False)
    v0 = anim.pose_meshes(clip="MorphAnim", t=1.0, loop=False)[0][0].positions[0]
    np.testing.assert_allclose(v0, [-2.0, 0.0, 2.0], atol=1e-5)


# ---------------------------------------------------------------------------
# 4. Animation-only meshopt GLB + attach_clips_from_glb retargeting test
# ---------------------------------------------------------------------------

def test_attach_clips_from_meshopt_animation_only_glb(tmp_path: Path):
    # Build a minimal rigged mesh GLB with 1 joint named "Spine" and 0 clips
    base_pos = np.array([[0.0, 0.0, 0.0], [1.0, 0.0, 0.0], [0.0, 1.0, 0.0]], dtype=np.float32)
    joints = np.zeros((3, 4), dtype=np.uint16)
    weights = np.array([[1, 0, 0, 0]] * 3, dtype=np.float32)
    ibm = np.eye(4, dtype=np.float32).reshape(1, 16)
    rig_bin = base_pos.tobytes() + joints.tobytes() + weights.tobytes() + ibm.tobytes()
    off0 = 0
    off1 = len(base_pos.tobytes())
    off2 = off1 + len(joints.tobytes())
    off3 = off2 + len(weights.tobytes())
    rig_gltf = {
        "asset": {"version": "2.0"},
        "buffers": [{"byteLength": len(rig_bin)}],
        "bufferViews": [
            {"buffer": 0, "byteOffset": off0, "byteLength": len(base_pos.tobytes())},
            {"buffer": 0, "byteOffset": off1, "byteLength": len(joints.tobytes())},
            {"buffer": 0, "byteOffset": off2, "byteLength": len(weights.tobytes())},
            {"buffer": 0, "byteOffset": off3, "byteLength": len(ibm.tobytes())},
        ],
        "accessors": [
            {"bufferView": 0, "componentType": 5126, "count": 3, "type": "VEC3"},
            {"bufferView": 1, "componentType": 5123, "count": 3, "type": "VEC4"},
            {"bufferView": 2, "componentType": 5126, "count": 3, "type": "VEC4"},
            {"bufferView": 3, "componentType": 5126, "count": 1, "type": "MAT4"},
        ],
        "meshes": [{"primitives": [{"attributes": {"POSITION": 0, "JOINTS_0": 1, "WEIGHTS_0": 2}}]}],
        "skins": [{"joints": [1], "inverseBindMatrices": 3}],
        "nodes": [{"name": "MeshNode", "mesh": 0, "skin": 0}, {"name": "Spine"}],
        "scenes": [{"nodes": [0, 1]}],
        "scene": 0,
    }
    rig_path = tmp_path / "rig.glb"
    rig_path.write_bytes(_pack_glb(rig_gltf, rig_bin))

    # Build a 0-triangle, EXT_meshopt_compression animation-only GLB translating "spine" (case-insensitive) by +5X
    times = np.array([0.0, 1.0], dtype=np.float32)
    trans = np.array([[0.0, 0.0, 0.0], [5.0, 0.0, 0.0]], dtype=np.float32)
    enc_t = _encode_meshopt_vertex_v0(times.tobytes(), 2, 4)
    enc_tr = _encode_meshopt_vertex_v0(trans.tobytes(), 2, 12)
    anim_bin = enc_t + enc_tr
    anim_gltf = {
        "asset": {"version": "2.0"},
        "extensionsUsed": ["EXT_meshopt_compression"],
        "extensionsRequired": ["EXT_meshopt_compression"],
        "buffers": [
            {"byteLength": len(anim_bin)},
            {"byteLength": 32, "extensions": {"EXT_meshopt_compression": {"fallback": True}}},
        ],
        "bufferViews": [
            {
                "buffer": 1,
                "byteOffset": 0,
                "byteLength": 8,
                "extensions": {
                    "EXT_meshopt_compression": {
                        "buffer": 0,
                        "byteOffset": 0,
                        "byteLength": len(enc_t),
                        "byteStride": 4,
                        "count": 2,
                        "mode": "ATTRIBUTES",
                    }
                },
            },
            {
                "buffer": 1,
                "byteOffset": 8,
                "byteLength": 24,
                "extensions": {
                    "EXT_meshopt_compression": {
                        "buffer": 0,
                        "byteOffset": len(enc_t),
                        "byteLength": len(enc_tr),
                        "byteStride": 12,
                        "count": 2,
                        "mode": "ATTRIBUTES",
                    }
                },
            },
        ],
        "accessors": [
            {"bufferView": 0, "componentType": 5126, "count": 2, "type": "SCALAR"},
            {"bufferView": 1, "componentType": 5126, "count": 2, "type": "VEC3"},
        ],
        "nodes": [{"name": "spine"}],
        "animations": [
            {
                "name": "Slide",
                "samplers": [{"input": 0, "output": 1, "interpolation": "LINEAR"}],
                "channels": [{"sampler": 0, "target": {"node": 0, "path": "translation"}}],
            }
        ],
    }
    anim_path = tmp_path / "anim_only_meshopt.glb"
    anim_path.write_bytes(_pack_glb(anim_gltf, anim_bin))

    # Standalone load_animation_clips works on 0-triangle meshopt GLB
    node_names, clips = load_animation_clips(anim_path)
    assert node_names == ["spine"]
    assert "Slide" in clips

    # Attach onto rigged asset and verify posed vertices move by +2.5X at t=0.5
    rig = load_animated_glb(rig_path, y_up_to_z_up=False)
    attached = rig.attach_clips_from_glb(anim_path, prefix="m2m_")
    assert attached == ["m2m_Slide"]
    p_mid = rig.pose_meshes(clip="m2m_Slide", t=0.5, loop=False)[0][0].positions
    np.testing.assert_allclose(p_mid[0], [2.5, 0.0, 0.0], atol=1e-5)

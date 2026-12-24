"""Native 3D mesh loaders for Ashen Core (OBJ, STL, GLB)."""
from __future__ import annotations

import json
from pathlib import Path
import struct

import numpy as np

from .scene import Material, Mesh


def _rgb_float_to_hex(rgb) -> str:
    r, g, b = (int(round(max(0.0, min(1.0, float(c))) * 255.0)) for c in rgb[:3])
    return f"#{r:02x}{g:02x}{b:02x}"


def _mesh_from_indexed(positions: np.ndarray, indices: np.ndarray | None, normals: np.ndarray | None = None,
                       *, scale: float = 1.0, center: bool = False) -> Mesh:
    pos = np.asarray(positions, dtype=np.float32)
    if pos.ndim != 2 or pos.shape[1] != 3 or len(pos) == 0:
        raise ValueError("positions must be non-empty N×3 array")
    if center:
        lo, hi = pos.min(axis=0), pos.max(axis=0)
        pos = pos - 0.5 * (lo + hi)
    if scale != 1.0:
        pos = pos * float(scale)

    if indices is not None:
        idx = np.asarray(indices, dtype=np.int64).reshape(-1)
        if len(idx) == 0 or len(idx) % 3 != 0:
            raise ValueError("triangle indices must be non-empty and divisible by 3")
        tri_pos = pos[idx]
        if normals is not None:
            nrm = np.asarray(normals, dtype=np.float32)[idx]
        else:
            nrm = None
    else:
        if len(pos) % 3 != 0:
            raise ValueError("unindexed triangle positions must be divisible by 3")
        tri_pos = pos
        nrm = np.asarray(normals, dtype=np.float32) if normals is not None else None

    if nrm is None:
        tris = tri_pos.reshape(-1, 3, 3)
        face_n = np.cross(tris[:, 1] - tris[:, 0], tris[:, 2] - tris[:, 0])
        lengths = np.linalg.norm(face_n, axis=1, keepdims=True)
        valid = (lengths[:, 0] > 1e-10)
        if not np.all(valid):
            tris = tris[valid]
            face_n = face_n[valid]
            lengths = lengths[valid]
            if len(tris) == 0:
                raise ValueError("mesh contains only degenerate triangles")
        face_n = face_n / lengths
        tri_pos = tris.reshape(-1, 3)
        nrm = np.repeat(face_n, 3, axis=0)
    else:
        lens = np.linalg.norm(nrm, axis=1, keepdims=True)
        bad = lens[:, 0] < 1e-8
        if np.any(bad):
            nrm = nrm.copy()
            nrm[bad] = np.array([0.0, 0.0, 1.0], dtype=np.float32)
            lens = np.linalg.norm(nrm, axis=1, keepdims=True)
        nrm = nrm / lens

    return Mesh(tri_pos.astype(np.float32), nrm.astype(np.float32))


def load_obj(path: str | Path, *, scale: float = 1.0, center: bool = False) -> Mesh:
    """Load a Wavefront .obj file into an Ashen Core Mesh."""
    verts = []
    vnorms = []
    out_pos = []
    out_nrm = []
    has_all_normals = True

    for raw in Path(path).read_text(encoding="utf-8", errors="ignore").splitlines():
        line = raw.strip()
        if not line or line.startswith("#"):
            continue
        parts = line.split()
        tag = parts[0]
        if tag == "v" and len(parts) >= 4:
            verts.append((float(parts[1]), float(parts[2]), float(parts[3])))
        elif tag == "vn" and len(parts) >= 4:
            vnorms.append((float(parts[1]), float(parts[2]), float(parts[3])))
        elif tag == "f" and len(parts) >= 4:
            face_v = []
            face_vn = []
            for tok in parts[1:]:
                comps = tok.split("/")
                vi = int(comps[0])
                vi = vi - 1 if vi > 0 else len(verts) + vi
                face_v.append(vi)
                if len(comps) >= 3 and comps[2]:
                    ni = int(comps[2])
                    ni = ni - 1 if ni > 0 else len(vnorms) + ni
                    face_vn.append(ni)
                else:
                    face_vn.append(None)
                    has_all_normals = False
            for k in range(1, len(face_v) - 1):
                for idx_v, idx_n in ((face_v[0], face_vn[0]), (face_v[k], face_vn[k]), (face_v[k + 1], face_vn[k + 1])):
                    out_pos.append(verts[idx_v])
                    if idx_n is not None:
                        out_nrm.append(vnorms[idx_n])

    if not out_pos:
        raise ValueError(f"OBJ file contains no faces: {path}")
    pos = np.asarray(out_pos, dtype=np.float32)
    nrm = np.asarray(out_nrm, dtype=np.float32) if (has_all_normals and len(out_nrm) == len(out_pos)) else None
    return _mesh_from_indexed(pos, None, nrm, scale=scale, center=center)


def load_stl(path: str | Path, *, scale: float = 1.0, center: bool = False) -> Mesh:
    """Load a binary or ASCII .stl mesh file into an Ashen Core Mesh."""
    data = Path(path).read_bytes()
    if len(data) >= 84:
        tri_count = struct.unpack_from("<I", data, 80)[0]
        if 84 + tri_count * 50 == len(data) and tri_count > 0:
            raw = np.frombuffer(data, dtype=np.dtype([
                ("normal", "<f4", (3,)),
                ("v0", "<f4", (3,)),
                ("v1", "<f4", (3,)),
                ("v2", "<f4", (3,)),
                ("attr", "<u2"),
            ]), offset=84, count=tri_count)
            pos = np.empty((tri_count * 3, 3), dtype=np.float32)
            pos[0::3] = raw["v0"]
            pos[1::3] = raw["v1"]
            pos[2::3] = raw["v2"]
            return _mesh_from_indexed(pos, None, None, scale=scale, center=center)

    verts = []
    for line in data.decode("utf-8", errors="ignore").splitlines():
        parts = line.strip().split()
        if len(parts) == 4 and parts[0].lower() == "vertex":
            verts.append((float(parts[1]), float(parts[2]), float(parts[3])))
    if len(verts) < 3 or len(verts) % 3 != 0:
        raise ValueError(f"STL file contains no valid triangles: {path}")
    return _mesh_from_indexed(np.asarray(verts, dtype=np.float32), None, None, scale=scale, center=center)


_GLTF_COMPONENT_DTYPE = {
    5120: np.int8,
    5121: np.uint8,
    5122: np.int16,
    5123: np.uint16,
    5125: np.uint32,
    5126: np.float32,
}
_GLTF_TYPE_COUNT = {
    "SCALAR": 1,
    "VEC2": 2,
    "VEC3": 3,
    "VEC4": 4,
    "MAT4": 16,
}


def _gltf_accessor_array(gltf: dict, bin_blob: bytes, accessor_index: int) -> np.ndarray:
    acc = gltf["accessors"][accessor_index]
    bv = gltf["bufferViews"][acc["bufferView"]]
    dtype = np.dtype(_GLTF_COMPONENT_DTYPE[acc["componentType"]])
    comps = _GLTF_TYPE_COUNT[acc["type"]]
    count = int(acc["count"])
    offset = int(bv.get("byteOffset", 0)) + int(acc.get("byteOffset", 0))
    stride = int(bv.get("byteStride", 0)) or (dtype.itemsize * comps)
    elem_bytes = dtype.itemsize * comps
    if stride == elem_bytes:
        arr = np.frombuffer(bin_blob, dtype=dtype, count=count * comps, offset=offset)
        return arr.reshape((count, comps)) if comps > 1 else arr.copy()
    out = np.empty((count, comps), dtype=dtype)
    for i in range(count):
        base = offset + i * stride
        out[i] = np.frombuffer(bin_blob, dtype=dtype, count=comps, offset=base)
    return out if comps > 1 else out.reshape(-1)


def _node_matrix(node: dict) -> np.ndarray:
    if "matrix" in node:
        return np.asarray(node["matrix"], dtype=float).reshape((4, 4), order="F")
    t = np.asarray(node.get("translation", [0.0, 0.0, 0.0]), dtype=float)
    s = np.asarray(node.get("scale", [1.0, 1.0, 1.0]), dtype=float)
    qx, qy, qz, qw = node.get("rotation", [0.0, 0.0, 0.0, 1.0])
    rot = np.array([
        [1 - 2 * (qy * qy + qz * qz), 2 * (qx * qy - qz * qw), 2 * (qx * qz + qy * qw)],
        [2 * (qx * qy + qz * qw), 1 - 2 * (qx * qx + qz * qz), 2 * (qy * qz - qx * qw)],
        [2 * (qx * qz - qy * qw), 2 * (qy * qz + qx * qw), 1 - 2 * (qx * qx + qy * qy)],
    ], dtype=float)
    mat = np.eye(4, dtype=float)
    mat[:3, :3] = rot @ np.diag(s)
    mat[:3, 3] = t
    return mat


def load_glb(path: str | Path, *, scale: float = 1.0, center: bool = False, y_up_to_z_up: bool = True) -> list[tuple[Mesh, Material]]:
    """Load a binary glTF 2.0 (.glb) asset into (Mesh, Material) pairs for Scene.add_asset()."""
    raw = Path(path).read_bytes()
    if len(raw) < 20 or raw[:4] != b"glTF":
        raise ValueError(f"Not a valid binary glTF (.glb) file: {path}")
    version, _length = struct.unpack_from("<II", raw, 4)
    if version != 2:
        raise ValueError(f"Unsupported glTF version {version}; expected 2")

    offset = 12
    gltf = None
    bin_blob = b""
    while offset + 8 <= len(raw):
        chunk_len, chunk_type = struct.unpack_from("<II", raw, offset)
        offset += 8
        chunk = raw[offset:offset + chunk_len]
        offset += chunk_len
        if chunk_type == 0x4E4F534A:  # JSON
            gltf = json.loads(chunk.decode("utf-8"))
        elif chunk_type == 0x004E4942:  # BIN
            bin_blob = chunk

    if gltf is None:
        raise ValueError(f"GLB missing JSON chunk: {path}")

    materials_raw = gltf.get("materials", [])
    def _mat_for(idx: int | None) -> Material:
        if idx is None or idx >= len(materials_raw):
            return Material("#b8bec4", roughness=0.5, metallic=0.0)
        m = materials_raw[idx]
        pbr = m.get("pbrMetallicRoughness", {})
        base = pbr.get("baseColorFactor", [0.8, 0.8, 0.8, 1.0])
        metallic = float(pbr.get("metallicFactor", 0.0))
        roughness = float(pbr.get("roughnessFactor", 0.6))
        emissive = m.get("emissiveFactor", [0.0, 0.0, 0.0])
        em_max = max(float(c) for c in emissive[:3])
        em_hex = _rgb_float_to_hex([c / em_max for c in emissive[:3]]) if em_max > 1e-4 else "#000000"
        coat = 0.0
        ext = m.get("extensions", {})
        if "KHR_materials_clearcoat" in ext:
            coat = float(ext["KHR_materials_clearcoat"].get("clearcoatFactor", 0.0))
        return Material(
            _rgb_float_to_hex(base),
            roughness=max(0.0, min(1.0, roughness)),
            metallic=max(0.0, min(1.0, metallic)),
            clearcoat=max(0.0, min(1.0, coat)),
            emissive=em_hex,
            emissive_strength=em_max,
        )

    axis_conv = np.array([
        [1.0, 0.0, 0.0, 0.0],
        [0.0, 0.0, -1.0, 0.0],
        [0.0, 1.0, 0.0, 0.0],
        [0.0, 0.0, 0.0, 1.0],
    ], dtype=float) if y_up_to_z_up else np.eye(4, dtype=float)

    nodes = gltf.get("nodes", [])
    meshes = gltf.get("meshes", [])
    collected: list[tuple[np.ndarray, np.ndarray | None, np.ndarray | None, Material]] = []

    def _visit(node_idx: int, parent_mat: np.ndarray):
        node = nodes[node_idx]
        world = parent_mat @ _node_matrix(node)
        if "mesh" in node:
            mesh_def = meshes[node["mesh"]]
            inv_t = np.linalg.inv(world[:3, :3]).T
            for prim in mesh_def.get("primitives", []):
                if prim.get("mode", 4) != 4:  # TRIANGLES only
                    continue
                attrs = prim.get("attributes", {})
                if "POSITION" not in attrs:
                    continue
                pos = _gltf_accessor_array(gltf, bin_blob, attrs["POSITION"]).astype(np.float64)
                pos_w = (pos @ world[:3, :3].T + world[:3, 3]).astype(np.float32)
                nrm_w = None
                if "NORMAL" in attrs:
                    nrm = _gltf_accessor_array(gltf, bin_blob, attrs["NORMAL"]).astype(np.float64)
                    nrm_w = (nrm @ inv_t.T).astype(np.float32)
                idx = _gltf_accessor_array(gltf, bin_blob, prim["indices"]) if "indices" in prim else None
                collected.append((pos_w, idx, nrm_w, _mat_for(prim.get("material"))))
        for child in node.get("children", []):
            _visit(child, world)

    if nodes:
        scenes = gltf.get("scenes", [])
        root_indices = scenes[gltf.get("scene", 0)].get("nodes", list(range(len(nodes)))) if scenes else list(range(len(nodes)))
        for r_idx in root_indices:
            _visit(r_idx, axis_conv)
    else:
        for mesh_def in meshes:
            for prim in mesh_def.get("primitives", []):
                if prim.get("mode", 4) != 4 or "POSITION" not in prim.get("attributes", {}):
                    continue
                pos = _gltf_accessor_array(gltf, bin_blob, prim["attributes"]["POSITION"]).astype(np.float64)
                pos_w = (pos @ axis_conv[:3, :3].T).astype(np.float32)
                nrm_w = None
                if "NORMAL" in prim["attributes"]:
                    nrm = _gltf_accessor_array(gltf, bin_blob, prim["attributes"]["NORMAL"]).astype(np.float64)
                    nrm_w = (nrm @ axis_conv[:3, :3].T).astype(np.float32)
                idx = _gltf_accessor_array(gltf, bin_blob, prim["indices"]) if "indices" in prim else None
                collected.append((pos_w, idx, nrm_w, _mat_for(prim.get("material"))))

    if not collected:
        raise ValueError(f"GLB contains no triangle primitives: {path}")

    shift = np.zeros(3, dtype=np.float32)
    if center:
        all_p = np.concatenate([c[0] for c in collected], axis=0)
        shift = 0.5 * (all_p.min(axis=0) + all_p.max(axis=0))

    parts: list[tuple[Mesh, Material]] = []
    for pos_w, idx, nrm_w, mat in collected:
        mesh = _mesh_from_indexed(pos_w - shift, idx, nrm_w, scale=scale, center=False)
        parts.append((mesh, mat))
    return parts

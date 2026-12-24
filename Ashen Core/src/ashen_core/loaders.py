"""Native 3D asset & PCB mesh loaders for Ashen Core (OBJ, STL, GLB, KiCad PCB)."""
from __future__ import annotations

import json
import math
from pathlib import Path
import struct

import numpy as np

from .geometry import box, cylinder, triangles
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
    """Load a binary or ASCII .stl CAD file into an Ashen Core Mesh."""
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

    # ASCII STL fallback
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

    # Convert glTF Y-up to Ashen Core Z-up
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


def _parse_sexpr(text: str) -> list:
    tokens = []
    i, n = 0, len(text)
    while i < n:
        c = text[i]
        if c.isspace():
            i += 1
        elif c in "()":
            tokens.append(c)
            i += 1
        elif c == '"':
            j = i + 1
            buf = []
            while j < n and text[j] != '"':
                if text[j] == "\\" and j + 1 < n:
                    buf.append(text[j + 1])
                    j += 2
                else:
                    buf.append(text[j])
                    j += 1
            tokens.append("".join(buf))
            i = j + 1
        else:
            j = i
            while j < n and not text[j].isspace() and text[j] not in "()":
                j += 1
            tokens.append(text[i:j])
            i = j

    stack: list[list] = [[]]
    for tok in tokens:
        if tok == "(":
            node: list = []
            stack[-1].append(node)
            stack.append(node)
        elif tok == ")":
            if len(stack) > 1:
                stack.pop()
        else:
            stack[-1].append(tok)
    return stack[0]


def _find_child(node: list, tag: str) -> list | None:
    for item in node[1:]:
        if isinstance(item, list) and item and item[0] == tag:
            return item
    return None


def _concat_meshes(meshes: list[Mesh]) -> Mesh | None:
    if not meshes:
        return None
    pos = np.concatenate([m.positions for m in meshes], axis=0)
    nrm = np.concatenate([m.normals for m in meshes], axis=0)
    return Mesh(pos, nrm)


def _offset_mesh(mesh: Mesh, dx: float, dy: float, dz: float, rot_deg: float = 0.0) -> Mesh:
    p = mesh.positions.copy()
    n = mesh.normals.copy()
    if abs(rot_deg) > 1e-6:
        rad = math.radians(rot_deg)
        c, s = math.cos(rad), math.sin(rad)
        rot = np.array([[c, -s, 0.0], [s, c, 0.0], [0.0, 0.0, 1.0]], dtype=np.float32)
        p = p @ rot.T
        n = n @ rot.T
    p[:, 0] += dx
    p[:, 1] += dy
    p[:, 2] += dz
    return Mesh(p, n)


def load_kicad_pcb(
    path: str | Path,
    *,
    scale: float = 0.05,
    board_thickness_mm: float = 1.6,
    solder_mask: str = "#0d4a33",
    copper_finish: str = "#ddb35c",
) -> list[tuple[Mesh, Material]]:
    """Parse a KiCad .kicad_pcb file into multi-material PBR (Mesh, Material) pairs."""
    roots = _parse_sexpr(Path(path).read_text(encoding="utf-8", errors="ignore"))
    pcb = next((r for r in roots if isinstance(r, list) and r and r[0] == "kicad_pcb"), None)
    if pcb is None:
        raise ValueError(f"Not a valid .kicad_pcb file: {path}")

    edge_pts: list[tuple[float, float]] = []
    segments: list[tuple[float, float, float, float, float, str]] = []
    vias: list[tuple[float, float, float]] = []
    pads: list[tuple[float, float, float, float, float, str]] = []
    packages: list[tuple[float, float, float, float, float, float]] = []

    for node in pcb[1:]:
        if not isinstance(node, list) or not node:
            continue
        tag = node[0]
        if tag in ("gr_rect", "gr_line"):
            layer = _find_child(node, "layer")
            if layer and len(layer) > 1 and layer[1] == "Edge.Cuts":
                st = _find_child(node, "start")
                en = _find_child(node, "end")
                if st and en and len(st) >= 3 and len(en) >= 3:
                    edge_pts.append((float(st[1]), float(st[2])))
                    edge_pts.append((float(en[1]), float(en[2])))
        elif tag == "segment":
            st = _find_child(node, "start")
            en = _find_child(node, "end")
            w = _find_child(node, "width")
            layer = _find_child(node, "layer")
            if st and en and w:
                lay = layer[1] if (layer and len(layer) > 1) else "F.Cu"
                segments.append((float(st[1]), float(st[2]), float(en[1]), float(en[2]), float(w[1]), lay))
        elif tag == "via":
            at = _find_child(node, "at")
            sz = _find_child(node, "size")
            if at and sz:
                vias.append((float(at[1]), float(at[2]), float(sz[1])))
        elif tag == "footprint":
            at = _find_child(node, "at")
            fx = float(at[1]) if (at and len(at) >= 3) else 0.0
            fy = float(at[2]) if (at and len(at) >= 3) else 0.0
            frot = float(at[3]) if (at and len(at) >= 4) else 0.0
            rad = math.radians(-frot)
            cr, sr = math.cos(rad), math.sin(rad)
            fp_pad_xs, fp_pad_ys = [], []
            for child in node[1:]:
                if isinstance(child, list) and child and child[0] == "pad":
                    pat = _find_child(child, "at")
                    psz = _find_child(child, "size")
                    if pat and psz:
                        lx, ly = float(pat[1]), float(pat[2])
                        wx = fx + lx * cr - ly * sr
                        wy = fy + lx * sr + ly * cr
                        pw, ph = float(psz[1]), float(psz[2])
                        pads.append((wx, wy, pw, ph, frot, "F.Cu"))
                        fp_pad_xs.extend([wx - pw * 0.5, wx + pw * 0.5])
                        fp_pad_ys.extend([wy - ph * 0.5, wy + ph * 0.5])
            if fp_pad_xs and fp_pad_ys:
                bx = 0.5 * (min(fp_pad_xs) + max(fp_pad_xs))
                by = 0.5 * (min(fp_pad_ys) + max(fp_pad_ys))
                bw = max(1.0, (max(fp_pad_xs) - min(fp_pad_xs)) * 0.72)
                bh = max(1.0, (max(fp_pad_ys) - min(fp_pad_ys)) * 0.72)
                b_height = 1.4 if max(bw, bh) > 5.0 else 0.75
                packages.append((bx, by, bw, bh, b_height, frot))

    # Determine board bounds in mm
    all_x = [p[0] for p in edge_pts] + [s[0] for s in segments] + [s[2] for s in segments] + [p[0] for p in pads]
    all_y = [p[1] for p in edge_pts] + [s[1] for s in segments] + [s[3] for s in segments] + [p[1] for p in pads]
    if not all_x:
        raise ValueError(f"KiCad PCB contains no geometry: {path}")
    cx = 0.5 * (min(all_x) + max(all_x))
    cy = 0.5 * (min(all_y) + max(all_y))
    board_w = max(10.0, (max(all_x) - min(all_x)) + (0.0 if edge_pts else 6.0))
    board_h = max(10.0, (max(all_y) - min(all_y)) + (0.0 if edge_pts else 6.0))

    s = float(scale)
    t = float(board_thickness_mm) * s
    top_z = t * 0.5

    parts: list[tuple[Mesh, Material]] = []

    # 1. Emerald solder-mask FR4 substrate with clearcoat
    mat_board = Material(solder_mask, roughness=0.28, metallic=0.05, grain=0.08, clearcoat=0.88)
    parts.append((box(board_w * s, board_h * s, t), mat_board))

    # 2. Gold ENIG copper traces & pads
    copper_meshes: list[Mesh] = []
    trace_h = max(0.06 * s, 0.004)
    for x0, y0, x1, y1, w_mm, lay in segments:
        dx, dy = (x1 - x0) * s, -(y1 - y0) * s
        seg_len = math.hypot(dx, dy)
        if seg_len < 1e-6:
            continue
        mx = (0.5 * (x0 + x1) - cx) * s
        my = -(0.5 * (y0 + y1) - cy) * s
        ang = math.degrees(math.atan2(dy, dx))
        z_off = (top_z + trace_h * 0.5) if lay == "F.Cu" else (-top_z - trace_h * 0.5)
        seg_w = max(w_mm * s, 0.012)
        copper_meshes.append(_offset_mesh(box(seg_len + seg_w * 0.6, seg_w, trace_h), mx, my, z_off, ang))

    pad_h = max(0.09 * s, 0.006)
    for px, py, pw, ph, rot_deg, _lay in pads:
        mx, my = (px - cx) * s, -(py - cy) * s
        copper_meshes.append(_offset_mesh(box(pw * s, ph * s, pad_h), mx, my, top_z + pad_h * 0.5, rot_deg))

    for vx, vy, vsz in vias:
        mx, my = (vx - cx) * s, -(vy - cy) * s
        r_via = max(vsz * 0.5 * s, 0.015)
        copper_meshes.append(_offset_mesh(cylinder(r_via, t + pad_h * 1.4, sides=16), mx, my, 0.0))

    merged_copper = _concat_meshes(copper_meshes)
    if merged_copper is not None:
        mat_gold = Material(copper_finish, roughness=0.18, metallic=0.95, grain=0.14)
        parts.append((merged_copper, mat_gold))

    # 3. Matte-black silicon IC packages & SMD bodies
    pkg_meshes: list[Mesh] = []
    for bx, by, bw, bh, b_height, rot_deg in packages:
        mx, my = (bx - cx) * s, -(by - cy) * s
        h_s = b_height * s
        pkg_meshes.append(_offset_mesh(box(bw * s, bh * s, h_s), mx, my, top_z + pad_h + h_s * 0.5, rot_deg))

    merged_pkg = _concat_meshes(pkg_meshes)
    if merged_pkg is not None:
        mat_ic = Material("#171b20", roughness=0.46, metallic=0.08, grain=0.18, clearcoat=0.15)
        parts.append((merged_pkg, mat_ic))

    return parts

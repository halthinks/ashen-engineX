# Created in 2026 by halthinks (ashen-engineX):
# glTF 2.0 skeletal animation (skins + animations) with vectorized NumPy linear blend skinning,
# TRS keyframe interpolation (LINEAR with quaternion SLERP, STEP, CUBICSPLINE),
# bone-tracking world matrices for prop/weapon attachment, and material overrides.
"""glTF 2.0 skeletal animation (skins + animations) loader and evaluator."""
from __future__ import annotations

import json
import math
import struct
from dataclasses import dataclass, field
from pathlib import Path
from typing import Dict, List, Mapping, Optional, Sequence, Tuple, Union

import numpy as np

from .loaders import load_glb
from .scene import Material, Mesh, Scene

_COMPONENT_DTYPE = {
    5120: np.int8,
    5121: np.uint8,
    5122: np.int16,
    5123: np.uint16,
    5125: np.uint32,
    5126: np.float32,
}

_TYPE_COUNT = {
    "SCALAR": 1,
    "VEC2": 2,
    "VEC3": 3,
    "VEC4": 4,
    "MAT2": 4,
    "MAT3": 9,
    "MAT4": 16,
}


def _read_accessor(gltf: dict, bin_blob: bytes, accessor_idx: int) -> np.ndarray:
    acc = gltf["accessors"][accessor_idx]
    count = int(acc["count"])
    comp_type = int(acc["componentType"])
    acc_type = acc["type"]
    dtype = _COMPONENT_DTYPE[comp_type]
    ncomp = _TYPE_COUNT[acc_type]
    item_bytes = np.dtype(dtype).itemsize

    if "bufferView" not in acc:
        out = np.zeros((count, ncomp), dtype=dtype)
    else:
        bv = gltf["bufferViews"][acc["bufferView"]]
        base_offset = int(bv.get("byteOffset", 0)) + int(acc.get("byteOffset", 0))
        stride = int(bv.get("byteStride", 0))
        elem_size = ncomp * item_bytes
        if stride == 0 or stride == elem_size:
            raw = memoryview(bin_blob)[base_offset : base_offset + count * elem_size]
            out = np.frombuffer(raw, dtype=dtype).reshape(count, ncomp).copy()
        else:
            out = np.empty((count, ncomp), dtype=dtype)
            for i in range(count):
                off = base_offset + i * stride
                out[i] = np.frombuffer(
                    bin_blob, dtype=dtype, count=ncomp, offset=off
                )

    if acc.get("normalized", False) and np.issubdtype(out.dtype, np.integer):
        info = np.iinfo(out.dtype)
        if np.issubdtype(out.dtype, np.unsignedinteger):
            out = out.astype(np.float32) / float(info.max)
        else:
            out = np.maximum(out.astype(np.float32) / float(info.max), -1.0)

    if ncomp == 1:
        return out.reshape(count)
    return out


def _quat_to_mat4(q: np.ndarray) -> np.ndarray:
    """Convert glTF quaternion [x, y, z, w] to 4x4 rotation matrix."""
    x, y, z, w = float(q[0]), float(q[1]), float(q[2]), float(q[3])
    n = math.sqrt(x * x + y * y + z * z + w * w)
    if n > 1e-12:
        x, y, z, w = x / n, y / n, z / n, w / n
    else:
        x, y, z, w = 0.0, 0.0, 0.0, 1.0
    xx, yy, zz = x * x, y * y, z * z
    xy, xz, yz = x * y, x * z, y * z
    wx, wy, wz = w * x, w * y, w * z
    return np.array(
        [
            [1.0 - 2.0 * (yy + zz), 2.0 * (xy - wz), 2.0 * (xz + wy), 0.0],
            [2.0 * (xy + wz), 1.0 - 2.0 * (xx + zz), 2.0 * (yz - wx), 0.0],
            [2.0 * (xz - wy), 2.0 * (yz + wx), 1.0 - 2.0 * (xx + yy), 0.0],
            [0.0, 0.0, 0.0, 1.0],
        ],
        dtype=np.float32,
    )


def _trs_to_mat4(t: np.ndarray, r: np.ndarray, s: np.ndarray) -> np.ndarray:
    m = _quat_to_mat4(r)
    m[0, 0] *= float(s[0])
    m[1, 0] *= float(s[0])
    m[2, 0] *= float(s[0])
    m[0, 1] *= float(s[1])
    m[1, 1] *= float(s[1])
    m[2, 1] *= float(s[1])
    m[0, 2] *= float(s[2])
    m[1, 2] *= float(s[2])
    m[2, 2] *= float(s[2])
    m[0, 3] = float(t[0])
    m[1, 3] = float(t[1])
    m[2, 3] = float(t[2])
    return m


def _quat_slerp(q0: np.ndarray, q1: np.ndarray, alpha: float) -> np.ndarray:
    a = np.asarray(q0, dtype=np.float64)
    b = np.asarray(q1, dtype=np.float64)
    na = np.linalg.norm(a)
    nb = np.linalg.norm(b)
    if na > 1e-12:
        a = a / na
    else:
        a = np.array([0.0, 0.0, 0.0, 1.0], dtype=np.float64)
    if nb > 1e-12:
        b = b / nb
    else:
        b = np.array([0.0, 0.0, 0.0, 1.0], dtype=np.float64)
    dot = float(np.dot(a, b))
    if dot < 0.0:
        b = -b
        dot = -dot
    if dot > 0.9995:
        out = a + alpha * (b - a)
        out /= max(np.linalg.norm(out), 1e-12)
        return out.astype(np.float32)
    dot = min(max(dot, -1.0), 1.0)
    theta_0 = math.acos(dot)
    sin_theta_0 = math.sin(theta_0)
    theta = theta_0 * alpha
    sin_theta = math.sin(theta)
    s0 = math.cos(theta) - dot * sin_theta / sin_theta_0
    s1 = sin_theta / sin_theta_0
    return (s0 * a + s1 * b).astype(np.float32)


def _euler_deg_to_mat4(
    position: Tuple[float, float, float],
    rotation_deg: Tuple[float, float, float],
    scale: Union[float, Tuple[float, float, float]],
) -> np.ndarray:
    """Match Scene.add transform convention (Rz * Ry * Rx in degrees, then scale & translate)."""
    rx, ry, rz = (math.radians(float(a)) for a in rotation_deg)
    cx, sx = math.cos(rx), math.sin(rx)
    cy, sy = math.cos(ry), math.sin(ry)
    cz, sz = math.cos(rz), math.sin(rz)
    mx = np.array(
        [[1, 0, 0, 0], [0, cx, -sx, 0], [0, sx, cx, 0], [0, 0, 0, 1]],
        dtype=np.float32,
    )
    my = np.array(
        [[cy, 0, sy, 0], [0, 1, 0, 0], [-sy, 0, cy, 0], [0, 0, 0, 1]],
        dtype=np.float32,
    )
    mz = np.array(
        [[cz, -sz, 0, 0], [sz, cz, 0, 0], [0, 0, 1, 0], [0, 0, 0, 1]],
        dtype=np.float32,
    )
    if isinstance(scale, (int, float)):
        sx_v = sy_v = sz_v = float(scale)
    else:
        sx_v, sy_v, sz_v = float(scale[0]), float(scale[1]), float(scale[2])
    ms = np.diag([sx_v, sy_v, sz_v, 1.0]).astype(np.float32)
    m = mz @ my @ mx @ ms
    m[0, 3] = float(position[0])
    m[1, 3] = float(position[1])
    m[2, 3] = float(position[2])
    return m


def _compute_flat_normals(positions: np.ndarray) -> np.ndarray:
    tris = positions.reshape(-1, 3, 3)
    e1 = tris[:, 1] - tris[:, 0]
    e2 = tris[:, 2] - tris[:, 0]
    n = np.cross(e1, e2)
    lens = np.linalg.norm(n, axis=1, keepdims=True)
    n = np.where(lens > 1e-12, n / np.maximum(lens, 1e-12), np.array([0.0, 1.0, 0.0], dtype=np.float32))
    return np.repeat(n, 3, axis=0).astype(np.float32)


@dataclass
class _AnimChannel:
    node_idx: int
    path: str  # "translation", "rotation", "scale"
    interpolation: str  # "LINEAR", "STEP", "CUBICSPLINE"
    times: np.ndarray  # (K,) float32
    values: np.ndarray  # (K, D) or (K, 3, D) for CUBICSPLINE


@dataclass
class AnimationClip:
    """Decoded glTF 2.0 animation clip."""
    name: str
    duration: float
    channels: List[_AnimChannel] = field(default_factory=list)


@dataclass
class _SkinData:
    joints: List[int]
    inverse_bind_matrices: np.ndarray  # (J, 4, 4) float32


@dataclass
class _SkinnedPrimitive:
    node_idx: int
    skin_idx: Optional[int]
    material_name: str
    material: Material
    positions: np.ndarray  # (V, 3) float32
    normals: Optional[np.ndarray]  # (V, 3) float32 or None
    uvs: Optional[np.ndarray]  # (V, 2) float32 or None
    uvs1: Optional[np.ndarray]  # (V, 2) float32 or None
    tangents: Optional[np.ndarray]  # (V, 4) float32 or None
    indices: Optional[np.ndarray]  # (I,) uint32 or None
    joints: Optional[np.ndarray]  # (V, 4) int32 or None
    weights: Optional[np.ndarray]  # (V, 4) float32 or None


class AnimatedGlbAsset:
    """Rigged, animated glTF 2.0 asset with CPU-vectorized linear blend skinning.

    Evaluates skeletal animation clips at any timestamp ``t`` (seconds) and outputs
    standard ``(Mesh, Material)`` tuples compatible with ``Scene.add()``.
    """

    def __init__(
        self,
        nodes_t: List[np.ndarray],
        nodes_r: List[np.ndarray],
        nodes_s: List[np.ndarray],
        nodes_matrix: List[Optional[np.ndarray]],
        node_parents: List[int],
        node_names: List[str],
        skins: List[_SkinData],
        primitives: List[_SkinnedPrimitive],
        clips: Dict[str, AnimationClip],
        clip_order: List[str],
        y_up_to_z_up: bool = True,
    ) -> None:
        self._nodes_t = nodes_t
        self._nodes_r = nodes_r
        self._nodes_s = nodes_s
        self._nodes_matrix = nodes_matrix
        self._node_parents = node_parents
        self.node_names = node_names
        self._node_name_to_idx: Dict[str, int] = {
            name: idx for idx, name in enumerate(node_names) if name
        }
        self._skins = skins
        self._primitives = primitives
        self.clips = clips
        self.clip_names = list(clip_order)
        self.y_up_to_z_up = bool(y_up_to_z_up)
        self._axis_conv = (
            np.array(
                [
                    [1.0, 0.0, 0.0, 0.0],
                    [0.0, 0.0, -1.0, 0.0],
                    [0.0, 1.0, 0.0, 0.0],
                    [0.0, 0.0, 0.0, 1.0],
                ],
                dtype=np.float32,
            )
            if self.y_up_to_z_up
            else np.eye(4, dtype=np.float32)
        )

        # Precompute topological order (parents before children)
        n = len(node_parents)
        visited = [False] * n
        order: List[int] = []

        def _visit(i: int) -> None:
            if visited[i]:
                return
            p = node_parents[i]
            if p >= 0:
                _visit(p)
            visited[i] = True
            order.append(i)

        for idx in range(n):
            _visit(idx)
        self._topo_order = order

    @property
    def num_skins(self) -> int:
        return len(self._skins)

    @property
    def joint_names(self) -> List[str]:
        seen: List[str] = []
        for skin in self._skins:
            for j in skin.joints:
                name = self.node_names[j]
                if name and name not in seen:
                    seen.append(name)
        return seen

    @property
    def material_names(self) -> List[str]:
        seen: List[str] = []
        for p in self._primitives:
            if p.material_name not in seen:
                seen.append(p.material_name)
        return seen

    def _resolve_clip(self, clip: Optional[Union[str, int]]) -> Optional[AnimationClip]:
        if clip is None:
            return self.clips[self.clip_names[0]] if self.clip_names else None
        if isinstance(clip, int):
            return self.clips[self.clip_names[clip]]
        if clip in self.clips:
            return self.clips[clip]
        # Allow partial suffix match (e.g. "Gallop" -> "AnimalArmature|Gallop")
        for name in self.clip_names:
            if name.endswith(f"|{clip}") or name.lower() == clip.lower():
                return self.clips[name]
        raise KeyError(f"Animation clip {clip!r} not found; available: {self.clip_names}")

    def clip_duration(self, clip: Optional[Union[str, int]] = None) -> float:
        c = self._resolve_clip(clip)
        return c.duration if c is not None else 0.0

    @staticmethod
    def _sample_channel(ch: _AnimChannel, t: float) -> np.ndarray:
        times = ch.times
        n = len(times)
        if n == 0:
            return np.zeros(3 if ch.path != "rotation" else 4, dtype=np.float32)
        if n == 1 or t <= float(times[0]):
            return ch.values[0, 1] if ch.interpolation == "CUBICSPLINE" else ch.values[0]
        if t >= float(times[-1]):
            return ch.values[-1, 1] if ch.interpolation == "CUBICSPLINE" else ch.values[-1]

        idx = int(np.searchsorted(times, t, side="right")) - 1
        idx = max(0, min(idx, n - 2))
        t0 = float(times[idx])
        t1 = float(times[idx + 1])
        dt = max(t1 - t0, 1e-9)
        alpha = (t - t0) / dt

        if ch.interpolation == "STEP":
            return ch.values[idx]

        if ch.interpolation == "CUBICSPLINE":
            v0 = ch.values[idx, 1]
            b0 = ch.values[idx, 2]
            a1 = ch.values[idx + 1, 0]
            v1 = ch.values[idx + 1, 1]
            s = alpha
            s2 = s * s
            s3 = s2 * s
            val = (
                (2.0 * s3 - 3.0 * s2 + 1.0) * v0
                + dt * (s3 - 2.0 * s2 + s) * b0
                + (-2.0 * s3 + 3.0 * s2) * v1
                + dt * (s3 - s2) * a1
            )
            if ch.path == "rotation":
                val = val / max(float(np.linalg.norm(val)), 1e-12)
            return val.astype(np.float32)

        # LINEAR
        if ch.path == "rotation":
            return _quat_slerp(ch.values[idx], ch.values[idx + 1], alpha)
        return ((1.0 - alpha) * ch.values[idx] + alpha * ch.values[idx + 1]).astype(np.float32)

    def _evaluate_world_matrices(
        self,
        clip: Optional[Union[str, int]],
        t: float,
        loop: bool = True,
    ) -> List[np.ndarray]:
        n = len(self._node_parents)
        ts = [v.copy() for v in self._nodes_t]
        rs = [v.copy() for v in self._nodes_r]
        ss = [v.copy() for v in self._nodes_s]
        animated_nodes = set()

        c = self._resolve_clip(clip)
        if c is not None and c.channels:
            eval_t = float(t)
            if c.duration > 1e-9:
                if loop:
                    eval_t = eval_t % c.duration
                else:
                    eval_t = min(max(eval_t, 0.0), c.duration)
            for ch in c.channels:
                val = self._sample_channel(ch, eval_t)
                animated_nodes.add(ch.node_idx)
                if ch.path == "translation":
                    ts[ch.node_idx] = val
                elif ch.path == "rotation":
                    rs[ch.node_idx] = val
                elif ch.path == "scale":
                    ss[ch.node_idx] = val

        world: List[np.ndarray] = [np.eye(4, dtype=np.float32)] * n
        for idx in self._topo_order:
            if idx not in animated_nodes and self._nodes_matrix[idx] is not None:
                local = self._nodes_matrix[idx]
            else:
                local = _trs_to_mat4(ts[idx], rs[idx], ss[idx])
            p = self._node_parents[idx]
            world[idx] = (self._axis_conv @ local) if p < 0 else (world[p] @ local)
        return world

    def node_world_matrix(
        self,
        node: Union[str, int],
        clip: Optional[Union[str, int]] = None,
        t: float = 0.0,
        loop: bool = True,
        position: Tuple[float, float, float] = (0.0, 0.0, 0.0),
        rotation: Tuple[float, float, float] = (0.0, 0.0, 0.0),
        scale: Union[float, Tuple[float, float, float]] = 1.0,
    ) -> np.ndarray:
        """Return the 4x4 world matrix of a named joint/node at time ``t``."""
        if isinstance(node, int):
            idx = node
        else:
            if node in self._node_name_to_idx:
                idx = self._node_name_to_idx[node]
            else:
                matches = [i for i, nm in enumerate(self.node_names) if nm.endswith(node)]
                if not matches:
                    raise KeyError(f"Node {node!r} not found")
                idx = matches[0]
        world = self._evaluate_world_matrices(clip, t, loop=loop)
        root_xform = _euler_deg_to_mat4(position, rotation, scale)
        return (root_xform @ world[idx]).astype(np.float32)

    def pose_meshes(
        self,
        clip: Optional[Union[str, int]] = None,
        t: float = 0.0,
        loop: bool = True,
        material_overrides: Optional[Mapping[str, Material]] = None,
    ) -> List[Tuple[Mesh, Material]]:
        """Evaluate skeletal/node animation at ``t`` seconds and return ``(Mesh, Material)`` pairs."""
        world = self._evaluate_world_matrices(clip, t, loop=loop)

        # Precompute joint skinning matrices per skin
        skin_mats: List[np.ndarray] = []
        for skin in self._skins:
            jm = np.empty((len(skin.joints), 4, 4), dtype=np.float32)
            for ji, node_idx in enumerate(skin.joints):
                jm[ji] = world[node_idx] @ skin.inverse_bind_matrices[ji]
            skin_mats.append(jm)

        out: List[Tuple[Mesh, Material]] = []
        for prim in self._primitives:
            if prim.skin_idx is not None and prim.joints is not None and prim.weights is not None:
                jm = skin_mats[prim.skin_idx]  # (J, 4, 4)
                gathered = jm[prim.joints]  # (V, 4, 4, 4)
                blended = np.einsum("vk,vkij->vij", prim.weights, gathered, optimize=True)
                rot3 = blended[:, :3, :3]  # (V, 3, 3)
                trans3 = blended[:, :3, 3]  # (V, 3)
                pos = np.einsum("vij,vj->vi", rot3, prim.positions) + trans3
                if prim.normals is not None:
                    nrm = np.einsum("vij,vj->vi", rot3, prim.normals)
                    nl = np.linalg.norm(nrm, axis=1, keepdims=True)
                    nrm = np.where(nl > 1e-8, nrm / np.maximum(nl, 1e-8), np.array([0.0, 1.0, 0.0], dtype=np.float32))
                else:
                    nrm = None
                if prim.tangents is not None:
                    t_xyz = np.einsum("vij,vj->vi", rot3, prim.tangents[:, :3])
                    tl = np.linalg.norm(t_xyz, axis=1, keepdims=True)
                    t_xyz = np.where(tl > 1e-8, t_xyz / np.maximum(tl, 1e-8), np.array([1.0, 0.0, 0.0], dtype=np.float32))
                    tan = np.concatenate([t_xyz, prim.tangents[:, 3:4]], axis=1).astype(np.float32)
                else:
                    tan = None
            else:
                m = world[prim.node_idx]
                rot3 = m[:3, :3]
                trans3 = m[:3, 3]
                pos = (prim.positions @ rot3.T) + trans3
                if prim.normals is not None:
                    nrm = prim.normals @ rot3.T
                    nl = np.linalg.norm(nrm, axis=1, keepdims=True)
                    nrm = np.where(nl > 1e-8, nrm / np.maximum(nl, 1e-8), np.array([0.0, 1.0, 0.0], dtype=np.float32))
                else:
                    nrm = None
                if prim.tangents is not None:
                    t_xyz = prim.tangents[:, :3] @ rot3.T
                    tl = np.linalg.norm(t_xyz, axis=1, keepdims=True)
                    t_xyz = np.where(tl > 1e-8, t_xyz / np.maximum(tl, 1e-8), np.array([1.0, 0.0, 0.0], dtype=np.float32))
                    tan = np.concatenate([t_xyz, prim.tangents[:, 3:4]], axis=1).astype(np.float32)
                else:
                    tan = None

            # Expand indexed geometry into flat triangle arrays for Ashen Mesh
            if prim.indices is not None:
                idx = prim.indices
                pos_f = pos[idx].astype(np.float32, copy=False)
                nrm_f = (
                    nrm[idx].astype(np.float32, copy=False)
                    if nrm is not None
                    else _compute_flat_normals(pos_f)
                )
                uv0_f = prim.uvs[idx] if prim.uvs is not None else None
                uv1_f = prim.uvs1[idx] if prim.uvs1 is not None else None
                tan_f = tan[idx] if tan is not None else None
            else:
                pos_f = pos.astype(np.float32, copy=False)
                nrm_f = (
                    nrm.astype(np.float32, copy=False)
                    if nrm is not None
                    else _compute_flat_normals(pos_f)
                )
                uv0_f = prim.uvs
                uv1_f = prim.uvs1
                tan_f = tan

            mesh = Mesh(
                positions=np.ascontiguousarray(pos_f, dtype=np.float32),
                normals=np.ascontiguousarray(nrm_f, dtype=np.float32),
                uvs=np.ascontiguousarray(uv0_f, dtype=np.float32) if uv0_f is not None else None,
                uvs1=np.ascontiguousarray(uv1_f, dtype=np.float32) if uv1_f is not None else None,
                tangents=np.ascontiguousarray(tan_f, dtype=np.float32) if tan_f is not None else None,
            )
            mat = prim.material
            if material_overrides is not None:
                if prim.material_name in material_overrides:
                    mat = material_overrides[prim.material_name]
                elif "*" in material_overrides:
                    mat = material_overrides["*"]
            out.append((mesh, mat))
        return out

    def add_to_scene(
        self,
        scene: Scene,
        clip: Optional[Union[str, int]] = None,
        t: float = 0.0,
        loop: bool = True,
        position: Tuple[float, float, float] = (0.0, 0.0, 0.0),
        rotation: Tuple[float, float, float] = (0.0, 0.0, 0.0),
        scale: Union[float, Tuple[float, float, float]] = 1.0,
        material_overrides: Optional[Mapping[str, Material]] = None,
    ) -> None:
        """Evaluate the pose at time ``t`` and add all posed meshes to ``scene``."""
        for mesh, mat in self.pose_meshes(
            clip=clip, t=t, loop=loop, material_overrides=material_overrides
        ):
            scene.add(mesh, mat, position=position, rotation=rotation, scale=scale)


def _parse_glb_chunks(path: Path) -> Tuple[dict, bytes]:
    data = path.read_bytes()
    if len(data) < 20 or data[:4] != b"glTF":
        raise ValueError(f"Not a valid GLB file: {path}")
    magic, version, total_len = struct.unpack_from("<4sII", data, 0)
    if version != 2:
        raise ValueError(f"Unsupported glTF version {version} in {path}")
    offset = 12
    gltf_json = None
    bin_blob = b""
    while offset + 8 <= len(data):
        chunk_len, chunk_type = struct.unpack_from("<II", data, offset)
        offset += 8
        chunk_data = data[offset : offset + chunk_len]
        offset += chunk_len
        if chunk_type == 0x4E4F534A:  # JSON
            gltf_json = json.loads(chunk_data.decode("utf-8"))
        elif chunk_type == 0x004E4942:  # BIN
            bin_blob = chunk_data
    if gltf_json is None:
        raise ValueError(f"GLB missing JSON chunk: {path}")
    return gltf_json, bin_blob


def load_animated_glb(path: Union[str, Path], *, y_up_to_z_up: bool = True) -> AnimatedGlbAsset:
    """Load a rigged/animated glTF 2.0 binary (``.glb``) asset.

    Decodes full PBR materials (including all 19 KHR material extensions) via
    ``load_glb()`` while preserving bind-pose vertex attributes, ``JOINTS_0``,
    ``WEIGHTS_0``, ``skins``, and ``animations`` for per-frame skinning.
    """
    p = Path(path)
    gltf, bin_blob = _parse_glb_chunks(p)

    # Decode full PBR + KHR materials using existing load_glb()
    static_asset = load_glb(str(p))
    gltf_materials = gltf.get("materials", [])
    static_materials_iter = iter(mat for _, mat in static_asset)

    nodes_raw = gltf.get("nodes", [])
    n_nodes = len(nodes_raw)
    nodes_t: List[np.ndarray] = []
    nodes_r: List[np.ndarray] = []
    nodes_s: List[np.ndarray] = []
    nodes_matrix: List[Optional[np.ndarray]] = []
    node_parents: List[int] = [-1] * n_nodes
    node_names: List[str] = []

    for i, node in enumerate(nodes_raw):
        node_names.append(str(node.get("name", f"node_{i}")))
        for ch in node.get("children", []):
            node_parents[int(ch)] = i
        if "matrix" in node:
            m = np.array(node["matrix"], dtype=np.float32).reshape(4, 4).T
            nodes_matrix.append(m)
            nodes_t.append(m[:3, 3].copy())
            nodes_r.append(np.array([0.0, 0.0, 0.0, 1.0], dtype=np.float32))
            nodes_s.append(np.array([1.0, 1.0, 1.0], dtype=np.float32))
        else:
            nodes_matrix.append(None)
            nodes_t.append(np.array(node.get("translation", [0.0, 0.0, 0.0]), dtype=np.float32))
            nodes_r.append(np.array(node.get("rotation", [0.0, 0.0, 0.0, 1.0]), dtype=np.float32))
            nodes_s.append(np.array(node.get("scale", [1.0, 1.0, 1.0]), dtype=np.float32))

    # Decode skins
    skins: List[_SkinData] = []
    for skin in gltf.get("skins", []):
        joints = [int(j) for j in skin.get("joints", [])]
        if "inverseBindMatrices" in skin:
            raw_ibm = _read_accessor(gltf, bin_blob, int(skin["inverseBindMatrices"]))
            ibms = raw_ibm.astype(np.float32).reshape(-1, 4, 4).transpose(0, 2, 1).copy()
        else:
            ibms = np.broadcast_to(np.eye(4, dtype=np.float32), (len(joints), 4, 4)).copy()
        skins.append(_SkinData(joints=joints, inverse_bind_matrices=ibms))

    # Collect mesh-bearing nodes in scene traversal order (matching load_glb)
    scenes = gltf.get("scenes", [])
    if scenes:
        scene_idx = int(gltf.get("scene", 0))
        roots = [int(r) for r in scenes[scene_idx].get("nodes", [])]
    else:
        roots = [i for i, par in enumerate(node_parents) if par < 0]

    ordered_mesh_nodes: List[int] = []

    def _walk(ni: int) -> None:
        if "mesh" in nodes_raw[ni]:
            ordered_mesh_nodes.append(ni)
        for ch in nodes_raw[ni].get("children", []):
            _walk(int(ch))

    for r in roots:
        _walk(r)

    meshes_raw = gltf.get("meshes", [])
    primitives: List[_SkinnedPrimitive] = []
    fallback_mat = Material("#CCCCCC", roughness=0.5)

    for ni in ordered_mesh_nodes:
        node = nodes_raw[ni]
        mesh_def = meshes_raw[int(node["mesh"])]
        skin_idx = int(node["skin"]) if "skin" in node else None
        for prim in mesh_def.get("primitives", []):
            if int(prim.get("mode", 4)) != 4:
                continue
            attrs = prim.get("attributes", {})
            if "POSITION" not in attrs:
                continue
            pos = _read_accessor(gltf, bin_blob, int(attrs["POSITION"])).astype(np.float32)
            nrm = (
                _read_accessor(gltf, bin_blob, int(attrs["NORMAL"])).astype(np.float32)
                if "NORMAL" in attrs
                else None
            )
            uv0 = (
                _read_accessor(gltf, bin_blob, int(attrs["TEXCOORD_0"])).astype(np.float32)
                if "TEXCOORD_0" in attrs
                else None
            )
            uv1 = (
                _read_accessor(gltf, bin_blob, int(attrs["TEXCOORD_1"])).astype(np.float32)
                if "TEXCOORD_1" in attrs
                else None
            )
            tan = (
                _read_accessor(gltf, bin_blob, int(attrs["TANGENT"])).astype(np.float32)
                if "TANGENT" in attrs
                else None
            )
            indices = (
                _read_accessor(gltf, bin_blob, int(prim["indices"])).astype(np.uint32)
                if "indices" in prim
                else None
            )
            if "JOINTS_0" in attrs and "WEIGHTS_0" in attrs:
                joints = _read_accessor(gltf, bin_blob, int(attrs["JOINTS_0"])).astype(np.int32)
                weights = _read_accessor(gltf, bin_blob, int(attrs["WEIGHTS_0"])).astype(np.float32)
                wsum = np.sum(weights, axis=1, keepdims=True)
                weights = np.where(wsum > 1e-8, weights / np.maximum(wsum, 1e-8), weights)
            else:
                joints = None
                weights = None

            mat_idx = prim.get("material", None)
            if mat_idx is not None and int(mat_idx) < len(gltf_materials):
                mat_name = str(gltf_materials[int(mat_idx)].get("name", f"material_{mat_idx}"))
            else:
                mat_name = "default"
            mat = next(static_materials_iter, fallback_mat)

            primitives.append(
                _SkinnedPrimitive(
                    node_idx=ni,
                    skin_idx=skin_idx,
                    material_name=mat_name,
                    material=mat,
                    positions=pos,
                    normals=nrm,
                    uvs=uv0,
                    uvs1=uv1,
                    tangents=tan,
                    indices=indices,
                    joints=joints,
                    weights=weights,
                )
            )

    # Decode animation clips
    clips: Dict[str, AnimationClip] = {}
    clip_order: List[str] = []
    for ai, anim in enumerate(gltf.get("animations", [])):
        cname = str(anim.get("name", f"clip_{ai}"))
        samplers = anim.get("samplers", [])
        channels: List[_AnimChannel] = []
        max_t = 0.0
        for ch in anim.get("channels", []):
            target = ch.get("target", {})
            if "node" not in target:
                continue
            path_name = str(target.get("path", ""))
            if path_name not in ("translation", "rotation", "scale"):
                continue
            sampler = samplers[int(ch["sampler"])]
            times = _read_accessor(gltf, bin_blob, int(sampler["input"])).astype(np.float32)
            values = _read_accessor(gltf, bin_blob, int(sampler["output"])).astype(np.float32)
            interp = str(sampler.get("interpolation", "LINEAR"))
            if interp == "CUBICSPLINE":
                values = values.reshape(len(times), 3, -1)
            if len(times) > 0:
                max_t = max(max_t, float(times[-1]))
            channels.append(
                _AnimChannel(
                    node_idx=int(target["node"]),
                    path=path_name,
                    interpolation=interp,
                    times=times,
                    values=values,
                )
            )
        clip_obj = AnimationClip(name=cname, duration=max_t, channels=channels)
        clips[cname] = clip_obj
        clip_order.append(cname)

    return AnimatedGlbAsset(
        nodes_t=nodes_t,
        nodes_r=nodes_r,
        nodes_s=nodes_s,
        nodes_matrix=nodes_matrix,
        node_parents=node_parents,
        node_names=node_names,
        skins=skins,
        primitives=primitives,
        clips=clips,
        clip_order=clip_order,
        y_up_to_z_up=y_up_to_z_up,
    )

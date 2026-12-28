# Created in 2026 by halthinks (ashen-engineX):
# Pure-Python EXT_meshopt_compression decoder (ATTRIBUTES, TRIANGLES, INDICES +
# OCTAHEDRAL, QUATERNION, EXPONENTIAL post-filters) and optional KHR_draco_mesh_compression
# primitive decoder backed by DracoPy.
"""glTF 2.0 geometry & animation compression codecs (EXT_meshopt_compression, KHR_draco_mesh_compression)."""
from __future__ import annotations

import math
import struct
from typing import Dict, Optional

import numpy as np

# ---------------------------------------------------------------------------
# EXT_meshopt_compression — Pure-Python spec-compliant decoder
# ---------------------------------------------------------------------------

_VERTEX_HEADER_MAGIC = 0xA0
_INDEX_HEADER_MAGIC = 0xE0
_SEQUENCE_HEADER_MAGIC = 0xD0
_BYTE_GROUP_SIZE = 16
_VERTEX_BLOCK_SIZE_BYTES = 8192
_VERTEX_BLOCK_MAX_SIZE = 256


def _get_vertex_block_size(vertex_size: int) -> int:
    result = _VERTEX_BLOCK_SIZE_BYTES // vertex_size
    result &= ~(_BYTE_GROUP_SIZE - 1)
    if result < _BYTE_GROUP_SIZE:
        result = _BYTE_GROUP_SIZE
    return min(result, _VERTEX_BLOCK_MAX_SIZE)


def _decode_bytes_group_v0(
    data: memoryview, pos: int, end: int, bitslog2: int
) -> tuple[bytes, int]:
    if bitslog2 == 0:
        return b"\x00" * 16, pos
    if bitslog2 == 1:
        if pos + 4 > end:
            raise ValueError("EXT_meshopt_compression: truncated 2-bit byte group")
        packed = data[pos : pos + 4]
        pos += 4
        out = bytearray(16)
        idx = 0
        for byte in packed:
            for sh in (6, 4, 2, 0):
                v = (byte >> sh) & 3
                if v == 3:
                    if pos >= end:
                        raise ValueError("EXT_meshopt_compression: truncated 2-bit escape byte")
                    v = data[pos]
                    pos += 1
                out[idx] = v
                idx += 1
        return bytes(out), pos
    if bitslog2 == 2:
        if pos + 8 > end:
            raise ValueError("EXT_meshopt_compression: truncated 4-bit byte group")
        packed = data[pos : pos + 8]
        pos += 8
        out = bytearray(16)
        idx = 0
        for byte in packed:
            for sh in (4, 0):
                v = (byte >> sh) & 0x0F
                if v == 15:
                    if pos >= end:
                        raise ValueError("EXT_meshopt_compression: truncated 4-bit escape byte")
                    v = data[pos]
                    pos += 1
                out[idx] = v
                idx += 1
        return bytes(out), pos
    if bitslog2 == 3:
        if pos + 16 > end:
            raise ValueError("EXT_meshopt_compression: truncated 8-bit byte group")
        return bytes(data[pos : pos + 16]), pos + 16
    raise ValueError(f"EXT_meshopt_compression: invalid byte group bitslog2={bitslog2}")


def _decode_bytes_v0(
    data: memoryview, pos: int, end: int, count: int
) -> tuple[bytearray, int]:
    aligned = (count + 15) & ~15
    header_size = ((aligned // 16) + 3) // 4
    if pos + header_size > end:
        raise ValueError("EXT_meshopt_compression: truncated vertex block header")
    header = data[pos : pos + header_size]
    pos += header_size

    out = bytearray(aligned)
    groups = aligned // 16
    for g in range(groups):
        bitslog2 = (header[g >> 2] >> ((g & 3) * 2)) & 3
        chunk, pos = _decode_bytes_group_v0(data, pos, end, bitslog2)
        out[g * 16 : (g + 1) * 16] = chunk
    return out[:count], pos


def decode_meshopt_vertex_buffer(
    encoded: bytes | memoryview, vertex_count: int, vertex_size: int
) -> bytearray:
    """Decode an EXT_meshopt_compression ATTRIBUTES buffer (vertex codec v0)."""
    if vertex_size <= 0 or vertex_size > 256 or (vertex_size % 4) != 0:
        raise ValueError(
            f"EXT_meshopt_compression: invalid vertex byteStride {vertex_size}"
        )
    if vertex_count < 0:
        raise ValueError(f"EXT_meshopt_compression: negative count {vertex_count}")
    if vertex_count == 0:
        return bytearray()

    mv = memoryview(encoded)
    tail_size = max(vertex_size, 32)
    if len(mv) < 1 + tail_size:
        raise ValueError("EXT_meshopt_compression: vertex buffer too small")

    header = mv[0]
    if (header & 0xF0) != _VERTEX_HEADER_MAGIC:
        raise ValueError(
            f"EXT_meshopt_compression: invalid vertex header byte 0x{header:02x}"
        )
    version = header & 0x0F
    if version != 0:
        raise ValueError(
            f"EXT_meshopt_compression: unsupported vertex codec version {version}"
        )

    pos = 1
    end = len(mv) - tail_size
    last_vertex = bytearray(mv[len(mv) - vertex_size :])

    block_max = _get_vertex_block_size(vertex_size)
    out = bytearray(vertex_count * vertex_size)

    offset = 0
    while offset < vertex_count:
        block_size = min(vertex_count - offset, block_max)
        for k in range(vertex_size):
            deltas, pos = _decode_bytes_v0(mv, pos, end, block_size)
            acc = last_vertex[k]
            base = offset * vertex_size + k
            for i in range(block_size):
                v = deltas[i]
                d = (v >> 1) ^ (0xFF if (v & 1) else 0)
                acc = (acc + d) & 0xFF
                out[base + i * vertex_size] = acc
            last_vertex[k] = acc
        offset += block_size

    if pos != end:
        raise ValueError(
            f"EXT_meshopt_compression: vertex stream trailing bytes ({end - pos})"
        )
    return out


def _decode_vbyte(data: memoryview, pos: int, end: int) -> tuple[int, int]:
    if pos >= end:
        raise ValueError("EXT_meshopt_compression: truncated varint")
    lead = data[pos]
    pos += 1
    if lead < 128:
        return lead, pos
    result = lead & 127
    shift = 7
    while True:
        if pos >= end:
            raise ValueError("EXT_meshopt_compression: truncated varint continuation")
        group = data[pos]
        pos += 1
        result |= (group & 127) << shift
        shift += 7
        if group < 128:
            break
        if shift > 35:
            raise ValueError("EXT_meshopt_compression: varint overflow")
    return result, pos


def _decode_index_delta(
    data: memoryview, pos: int, end: int, last: int
) -> tuple[int, int]:
    v, pos = _decode_vbyte(data, pos, end)
    d = (v >> 1) ^ (-(v & 1))
    return (last + d) & 0xFFFFFFFF, pos


def decode_meshopt_index_buffer(
    encoded: bytes | memoryview, index_count: int, index_size: int
) -> bytearray:
    """Decode an EXT_meshopt_compression TRIANGLES buffer (index codec v0/v1)."""
    if index_size not in (2, 4):
        raise ValueError(
            f"EXT_meshopt_compression: invalid TRIANGLES index byteStride {index_size}"
        )
    if (index_count % 3) != 0 or index_count < 0:
        raise ValueError(
            f"EXT_meshopt_compression: TRIANGLES count {index_count} must be a multiple of 3"
        )
    if index_count == 0:
        return bytearray()

    mv = memoryview(encoded)
    tri_count = index_count // 3
    if len(mv) < 1 + tri_count + 16:
        raise ValueError("EXT_meshopt_compression: TRIANGLES buffer too small")

    header = mv[0]
    if (header & 0xF0) != _INDEX_HEADER_MAGIC:
        raise ValueError(
            f"EXT_meshopt_compression: invalid TRIANGLES header byte 0x{header:02x}"
        )
    version = header & 0x0F
    if version > 1:
        raise ValueError(
            f"EXT_meshopt_compression: unsupported TRIANGLES codec version {version}"
        )

    codes = mv[1 : 1 + tri_count]
    extra_pos = 1 + tri_count
    extra_end = len(mv) - 16
    codeaux_table = mv[extra_end:]

    edgefifo = [(0, 0)] * 16
    vertexfifo = [0] * 16
    edgefifo_off = 0
    vertexfifo_off = 0
    next_v = 0
    last_v = 0
    fecmax = 13 if version == 1 else 15

    indices = [0] * index_count
    out_i = 0

    for i in range(tri_count):
        code = codes[i]
        if code < 0xF0:
            fe = code >> 4
            a, b = edgefifo[(edgefifo_off - 1 - fe) & 15]
            fec = code & 0x0F
            if fec < fecmax:
                c = next_v if fec == 0 else vertexfifo[(vertexfifo_off - 1 - fec) & 15]
                if fec == 0:
                    next_v += 1
                indices[out_i] = a
                indices[out_i + 1] = b
                indices[out_i + 2] = c
                out_i += 3

                vertexfifo[vertexfifo_off] = c
                vertexfifo_off = (vertexfifo_off + 1) & 15

                edgefifo[edgefifo_off] = (c, b)
                edgefifo_off = (edgefifo_off + 1) & 15
                edgefifo[edgefifo_off] = (a, c)
                edgefifo_off = (edgefifo_off + 1) & 15
            else:
                if fec != 0x0F:
                    c = (last_v + (fec - (fecmax - 3))) & 0xFFFFFFFF
                    # v1 special relative offsets: fec=13 -> last-1, fec=14 -> last+1
                    c = (last_v - 1) & 0xFFFFFFFF if fec == 13 else (last_v + 1) & 0xFFFFFFFF
                else:
                    c, extra_pos = _decode_index_delta(mv, extra_pos, extra_end, last_v)
                last_v = c

                indices[out_i] = a
                indices[out_i + 1] = b
                indices[out_i + 2] = c
                out_i += 3

                vertexfifo[vertexfifo_off] = c
                vertexfifo_off = (vertexfifo_off + 1) & 15

                edgefifo[edgefifo_off] = (c, b)
                edgefifo_off = (edgefifo_off + 1) & 15
                edgefifo[edgefifo_off] = (a, c)
                edgefifo_off = (edgefifo_off + 1) & 15
        else:
            if code < 0xFE:
                codeaux = codeaux_table[code & 0x0F]
                feb = codeaux >> 4
                fec = codeaux & 0x0F

                a = next_v
                next_v += 1

                if feb == 0:
                    b = next_v
                    next_v += 1
                elif feb < 15:
                    b = vertexfifo[(vertexfifo_off - feb) & 15]
                else:
                    b, extra_pos = _decode_index_delta(mv, extra_pos, extra_end, last_v)
                    last_v = b

                if fec == 0:
                    c = next_v
                    next_v += 1
                elif fec < 15:
                    c = vertexfifo[(vertexfifo_off - fec) & 15]
                else:
                    c, extra_pos = _decode_index_delta(mv, extra_pos, extra_end, last_v)
                    last_v = c

                indices[out_i] = a
                indices[out_i + 1] = b
                indices[out_i + 2] = c
                out_i += 3

                vertexfifo[vertexfifo_off] = a
                vertexfifo_off = (vertexfifo_off + 1) & 15
                if feb == 0 or feb == 15:
                    vertexfifo[vertexfifo_off] = b
                    vertexfifo_off = (vertexfifo_off + 1) & 15
                if fec == 0 or fec == 15:
                    vertexfifo[vertexfifo_off] = c
                    vertexfifo_off = (vertexfifo_off + 1) & 15

                edgefifo[edgefifo_off] = (b, a)
                edgefifo_off = (edgefifo_off + 1) & 15
                edgefifo[edgefifo_off] = (c, b)
                edgefifo_off = (edgefifo_off + 1) & 15
                edgefifo[edgefifo_off] = (a, c)
                edgefifo_off = (edgefifo_off + 1) & 15
            else:
                if extra_pos >= extra_end:
                    raise ValueError("EXT_meshopt_compression: truncated codeaux byte")
                codeaux = mv[extra_pos]
                extra_pos += 1
                fea = 0 if code == 0xFE else 15
                feb = codeaux >> 4
                fec = codeaux & 0x0F

                if fea == 0:
                    a = next_v
                    next_v += 1
                else:
                    a, extra_pos = _decode_index_delta(mv, extra_pos, extra_end, last_v)
                    last_v = a

                if feb == 0:
                    b = next_v
                    next_v += 1
                else:
                    b, extra_pos = _decode_index_delta(mv, extra_pos, extra_end, last_v)
                    last_v = b

                if fec == 0:
                    c = next_v
                    next_v += 1
                else:
                    c, extra_pos = _decode_index_delta(mv, extra_pos, extra_end, last_v)
                    last_v = c

                indices[out_i] = a
                indices[out_i + 1] = b
                indices[out_i + 2] = c
                out_i += 3

                vertexfifo[vertexfifo_off] = a
                vertexfifo_off = (vertexfifo_off + 1) & 15
                vertexfifo[vertexfifo_off] = b
                vertexfifo_off = (vertexfifo_off + 1) & 15
                vertexfifo[vertexfifo_off] = c
                vertexfifo_off = (vertexfifo_off + 1) & 15

                edgefifo[edgefifo_off] = (b, a)
                edgefifo_off = (edgefifo_off + 1) & 15
                edgefifo[edgefifo_off] = (c, b)
                edgefifo_off = (edgefifo_off + 1) & 15
                edgefifo[edgefifo_off] = (a, c)
                edgefifo_off = (edgefifo_off + 1) & 15

    if extra_pos != extra_end:
        raise ValueError(
            f"EXT_meshopt_compression: TRIANGLES trailing bytes ({extra_end - extra_pos})"
        )

    dtype = np.uint16 if index_size == 2 else np.uint32
    return bytearray(np.asarray(indices, dtype=dtype).tobytes())


def decode_meshopt_index_sequence(
    encoded: bytes | memoryview, index_count: int, index_size: int
) -> bytearray:
    """Decode an EXT_meshopt_compression INDICES buffer (index sequence codec v0/v1)."""
    if index_size not in (2, 4):
        raise ValueError(
            f"EXT_meshopt_compression: invalid INDICES byteStride {index_size}"
        )
    if index_count < 0:
        raise ValueError(f"EXT_meshopt_compression: negative INDICES count {index_count}")
    if index_count == 0:
        return bytearray()

    mv = memoryview(encoded)
    if len(mv) < 5:
        raise ValueError("EXT_meshopt_compression: INDICES buffer too small")

    header = mv[0]
    if (header & 0xF0) != _SEQUENCE_HEADER_MAGIC:
        raise ValueError(
            f"EXT_meshopt_compression: invalid INDICES header byte 0x{header:02x}"
        )
    version = header & 0x0F
    if version > 1:
        raise ValueError(
            f"EXT_meshopt_compression: unsupported INDICES codec version {version}"
        )

    pos = 1
    end = len(mv) - 4
    tail = struct.unpack_from("<I", mv, end)[0]
    baseline = tail & 0x7FFFFFFF
    # v1 uses 2-entry last table + 1-bit op; v0 uses 1-bit op with baseline
    last = [0, 0]
    current = 0
    indices = [0] * index_count

    for i in range(index_count):
        v, pos = _decode_vbyte(mv, pos, end)
        op = v & 1
        v >>= 1
        d = (v >> 1) ^ (-(v & 1))
        last[current] = (last[current] + d) & 0xFFFFFFFF
        indices[i] = (last[current] + baseline) & 0xFFFFFFFF if version == 0 else last[current]
        current ^= op

    if pos != end:
        raise ValueError(
            f"EXT_meshopt_compression: INDICES trailing bytes ({end - pos})"
        )

    dtype = np.uint16 if index_size == 2 else np.uint32
    return bytearray(np.asarray(indices, dtype=dtype).tobytes())


# ---------------------------------------------------------------------------
# EXT_meshopt_compression Post-Filters (vectorized NumPy)
# ---------------------------------------------------------------------------

def _apply_filter_octahedral(buf: bytearray, count: int, stride: int) -> bytearray:
    if stride == 4:
        arr = np.frombuffer(buf, dtype=np.int8).reshape(count, 4).copy()
        max_val = 127.0
        out_dtype = np.int8
    elif stride == 8:
        arr = np.frombuffer(buf, dtype=np.int16).reshape(count, 4).copy()
        max_val = 32767.0
        out_dtype = np.int16
    else:
        raise ValueError(
            f"EXT_meshopt_compression: OCTAHEDRAL filter requires stride 4 or 8, got {stride}"
        )

    x = arr[:, 0].astype(np.float32)
    y = arr[:, 1].astype(np.float32)
    one = arr[:, 2].astype(np.float32)
    w = arr[:, 3]

    one_safe = np.where(one == 0.0, 1.0, one)
    x = x / one_safe
    y = y / one_safe
    z = 1.0 - np.abs(x) - np.abs(y)

    t = np.minimum(z, 0.0)
    x = x + np.where(x >= 0.0, t, -t)
    y = y + np.where(y >= 0.0, t, -t)

    length = np.sqrt(x * x + y * y + z * z)
    inv_len = np.where(length > 0.0, max_val / length, 0.0)

    out = np.empty((count, 4), dtype=out_dtype)
    out[:, 0] = np.rint(x * inv_len).clip(-max_val, max_val).astype(out_dtype)
    out[:, 1] = np.rint(y * inv_len).clip(-max_val, max_val).astype(out_dtype)
    out[:, 2] = np.rint(z * inv_len).clip(-max_val, max_val).astype(out_dtype)
    out[:, 3] = w
    return bytearray(out.tobytes())


def _apply_filter_quaternion(buf: bytearray, count: int, stride: int) -> bytearray:
    if stride != 8:
        raise ValueError(
            f"EXT_meshopt_compression: QUATERNION filter requires stride 8, got {stride}"
        )
    arr = np.frombuffer(buf, dtype=np.int16).reshape(count, 4).copy()
    x = arr[:, 0].astype(np.float32)
    y = arr[:, 1].astype(np.float32)
    z = arr[:, 2].astype(np.float32)
    w_raw = arr[:, 3].astype(np.int32)

    qc = w_raw & 3
    # Scale factor per meshoptimizer decodeFilterQuat:
    # range = 1.0 / sqrt(2.0), sf = range / float(w | 3)
    denom = (w_raw | 3).astype(np.float32)
    sf = np.where(denom != 0.0, (1.0 / math.sqrt(2.0)) / denom, 0.0)

    fx = x * sf
    fy = y * sf
    fz = z * sf
    fw = np.sqrt(np.maximum(0.0, 1.0 - fx * fx - fy * fy - fz * fz))

    qx = np.rint(fx * 32767.0).clip(-32767.0, 32767.0).astype(np.int16)
    qy = np.rint(fy * 32767.0).clip(-32767.0, 32767.0).astype(np.int16)
    qz = np.rint(fz * 32767.0).clip(-32767.0, 32767.0).astype(np.int16)
    qw = np.rint(fw * 32767.0).clip(-32767.0, 32767.0).astype(np.int16)

    # Rotate components so largest component lands at index qc:
    # qc == 0: (w, x, y, z) -> actually per meshopt:
    #   data[0] = (qc == 0) ? w : x ... wait: in meshoptimizer vertexfilter.cpp:
    #   r[0] = qx, r[1] = qy, r[2] = qz, r[3] = qw
    #   data[(qc + 1) & 3] = qx; data[(qc + 2) & 3] = qy;
    #   data[(qc + 3) & 3] = qz; data[(qc + 0) & 3] = qw;
    out = np.empty((count, 4), dtype=np.int16)
    idx = np.arange(count)
    out[idx, (qc + 1) & 3] = qx
    out[idx, (qc + 2) & 3] = qy
    out[idx, (qc + 3) & 3] = qz
    out[idx, qc] = qw
    return bytearray(out.tobytes())


def _apply_filter_exponential(buf: bytearray, count: int, stride: int) -> bytearray:
    if stride <= 0 or (stride % 4) != 0:
        raise ValueError(
            f"EXT_meshopt_compression: EXPONENTIAL filter requires stride multiple of 4, got {stride}"
        )
    u32 = np.frombuffer(buf, dtype=np.uint32)
    # Signed 8-bit exponent in top byte, signed 24-bit mantissa in low 24 bits
    exp = u32.view(np.int8)[3::4].astype(np.int32)
    # Sign-extend 24-bit mantissa
    mant_u = (u32 & 0x00FFFFFF).astype(np.int32)
    mant = np.where(mant_u >= 0x00800000, mant_u - 0x01000000, mant_u)
    vals = np.ldexp(mant.astype(np.float64), exp).astype(np.float32)
    return bytearray(vals.tobytes())


def decode_meshopt_buffer_views(gltf: dict, bin_blob: bytes) -> Dict[int, bytes]:
    """Decode all EXT_meshopt_compression bufferViews in a glTF JSON + BIN pair.

    Returns a mapping ``{buffer_view_index: decoded_bytes}`` for every bufferView
    carrying an ``EXT_meshopt_compression`` extension. Uncompressed bufferViews
    are omitted from the returned dict.
    """
    decoded: Dict[int, bytes] = {}
    bvs = gltf.get("bufferViews", [])
    if not isinstance(bvs, list):
        return decoded

    for bv_idx, bv in enumerate(bvs):
        if not isinstance(bv, dict):
            continue
        exts = bv.get("extensions")
        if not isinstance(exts, dict) or "EXT_meshopt_compression" not in exts:
            continue
        ext = exts["EXT_meshopt_compression"]
        if not isinstance(ext, dict):
            raise ValueError(
                f"GLB bufferViews[{bv_idx}] EXT_meshopt_compression must be an object"
            )
        src_buf = ext.get("buffer", 0)
        if not isinstance(src_buf, int) or isinstance(src_buf, bool) or src_buf != 0:
            raise ValueError(
                f"EXT_meshopt_compression buffer index {src_buf!r} is not supported in GLB (expected 0)"
            )
        byte_offset = int(ext.get("byteOffset", 0))
        byte_length = int(ext["byteLength"])
        byte_stride = int(ext["byteStride"])
        count = int(ext["count"])
        mode = str(ext["mode"])
        flt = str(ext.get("filter", "NONE"))

        if byte_offset < 0 or byte_length < 0 or byte_offset + byte_length > len(bin_blob):
            raise ValueError(
                f"EXT_meshopt_compression bufferViews[{bv_idx}] slice exceeds BIN chunk bounds"
            )
        raw = memoryview(bin_blob)[byte_offset : byte_offset + byte_length]

        if mode == "ATTRIBUTES":
            out = decode_meshopt_vertex_buffer(raw, count, byte_stride)
        elif mode == "TRIANGLES":
            out = decode_meshopt_index_buffer(raw, count, byte_stride)
        elif mode == "INDICES":
            out = decode_meshopt_index_sequence(raw, count, byte_stride)
        else:
            raise ValueError(f"EXT_meshopt_compression: unsupported mode {mode!r}")

        if flt == "NONE":
            pass
        elif flt == "OCTAHEDRAL":
            out = _apply_filter_octahedral(out, count, byte_stride)
        elif flt == "QUATERNION":
            out = _apply_filter_quaternion(out, count, byte_stride)
        elif flt == "EXPONENTIAL":
            out = _apply_filter_exponential(out, count, byte_stride)
        else:
            raise ValueError(f"EXT_meshopt_compression: unsupported filter {flt!r}")

        decoded[bv_idx] = bytes(out)

    return decoded


# ---------------------------------------------------------------------------
# KHR_draco_mesh_compression — Optional DracoPy-backed primitive decoder
# ---------------------------------------------------------------------------

def decode_draco_primitive(
    gltf: dict,
    bin_blob: bytes,
    prim: dict,
    decoded_buffer_views: Optional[Dict[int, bytes]] = None,
) -> Dict[str, np.ndarray]:
    """Decode a glTF primitive compressed with KHR_draco_mesh_compression.

    Returns a dictionary mapping glTF attribute names (``POSITION``, ``NORMAL``,
    ``TANGENT``, ``TEXCOORD_0``, ``TEXCOORD_1``, ``JOINTS_0``, ``WEIGHTS_0``, ...)
    plus ``"__indices__"`` (1-D ``uint32`` array if faces exist) to NumPy arrays.
    """
    try:
        import DracoPy  # type: ignore[import-not-found]
    except ImportError as exc:
        raise ImportError(
            "Loading Draco-compressed glTF assets (KHR_draco_mesh_compression) requires "
            "the optional 'DracoPy' package. Install it with: "
            "pip install 'ashen-core[draco]' (or pip install DracoPy)."
        ) from exc

    ext = prim.get("extensions", {}).get("KHR_draco_mesh_compression")
    if not isinstance(ext, dict):
        raise ValueError("KHR_draco_mesh_compression extension must be an object")

    bv_idx = ext.get("bufferView")
    if not isinstance(bv_idx, int) or isinstance(bv_idx, bool) or bv_idx < 0:
        raise ValueError(f"Invalid KHR_draco_mesh_compression bufferView: {bv_idx!r}")

    bvs = gltf.get("bufferViews", [])
    if bv_idx >= len(bvs):
        raise ValueError(f"KHR_draco_mesh_compression bufferView {bv_idx} out of range")

    if decoded_buffer_views is not None and bv_idx in decoded_buffer_views:
        raw_bytes = decoded_buffer_views[bv_idx]
    else:
        bv = bvs[bv_idx]
        if bv.get("buffer", 0) != 0:
            raise ValueError(
                f"Unsupported buffer index {bv.get('buffer')!r} in KHR_draco_mesh_compression"
            )
        bv_off = int(bv.get("byteOffset", 0))
        bv_len = int(bv["byteLength"])
        if bv_off < 0 or bv_len <= 0 or bv_off + bv_len > len(bin_blob):
            raise ValueError("KHR_draco_mesh_compression bufferView exceeds BIN chunk bounds")
        raw_bytes = bin_blob[bv_off : bv_off + bv_len]

    draco_mesh = DracoPy.decode(raw_bytes)
    result: Dict[str, np.ndarray] = {}

    attr_map = ext.get("attributes", {})
    if not isinstance(attr_map, dict):
        raise ValueError("KHR_draco_mesh_compression attributes must be an object")

    accessors = gltf.get("accessors", [])
    prim_attrs = prim.get("attributes", {})

    for attr_name, unique_id in attr_map.items():
        if not isinstance(unique_id, int) or isinstance(unique_id, bool):
            raise ValueError(
                f"Invalid Draco attribute unique_id {unique_id!r} for {attr_name!r}"
            )
        attr_info = draco_mesh.get_attribute_by_unique_id(unique_id)
        if attr_info is not None and attr_info.get("data") is not None:
            arr = np.asarray(attr_info["data"])
        elif attr_name == "POSITION" and getattr(draco_mesh, "points", None) is not None:
            arr = np.asarray(draco_mesh.points)
        elif attr_name == "NORMAL" and getattr(draco_mesh, "normals", None) is not None:
            arr = np.asarray(draco_mesh.normals)
        elif attr_name == "TEXCOORD_0" and getattr(draco_mesh, "tex_coord", None) is not None:
            arr = np.asarray(draco_mesh.tex_coord)
        else:
            continue

        # Normalize integer attributes if the corresponding glTF accessor specifies normalized=True
        acc_idx = prim_attrs.get(attr_name)
        if isinstance(acc_idx, int) and 0 <= acc_idx < len(accessors):
            acc = accessors[acc_idx]
            if acc.get("normalized", False) and np.issubdtype(arr.dtype, np.integer):
                info = np.iinfo(arr.dtype)
                if np.issubdtype(arr.dtype, np.unsignedinteger):
                    arr = arr.astype(np.float32) / float(info.max)
                else:
                    arr = np.maximum(arr.astype(np.float32) / float(info.max), -1.0)

        result[attr_name] = arr.copy()

    faces = getattr(draco_mesh, "faces", None)
    if faces is not None and len(faces) > 0:
        result["__indices__"] = np.asarray(faces, dtype=np.uint32).reshape(-1).copy()

    return result

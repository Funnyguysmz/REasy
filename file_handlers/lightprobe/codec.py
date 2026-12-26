"""Strict RE4 probe codecs and a CPU query for the legacy tetrahedral grid.

PRB has no embedded version. Use these entry points for .prb.9 and .lprb.6
resources only. Coordinates and light terms are supplied by the caller.
"""
from dataclasses import dataclass
from itertools import permutations
import math
import operator
import struct

import numpy as np

from utils.hash_util import murmur3_hash
from .data import PrbData, LprbData
from .prb_parser import _LEGACY_TETRAHEDRON_DTYPE, parse_prb
from .lprb_parser import parse_lprb


@dataclass(frozen=True, slots=True)
class ProbeHit:
    tetra: int
    steps: int
    ids: tuple[int, ...]
    weights: tuple[float, ...]
    error_m: float


def _neighbors(ids):
    # The neighbor in lane k is across the face opposite vertex k.
    result = np.full(ids.shape, -1, dtype="<i4")
    pending = {}
    for i, vertices in enumerate(ids.tolist()):
        for k in range(4):
            face = tuple(sorted(vertices[:k] + vertices[k + 1:]))
            pair = pending.get(face)
            if pair is None:
                pending[face] = i, k
            else:
                j, lane = pair
                if result[j, lane] != -1:
                    raise ValueError("More than two tetrahedra share a face")
                result[j, lane], result[i, k] = i, j
    return result


def _edges(pos, indices):
    vertices = pos[indices].astype(np.float64)
    return (vertices[:, :3] - vertices[:, 3:]).transpose(0, 2, 1)


def decode_prb9(data: bytes) -> PrbData:
    """Parse and check tetrahedra, reciprocal neighbors and inverse transforms."""
    net = parse_prb(data, version=9)
    pos = net.probe_positions
    ids = net.tetra_probe_indices.reshape(-1, 4)
    matrix = net.tetra_transforms.reshape(-1, 3, 4)
    if (not len(ids) or not len(net.grid_indices) or not np.isfinite(pos).all()
            or not np.isfinite(matrix).all() or not np.isfinite(net.grid_bias).all()
            or not all(math.isfinite(x) and x > 0 for x in net.inv_cell_size)):
        raise ValueError("Invalid probe grid or transform")
    edges = _edges(pos, ids)
    if np.any(np.linalg.det(edges) >= 0):
        raise ValueError("Degenerate or inverted tetrahedron")
    if (not np.array_equal(matrix[:, :, 3], pos[ids[:, 3]])
            or not np.allclose(matrix[:, :, :3], np.linalg.inv(edges), rtol=1e-4, atol=1e-5)):
        raise ValueError("Probe transform disagrees with vertices")
    if not np.array_equal(_neighbors(ids), net.tetra_neighbors.reshape(-1, 4)):
        raise ValueError("Inconsistent tetrahedron neighbors")
    return net


def encode_prb9(positions, shape) -> bytes:
    """Triangulate a rectangular XYZ lattice, Z fastest. Spacing may differ by axis."""
    shape = tuple(map(operator.index, shape))
    if len(shape) != 3 or min(shape) < 2:
        raise ValueError("Expected three lattice dimensions of at least two")
    cells = tuple(n - 1 for n in shape)
    count = math.prod(cells)
    sx, sy = cells[1] * cells[2], cells[2]
    if sx > 65535 or count * 6 > 0x7fffffff or math.prod(shape) > 0xffffffff:
        raise ValueError("Grid exceeds PRB9 strides or indices")
    pos = np.asarray(positions, dtype="<f4")
    if pos.shape != (math.prod(shape), 3) or not np.isfinite(pos).all():
        raise ValueError("Expected one finite XYZ position per lattice point")
    grid = np.indices(shape).reshape(3, -1).T
    step = (pos[-1].astype(float) - pos[0]) / cells
    expected = pos[0] + grid * step
    if np.any(step <= 0) or np.any(abs(pos - expected) > step * 1e-4):
        raise ValueError("Positions must form a regular increasing XYZ grid")
    strides = np.array((shape[1] * shape[2], shape[2], 1))
    starts = np.indices(cells).reshape(3, -1).T @ strides
    # Each path along the three distinct axes gives one simplex of the cube.
    paths = np.array(list(permutations(strides))).cumsum(axis=1)
    paths = np.pad(paths, ((0, 0), (1, 0)))
    ids = (starts[:, None, None] + paths).reshape(-1, 4).astype("<u4")
    det = np.linalg.det(_edges(pos, ids))
    if np.any(det == 0):
        raise ValueError("Collapsed tetrahedron after float32 conversion")
    ids[det > 0, :2] = ids[det > 0, 1::-1]
    records = np.empty(len(ids), dtype=_LEGACY_TETRAHEDRON_DTYPE)
    records["probe_indices"] = ids
    records["neighbors"] = _neighbors(ids)
    records["transform"][:, :, :3] = np.linalg.inv(_edges(pos, ids))
    records["transform"][:, :, 3] = pos[ids[:, 3]]
    inv = (1 / step).astype("<f4")
    bias = -pos[0] * inv
    if not all(np.isfinite(x).all() for x in (records["transform"], inv, bias)):
        raise ValueError("Grid cannot be represented in float32")
    seeds = np.arange(0, count * 6, 6, dtype="<u4")
    bsp = struct.pack("<3fI3fHH", *bias, count, *inv, sx, sy) + seeds.tobytes()
    return b"".join((struct.pack("<I", len(pos)), np.pad(pos, ((0, 0), (0, 1))).tobytes(),
                     struct.pack("<I", len(ids)), records.tobytes(), struct.pack("<I", len(bsp)), bsp))


def locate_probe(net: PrbData, point) -> ProbeHit | None:
    """Walk from the BSP seed. The upper grid boundary is exclusive."""
    p = np.asarray(point, dtype=np.float32)
    if net.version != 9 or p.shape != (3,) or not np.isfinite(p).all():
        raise ValueError("Expected a decoded PRB9 and a finite XYZ point")
    cell = np.floor(p * np.float32(net.inv_cell_size) + np.float32(net.grid_bias))
    if np.any(cell < 0) or np.any(cell >= net.grid_dimensions):
        return None
    stride = (net.linear_x_stride, net.linear_y_stride, 1)
    current = int(net.grid_indices[cell.astype(np.int64) @ stride])
    if current == 0xffffffff:
        return None
    visited = set()
    for step in range(1, 200):
        if current == -1:
            return None
        if not 0 <= current < net.tetrahedron_count or current in visited:
            raise ValueError("Invalid or cyclic probe walk")
        visited.add(current)
        m = net.tetra_transforms.reshape(-1, 3, 4)[current]
        w = m[:, :3] @ (p - m[:, 3])
        weights = np.append(w, 1 - w.sum())
        lane = int(weights.argmin())
        if not np.isfinite(weights).all():
            raise ValueError("Non-finite probe weights")
        if weights[lane] >= -1e-5:
            ids = net.tetra_probe_indices.reshape(-1, 4)[current]
            err = np.linalg.norm(weights @ net.probe_positions[ids] - p)
            return ProbeHit(current, step, tuple(map(int, ids)), tuple(map(float, weights)), float(err))
        current = int(net.tetra_neighbors.reshape(-1, 4)[current, lane])
    return None


def encode_lprb6(terms_rgb) -> bytes:
    """Pack twelve unsigned RGB terms per probe, sharing identical R11G11B10 rows."""
    values = np.asarray(terms_rgb, dtype=np.float64)
    if (values.ndim != 3 or not len(values) or values.shape[1:] != (12, 3)
            or not np.isfinite(values).all() or np.any(values < 0)
            or np.any(values > (65024, 65024, 64512))):
        raise ValueError("Expected representable unsigned RGB terms of shape (N, 12, 3)")
    bits = np.abs(values).astype("<f2").view("<u2").astype("<u4")
    r, g, b = np.moveaxis(bits, -1, 0)
    packed = (r >> 4) | ((g >> 4) << 11) | ((b >> 5) << 22)
    unique, indices = np.unique(packed, axis=0, return_inverse=True)
    n = len(values)
    if 4 * n + 48 * len(unique) > 0xffffffff:
        raise ValueError("LPRB payload too large")
    offsets = (4 * n + 48 * indices.reshape(-1)).astype("<u4")
    body = offsets.tobytes() + unique.astype("<u4").tobytes()
    return struct.pack("<4sIII", b"NPRB", n, len(body), murmur3_hash(body) & 0xffffffff) + body


def decode_lprb6(data: bytes, count: int | None = None) -> LprbData:
    """Check the full payload including its checksum and record boundaries."""
    if len(data) < 16 or data[:4] != b"NPRB":
        raise ValueError("Missing LPRB6 header")
    n, size, checksum = struct.unpack_from("<III", data, 4)
    if not n or (count is not None and n != count) or size != len(data) - 16:
        raise ValueError("Inconsistent probe count or payload size")
    if size <= 4 * n or (size - 4 * n) % 48 or checksum != murmur3_hash(data[16:]) & 0xffffffff:
        raise ValueError("Invalid lighting records or checksum")
    offsets = np.frombuffer(data, "<u4", n, 16)
    if np.any(offsets < 4 * n) or np.any((offsets - 4 * n) % 48):
        raise ValueError("Invalid lighting record alignment")
    result = parse_lprb(data, version=6)
    if not np.isfinite(result.terms_rgb).all():
        raise ValueError("Non-finite lighting term")
    return result

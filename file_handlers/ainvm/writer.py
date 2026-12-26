"""Append a separate triangulated surface. Preserve the template's existing graph topology."""
import math
import struct

import numpy as np

from .reader import _require, parse_ainvm


def _words(*values):
    return struct.pack(f"<{len(values)}I", *values)


def _pad(buf):
    buf.extend(bytes(-len(buf) % 16))


def _shift(ids, threshold, count):
    # Special nodes follow the ordinary cells in each graph.
    out = ids.copy()
    out[out >= threshold] += count
    return out


def _surface(vertices, triangles):
    points = np.asarray(vertices, dtype="<f4")
    ids = np.asarray(triangles)
    _require(points.ndim == 2 and points.shape[1] == 3 and len(points) and np.isfinite(points).all(),
             "Expected finite XYZ positions")
    _require(ids.ndim == 2 and ids.shape[1] == 3 and len(ids) and ids.dtype.kind in "iu"
             and ids.min() >= 0 and ids.max() < len(points), "Invalid triangle indices")
    _require(len(np.unique(ids)) == len(points), "Unreferenced input vertices")
    tri = points[ids].astype(float)
    _require(np.all(np.cross(tri[:, 1] - tri[:, 0], tri[:, 2] - tri[:, 0])[:, 1] > 0),
             "Expected non-degenerate, upward-facing triangles")
    sides = {}
    for i, face in enumerate(ids.tolist()):
        for j, a in enumerate(face):
            key = a, face[(j + 1) % 3]
            _require(key not in sides, "Repeated directed side")
            sides[key] = (i, j)
    flags = np.full(ids.shape, 25, dtype=np.uint8)
    arcs = []
    for (a, b), (i, side) in sides.items():
        if (b, a) in sides:
            target, lane = sides[b, a]
            flags[i, side] = 24
            arcs.append((0, i, target, lane, 0, 0, 0))
    return points, ids, flags, np.asarray(arcs, dtype="<i4").reshape(-1, 7)


def _extend(graph, fine, surface, bounds, diameter):
    vertices, ids, flags, arcs = surface
    count, offset, base = len(ids), len(graph.cells), len(graph.vertices)
    _require(len(graph.nodes) + count < 2**31 and len(graph.edges) + len(arcs) < 2**31
             and base + len(vertices) < 2**32, "Navigation graph exceeds index domain")
    limits = graph.bounds.copy()
    lo = np.minimum(vertices.min(0), limits[0, :3])
    hi = np.maximum(vertices.max(0), limits[1, :3])
    if bounds is not None:
        new = np.asarray(bounds, dtype="<f4")
        _require(new.shape == (2, 3) and np.isfinite(new).all()
                 and np.all(new[0] <= lo) and np.all(new[1] >= hi), "Bounds would clip navigation")
        lo, hi = new
    _require(lo[1] == limits[0, 1] and hi[1] == limits[1, 1], "Cannot move the original height slices")
    limits[0, :3], limits[1, :3] = lo, hi

    out = bytearray(graph._prefix)
    out.extend(_words(offset + count))
    for cell in graph.cells:
        n = len(cell.indices)
        if not fine:
            out.extend(_words(n))
        out.extend(_words(*cell.indices))
        out.extend(cell.flags + bytes(-n % 4))
        out.extend(struct.pack(f"<{n}f", *cell.lengths_squared))
        if not fine:
            out.extend(struct.pack("<6f", *cell.bounds))

    tri = vertices[ids]
    lengths = np.linalg.norm(np.roll(tri, -1, axis=1) - tri, axis=2)
    # Only the fine graph adds the agent diameter to traversable sides.
    if fine:
        lengths = lengths + diameter * (flags == 24)
    squares = (lengths ** 2).astype("<f4")
    _require(np.isfinite(squares).all() and (squares > 0).all(), "Unrepresentable side length")
    lower, upper = tri.min(axis=1), tri.max(axis=1)
    for j, face in enumerate(ids.tolist()):
        if not fine:
            out.extend(_words(3))
        out.extend(_words(*(base + index for index in face)))
        out.extend(flags[j].tobytes() + b"\0" + squares[j].tobytes())
        if not fine:
            out.extend(lower[j].tobytes() + upper[j].tobytes())
    out.extend(graph._groups)
    out.extend(_words(base + len(vertices)))
    out.extend(graph.vertices.tobytes())
    out.extend(np.pad(vertices, ((0, 0), (0, 1))).tobytes())

    nodes = np.zeros((count, 8), dtype="<i4")
    nodes[:, 0] = nodes[:, 2] = np.arange(offset, offset + count)
    nodes[:, 4] = int(fine)
    nodes[:, 7] = (flags == 24).sum(axis=1)
    special = graph.nodes[offset:].copy()
    special[:, 0] += count
    size = len(graph.nodes) + count
    out.extend(_words(size, size - 1))
    out.extend(graph.nodes[:offset].tobytes() + nodes.tobytes() + special.tobytes())

    old = graph.edges.copy()
    special_rows = np.flatnonzero((old[:, 1:3] >= offset).any(axis=1))
    at = special_rows[0] if len(special_rows) else len(old)
    old[:, 1:3] = _shift(old[:, 1:3], offset, count)
    new = arcs.copy()
    new[:, 1:3] += offset
    edges = np.vstack((old[:at], new, old[at:]))
    edges[:, 0] = np.arange(len(edges))
    out.extend(_words(len(edges)) + edges.tobytes())
    out.extend(graph._settings + limits.tobytes())
    if fine:
        out.extend(bytes(16))
    else:
        levels = np.linspace(lo[1], hi[1], 5)
        buckets = []
        for i, bucket in enumerate(graph.buckets):
            overlap = (upper[:, 1] >= levels[i]) & (lower[:, 1] <= levels[i + 1])
            extra = np.flatnonzero(overlap) + offset
            buckets.append(np.concatenate((_shift(bucket, offset, count), extra)).astype("<i4"))
        out.extend(_words(*map(len, buckets)))
        for bucket in buckets:
            out.extend(bucket.tobytes())
    _pad(out)
    return out


def append_island(template: bytes, vertices, triangles, *, version=18, agent_diameter=0.6,
                  bounds=None) -> bytes:
    """Append independent triangles to both graphs, with reciprocal internal portals.

    Use XYZ points, Y up, and local zero-based triangle indices. Optional bounds
    are (min_xyz, max_xyz) and may only expand X/Z. Existing special nodes,
    height slices and opaque suffix data are retained. No links to the original
    cells are inferred. Overlap and game-specific path feasibility are not tested.
    """
    src = bytes(template)
    nav = parse_ainvm(src, version=version)
    _require(math.isfinite(agent_diameter) and agent_diameter >= 0, "Invalid agent diameter")
    surface = _surface(vertices, triangles)
    count = len(surface[1])
    fa, cb = len(nav.fine.cells), len(nav.coarse.cells)
    extra, rsz, tail, fine, _, _, _ = nav._pointers
    out = bytearray(src[:fine])
    out.extend(_extend(nav.fine, True, surface, bounds, float(agent_diameter)))
    coarse = len(out)
    out.extend(_extend(nav.coarse, False, surface, bounds, float(agent_diameter)))
    forward = len(out)
    mapping = _shift(nav.forward, cb, count)
    out.extend(mapping[:fa].tobytes())
    out.extend(np.arange(cb, cb + count, dtype="<i4").tobytes())
    out.extend(mapping[fa:].tobytes())
    _pad(out)
    reverse = len(out)
    for row in nav.reverse[:cb]:
        out.extend(_words(len(row)) + _shift(row, fa, count).tobytes())
    for j in range(count):
        out.extend(_words(1, fa + j))
    for row in nav.reverse[cb:]:
        out.extend(_words(len(row)) + _shift(row, fa, count).tobytes())
    _pad(out)
    delta = len(out) - extra
    out.extend(src[extra:])
    struct.pack_into("<7Q", out, nav._directory, extra + delta, rsz + delta, tail + delta,
                     fine, forward, coarse, reverse)
    result = bytes(out)
    check = parse_ainvm(result)
    _require(np.array_equal(check.forward[fa:fa + count], np.arange(cb, cb + count)),
             "Cross-graph readback mismatch")
    return result

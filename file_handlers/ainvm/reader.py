"""Bounded structural reader for the AIMP triangle / polygon graph pair."""
from dataclasses import dataclass, field
import math
import struct

import numpy as np


class AinvmError(ValueError):
    """Unsupported or inconsistent navigation resource."""


@dataclass(frozen=True, slots=True)
class Cell:
    indices: tuple[int, ...]
    flags: bytes
    lengths_squared: tuple[float, ...]
    bounds: tuple[float, ...] | None


@dataclass(frozen=True, slots=True)
class Graph:
    """Arrays are read-only views. Nodes include the trailing boundary/AABB nodes."""
    cells: tuple[Cell, ...]
    vertices: np.ndarray
    nodes: np.ndarray
    edges: np.ndarray
    bounds: np.ndarray
    buckets: tuple[np.ndarray, ...]
    _prefix: bytes = field(repr=False)
    _groups: bytes = field(repr=False)
    _settings: bytes = field(repr=False)


@dataclass(frozen=True, slots=True)
class Navigation:
    name: str
    fine: Graph
    coarse: Graph
    forward: np.ndarray
    reverse: tuple[np.ndarray, ...]
    _pointers: tuple[int, ...] = field(repr=False)
    _directory: int = field(repr=False)


def _require(ok, message):
    if not ok:
        raise AinvmError(message)


class _Cursor:
    def __init__(self, data, start, end):
        self.data, self.pos, self.end = data, start, end

    def take(self, size):
        start = self.pos
        _require(0 <= size <= self.end - start, "Truncated AIMP section")
        self.pos += size
        return self.data[start:self.pos]

    def words(self, n, fmt="I"):
        return struct.unpack(f"<{n}{fmt}", self.take(n * 4))

    def u32(self):
        return self.words(1)[0]

    def array(self, n, width=1, dtype="<i4"):
        values = np.frombuffer(self.take(n * width * 4), dtype)
        return values if width == 1 else values.reshape(n, width)

    def string(self):
        n = self.u32()
        _require(n > 0, "Missing AIMP string")
        raw = self.take(2 * n)
        _require(not any(self.take((-2 * n) % 4)), "Bad name alignment")
        try:
            value = bytes(raw).decode("utf-16-le")
        except UnicodeError as exc:
            raise AinvmError("Invalid AIMP UTF-16") from exc
        _require(value.endswith("\0") and "\0" not in value[:-1], "Invalid AIMP string")
        return value[:-1]

    def finish(self):
        _require(self.end - self.pos < 16 and not any(self.take(self.end - self.pos)),
                 "Unknown data or nonzero padding after section")


def _cell(r, fine):
    n = 3 if fine else r.u32()
    _require(3 <= n <= 6, "Unsupported polygon size")
    indices = r.words(n)
    flags = bytes(r.take(n))
    _require(not any(r.take(-n % 4)), "Unrecognized side padding")
    lengths = r.words(n, "f")
    _require(len(set(indices)) == n and all(math.isfinite(x) and x > 0 for x in lengths),
             "Invalid navigation sides")
    box = None if fine else r.words(6, "f")
    if box:
        _require(all(map(math.isfinite, box)) and all(a <= b for a, b in zip(box, box[3:])),
                 "Invalid polygon bounds")
    return Cell(indices, flags, lengths, box)


def _graph(data, start, end, fine):
    r = _Cursor(data, start, end)
    tag, special = ("Triangle", "MapBoundary") if fine else ("Polygon", "MapAABB")
    prefix = "via.navigation.map.ContentGroup"
    _require(r.u32() == 2 and r.string() == prefix + tag, "Unsupported graph content")
    header = bytes(data[start:r.pos])
    count = r.u32()
    _require(0 < count <= (end - r.pos) // (28 if fine else 56), "Invalid cell count")
    cells = tuple(_cell(r, fine) for _ in range(count))
    start_group = r.pos
    _require(r.string() == prefix + special, "Unsupported secondary group")
    extra = r.u32()
    r.take(extra * (56 if fine else 60))
    _require(r.u32() == 0, "Unsupported additional graph data")
    groups = bytes(data[start_group:r.pos])
    vertices = r.array(r.u32(), 4, "<f4")
    _require(np.isfinite(vertices).all() and max(max(c.indices) for c in cells) < len(vertices),
             "Invalid navigation vertex or reference")
    n, last = r.words(2)
    _require(n == count + extra and last == n - 1, "Invalid node count")
    nodes = r.array(n, 8)
    _require(np.array_equal(nodes[:, 0], np.arange(n))
             and np.array_equal(nodes[:count, 2], np.arange(count))
             and np.all(nodes[:count, 1] == 0) and np.all(nodes[count:, 1] == 1)
             and np.all((nodes[count:, 2] >= 0) & (nodes[count:, 2] < extra)), "Invalid node table")
    edges = r.array(r.u32(), 7)
    _require(np.array_equal(edges[:, 0], np.arange(len(edges)))
             and np.all((edges[:, 1:3] >= 0) & (edges[:, 1:3] < n)), "Invalid edge IDs")
    _require(np.array_equal(np.bincount(edges[:, 1], minlength=n), nodes[:, 7]), "Edge degree mismatch")
    links = edges[edges[:, 2] < count]
    sides = np.array([len(c.indices) for c in cells])
    _require(np.all((links[:, 3] & 0xffffff) < sides[links[:, 2]]), "Invalid target side")
    settings = bytes(r.take(12))
    flag, scale, slope = struct.unpack("<Iff", settings)
    _require(not flag and math.isfinite(scale) and math.isfinite(slope), "Unknown graph settings")
    bounds = r.array(2, 4, "<f4")
    _require(np.isfinite(bounds).all() and np.all(bounds[0, :3] <= bounds[1, :3])
             and bounds[0, 1] < bounds[1, 1], "Invalid graph bounds")
    if fine:
        _require(not any(r.take(16)), "Unsupported fine graph buckets")
        buckets = ()
    else:
        buckets = tuple(r.array(size) for size in r.words(4))
        cuts = np.linspace(*bounds[:, 1], 5)
        boxes = np.array([cell.bounds for cell in cells])
        for i, bucket in enumerate(buckets):
            _require(np.all((bucket >= 0) & (bucket < n)) and len(np.unique(bucket)) == len(bucket),
                     "Invalid height bucket")
            expected = np.flatnonzero((boxes[:, 4] >= cuts[i]) & (boxes[:, 1] <= cuts[i + 1]))
            _require(np.array_equal(np.sort(bucket[bucket < count]), expected),
                     "Polygon does not match its height bucket")
    r.finish()
    return Graph(cells, vertices, nodes, edges, bounds, buckets, header, groups, settings)


def parse_ainvm(data: bytes, *, version: int = 18) -> Navigation:
    """Read both graphs and their cross-references. Supply the suffix version.

    The AIMP header has no extension number. Unknown secondary group layouts
    are rejected. Boundary payloads and the RSZ suffix stay opaque.
    """
    _require(version == 18, "Expected .ainvm.18")
    view = memoryview(bytes(data))
    head = _Cursor(view, 0, len(view))
    _require(head.take(4) == b"AIMP", "Invalid navigation signature")
    name = head.string()
    head.string()
    _require(head.u32() == 0, "Unsupported AIMP header")
    head.take(16)
    _require(head.u32() == 1, "Expected one dual graph")
    directory = head.pos
    pointers = struct.unpack("<7Q", head.take(56))
    extra, rsz, tail, fine, forward, coarse, reverse = pointers
    _require(head.pos <= fine < coarse < forward < reverse < extra < rsz < tail
             and tail + 20 == len(view) and all(p % 16 == 0 for p in pointers),
             "Invalid section order, alignment or length")
    head.end = fine
    head.finish()
    _require(view[rsz:rsz + 4] == b"RSZ\0", "Missing RSZ suffix")
    a = _graph(view, fine, coarse, True)
    b = _graph(view, coarse, forward, False)
    r = _Cursor(view, forward, reverse)
    mapping = r.array(len(a.nodes))
    _require(np.all((mapping >= -1) & (mapping < len(b.nodes))), "Invalid forward map")
    r.finish()
    r = _Cursor(view, reverse, extra)
    back = tuple(r.array(r.u32()) for _ in b.nodes)
    r.finish()
    covered = mapping == -1
    for i, group in enumerate(back):
        _require(np.all((group >= 0) & (group < len(a.nodes))), "Invalid reverse map")
        # A fine node may belong to multiple coarse groups.
        covered[group[mapping[group] == i]] = True
    _require(covered.all(), "Forward and reverse navigation maps disagree")
    return Navigation(name, a, b, mapping, back, pointers, directory)

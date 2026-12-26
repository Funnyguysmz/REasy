"""Two-sided triangle crossings for static meshes in a common coordinate frame.

Build the index from current geometry. No game BVH or collision filters are used.
Coplanar overlap, tangency, endpoint-only contact and containment without a
surface crossing are deliberately outside this query.
"""
from __future__ import annotations

from collections.abc import Iterator, Mapping
from dataclasses import dataclass
import math

import numpy as np


@dataclass(frozen=True, slots=True)
class TriangleCrossing:
    left_face: int
    right_face: int
    point: tuple[float, float, float]


@dataclass(slots=True)
class _Node:
    low: np.ndarray
    high: np.ndarray
    indices: np.ndarray
    children: tuple[_Node, ...] = ()


def _build(low, high, centers, indices):
    node = _Node(low[indices].min(0), high[indices].max(0), indices)
    if len(indices) > 24:
        mid = len(indices) // 2
        axis = (node.high - node.low).argmax()
        indices[:] = indices[np.argpartition(centers[indices, axis], mid)]
        node.children = tuple(_build(low, high, centers, part)
                              for part in (indices[:mid], indices[mid:]))
    return node


def _dot(a, b):
    return np.einsum("ij,ij->i", a, b)


def _clip(tri, distances):
    """Intersect each straddling triangle with a plane using signed distances."""
    order = distances.argsort(axis=1)
    row = np.arange(len(order))
    mid = order[:, 1]
    lone_is_low = distances[row, mid] >= 0
    lone = np.where(lone_is_low, order[:, 0], order[:, 2])
    other = np.where(lone_is_low, order[:, 2], order[:, 0])
    p = tri[row, lone]
    distance = distances[row, lone]

    def through(index):
        fraction = distance / (distance - distances[row, index])
        return p + fraction[:, None] * (tri[row, index] - p)

    return through(mid), through(other)


def _intersections(a, b, tolerance):
    """Produce an interior witness on the common segment, never an AABB center."""
    def normals(t):
        n = np.cross(t[:, 1] - t[:, 0], t[:, 2] - t[:, 0])
        size = np.linalg.norm(n, axis=1, keepdims=True)
        return np.divide(n, size, out=np.zeros_like(n), where=size > 0)

    na, nb = normals(a), normals(b)
    da = np.einsum("ijk,ik->ij", a - b[:, :1], nb)
    db = np.einsum("ijk,ik->ij", b - a[:, :1], na)
    # Both faces must have material on both sides of the other plane.
    keep = np.flatnonzero((da.min(1) < -tolerance) & (da.max(1) > tolerance)
                         & (db.min(1) < -tolerance) & (db.max(1) > tolerance))
    if not len(keep):
        return
    start, end = _clip(a[keep], da[keep])
    p, q = _clip(b[keep], db[keep])
    direction = end - start
    length = np.linalg.norm(direction, axis=1)
    direction = np.divide(direction, length[:, None], out=np.zeros_like(direction),
                          where=length[:, None] > 0)
    x, y = _dot(p - start, direction), _dot(q - start, direction)
    lo = np.maximum(0., np.minimum(x, y))
    hi = np.minimum(length, np.maximum(x, y))
    for j in np.flatnonzero(hi - lo > tolerance):
        yield keep[j], start[j] + (.5 * (lo[j] + hi[j])) * direction[j]


def _check_tolerance(value):
    if not math.isfinite(value) or value < 0:
        raise ValueError("Expected a nonnegative finite tolerance")


class TriangleBVH:
    """Reusable index over a snapshot of (N, 3, 3) triangle coordinates.

    Returned face indices refer to the original rows. Degenerate triangles
    retain their indices but cannot produce transverse crossings.
    """

    def __init__(self, triangles):
        faces = np.asarray(triangles)
        if faces.shape == (0,):
            faces = np.empty((0, 3, 3))
        if (faces.ndim != 3 or faces.shape[1:] != (3, 3) or faces.dtype.kind not in "iuf"
                or not np.isfinite(faces).all()):
            raise ValueError("Expected finite triangles shaped (N, 3, 3)")
        self._faces = np.array(faces, dtype=np.float64, order="C", copy=True)
        if np.any(np.abs(self._faces) > np.finfo(np.float32).max):
            raise ValueError("Coordinates exceed the mesh domain")
        self._low, self._high = self._faces.min(1), self._faces.max(1)
        self._root = (_build(self._low, self._high, (self._low + self._high) * .5,
                             np.arange(len(faces))) if len(faces) else None)

    def _candidates(self, other):
        if self._root is None or other._root is None:
            return
        stack = [(self._root, other._root)]
        while stack:
            a, b = stack.pop()
            if (a.low > b.high).any() or (b.low > a.high).any():
                continue
            if a.children and (not b.children or len(a.indices) >= len(b.indices)):
                stack.extend((child, b) for child in a.children)
            elif b.children:
                stack.extend((a, child) for child in b.children)
            else:
                left, right = a.indices, b.indices
                mask = ((self._low[left, None] <= other._high[right]).all(axis=2)
                        & (self._high[left, None] >= other._low[right]).all(axis=2))
                if self is other:
                    mask &= left[:, None] < right
                i, j = np.nonzero(mask)
                if len(i):
                    yield left[i], right[j]

    def crossings(self, other: TriangleBVH, *, tolerance=1e-6) -> Iterator[TriangleCrossing]:
        """Yield one point per transversely crossing face pair, in traversal order.

        Tolerance is a distance in the input space, applied to plane distances
        and overlap length. Self-queries return each unordered face pair once.
        """
        _check_tolerance(tolerance)
        if not isinstance(other, TriangleBVH):
            raise TypeError("Expected another TriangleBVH")

        def process(batch):
            i, j = (np.concatenate(rows) for rows in zip(*batch))
            for k, point in _intersections(self._faces[i], other._faces[j], tolerance):
                yield TriangleCrossing(int(i[k]), int(j[k]), tuple(map(float, point)))

        batch = []
        size = 0
        for i, j in self._candidates(other):
            batch.append((i, j))
            size += len(i)
            if size >= 512:
                yield from process(batch)
                batch.clear()
                size = 0
        if batch:
            yield from process(batch)

    def first_crossing(self, other: TriangleBVH, *, tolerance=1e-6) -> TriangleCrossing | None:
        """Return one witness or None. This does not test for solid containment."""
        return next(self.crossings(other, tolerance=tolerance), None)


def crossing_pairs(subjects: Mapping, others: Mapping | None = None, *, tolerance=1e-6):
    """Yield (left_key, right_key, witness) for pairs of prepared TriangleBVHs.

    Supply one mapping for unique unordered pairs or two for a bipartite scan.
    Overlapping bounds only select candidates for the face test.
    """
    _check_tolerance(tolerance)
    same = others is None or others is subjects
    if same:
        others = subjects
    for group in (subjects, others):
        if not isinstance(group, Mapping) or not all(isinstance(t, TriangleBVH) for t in group.values()):
            raise TypeError("Expected a mapping of keys to TriangleBVH objects")
    rows = [(key, tree) for key, tree in others.items() if tree._root is not None]
    if not rows:
        return
    low = np.array([tree._root.low for _, tree in rows])
    high = np.array([tree._root.high for _, tree in rows])
    for i, (left_key, left) in enumerate(rows if same else subjects.items()):
        if left._root is None:
            continue
        near = (left._root.high >= low).all(1) & (left._root.low <= high).all(1)
        if same:
            near[:i + 1] = False
        for j in np.flatnonzero(near):
            right_key, right = rows[j]
            hit = left.first_crossing(right, tolerance=tolerance)
            if hit is not None:
                yield left_key, right_key, hit

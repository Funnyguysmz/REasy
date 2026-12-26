"""Static, Y-up geometry checks. All input geometry must share the same coordinate space."""
from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass
import math

import numpy as np


def _array(data, shape):
    array = np.asarray(data, dtype=np.float64)
    if array.ndim != len(shape) + 1 or array.shape[1:] != shape or not np.isfinite(array).all():
        raise ValueError(f"Expected finite (N, {shape}) geometry")
    return array


def _boxes(boxes):
    if not len(boxes):
        return np.empty((0, 2, 3))
    bounds = _array(boxes, (2, 3))
    if (bounds[:, 0] > bounds[:, 1]).any():
        raise ValueError("Box corners out of order")
    return bounds


def sample_path(points, *, spacing: float, repeat_joints: bool = False):
    """Sample a polyline at intervals <= spacing, preserving endpoints of each segment."""
    path = _array(points, (3,))
    if not len(path) or not math.isfinite(spacing) or spacing <= 0:
        raise ValueError("Expected a nonempty path and positive spacing")
    pieces = [path[:1]]
    for i, (a, b) in enumerate(zip(path, path[1:])):
        steps = math.ceil(np.linalg.norm(b - a) / spacing)
        if steps:
            pieces.append(np.linspace(a, b, steps + 1)[0 if repeat_joints and i else 1:])
    return np.concatenate(pieces)


def horizontal_clearance(feet, boxes, *, height: float, ground_tolerance: float = 0.0):
    """Minimum horizontal centre distance per point to vertically overlapping AABBs."""
    p = _array(feet, (3,))
    if not math.isfinite(height) or not 0 <= ground_tolerance < height:
        raise ValueError("Expected 0 <= ground tolerance < finite height")
    gaps = np.full(len(p), np.inf)
    for lo, hi in _boxes(boxes):
        mask = (p[:, 1] < hi[1] - ground_tolerance) & (p[:, 1] + height > lo[1])
        delta = np.maximum(np.maximum(p[mask] - hi, lo - p[mask]), 0)
        gaps[mask] = np.minimum(gaps[mask], np.linalg.norm(delta[:, [0, 2]], axis=1))
    return gaps


def contact_sets(triangles, boxes, *, tolerance: float = 0.0):
    """Return (direct, connected) box index sets. Contact is geometric, not load bearing.

    Direct means a triangle overlaps the box. Connected includes boxes reachable
    via other touching boxes. Input triangles may represent any static surface.
    """
    if not math.isfinite(tolerance) or tolerance < 0:
        raise ValueError("Invalid contact tolerance")
    faces = _array(triangles, (3, 3))
    bounds = _boxes(boxes)
    lo, hi = bounds[:, 0], bounds[:, 1]
    tlo, thi = faces.min(1), faces.max(1)
    direct = set()
    for index, (a, b) in enumerate(bounds):
        centre = (a + b) / 2
        radius = (b - a) / 2 + tolerance
        near = ((thi >= a - tolerance) & (tlo <= b + tolerance)).all(1)
        for tri in faces[near] - centre:
            edges = tri - np.roll(tri, 1, axis=0)
            # The three box axes were tested by the broad phase.
            axes = np.vstack((np.cross(edges[0], edges[1]),
                              np.cross(edges[:, None, :], np.eye(3)).reshape(-1, 3)))
            projected = axes @ tri.T
            extent = np.abs(axes) @ radius
            if ((projected.min(1) <= extent) & (projected.max(1) >= -extent)).all():
                direct.add(index)
                break
    seen = direct.copy()
    todo = list(direct)
    while todo:
        index = todo.pop()
        mask = ((hi >= lo[index] - tolerance) & (lo <= hi[index] + tolerance)).all(1)
        others = set(np.flatnonzero(mask).tolist()) - seen
        seen.update(others)
        todo.extend(others)
    return frozenset(direct), frozenset(seen)


@dataclass(frozen=True, slots=True)
class SegmentHit:
    name: str
    triangle: int
    distance: float
    point: tuple[float, float, float]


class SegmentScene:
    """Prepare named triangle soups once for batches of two-sided, finite segment tests."""

    def __init__(self, triangles: Mapping[str, np.ndarray]):
        from utils.native_build import ensure_fastmesh
        self._pick = ensure_fastmesh().ray_pick
        self._meshes = []
        for name, array in triangles.items():
            if not isinstance(name, str):
                raise TypeError("Expected a mesh name")
            faces = _array(array, (3, 3))
            if not len(faces):
                continue
            if len(faces) > (2 ** 32 - 1) // 3 or np.max(np.abs(faces)) > np.finfo(np.float32).max:
                raise ValueError("Input exceeds native mesh limits")
            xyz = np.array(faces, dtype=np.float32, copy=True, order="C").reshape(-1, 3)
            indices = np.arange(len(xyz), dtype=np.uint32).reshape(-1, 3)
            runs = np.array([[0, len(indices), 1, 0]], dtype=np.int32)
            self._meshes.append((name, xyz.min(0), xyz.max(0), xyz, indices, runs))

    def cast(self, start, end, *, skip: float = 0.) -> SegmentHit | None:
        """Find the nearest hit strictly between the skipped prefix and endpoint."""
        a, b = _array([start, end], (3,))
        if not math.isfinite(skip) or skip < 0:
            raise ValueError("Invalid segment prefix")
        distance = float(np.linalg.norm(b - a))
        if distance <= skip:
            return None
        direction = (b - a) / distance
        origin = a + skip * direction
        low, high = np.minimum(origin, b), np.maximum(origin, b)
        best = None
        for name, lo, hi, xyz, indices, runs in self._meshes:
            if (lo > high).any() or (hi < low).any():
                continue
            hit = self._pick(tuple(origin), tuple(direction), xyz, indices, runs, False)
            if hit is not None and hit[0] + skip < distance:
                distance = hit[0] + skip
                point = tuple((a + distance * direction).tolist())
                best = SegmentHit(name, int(hit[1]), distance, point)
        return best

    def batch(self, starts, ends, *, skip: float = 0.):
        """Return hits in input order so a hit remains paired with its camera sample."""
        return tuple(self.cast(a, b, skip=skip) for a, b in zip(starts, ends, strict=True))

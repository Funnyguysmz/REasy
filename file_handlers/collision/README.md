# RE4 collision resources

## Read MCOL geometry

Use `read_mcol(data, version=20021)` with unpacked bytes. It returns immutable values in the file coordinate system. No GUI, game process or NumPy installation is required by this reader.

```python
from file_handlers.collision import read_mcol, UnsupportedCollisionError, CollisionError

try:
    geometry = read_mcol(data, version=20021)
except UnsupportedCollisionError:
    status = "unsupported"
except CollisionError:
    status = "invalid"
else:
    status = "empty" if geometry.empty else "decoded"
    for issue in geometry.face_bounds_mismatches:
        print(issue.face, issue.overrun)
```

Only recognized header-only containers produce an empty result. Unknown layouts raise `UnsupportedCollisionError` (a subclass of `CollisionError`). Malformed records, including invalid primitive ranges, indices, non-finite coordinates and negative radii, raise `CollisionError`. Unsupported input is never replaced with a box or a partial mesh.

| Field | Geometry in resource coordinates |
| --- | --- |
| `mesh.vertices`, `mesh.triangles` | XYZ vertices and zero-based index triples. Unused vertices are retained. |
| `spheres` | Center and radius from 32-byte records. |
| `capsules` | Segment endpoints at hemisphere centers and a radius from 64-byte records. Coincident endpoints are possible. |
| `obbs` | Orthogonal positive-volume boxes. Axes are rows. |
| `planar_boxes` | One zero half-extent. Use `corners()` for the four corners. No volume or sidedness is assumed. |
| `affine_boxes` | Independent unit rows with shear. Preserve the rows when reconstructing corners. |
| `points` | Collapsed spheres or capsules, including original primitive kind and index. |
| `stored_bounds` | Optional resource bounds for broad-phase filtering only. |
| `face_bounds_mismatches` | Face ID and largest distance beyond its own BVHM leaf along any coordinate axis, in file units. |

For any box, a corner is the center plus the sum of three signed axes scaled by their corresponding half-extents. Primitive bounds are checked against their own leaves. The reader indexes leaves by ID and does not traverse the game's tree. Edited triangles may extend beyond old leaf bounds. Such triangles remain available with diagnostics. Build a fresh spatial index from the current vertices for offline queries. An AABB overlap alone never establishes contact. Apply scene transforms separately. Filters, materials, activation and gameplay responses remain outside this API.

## Narrow readers and RMESH

`extract_triangles(data, version=20021)` and `extract_obbs(data, version=20021)` retain their legacy MCOL subset. They do not enumerate other primitives. Use `read_mcol` to assess resource coverage. The strict box reader rejects flat and non-orthogonal records.

`extract_obbs(data, version=24013)` also supports the compact single-box RBM layout. `replace_single_obb(data, box, version=24013)` returns a new buffer after recomputing the bounds and rereading the box. Neither operation writes a file. The suffix version cannot be inferred from the signature alone.

Run `python tools/check_mcol.py`, `python tools/check_collision_obbs.py` and `python tools/check_collision_geometry.py` from the repository root for synthetic tests.

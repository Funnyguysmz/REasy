# Read-only RE4 collision boxes

`extract_obbs` returns an immutable tuple of oriented boxes in file order. It accepts an unpacked byte buffer and has no GUI or game dependencies.

```python
from file_handlers.collision import extract_obbs

boxes = extract_obbs(data, version=20021)  # MCOL
for box in boxes:
    x_axis, y_axis, z_axis = box.axes
    center = box.center
    half_extents = box.half_extents
    lower, upper = box.aabb()
```

Each vector is an XYZ tuple. The three axis vectors are **rows**. A point on the box is the center plus a linear combination of those rows, with coefficients bounded by the corresponding half lengths. The caller supplies any object placement or world transform. The returned AABB uses the same coordinate space as the resource.

## Supported subset

- `.mcol.20021` with the supported MCOL container and BVHM section layout. Only its contiguous 96-byte box records are returned, even when the resource also has triangles or other primitive types.
- `.rmesh.24013` with the 362-byte, single-box RBM layout. Pass `version=24013` for this format. The reader checks the box against the stored bounds, including for tilted axes.

When the extension is available, pass its numeric suffix as `version`. The known headers do not independently establish the extension number. Omitting the keyword selects by signature and structural checks alone. A mismatched suffix or unsupported layout raises `UnsupportedCollisionError`, a subclass of `CollisionError`. Malformed ranges, non-finite coordinates, non-orthonormal axes, non-positive half lengths and inconsistent bounds raise `CollisionError`. No partial result is returned.

The extractor does not traverse the BVH, reconstruct a triangle mesh, decode filter or material semantics, validate every unrelated field, or write either resource.

Run `python tools/check_collision_obbs.py` from the repository root for synthetic tests.

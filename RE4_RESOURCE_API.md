# RE4 resource APIs

Use the source checkout and the same Python environment as REasy. Import from the repository root. These APIs operate on bytes or parsed documents. The caller resolves paths, owns the source and chooses whether to save the result. Keep the original buffer and reopen any output before use.

## Cameras and cuts

```python
from file_handlers.mcamlist import (
    decode_mcamlist, decode_mcamlist_tracks, encode_mcamlist, read_mcamlist_channels,
)
from file_handlers.clip.camera_cuts import check_camera_cuts

keys = read_mcamlist_channels(template)
tracks = decode_mcamlist_tracks(dense_bank)
updated = encode_mcamlist(template, tracks)
assert decode_mcamlist_tracks(updated) == tracks
cuts = check_camera_cuts(timelines, tracks, resource=camera_resource)
```

For clst 22 / mcam 12, `keys` contains each slot's name, fps, frame count and indexed XYZ, XYZW and lens samples. Constant channels have one sample. A missing lens has an empty key list. No interpolation is implied. Dense decoders require consecutive keys for every channel. `decode_mcamlist` remains the single-track entry point for [Stage](file_handlers/efx/re4r/README.md). Frame numbers start at zero and FOV is in radians.

The writer accepts a single `CameraTrack` or a sequence. It retains the first matching number of template slots in order and **drops the rest**. Supply all tracks to keep every slot. Slot names and directory records come from the template. Same-size edits preserve the existing channel layout. Resizing requires a recognized layout and emits dense uint16 keys. Output is float32. The optional CLIP 54 check expects one sequential camera controller with matching cut action and notification keys. Pass the unversioned camera resource string stored in CLIP. Use `lead_frames` to check the optional near-end notification.

## Lighting and navigation

```python
from file_handlers.lightprobe.codec import (
    decode_prb9, encode_prb9, decode_lprb6, encode_lprb6, locate_probe,
)
from file_handlers.ainvm import parse_ainvm, append_island

net = decode_prb9(probe_bytes)
light = decode_lprb6(light_bytes, net.probe_count)
hit = locate_probe(net, xyz)
if hit is not None:
    terms = sum(w * light.terms_rgb[i] for i, w in zip(hit.ids, hit.weights))

before = parse_ainvm(navigation_bytes, version=18)
edited = append_island(navigation_bytes, points_xyz, local_triangles, agent_diameter=0.6)
after = parse_ainvm(edited, version=18)
```

- PRB9 reading checks inverse transforms and reciprocal tetrahedral faces. `encode_prb9(positions, (nx, ny, nz))` takes a regular increasing XYZ lattice with Z varying fastest, and generates six tetrahedra per cell. The CPU walk returns four probe IDs and weights, or `None` outside coverage or after the step limit. `encode_lprb6(terms_rgb)` expects nonnegative finite values shaped (N, 12, 3). It quantizes to R11G11B10 and deduplicates rows. Record order may change. No lighting is baked.
- AIMP 18 exposes `fine` triangle and `coarse` polygon graphs with cells, vertices, nodes, edges, bounds, coarse height buckets, `forward` and `reverse` maps. The writer appends upward-facing triangles in both graphs, pairing shared sides within the new surface. It does not connect to existing cells or infer walkability. Keep Y within the existing range. Optional `bounds=(min_xyz, max_xyz)` can extend X/Z. Special groups and the RSZ suffix remain opaque.
- Use the correct resource suffix. The PRB and AIMP headers alone do not identify the requested suffix version.

## Additional modules

All module names below are relative to `file_handlers`. Each check is a standalone synthetic script under `tools`.

| Module | Entry points and scope | Check |
| --- | --- | --- |
| [gui](file_handlers/gui/GUIR540034.md) | `codec.parse_gui`, `serializer.serialize_gui` for GUIR 540034 with empty metadata. Files with unknown lookups support unchanged output only. | `check_gui540034.py` |
| gui.static_controls | `new_static_symbol`, `clone_static_control`, `set_static_values` edit a parsed document in memory. Animation, baseline and parameter fields are protected. Editing a bound default requires explicit opt-in. | `check_static_controls.py` |
| [collision](file_handlers/collision/README.md) | `read_mcol(data, version=20021)` returns indexed faces, round primitives, box variants and leaf diagnostics. | `check_mcol.py` |
| collision | `extract_obbs`, `extract_triangles(data, version=20021)`, `replace_single_obb(data, box, version=24013)`. The compact RMESH template must contain one box. No tree rebuild. | `check_collision_obbs.py`, `check_collision_geometry.py` |
| [collision.crossing](file_handlers/collision/README.md#static-mesh-crossings) | `TriangleBVH` and `crossing_pairs` return transverse face IDs and an interior witness from current triangle positions. | `check_triangle_crossing.py` |
| collision.inspection | `SegmentScene` for finite ray segments using fastmesh, `sample_path`, `horizontal_clearance`, `contact_sets`. Supply static geometry in a shared coordinate system. | `check_collision_inspection.py` |
| mesh.static_mesh | `audit_static_mesh`, `build_static_mesh` for a single RE4 static draw and material. Optional triangle ranges enable closed-edge and volume checks. Read output bytes from `.main`. | `check_static_mesh.py` |
| mesh.static_append | `append_static_triangles` extends a selected resident 16-bit draw with an even number of triangles. The original vertex planes and index values are preserved. | `check_static_append.py` |
| mdf.derive | `derive_material` selects one ordinary MDF2.32 donor material, then overrides existing texture slots or numeric parameters. | `check_mdf_derive.py` |
| sound.opus_prefetch | `opus_prefetch_size`, `replace_mono_opus_packets`, `rewrite_opus_prefetch` for packet-aligned streamed type-2 sources in v140 banks. Supply already encoded packets. Rebuilding the companion archive is separate. | `check_opus_prefetch.py` |
| msg.dialogue_timing | `parse_dialogue_timing(attribute)` reads MESTIME, VOTIME and CONVEND. Call `.overruns(durations)` with one resolved duration in seconds per voice. | `check_dialogue_timing.py` |
| rsz.rsz_audit | `audit_structure`, `audit_delta`, `context_rows`, `audit_contexts` inspect parsed documents or composite keys. Empty issue tuples indicate success for the checks enabled. | `check_rsz_audit.py` |

Run each script from the repository root with Python. Additional checks for the examples above are `tools/check_mcamlist.py`, `tools/check_camera_cuts.py`, `tools/check_probe_codec.py` and `tools/check_ainvm.py`. The optional `tools/check_mcamlist_stage.py` exercises the existing Stage UI offscreen. The synthetic tests do not need a game archive.

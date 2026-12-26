"""Extract a standalone MDF2.32 material using its original shader interface."""

from collections.abc import Mapping, Sequence
import math
from numbers import Real
import struct

from file_handlers.material_names import is_private_material_parameter
from utils.resource_file_utils import resource_version_from_path
from .mdf_file import MdfFile


class MaterialDerivationError(ValueError):
    """A requested derivation is ambiguous, lossy or outside this supported subset."""


def _one(items, key, name, kind):
    matches = [x for x in items if key(x) == name]
    if len(matches) != 1:
        raise MaterialDerivationError(f"expected one {kind} named {name!r}, found {len(matches)}")
    return matches[0]


def _numbers(name, values, size):
    if isinstance(values, Real):
        values = (values,)
    if not isinstance(values, Sequence) or len(values) != size:
        raise MaterialDerivationError(f"{name!r} needs {size} numeric components")
    if any(not isinstance(x, Real) or isinstance(x, bool) for x in values):
        raise MaterialDerivationError(f"{name!r} needs numeric components")
    # Match exactly what the binary parameter can store.
    fmt = f"<{size}f"
    try:
        result = struct.unpack(fmt, struct.pack(fmt, *values))
    except (OverflowError, struct.error) as exc:
        raise MaterialDerivationError(f"{name!r} exceeds float32") from exc
    if not all(map(math.isfinite, result)):
        raise MaterialDerivationError(f"{name!r} must be finite")
    return result + (0.,) * (4 - size)


def _texture_path(path):
    if (not isinstance(path, str) or not path.lower().endswith(".tex") or "\0" in path or ":" in path
            or "\\" in path or any(p in {"", ".", ".."} for p in path.split("/"))):
        raise MaterialDerivationError(f"expected a relative, unversioned .tex resource path, got {path!r}")
    return path


def derive_material(data: bytes, source_path: str, material: int | str, *, name: str | None = None,
                    textures: Mapping[str, str] | None = None,
                    parameters: Mapping[str, Real | Sequence[Real]] | None = None) -> bytes:
    """Return a one-material MDF, leaving the caller's source untouched.

    Select by zero-based index or exact unique name. Override existing slots by
    exact name. Use one float for a scalar or the declared number of components
    for a vector. This does not generate textures, edit MMTR, or rebind meshes.
    Only canonical, ordinary MDF2.32 donors with no selected GPU buffers or
    shader LOD redirects are supported.
    """
    if resource_version_from_path(source_path, ".mdf2") != 32:
        raise MaterialDerivationError("expected an .mdf2.32 source path")
    if name is not None and (not isinstance(name, str) or not name.strip() or "\0" in name):
        raise MaterialDerivationError("invalid material name")
    if any(x is not None and not isinstance(x, Mapping) for x in (textures, parameters)):
        raise MaterialDerivationError("overrides must be mappings")

    source = MdfFile()
    source.read(bytes(data), source_path)
    if isinstance(material, str):
        part = _one(source.materials, lambda x: x.header.mat_name, material, "material")
    elif type(material) is int and 0 <= material < len(source.materials):
        part = source.materials[material]
    else:
        raise MaterialDerivationError(f"invalid material index {material!r}")
    if (source.header.meshlet_material or part.gpu_buffers or part.shader_lod_redirects
            or part.header.shaderLODNum or part.header.BakeTextureArraySize):
        raise MaterialDerivationError("unsupported meshlet, buffer, array or shader redirect")
    if source.write() != data:
        raise MaterialDerivationError("source cannot be reproduced byte for byte by the MDF writer")
    source.materials = [part]
    baseline = source.write()
    original = part.header.mat_name
    if name is not None:
        part.header.mat_name = name

    # Store both sides of every requested change for the inverse check below.
    edits = []
    for key, value in (textures or {}).items():
        slot = _one(part.textures, lambda x: x.tex_type, key, "texture slot")
        edits.append(("textures", part.textures.index(slot), "tex_path", slot.tex_path, _texture_path(value)))
        slot.tex_path = value
    for key, value in (parameters or {}).items():
        slot = _one(part.parameters, lambda x: x.name, key, "parameter")
        if is_private_material_parameter(slot.name):
            raise MaterialDerivationError(f"cannot edit reserved parameter {key!r}")
        vector = _numbers(key, value, slot.component_count)
        edits.append(("parameters", part.parameters.index(slot), "parameter", slot.parameter, vector))
        slot.parameter = vector

    result = source.write()
    check = MdfFile()
    check.read(result, source_path)
    if len(check.materials) != 1 or check.materials[0].header.mat_name != part.header.mat_name:
        raise MaterialDerivationError("material selection changed during serialization")
    back = check.materials[0]
    back.header.mat_name = original
    for field, index, attr, before, after in edits:
        slot = getattr(back, field)[index]
        if getattr(slot, attr) != after:
            raise MaterialDerivationError(f"{field}[{index}] failed readback")
        setattr(slot, attr, before)
    if check.write() != baseline:
        raise MaterialDerivationError("an unrelated material field changed")
    return result

"""Catalog-free edits of existing, known GUIR 540034 types.

Work on parse_gui() documents and persist with serialize_gui(). These helpers
never create animation tracks, copy bindings, or provide runtime defaults.
They do not participate in a GuiEditDocument's undo stack.
"""
from __future__ import annotations

from collections.abc import Mapping
from copy import deepcopy
import math
import uuid

from .errors import GuiEditError, GuiWriteError
from .model import ZERO_GUID, GuiDocument, GuiObject, GuiSymbol, GuiValue
from .rules import gui_layout
from .serializer import encode_special, encode_value
from .storage import animated, baseline_masks, nodes
from .structure import Structure


def _editable(doc: GuiDocument) -> None:
    if doc.version != 540034 or doc._lookup_source is not None or any(any(o.lookup) for o in doc.objects):
        raise GuiEditError("Static edits require GUIR 540034 without opaque lookup data")
    doc.validate_relationships()


def _identity(doc: GuiDocument, name: str, guid: uuid.UUID, peers) -> None:
    if not isinstance(name, str) or not name or any(c in name for c in "/\\\0"):
        raise GuiEditError("Expected a nonempty local name without path separators")
    if any(peer.name == name for peer in peers):
        raise GuiEditError(f"Duplicate local name {name!r}")
    used = {ZERO_GUID, *(o.instance_guid for o in doc.objects), *(o.prototype_guid for o in doc.objects),
            *(x.guid for x in doc.symbols + doc.animations + doc.parameters)}
    if not isinstance(guid, uuid.UUID) or guid in used:
        raise GuiEditError("Expected an unused nonzero UUID")


def _apply(obj: GuiObject, values: Mapping[str, GuiValue], protected: set[str]) -> None:
    layout, pending = gui_layout(540034), []
    for name, value in values.items():
        if name in protected:
            raise GuiEditError(f"{obj.name}.{name} is driven by animation, a baseline or a binding")
        prop = obj.property(name)
        if prop is None:
            raise GuiEditError(f"{obj.name} has no stored property {name}")
        parts = value if isinstance(value, (list, tuple)) else (value,)
        if any(type(part) is float and not math.isfinite(part) for part in parts):
            raise GuiEditError(f"{name} contains a non-finite number")
        try:
            encode_value(layout, prop.type, value, name)
        except (GuiWriteError, OverflowError) as exc:
            raise GuiEditError(str(exc)) from exc
        pending.append((prop, list(value) if isinstance(value, (list, tuple)) else value))
    for prop, value in pending:
        prop.value = value


def set_static_values(doc: GuiDocument, obj: GuiObject, values: Mapping[str, GuiValue],
                      *, allow_bound_defaults: bool = False) -> None:
    """Update stored values together. Reject even partial animation masks.

    A binding can override a stored value on one path through a shared symbol.
    Opt in to change that default while leaving the binding untouched. Animation
    tracks, baselines and parameter references are always protected.
    """
    _editable(doc)
    graph = Structure(doc)
    owner = graph.owner.get(id(obj))
    if owner is None or sum(item.name == obj.name for item in owner.objects) != 1:
        raise GuiEditError("Expected an unambiguous object in a local symbol")
    protected = set(baseline_masks(obj, animated(owner).get(id(obj), {})))
    paths = set(graph.paths(obj))
    if not allow_bound_defaults:
        protected.update(b.property.name for b in doc.bindings if b.target_path in paths)
    protected.update(ref.field for ref in doc.parameter_references if ref.target_path in paths)
    _apply(obj, values, protected)


def new_static_symbol(doc: GuiDocument, donor: GuiSymbol, name: str, guid: uuid.UUID) -> GuiSymbol:
    """Append an empty symbol of a known local type. No root or state is copied."""
    _editable(doc)
    if donor not in doc.symbols or not doc.symbols:
        raise GuiEditError("Expected a local symbol as type donor")
    _identity(doc, name, guid, doc.symbols)
    symbol = GuiSymbol(guid, name, donor.type_name)
    doc.symbols.append(symbol)
    return symbol


def clone_static_control(
    doc: GuiDocument, owner: GuiSymbol, donor: GuiObject, name: str, guid: uuid.UUID,
    *, values: Mapping[str, GuiValue] | None = None, prototype: GuiSymbol | None = None,
    index: int | None = None,
) -> GuiObject:
    """Insert an independent static copy in a local symbol.

    Use a donor from this document, or a self-contained leaf of the same
    format. External resources and imported symbol references are not copied.
    A local prototype override is permitted on a symbol instance of like type.
    Owner order controls drawing. Declaration order remains append-only.
    """
    _editable(doc)
    if owner not in doc.symbols or donor is doc.root_object or any(donor.lookup):
        raise GuiEditError("Invalid destination or unsupported donor")
    _identity(doc, name, guid, owner.objects)
    if index is None:
        index = len(owner.objects)
    if type(index) is not int or not 0 <= index <= len(owner.objects):
        raise GuiEditError("Object index is outside its symbol")
    if any(node.name == name for a in owner.animations for node in nodes(a)):
        raise GuiEditError("New name would capture an existing animation node")
    if any(name in ref.target_path.split("/") for ref in [*doc.bindings, *doc.parameter_references]):
        raise GuiEditError("New name occurs in an existing binding path")
    if donor not in doc.objects and (donor.prototype_guid != ZERO_GUID or any(
            p.type.name in ("GUID", "ASSET") and p.value and p.value != ZERO_GUID
            for p in donor.properties)):
        raise GuiEditError("Foreign donor may contain unresolved references")
    if donor.prototype_guid != ZERO_GUID:
        if prototype is None:
            prototype = doc.symbol(donor.prototype_guid)
        if prototype not in doc.symbols or prototype.type_name != donor.type_name:
            raise GuiEditError("Expected a local prototype of the same type")
        if Structure(doc).contains(prototype, owner):
            raise GuiEditError("Prototype would introduce a symbol cycle")
    elif prototype is not None:
        raise GuiEditError("Cannot convert a leaf into a symbol instance")
    obj = deepcopy(donor)
    obj.name, obj.instance_guid, obj.name_at = name, guid, 0
    obj.baselines.clear()
    if prototype is not None:
        obj.prototype_guid = prototype.guid
    if obj.special_data is not None:
        encode_special(gui_layout(doc.version), obj.type_name, obj.special_data)
    _apply(obj, values or {}, set())
    owner.objects.insert(index, obj)
    doc.objects.append(obj)
    return obj

"""Read-only integrity checks on fully parsed, non-embedded RSZ files.

Each audit returns a tuple of issues (empty on success). Use reference closure
checks only with a complete external catalog. None leaves that check disabled.
An unsupported field in a delta or a malformed context selector raises instead
of reporting a clean comparison. No file serialization or viewer is required.
"""
from collections.abc import Mapping
from dataclasses import dataclass
from uuid import UUID

from .plain_values import plain_value
from .rsz_data_types import ArrayData, GameObjectRefData, ObjectData, StructData, UserDataData
from .spawn_rules import type_name_of
from .utils.rsz_field_utils import iter_field_reference_entries


@dataclass(frozen=True)
class AuditIssue:
    code: str
    path: tuple
    detail: str = ""


def _path(text):
    return text.rstrip("\0").replace("\\", "/").casefold()


def _guid(value):
    if isinstance(value, UUID):
        return value
    if isinstance(value, str):
        return UUID(value)
    if isinstance(value, (bytes, bytearray, memoryview)):
        return UUID(bytes_le=bytes(value))
    raise TypeError("Expected a UUID, UUID text or 16 little-endian bytes")


def _groups(fields, path):
    # Field utilities handle scalar and direct array references. Embedded
    # struct fields have their own names and need a separate iteration.
    yield fields, path
    for name, field in fields.items():
        if isinstance(field, StructData):
            for i, row in enumerate(field.values):
                yield from _groups(row, (*path, name, i))
        elif isinstance(field, ArrayData):
            for i, element in enumerate(field.values):
                if isinstance(element, (ArrayData, StructData)):
                    yield from _groups({i: element}, (*path, name))


def _links(fields, path):
    for name, value in fields.items():
        if isinstance(value, GameObjectRefData):
            yield (*path, name), value
        elif isinstance(value, ArrayData):
            for i, element in enumerate(value.values):
                if isinstance(element, GameObjectRefData):
                    yield (*path, name, i), element


def _scene_issues(rsz, known, require_transform):
    parents, owners = {}, set()
    size = len(rsz.object_table)
    for node in (*rsz.folder_infos, *rsz.gameobjects):
        start = node.id
        end = start + 1 + getattr(node, "component_count", 0)
        if start in parents:
            yield AuditIssue("duplicate_owner", ("object_table", start))
        parents[start] = node.parent_id
        if not 0 <= start < end <= size:
            yield AuditIssue("invalid_row", ("object_table", start), str(end))
            continue
        for slot in range(start, end):
            if slot in owners:
                yield AuditIssue("overlapping_row", ("object_table", slot))
            owners.add(slot)
        if require_transform and hasattr(node, "component_count"):
            for slot, expected in ((start, "via.GameObject"), (start + 1, "via.Transform")):
                if (slot >= end or not 0 < rsz.object_table[slot] < len(rsz.instance_infos)
                        or type_name_of(rsz, rsz.object_table[slot]) != expected):
                    yield AuditIssue("row_type", ("object_table", slot), expected)
    for slot in range(size):
        if slot not in owners:
            yield AuditIssue("unowned_slot", ("object_table", slot))
    done = set()
    for start in parents:
        trail, current = set(), start
        while current != -1 and current not in done:
            if current not in parents or current in trail:
                code = "parent_cycle" if current in trail else "missing_parent"
                yield AuditIssue(code, ("object_table", start), str(current))
                break
            trail.add(current)
            current = parents[current]
        done.update(trail)
    for obj in rsz.gameobjects:
        loc = ("object_table", obj.id, "guid")
        try:
            guid = _guid(obj.guid)
        except (ValueError, TypeError):
            yield AuditIssue("invalid_guid", loc)
            continue
        if not guid.int:
            yield AuditIssue("null_guid", loc)
        elif guid in known:
            yield AuditIssue("duplicate_guid", loc, str(guid))
        known.add(guid)


def audit_structure(rsz, *, ordered=True, scene=None, require_transform=False,
                    unique_users=False, user_paths=None, external_guids=None):
    """Check IDs, SCN rows, references and USER paths on a read-back document.

    ordered enforces backward references. scene defaults to detecting owner
    rows. Disable it for prefab layouts. require_transform is an optional
    via.GameObject/via.Transform convention. user_paths are exact logical
    names (case/slash insensitive), not versioned physical paths. Provide
    external_guids=() for strict same-scene GameObjectRef validation.
    """
    issues = []
    valid = range(1, len(rsz.instance_infos))
    guids = set()
    if scene is None:
        scene = bool(rsz.gameobjects or rsz.folder_infos)
    if scene:
        issues.extend(_scene_issues(rsz, guids, require_transform))
    if external_guids is not None:
        guids.update(_guid(v) for v in external_guids)
    used = set()
    for slot, target in enumerate(rsz.object_table):
        if target not in valid:
            issues.append(AuditIssue("invalid_root", ("object_table", slot), str(target)))
        elif target in used:
            issues.append(AuditIssue("duplicate_root", ("object_table", slot), str(target)))
        used.add(target)
    available = None if user_paths is None else {_path(p) for p in user_paths}
    users, typed = {}, set()
    for row in rsz.rsz_userdata_infos:
        i = row.instance_id
        loc = (i, "$user")
        if i not in valid or i in users:
            issues.append(AuditIssue("invalid_user_id", loc))
            continue
        name = _path(rsz.get_rsz_userdata_string(row) or "")
        key = (rsz.instance_infos[i].type_id, name)
        if not name or (available is not None and name not in available):
            issues.append(AuditIssue("missing_user_path", loc, name))
        if unique_users and key in typed:
            issues.append(AuditIssue("duplicate_user", loc, name))
        typed.add(key)
        users[i] = name
    for i in valid:
        if i not in rsz.parsed_elements and i not in users:
            issues.append(AuditIssue("missing_instance", (i,)))
    for i, row in rsz.parsed_elements.items():
        if i not in valid and (i or row):
            issues.append(AuditIssue("invalid_instance", (i,)))
        for fields, path in _groups(row, (i,)):
            for name, ref, slot in iter_field_reference_entries(fields):
                target = ref.value
                if not target:
                    continue
                loc = (*path, name) if slot is None else (*path, name, slot)
                if target not in valid:
                    issues.append(AuditIssue("missing_reference", loc, str(target)))
                    continue
                if ordered and target >= i:
                    issues.append(AuditIssue("reference_order", loc, str(target)))
                if isinstance(ref, UserDataData):
                    if target not in users:
                        issues.append(AuditIssue("unregistered_user", loc, str(target)))
                    elif ref.string and _path(ref.string) != users[target]:
                        issues.append(AuditIssue("wrong_user_path", loc, str(target)))
            if external_guids is not None:
                for loc, ref in _links(fields, path):
                    try:
                        guid = _guid(ref.guid_str)
                    except (ValueError, TypeError, AttributeError):
                        issues.append(AuditIssue("invalid_guid_reference", loc))
                    else:
                        if guid.int and guid not in guids:
                            issues.append(AuditIssue("unknown_guid", loc, str(guid)))
    return tuple(issues)


def context_rows(rsz, owners, *, reference, fields):
    """Yield (owner instance, composite key) from an explicit list of owners.

    Set reference=None when the key is stored inline. A caller can instead
    supply any iterable of (owner, hashable key) pairs to audit_contexts.
    """
    fields = tuple(fields)
    if not fields:
        raise ValueError("A context key must have at least one field")
    for owner in owners:
        row = rsz.parsed_elements[owner]
        if reference is not None:
            ref = row[reference]
            if not isinstance(ref, ObjectData) or ref.value <= 0:
                raise ValueError(f"Expected a non-null object at {owner}.{reference}")
            row = rsz.parsed_elements[ref.value]
        yield owner, tuple(plain_value(row[name]) for name in fields)


def audit_contexts(live, saved, *, include=None, require_nonempty=True):
    """Compare live and saved composite keys. include(key) filters both sides."""
    issues = []
    maps = []
    for side, pairs in (("live", live), ("saved", saved)):
        index = {}
        for owner, key in pairs:
            if include is not None and not include(key):
                continue
            if key in index:
                issues.append(AuditIssue("duplicate_context", (side, owner), repr((key, index[key]))))
            else:
                index[key] = owner
        if require_nonempty and not index:
            issues.append(AuditIssue("empty_contexts", (side,)))
        maps.append(index)
    for side, left, right in (("live", *maps), ("saved", *reversed(maps))):
        for key, owner in left.items():
            if key not in right:
                issues.append(AuditIssue("unpaired_context", (side, owner), repr(key)))
    return tuple(issues)


def _leaves(value, path):
    """Compare effective values and identities without following object references."""
    if isinstance(value, Mapping):
        yield path, tuple(value)
        for name, item in value.items():
            yield from _leaves(item, (*path, name))
        return
    kind = (type(value), getattr(value, "orig_type", None))
    if isinstance(value, (ArrayData, StructData)):
        yield path, (kind, len(value.values))
        for i, item in enumerate(value.values):
            yield from _leaves(item, (*path, i))
    elif isinstance(value, UserDataData):
        yield path, (kind, value.value, value.string)
    elif isinstance(value, ObjectData):
        yield path, (kind, value.value)
    else:
        yield path, (kind, plain_value(value))


def _layout(rsz):
    return {
        "object_table": list(rsz.object_table),
        "gameobjects": [(g.id, g.parent_id, _guid(g.guid), g.component_count, g.prefab_id)
                        for g in rsz.gameobjects],
        "folders": [(f.id, f.parent_id) for f in rsz.folder_infos],
        "users": [(u.instance_id, rsz.get_rsz_userdata_string(u)) for u in rsz.rsz_userdata_infos],
    }


def audit_delta(before, after, *, allow_instances=(), allow_paths=(), allow_append=False):
    """Protect original instance IDs, types, layout and non-target fields.

    allow_paths is an iterable of tuples such as (10, "Slots", 2). A match
    permits the entire subtree. allow_instances permits field changes only.
    allow_append permits trailing instances and table rows, never ID shifts.
    Check structure separately. This compares parsed values, not padding,
    resource tables, original binary bytes or embedded USER payloads.
    """
    issues = []
    allowed = {(i,) for i in allow_instances} | {tuple(p) for p in allow_paths}
    if any(not p or type(p[0]) is not int for p in allowed):
        raise ValueError("Use tuples starting with an integer instance ID")
    a, b = _layout(before), _layout(after)
    for name, entries in a.items():
        other = b[name]
        if entries != (other[:len(entries)] if allow_append else other):
            issues.append(AuditIssue("layout_changed", (name,)))
    size = len(before.instance_infos)
    if len(after.instance_infos) < size or (not allow_append and len(after.instance_infos) != size):
        issues.append(AuditIssue("instance_count", ()))
    for i in range(min(size, len(after.instance_infos))):
        src, dst = before.instance_infos[i], after.instance_infos[i]
        if (src.type_id, src.crc) != (dst.type_id, dst.crc):
            issues.append(AuditIssue("instance_type", (i,)))
        if (i,) in allowed:
            continue
        left, right = (dict(_leaves(doc.parsed_elements.get(i, {}), (i,))) for doc in (before, after))
        for path in dict.fromkeys((*left, *right)):
            if any(path[:n] in allowed for n in range(2, len(path)+1)):
                continue
            if path not in left or path not in right or left[path] != right[path]:
                issues.append(AuditIssue("field_changed", path))
    return tuple(issues)

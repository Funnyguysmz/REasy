"""See docs/internals/efx-editor.md."""

from __future__ import annotations

import re

from file_handlers.base_handler import DocumentHandler

lazy from utils.resource_file_utils import resolve_companion_resource

lazy from .document import EfxDocument
lazy from .editor import EfxEditor
lazy from .errors import EfxFormatError

_MAGIC = b"efxr"
_VERSION = re.compile(r"\.efx\.(\d+)(?:\.[^.]+)*$", re.IGNORECASE)


class EfxHandler(DocumentHandler):
    def __init__(self):
        super().__init__()
        self.document: EfxDocument | None = None

    @classmethod
    def can_handle(cls, data: bytes) -> bool:
        return data[:4] == _MAGIC

    def read(self, data: bytes) -> None:
        found = _VERSION.search(self.filepath or "")
        if found is None:
            raise EfxFormatError("an .efx file states its version in its name, as in name.efx.2621998")
        self.document = EfxDocument.read(data, int(found.group(1)), self)
        self.modified = False

    def resolve_resource(self, resource_path: str) -> tuple[str, bytes] | None:
        assets = getattr(self, 're4_assets', None)
        if assets and self.document.effect.version == 3539837:
            return assets.resolve_local(resource_path)
        return resolve_companion_resource(self, resource_path)

    def create_viewer(self):
        self.re4_assets = None
        if self.document.effect.version == 3539837:
            from .re4r import available
            if available():
                from pathlib import Path
                from .re4r.particles import Assets
                self.re4_assets = Assets(Path(self.filepath), lambda path: resolve_companion_resource(self, path))
        editor = EfxEditor(self.document, self)
        editor.modified_changed.connect(self._set_modified)
        if self.re4_assets is not None:
            from .re4r.editor import attach
            attach(editor)
        return editor

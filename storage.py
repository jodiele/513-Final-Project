"""Media storage layer.

Design decision: media payloads live OUTSIDE the catalog, as plain files under
data/images/ and data/audio/. The catalog only stores a relative path and the
size in bytes, so metadata scans never have to read or skip over media bytes.
A payload is only touched when a query actually asks for it.
"""
from __future__ import annotations

import os
import shutil
from pathlib import Path

MEDIA_DIRS = {"image": "images", "audio": "audio"}


class MediaStore:
    def __init__(self, root: str | os.PathLike = "data"):
        self.root = Path(root)
        for sub in MEDIA_DIRS.values():
            (self.root / sub).mkdir(parents=True, exist_ok=True)

    def _target(self, media_type: str, object_id: int, ext: str) -> Path:
        if media_type not in MEDIA_DIRS:
            raise ValueError(f"unknown media type: {media_type}")
        return self.root / MEDIA_DIRS[media_type] / f"{object_id}{ext}"

    def put_file(self, src: str | os.PathLike, media_type: str, object_id: int) -> tuple[str, int]:
        """Copy an existing file into the store. Returns (relative path, size in bytes)."""
        src = Path(src)
        dst = self._target(media_type, object_id, src.suffix.lower())
        shutil.copyfile(src, dst)
        return self._rel(dst), dst.stat().st_size

    def put_bytes(self, data: bytes, media_type: str, object_id: int, ext: str) -> tuple[str, int]:
        """Write raw bytes (for example an encoded PNG) into the store."""
        dst = self._target(media_type, object_id, ext)
        dst.write_bytes(data)
        return self._rel(dst), len(data)

    def read(self, rel_path: str) -> bytes:
        return (self.root / rel_path).read_bytes()

    def abspath(self, rel_path: str) -> Path:
        return self.root / rel_path

    def remove(self, rel_path: str) -> None:
        p = self.root / rel_path
        if p.exists():
            p.unlink()

    def total_bytes(self) -> int:
        return sum(p.stat().st_size for sub in MEDIA_DIRS.values()
                   for p in (self.root / sub).iterdir() if p.is_file() and p.name != ".gitkeep")

    def _rel(self, p: Path) -> str:
        return str(p.relative_to(self.root))

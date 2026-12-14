"""Metadata catalog.

Each media object is one MediaObject record. Records are kept in a heap
(a Python list) in insertion order; a record's position in the heap is its
"slot", which plays the role of a record id (RID). Indexes map attribute
values to slots, and fetch_slot() is the O(1) "go to this RID" operation.

Without an index, finding a record means scan(), which visits every slot and
counts how many records it examined. That counter is what the benchmarks
report as "candidates examined".

Embeddings are NOT stored in the records. They live in a separate NumPy file,
and a record only keeps embedding_row (its row in that matrix). This keeps
metadata scans small and lets exact vector search run as one matrix operation.

Deletes are tombstones: the record is marked deleted and skipped by scans,
so slots and embedding rows never shift.
"""
from __future__ import annotations

import json
import os
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any, Iterator, Optional


@dataclass
class MediaObject:
    object_id: int
    media_type: str            # "image" or "audio"
    path: str                  # relative to the media store root
    size: int                  # bytes
    timestamp: str             # ISO date/time, e.g. "2026-03-14T09:30:00"
    metadata: dict[str, Any] = field(default_factory=dict)  # category, camera, device, ...
    embedding_row: Optional[int] = None
    deleted: bool = False

    def get(self, attr: str) -> Any:
        """Look up a top-level field or a metadata attribute by name."""
        if attr in self.__dataclass_fields__:
            return getattr(self, attr)
        return self.metadata.get(attr)


class Catalog:
    def __init__(self) -> None:
        self._heap: list[MediaObject] = []
        self.records_examined = 0

    # ---- writes -------------------------------------------------------
    def add(self, media_type: str, path: str, size: int, timestamp: str,
            metadata: dict[str, Any] | None = None,
            embedding_row: int | None = None) -> MediaObject:
        obj = MediaObject(object_id=len(self._heap), media_type=media_type, path=path,
                          size=size, timestamp=timestamp, metadata=metadata or {},
                          embedding_row=embedding_row)
        self._heap.append(obj)
        return obj

    def delete(self, slot: int) -> None:
        self._heap[slot].deleted = True

    # ---- reads --------------------------------------------------------
    def fetch_slot(self, slot: int) -> Optional[MediaObject]:
        """Direct access by slot (what an index lookup ends with)."""
        self.records_examined += 1
        obj = self._heap[slot] if 0 <= slot < len(self._heap) else None
        return None if obj is None or obj.deleted else obj

    def scan(self, media_type: str | None = None) -> Iterator[tuple[int, MediaObject]]:
        """Full scan. Yields (slot, record) for every live record."""
        for slot, obj in enumerate(self._heap):
            self.records_examined += 1
            if obj.deleted:
                continue
            if media_type is not None and obj.media_type != media_type:
                continue
            yield slot, obj

    def reset_stats(self) -> None:
        self.records_examined = 0

    def __len__(self) -> int:
        return sum(1 for o in self._heap if not o.deleted)

    @property
    def num_slots(self) -> int:
        return len(self._heap)

    # ---- persistence ----------------------------------------------------
    def save(self, path: str | os.PathLike) -> None:
        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)
        tmp = path.with_suffix(path.suffix + ".tmp")
        with open(tmp, "w") as f:
            json.dump([asdict(o) for o in self._heap], f)
        os.replace(tmp, path)   # atomic swap so a crash never leaves half a catalog

    @classmethod
    def load(cls, path: str | os.PathLike) -> "Catalog":
        cat = cls()
        with open(path) as f:
            cat._heap = [MediaObject(**d) for d in json.load(f)]
        return cat

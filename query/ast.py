"""Abstract syntax tree for parsed queries.

Design choice: plain frozen dataclasses, one per statement and clause. The
parser builds them and the planner reads them; nothing here knows about
indexes or storage, so the language can change without touching execution.

Alternative: pass raw token lists or nested tuples to the planner. That is
less code, but every consumer would have to re-interpret positions, and
EXPLAIN output and tests would be harder to read.
"""
from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Optional, Union

# Media types a FIND can target. OBJECT means both images and audio.
# SEGMENT means 1 second audio windows (segment level search, results carry
# start_sec). WHERE predicates on a SEGMENT query apply to the parent clip.
MEDIA_TYPES = ("image", "audio", "object", "segment")

HINTS = ("SCAN", "INDEX", "EXACT", "ANN", "FILTER_FIRST", "VECTOR_FIRST")


@dataclass(frozen=True)
class Predicate:
    attr: str
    op: str            # "=", "!=", "<", "<=", ">", ">=", "BETWEEN", "CONTAINS"
    value: Any
    value2: Any = None  # upper bound for BETWEEN

    def __str__(self) -> str:
        if self.op == "BETWEEN":
            return f"{self.attr} BETWEEN {self.value!r} AND {self.value2!r}"
        return f"{self.attr} {self.op} {self.value!r}"


@dataclass(frozen=True)
class SimilarTo:
    kind: str     # "text", "path", "vector", "id"
    value: Any    # str, tuple[float, ...], or int object id

    def __str__(self) -> str:
        if self.kind == "vector":
            return f"vector[{len(self.value)}]"
        if self.kind == "id":
            return f"ID {self.value}"
        return f"{self.kind} {self.value!r}"


@dataclass(frozen=True)
class FindQuery:
    media_type: str                          # one of MEDIA_TYPES
    predicates: tuple[Predicate, ...] = ()   # implicit AND
    similar: Optional[SimilarTo] = None
    limit: Optional[int] = None
    hints: tuple[str, ...] = ()
    explain: bool = False                    # EXPLAIN: plan only
    analyze: bool = False                    # EXPLAIN ANALYZE: run and show plan


@dataclass(frozen=True)
class GetQuery:
    object_id: int
    hints: tuple[str, ...] = ()
    explain: bool = False
    analyze: bool = False


Query = Union[FindQuery, GetQuery]

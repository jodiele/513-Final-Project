"""Database handle: everything a query needs, loaded once at startup.

The planner and executor never import storage modules directly. They get a
Database that bundles:
  * the Catalog (heap of MediaObject records),
  * hash indexes by attribute (hash_index.HashIndex, workstream A),
  * one VectorSpace per searchable embedding matrix (image, audio, and audio
    segments), each with an exact index and, if available, an ANN index
    (vector_index.ExactIndex / HNSWIndex, workstream C),
  * Statistics used by the planner to estimate selectivity,
  * an embedder that turns a SIMILAR TO target into a query vector
    (embeddings.embed_query, workstream B).

Design choice: statistics are gathered in one pass over the catalog when the
database opens (like running ANALYZE once). Equality selectivity comes from
exact value counts, range selectivity from min/max with a uniform
assumption, and AND combines predicates assuming independence.
Alternative: histograms or sampling. Exact counts are cheap at our scale
(a few thousand to ~100k records) and give the planner correct numbers for
the skewed attributes (camera, device) that the benchmarks rely on. The
uniform and independence assumptions are the classic System R ones; they
are wrong for correlated attributes (for example category and group), and
EXPLAIN ANALYZE shows estimated versus actual rows so this can be seen.

Every external module is loaded defensively. If an index module is missing
or fails, the engine still runs and the planner falls back to scans or
exact search, and the startup log says so.
"""
from __future__ import annotations

import csv
import inspect
import json
import math
import os
from collections import Counter
from dataclasses import dataclass, field
from datetime import datetime
from pathlib import Path
from typing import Any, Callable, Optional

import numpy as np

from catalog import Catalog, MediaObject

DEFAULT_INDEXED_ATTRS = ("object_id", "category", "camera", "device")
MAX_TRACKED_DISTINCT = 2000     # above this, keep only the distinct count
VECTOR_MEDIA = ("image", "audio")


# ---------------------------------------------------------------------------
# Value helpers shared by statistics and predicate evaluation
# ---------------------------------------------------------------------------
def to_ordinal(v: Any) -> Optional[float]:
    """Map a value onto a number line for range estimates (numbers, bools, ISO dates)."""
    if isinstance(v, bool):
        return float(v)
    if isinstance(v, (int, float)):
        return float(v)
    if isinstance(v, str):
        try:
            return datetime.fromisoformat(v).timestamp()
        except ValueError:
            try:
                return float(v)
            except ValueError:
                return None
    return None


# ---------------------------------------------------------------------------
# Statistics
# ---------------------------------------------------------------------------
@dataclass
class AttrStats:
    n_non_null: int = 0
    counts: Optional[Counter] = field(default_factory=Counter)  # None if too many distinct
    n_distinct: int = 0
    lo: Optional[float] = None
    hi: Optional[float] = None


class Statistics:
    """Per media type ("image", "audio", and "all") attribute statistics."""

    def __init__(self) -> None:
        self.n: dict[str, int] = {}
        self.attrs: dict[str, dict[str, AttrStats]] = {}

    @classmethod
    def build(cls, catalog: Catalog) -> "Statistics":
        st = cls()
        distinct: dict[tuple[str, str], set] = {}
        for _, obj in catalog.scan():
            for scope in (obj.media_type, "all"):
                st.n[scope] = st.n.get(scope, 0) + 1
                table = st.attrs.setdefault(scope, {})
                for attr, val in _record_items(obj):
                    if val is None or isinstance(val, (list, dict)):
                        continue
                    a = table.setdefault(attr, AttrStats())
                    a.n_non_null += 1
                    key = (scope, attr)
                    if a.counts is not None:
                        a.counts[val] += 1
                        if len(a.counts) > MAX_TRACKED_DISTINCT:
                            distinct[key] = set(a.counts)
                            a.counts = None
                    else:
                        distinct[key].add(val)
                    o = to_ordinal(val)
                    if o is not None:
                        a.lo = o if a.lo is None else min(a.lo, o)
                        a.hi = o if a.hi is None else max(a.hi, o)
        for scope, table in st.attrs.items():
            for attr, a in table.items():
                a.n_distinct = len(a.counts) if a.counts is not None else len(distinct[(scope, attr)])
        catalog.reset_stats()
        return st

    def count(self, scope: str) -> int:
        return self.n.get(scope, 0)

    def selectivity(self, scope: str, pred) -> float:
        """Estimated fraction of records in scope that satisfy pred (0..1)."""
        n = self.n.get(scope, 0)
        a = self.attrs.get(scope, {}).get(pred.attr)
        if n == 0:
            return 0.0
        if a is None or a.n_non_null == 0:
            return 0.0 if pred.op != "!=" else 1.0
        present = a.n_non_null / n
        op = pred.op
        if op in ("=", "!="):
            if a.counts is not None:
                hits = a.counts.get(_coerce_like(pred.value, a.counts), 0)
                eq = hits / n
            else:
                eq = present / max(a.n_distinct, 1)
            return eq if op == "=" else max(present - eq, 0.0)
        if op == "CONTAINS":
            if a.counts is not None:
                needle = str(pred.value).lower()
                hits = sum(c for v, c in a.counts.items() if needle in str(v).lower())
                return hits / n
            return 0.1 * present
        # range predicates: uniform between lo and hi
        if a.lo is None or a.hi is None:
            return present / 3
        lo, hi = a.lo, a.hi
        if op == "BETWEEN":
            x1, x2 = to_ordinal(pred.value), to_ordinal(pred.value2)
            if x1 is None or x2 is None:
                return present / 3
            frac = _range_frac(lo, hi, x1, x2)
        else:
            x = to_ordinal(pred.value)
            if x is None:
                return present / 3
            frac = _range_frac(lo, hi, x, math.inf) if op in (">", ">=") else _range_frac(lo, hi, -math.inf, x)
        return frac * present


def _range_frac(lo: float, hi: float, a: float, b: float) -> float:
    if hi <= lo:
        return 1.0 if a <= lo <= b else 0.0
    a, b = max(a, lo), min(b, hi)
    return max(0.0, (b - a) / (hi - lo))


def _record_items(obj: MediaObject):
    yield "object_id", obj.object_id
    yield "media_type", obj.media_type
    yield "size", obj.size
    yield "timestamp", obj.timestamp
    yield "path", obj.path
    for k, v in obj.metadata.items():
        yield k, v


def _coerce_like(value: Any, sample_keys) -> Any:
    """Turn '5' into 5 (or 5 into '5') when the stored values use the other type."""
    for k in sample_keys:
        if isinstance(k, bool) or isinstance(value, bool):
            return value
        if isinstance(k, (int, float)) and isinstance(value, str):
            try:
                return type(k)(value)
            except ValueError:
                return value
        if isinstance(k, str) and isinstance(value, (int, float)):
            return str(value)
        return value
    return value


# ---------------------------------------------------------------------------
# Vector spaces
# ---------------------------------------------------------------------------
@dataclass
class VectorSpace:
    """One embedding matrix plus its indexes and row <-> catalog slot mapping."""
    name: str                       # "image", "audio" or "segment"
    modality: str                   # embedding model family: "image" (CLIP) or "audio" (CLAP)
    matrix: np.ndarray              # float32, rows L2-normalised
    row_slot: np.ndarray            # row -> catalog slot (int64)
    slot_rows: dict[int, list[int]] # slot -> rows (one row for clips, many for segments)
    exact: Any                      # object with search(q, k, candidate_rows=None)
    ann: Any = None                 # optional ANN index with the same search API
    ann_params: dict = field(default_factory=dict)
    row_start: Optional[np.ndarray] = None   # segment start time in seconds

    @property
    def n(self) -> int:
        return int(self.matrix.shape[0])

    @property
    def dim(self) -> int:
        return int(self.matrix.shape[1])


class NumpyExact:
    """Fallback brute force search, used only when vector_index.ExactIndex is unavailable."""

    def __init__(self, matrix: np.ndarray):
        self.matrix = matrix

    def search(self, q, k, candidate_rows=None):
        q = np.asarray(q, dtype=np.float32).ravel()
        if candidate_rows is None:
            rows = np.arange(self.matrix.shape[0])
            scores = self.matrix @ q
        else:
            rows = np.asarray(candidate_rows, dtype=np.int64)
            scores = self.matrix[rows] @ q if len(rows) else np.empty(0, dtype=np.float32)
        k = min(k, len(rows))
        if k == 0:
            return np.empty(0, dtype=np.int64), np.empty(0, dtype=np.float32), len(rows)
        top = np.argpartition(-scores, k - 1)[:k]
        top = top[np.argsort(-scores[top])]
        return rows[top], scores[top], len(rows)


# ---------------------------------------------------------------------------
# Database
# ---------------------------------------------------------------------------
class Database:
    def __init__(self, catalog: Catalog, hash_indexes: dict[str, Any] | None = None,
                 spaces: dict[str, VectorSpace] | None = None,
                 embedder: Callable[[Any, str], np.ndarray] | None = None,
                 log: list[str] | None = None):
        self.catalog = catalog
        self.hash_indexes = hash_indexes or {}
        self.spaces = spaces or {}
        self.embedder = embedder
        self.stats = Statistics.build(catalog)
        self.log = log or []
        self.root: Optional[Path] = None
        self._slot_by_id = {obj.object_id: slot for slot, obj in catalog.scan()}
        catalog.reset_stats()

    def slot_of(self, object_id: int) -> Optional[int]:
        return self._slot_by_id.get(object_id)

    # ---- loading ----------------------------------------------------------
    @classmethod
    def open(cls, root: str | os.PathLike = ".", catalog_path: str | None = None,
             embeddings_dir: str | None = None, index_dir: str | None = None,
             indexed_attrs=DEFAULT_INDEXED_ATTRS, use_ann: bool = True,
             ann_params: dict | None = None) -> "Database":
        root = Path(root)
        log: list[str] = []
        cat_path = Path(catalog_path) if catalog_path else root / "data" / "catalog.json"
        catalog = Catalog.load(cat_path)
        log.append(f"catalog: {cat_path} ({len(catalog)} live records)")
        index_dir = Path(index_dir) if index_dir else root / "indexes"
        emb_dir = Path(embeddings_dir) if embeddings_dir else root / "data" / "embeddings"

        hash_indexes = load_hash_indexes(catalog, indexed_attrs, log)
        spaces = load_vector_spaces(catalog, emb_dir, index_dir, use_ann, ann_params or {}, log)
        embedder = load_embedder(log)
        db = cls(catalog, hash_indexes, spaces, embedder, log)
        db.root = root
        return db


def load_hash_indexes(catalog: Catalog, attrs, log: list[str]) -> dict[str, Any]:
    try:
        from hash_index import HashIndex  # workstream A
    except Exception as e:  # noqa: BLE001
        log.append(f"hash indexes: unavailable ({type(e).__name__}: {e}); WHERE uses full scans")
        return {}
    # Built fresh from the catalog every time the database opens rather than
    # loaded from indexes/*.hash.json: loading re-inserts every entry anyway, so
    # it is not faster, and a fresh build can never be stale after a reload.
    out = {}
    for attr in attrs:
        try:
            idx = HashIndex(attr)
            idx.build(catalog)
            out[attr] = idx
        except Exception as e:  # noqa: BLE001
            log.append(f"hash index on {attr}: failed ({type(e).__name__}: {e})")
    catalog.reset_stats()
    if out:
        log.append("hash indexes: " + ", ".join(out))
    return out


def _construct(cls, matrix: np.ndarray, **params):
    """Build an index object whatever constructor style workstream C chose."""
    try:
        idx = cls(**params)
    except TypeError:
        idx = cls(matrix, **params)
        return idx
    if hasattr(idx, "build"):
        idx.build(matrix)
    return idx


def load_vector_spaces(catalog: Catalog, emb_dir: Path, index_dir: Path, use_ann: bool,
                       ann_params: dict, log: list[str]) -> dict[str, VectorSpace]:
    try:
        from vector_index import ExactIndex  # workstream C
    except Exception as e:  # noqa: BLE001
        ExactIndex = None
        log.append(f"vector_index.ExactIndex unavailable ({type(e).__name__}); using numpy fallback")
    HNSWIndex = None
    if use_ann:
        try:
            from vector_index import HNSWIndex  # type: ignore
        except Exception as e:  # noqa: BLE001
            log.append(f"ANN index unavailable ({type(e).__name__}: {e}); planner will use exact search")

    spaces: dict[str, VectorSpace] = {}

    def finish(name: str, modality: str, matrix: np.ndarray, row_slot: np.ndarray,
               row_start: np.ndarray | None = None) -> None:
        slot_rows: dict[int, list[int]] = {}
        for r, s in enumerate(row_slot.tolist()):
            if s >= 0:
                slot_rows.setdefault(int(s), []).append(r)
        exact = _construct(ExactIndex, matrix) if ExactIndex else NumpyExact(matrix)
        ann = None
        params = {"M": 16, "ef_construction": 200, "ef_search": 64}
        params.update(ann_params)
        if HNSWIndex is not None:
            try:
                ann = None
                # Reuse a saved graph (indexes/hnsw_<space>/) only if it was built
                # on exactly this matrix; otherwise build a new one.
                saved = index_dir / f"hnsw_{name}"
                if not ann_params and (saved / "hnsw.bin").exists():
                    try:
                        cand = HNSWIndex.load(saved)
                        if cand.matrix.shape == matrix.shape and np.allclose(cand.matrix[:50], matrix[:50], atol=1e-5):
                            ann = cand
                            params = {"M": cand.M, "ef_construction": cand.ef_construction,
                                      "ef_search": cand.ef_search}
                            log.append(f"HNSW on {name}: loaded from {saved}")
                    except Exception:  # noqa: BLE001
                        ann = None
                if ann is None:
                    ann = _construct(HNSWIndex, matrix, **params)
            except Exception as e:  # noqa: BLE001
                log.append(f"HNSW on {name}: failed ({type(e).__name__}: {e})")
                ann = None
        spaces[name] = VectorSpace(name, modality, matrix, row_slot, slot_rows, exact, ann,
                                   params if ann is not None else {}, row_start)
        log.append(f"vector space {name}: {matrix.shape[0]} x {matrix.shape[1]}"
                   + (", HNSW" if ann is not None else ", exact only"))

    for mt in VECTOR_MEDIA:
        f = emb_dir / f"{mt}.npy"
        if not f.exists():
            log.append(f"no embeddings for {mt} ({f} missing); SIMILAR TO on {mt} disabled")
            continue
        matrix = np.load(f).astype(np.float32, copy=False)
        row_slot = np.full(matrix.shape[0], -1, dtype=np.int64)
        for slot, obj in catalog.scan(mt):
            if obj.embedding_row is not None and 0 <= obj.embedding_row < matrix.shape[0]:
                row_slot[obj.embedding_row] = slot
        finish(mt, mt, matrix, row_slot)

    seg = emb_dir / "audio_segments.npy"
    if seg.exists():
        mapping = _load_segment_map(emb_dir)
        if mapping is None:
            log.append("audio_segments.npy found but no segment mapping file; segment search disabled")
        else:
            matrix = np.load(seg).astype(np.float32, copy=False)
            slot_by_id = {obj.object_id: slot for slot, obj in catalog.scan("audio")}
            oids, starts = mapping
            row_slot = np.array([slot_by_id.get(int(o), -1) for o in oids], dtype=np.int64)
            finish("segment", "audio", matrix, row_slot, np.asarray(starts, dtype=np.float32))
    catalog.reset_stats()
    return spaces


def _load_segment_map(emb_dir: Path):
    """Read the segment row -> (object_id, start_sec) mapping, in whatever format it was saved."""
    for p in sorted(emb_dir.glob("audio_segment*")):
        if p.name == "audio_segments.npy":
            continue
        try:
            if p.suffix == ".npy":
                a = np.load(p, allow_pickle=False)
                if a.dtype.names:
                    names = a.dtype.names
                    return a[names[0]], a[names[1]]
                return a[:, 0], a[:, 1]
            if p.suffix == ".npz":
                z = np.load(p)
                keys = list(z.keys())
                oid = next(k for k in keys if "id" in k)
                st = next(k for k in keys if "start" in k)
                return z[oid], z[st]
            if p.suffix == ".json":
                d = json.loads(p.read_text())
                if isinstance(d, dict):
                    oid = next(k for k in d if "id" in k)
                    st = next(k for k in d if "start" in k)
                    return d[oid], d[st]
                if d and isinstance(d[0], dict):
                    oid = next(k for k in d[0] if "id" in k)
                    st = next(k for k in d[0] if "start" in k)
                    return [r[oid] for r in d], [r[st] for r in d]
                return [r[0] for r in d], [r[1] for r in d]
            if p.suffix in (".csv", ".tsv"):
                with open(p, newline="") as f:
                    rows = list(csv.DictReader(f, delimiter="\t" if p.suffix == ".tsv" else ","))
                oid = next(k for k in rows[0] if "id" in k)
                st = next(k for k in rows[0] if "start" in k)
                return [int(r[oid]) for r in rows], [float(r[st]) for r in rows]
        except Exception:  # noqa: BLE001
            continue
    return None


def load_embedder(log: list[str]) -> Optional[Callable[[Any, str], np.ndarray]]:
    """Wrap embeddings.embed_query (workstream B) as embed(value, modality) -> vector.

    The model is only loaded on the first SIMILAR TO 'text' or 'path' query,
    so starting the REPL and running metadata queries stays fast.
    """
    try:
        import embeddings  # workstream B
        fn = embeddings.embed_query
    except Exception as e:  # noqa: BLE001
        log.append(f"embeddings.embed_query unavailable ({type(e).__name__}); "
                   "SIMILAR TO accepts only ID <n> and [vectors]")
        return None
    params = list(inspect.signature(fn).parameters)
    kw = next((p for p in params[1:] if p in ("modality", "media_type", "space", "kind", "mode")), None)

    def embed(value: Any, modality: str) -> np.ndarray:
        if kw is not None:
            v = fn(value, **{kw: modality})
        elif len(params) >= 2:
            v = fn(value, modality)
        else:
            v = fn(value)
        return np.asarray(v, dtype=np.float32).ravel()

    return embed

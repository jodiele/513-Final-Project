"""Executor: runs a plan tree against the Database and reports what it cost.

Design choice: each plan node is evaluated eagerly into a list (slots for
metadata nodes, (row, score) pairs for vector nodes). This is the simple
"materialise each operator" model rather than a pull-based iterator
(Volcano) pipeline. Our intermediate results are at most tens of thousands
of integers, so materialising costs little memory, and it makes counting
work per operator (records examined, candidates examined) straightforward.
The tradeoff is that a LIMIT on a plain scan does not stop the scan early;
LIMIT with SIMILAR TO is pushed into the kNN as k, which is where it matters.

Counters reported per query:
  records_examined     catalog records read (scan visits + fetches by slot)
  candidates_examined  vectors scored by exact search or reported by the ANN
  index_probes         bucket/probe count reported by the hash index
  embed_ms             time to embed the SIMILAR TO target (model inference)
  latency_ms           total wall time including planning and embedding
"""
from __future__ import annotations

import os
import time
from dataclasses import dataclass, field
from typing import Any, Optional

import numpy as np

from .ast import FindQuery, GetQuery, Predicate, Query, SimilarTo
from .engine import Database, VectorSpace, to_ordinal
from .parser import parse
from .planner import (Filter, FullScan, IndexLookup, Limit, MergeTopK, Plan, PlanError, Planner,
                      PlanNode, VectorFirst, VectorSearch)


class ExecutionError(Exception):
    pass


@dataclass
class Result:
    rows: list[dict]
    plan: Plan
    stats: dict[str, Any] = field(default_factory=dict)
    executed: bool = True


# ---------------------------------------------------------------------------
# Predicate evaluation
# ---------------------------------------------------------------------------
def _coerce(stored: Any, value: Any) -> Any:
    """Make a literal comparable with the stored value ('5' vs 5, 1 vs True)."""
    if isinstance(stored, bool):
        if isinstance(value, str):
            return value.lower() in ("true", "1", "yes")
        return bool(value)
    if isinstance(stored, (int, float)) and isinstance(value, str):
        try:
            return type(stored)(value)
        except ValueError:
            return value
    if isinstance(stored, str) and isinstance(value, (int, float)) and not isinstance(value, bool):
        return str(value)
    return value


def _compare(stored: Any, op: str, value: Any) -> bool:
    if isinstance(stored, str) and isinstance(value, str) and op not in ("=", "!="):
        a, b = to_ordinal(stored), to_ordinal(value)     # dates compare as time, not text
        if a is not None and b is not None:
            stored, value = a, b
    try:
        if op == "=":
            return stored == value
        if op == "!=":
            return stored != value
        if op == "<":
            return stored < value
        if op == "<=":
            return stored <= value
        if op == ">":
            return stored > value
        if op == ">=":
            return stored >= value
    except TypeError:
        return False
    raise ExecutionError(f"unknown operator {op}")


def eval_predicate(obj, p: Predicate) -> bool:
    stored = obj.get(p.attr)
    if stored is None:
        return p.op == "!="
    if p.op == "CONTAINS":
        if isinstance(stored, (list, tuple, set)):
            return any(str(p.value).lower() == str(x).lower() for x in stored)
        return str(p.value).lower() in str(stored).lower()
    if p.op == "BETWEEN":
        lo, hi = _coerce(stored, p.value), _coerce(stored, p.value2)
        return _compare(stored, ">=", lo) and _compare(stored, "<=", hi)
    return _compare(stored, p.op, _coerce(stored, p.value))


def matches(obj, preds, media_type: Optional[str]) -> bool:
    if media_type is not None and obj.media_type != media_type:
        return False
    return all(eval_predicate(obj, p) for p in preds)


# ---------------------------------------------------------------------------
# Executor
# ---------------------------------------------------------------------------
class Executor:
    def __init__(self, db: Database):
        self.db = db
        self.planner = Planner(db)
        self._embed_cache: dict[tuple, np.ndarray] = {}

    # public API ------------------------------------------------------------
    def run(self, text_or_query: str | Query) -> Result:
        t0 = time.perf_counter()
        q = parse(text_or_query) if isinstance(text_or_query, str) else text_or_query
        plan = self.planner.plan(q)
        t_plan = time.perf_counter()
        if q.explain:
            return Result([], plan, {"plan_ms": (t_plan - t0) * 1e3}, executed=False)

        self._reset_counters()
        self.embed_ms = 0.0
        rows = self._execute(plan)
        t1 = time.perf_counter()
        stats = {
            "rows": len(rows),
            "latency_ms": (t1 - t0) * 1e3,
            "plan_ms": (t_plan - t0) * 1e3,
            "embed_ms": self.embed_ms,
            "records_examined": self.db.catalog.records_examined,
            "candidates_examined": self.candidates_examined,
            "index_probes": self.index_probes,
        }
        return Result(rows, plan, stats)

    # top level -------------------------------------------------------------
    def _execute(self, plan: Plan) -> list[dict]:
        q = plan.query
        root = plan.root
        if isinstance(q, GetQuery) or q.similar is None:
            slots = self._slots(root)
            # A bare index lookup has not read any record yet: fetch each slot
            # (this also skips tombstones). Scans and filters already read them.
            leaf = root.children[0] if isinstance(root, Limit) else root
            fetch = isinstance(leaf, IndexLookup)
            out = []
            for s in slots:
                obj = self.db.catalog.fetch_slot(s) if fetch else self.db.catalog._heap[s]
                if obj is not None:
                    out.append(_row(obj))
            return out
        qvecs = {}
        hits = self._vector(root, q, qvecs)
        return [self._hit_row(sp, r, score) for sp, r, score in hits]

    # metadata nodes -> list of slots ------------------------------------------
    def _slots(self, node: PlanNode) -> list[int]:
        cat = self.db.catalog
        if isinstance(node, FullScan):
            out = [slot for slot, _ in cat.scan(node.media_type)]
        elif isinstance(node, IndexLookup):
            idx = self.db.hash_indexes[node.attr]
            key = node.key
            if node.attr == "object_id" and isinstance(key, str) and key.isdigit():
                key = int(key)
            out = list(idx.lookup(key))
            self.index_probes += _probes(idx)
        elif isinstance(node, Filter):
            child = node.children[0]
            src = self._slots(child)
            out = []
            fetch = isinstance(child, IndexLookup)
            for s in src:
                obj = cat.fetch_slot(s) if fetch else cat._heap[s]
                if obj is not None and matches(obj, node.predicates, node.media_type):
                    out.append(s)
        elif isinstance(node, Limit):
            out = self._slots(node.children[0])[: node.k]
        else:
            raise ExecutionError(f"cannot produce slots from {node.label()}")
        node.actual_rows = len(out)
        return out

    # vector nodes -> list of (space, row, score) ---------------------------------
    def _vector(self, node: PlanNode, q: FindQuery, qvecs) -> list[tuple[VectorSpace, int, float]]:
        if isinstance(node, MergeTopK):
            allhits = []
            for c in node.children:
                allhits += self._vector(c, q, qvecs)
            allhits.sort(key=lambda h: -h[2])
            out = allhits[: node.k]
            node.actual_rows = len(out)
            return out
        sp = self.db.spaces[node.space]
        qv = self._query_vector(q.similar, sp, qvecs)

        if isinstance(node, VectorSearch):
            index = sp.ann if node.method == "ann" else sp.exact
            if node.children:                       # filter-first
                slots = self._slots(node.children[0])
                rows = []
                for s in slots:
                    rows.extend(sp.slot_rows.get(s, ()))
                node.notes.append(f"{len(slots):,} records matched, {len(rows):,} candidate vectors")
                r, sc, examined = sp.exact.search(qv, node.k, candidate_rows=np.asarray(rows, dtype=np.int64))
            else:
                r, sc, examined = index.search(qv, node.k)
            self.candidates_examined += max(int(examined), 0)
            heap = self.db.catalog._heap
            hits = [(sp, int(a), float(b)) for a, b in zip(r, sc)
                    if sp.row_slot[int(a)] >= 0 and not heap[int(sp.row_slot[int(a)])].deleted]
            node.actual_rows = len(hits)
            return hits

        if isinstance(node, VectorFirst):
            cat = self.db.catalog
            k_prime = node.k_prime
            rounds = 0
            while True:
                rounds += 1
                index = sp.ann if node.method == "ann" else sp.exact
                r, sc, examined = index.search(qv, k_prime)
                self.candidates_examined += max(int(examined), 0)
                hits = []
                for a, b in zip(r, sc):
                    slot = int(sp.row_slot[int(a)])
                    if slot < 0:
                        continue
                    obj = cat.fetch_slot(slot)
                    if obj is not None and matches(obj, node.predicates, node.media_type):
                        hits.append((sp, int(a), float(b)))
                        if len(hits) >= node.k:
                            break
                if len(hits) >= node.k or k_prime >= sp.n:
                    break
                k_prime = min(sp.n, k_prime * 2)     # widen and retry
            node.notes.append(f"{rounds} round(s), final k'={k_prime:,}, {len(hits)} rows survived the filter")
            if len(hits) < node.k and k_prime >= sp.n and node.method == "ann":
                node.notes.append("ANN returned the whole space and still fewer than k rows matched")
            node.actual_rows = len(hits)
            return hits[: node.k]
        raise ExecutionError(f"cannot run {node.label()} as a vector node")

    # query vectors ----------------------------------------------------------
    def _query_vector(self, s: SimilarTo, sp: VectorSpace, qvecs) -> np.ndarray:
        key = (sp.modality, sp.name if s.kind == "id" else "")
        if key in qvecs:
            return qvecs[key]
        if s.kind == "vector":
            v = np.asarray(s.value, dtype=np.float32)
            if v.shape[0] != sp.dim:
                raise ExecutionError(f"vector has {v.shape[0]} dims, {sp.name} embeddings have {sp.dim}")
        elif s.kind == "id":
            v = self._vector_of_object(s.value, sp)
        else:
            cache_key = (s.kind, s.value, sp.modality)
            v = self._embed_cache.get(cache_key)
            if v is None:
                if self.db.embedder is None:
                    raise ExecutionError("no embedding model available (embeddings.py not loaded); "
                                         "use SIMILAR TO ID <n> or a [vector]")
                value = s.value
                if s.kind == "path":
                    value = self._resolve_path(value)
                t = time.perf_counter()
                try:
                    v = self.db.embedder(value, sp.modality)
                except ValueError as e:
                    raise ExecutionError(str(e)) from None
                self.embed_ms += (time.perf_counter() - t) * 1e3
                self._embed_cache[cache_key] = v
        v = np.asarray(v, dtype=np.float32).ravel()
        norm = float(np.linalg.norm(v))
        if norm > 0:
            v = v / norm
        qvecs[key] = v
        return v

    def _resolve_path(self, p: str) -> str:
        """Accept a path as typed, relative to the repo root, or relative to data/."""
        cands = [p]
        if self.db.root is not None:
            cands += [str(self.db.root / p), str(self.db.root / "data" / p)]
        for c in cands:
            if os.path.isfile(c):
                return c
        raise ExecutionError(f"file not found: {p}")

    def _vector_of_object(self, object_id: int, sp: VectorSpace) -> np.ndarray:
        slot = self.db.slot_of(object_id)
        if slot is None:
            raise ExecutionError(f"no object with id {object_id}")
        obj = self.db.catalog._heap[slot]
        # A clip's own embedding lives in its media space; segments search with the clip vector.
        home = self.db.spaces.get(obj.media_type)
        if home is None or obj.embedding_row is None:
            raise ExecutionError(f"object {object_id} has no embedding")
        if home.modality != sp.modality:
            raise ExecutionError(f"object {object_id} is {obj.media_type}; cannot compare with {sp.name} vectors")
        return home.matrix[obj.embedding_row]

    # helpers --------------------------------------------------------------
    def _reset_counters(self) -> None:
        self.db.catalog.reset_stats()
        self.candidates_examined = 0
        self.index_probes = 0

    def _hit_row(self, sp: VectorSpace, row: int, score: float) -> dict:
        obj = self.db.catalog._heap[int(sp.row_slot[row])]
        d = _row(obj)
        d["score"] = round(score, 4)
        if sp.row_start is not None:
            d["start_sec"] = float(sp.row_start[row])
        return d


def _row(obj) -> dict:
    d = {"object_id": obj.object_id, "media_type": obj.media_type,
         "category": obj.metadata.get("category"), "timestamp": obj.timestamp, "path": obj.path}
    for extra in ("camera", "device", "group"):
        if extra in obj.metadata:
            d[extra] = obj.metadata[extra]
    return d


def _probes(idx) -> int:
    for name in ("last_probes", "probes", "last_bucket_accesses", "bucket_accesses", "last_lookup_probes"):
        v = getattr(idx, name, None)
        if isinstance(v, (int, np.integer)):
            return int(v)
        if callable(v):
            try:
                r = v()
                if isinstance(r, (int, np.integer)):
                    return int(r)
            except TypeError:
                pass
    stats = getattr(idx, "stats", None)
    if callable(stats):
        try:
            stats = stats()
        except TypeError:
            stats = None
    if isinstance(stats, dict):
        for k in ("probes", "last_probes", "bucket_accesses"):
            if k in stats:
                return int(stats[k])
    return 0


def run_query(db: Database, text: str) -> Result:
    return Executor(db).run(text)

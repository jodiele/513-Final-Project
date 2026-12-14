"""Query planner: turns a parsed query into a tree of physical operators.

Access paths it chooses between:
  * GET <id>                -> hash index lookup on object_id (scan if no index)
  * WHERE only              -> hash index lookup on the most selective indexed
                               equality predicate, else full scan; the other
                               predicates become a residual filter
  * SIMILAR TO only         -> exact kNN when the space is small, else ANN (HNSW)
  * WHERE + SIMILAR TO      -> one of two hybrid strategies:
      FILTER_FIRST: evaluate WHERE (index or scan), then exact kNN restricted
                    to the matching rows. Always exact. Cheap when few rows match.
      VECTOR_FIRST: ANN search for k' = k / selectivity * safety candidates,
                    then filter them; if fewer than k survive, double k' and
                    retry (widening). Cheap when most rows match.

Design choice: a small cost model with explicit constants, using the
selectivity estimates from engine.Statistics. Costs are in "record units":
  scan           = n * SEQ_COST
  index lookup   = INDEX_PROBE_COST + matches * RANDOM_FETCH_COST
  exact kNN      = candidates * DIST_COST
  ANN (HNSW)     = ANN_COST * log2(n) * max(ef_search, k')
The planner picks the cheapest plan. ANN is only considered when the space
has more than EXACT_MAX_ROWS rows, because below that exact search is fast
and has perfect recall.

Alternative: fixed rules ("filter-first if selectivity < 10%"). Rules are
easier to state but do not account for whether the filter can use an index
or how large k is. The cost model reduces to that rule in the common case
and is printed by EXPLAIN, so every choice can be traced. Its weak point is
that the constants are rough guesses calibrated on our data, not measured
per machine. Hints (USING ...) override the choice for benchmarks.
"""
from __future__ import annotations

import math
from dataclasses import dataclass, field
from typing import Any, Optional

from .ast import FindQuery, GetQuery, Predicate, Query
from .engine import Database, VectorSpace

SEQ_COST = 1.0            # read one record during a sequential scan
RANDOM_FETCH_COST = 1.5   # fetch one record by slot after an index lookup
INDEX_PROBE_COST = 1.0    # hash the key and walk one bucket
DIST_COST = 1.0           # one exact dot product
ANN_COST = 1.0            # per (log2 n * ef) unit of HNSW graph work
EXACT_MAX_ROWS = 2000     # spaces at most this large always use exact kNN
OVERSAMPLE_SAFETY = 2.0   # vector-first asks for k / selectivity * this
DEFAULT_K = 10


class PlanError(Exception):
    pass


# ---------------------------------------------------------------------------
# Plan nodes
# ---------------------------------------------------------------------------
@dataclass
class PlanNode:
    est_rows: float = 0.0
    est_cost: float = 0.0
    children: list["PlanNode"] = field(default_factory=list)
    # filled in by EXPLAIN ANALYZE
    actual_rows: Optional[int] = None
    notes: list[str] = field(default_factory=list)

    def label(self) -> str:
        return type(self).__name__

    def explain(self, indent: int = 0) -> str:
        pad = "  " * indent + ("-> " if indent else "")
        line = f"{pad}{self.label()}  (est rows={self.est_rows:,.0f}, cost={self.est_cost:,.0f}"
        if self.actual_rows is not None:
            line += f", actual rows={self.actual_rows:,}"
        line += ")"
        lines = [line]
        for n in self.notes:
            lines.append("  " * (indent + 1) + f"   note: {n}")
        for c in self.children:
            lines.append(c.explain(indent + 1))
        return "\n".join(lines)


@dataclass
class IndexLookup(PlanNode):
    attr: str = ""
    key: Any = None

    def label(self) -> str:
        return f"HashIndexLookup {self.attr} = {self.key!r}"


@dataclass
class FullScan(PlanNode):
    media_type: Optional[str] = None   # None = all media

    def label(self) -> str:
        return f"FullScan catalog" + (f" [{self.media_type}]" if self.media_type else " [all]")


@dataclass
class Filter(PlanNode):
    predicates: tuple[Predicate, ...] = ()
    media_type: Optional[str] = None   # residual media type check after an index lookup

    def label(self) -> str:
        parts = [str(p) for p in self.predicates]
        if self.media_type:
            parts.insert(0, f"media_type = {self.media_type!r}")
        return "Filter " + " AND ".join(parts)


@dataclass
class Limit(PlanNode):
    k: int = 0

    def label(self) -> str:
        return f"Limit {self.k}"


@dataclass
class VectorSearch(PlanNode):
    """k nearest neighbours in one space. With a child, search only the child's rows (filter-first)."""
    space: str = ""
    method: str = "exact"          # "exact" or "ann"
    k: int = DEFAULT_K

    def label(self) -> str:
        how = "ExactKNN" if self.method == "exact" else "HNSW ANN"
        scope = " over filtered rows" if self.children else ""
        return f"{how} {self.space} k={self.k}{scope}"


@dataclass
class VectorFirst(PlanNode):
    """Vector-first hybrid: top k' by vector, then filter, widening k' if short."""
    space: str = ""
    method: str = "ann"
    k: int = DEFAULT_K
    k_prime: int = DEFAULT_K
    predicates: tuple[Predicate, ...] = ()
    media_type: Optional[str] = None

    def label(self) -> str:
        how = "HNSW ANN" if self.method == "ann" else "ExactKNN"
        preds = " AND ".join(str(p) for p in self.predicates)
        return (f"VectorFirst {self.space}: {how} k'={self.k_prime} then Filter {preds} "
                f"(widen x2 until {self.k} rows)")


@dataclass
class MergeTopK(PlanNode):
    """Union of per-space results for FIND OBJECT, ordered by score."""
    k: int = DEFAULT_K

    def label(self) -> str:
        return f"MergeTopK k={self.k} (scores from different models are not calibrated)"


@dataclass
class Plan:
    query: Query
    root: PlanNode
    strategy: str                 # short name used in benchmark output
    reasons: list[str] = field(default_factory=list)

    def explain(self) -> str:
        out = [f"strategy: {self.strategy}"]
        out += [f"  why: {r}" for r in self.reasons]
        out.append(self.root.explain())
        return "\n".join(out)


# ---------------------------------------------------------------------------
# Planner
# ---------------------------------------------------------------------------
class Planner:
    def __init__(self, db: Database):
        self.db = db

    def plan(self, q: Query) -> Plan:
        if isinstance(q, GetQuery):
            return self._plan_get(q)
        return self._plan_find(q)

    # ---- GET -----------------------------------------------------------
    def _plan_get(self, q: GetQuery) -> Plan:
        pred = Predicate("object_id", "=", q.object_id)
        root, reason = self._access_path(None, (pred,), q.hints)
        return Plan(q, root, "point lookup (" + ("index" if _uses_index(root) else "scan") + ")", [reason])

    # ---- FIND ----------------------------------------------------------
    def _plan_find(self, q: FindQuery) -> Plan:
        hints = set(q.hints)
        _check_hints(hints, q)
        if q.similar is None:
            mt = None if q.media_type == "object" else q.media_type
            if q.media_type == "segment":
                raise PlanError("FIND SEGMENT needs SIMILAR TO (segments exist only as vectors)")
            root, reason = self._access_path(mt, q.predicates, hints)
            if q.limit:
                root = Limit(est_rows=min(root.est_rows, q.limit), est_cost=root.est_cost,
                             children=[root], k=q.limit)
            kind = "metadata query" if q.predicates else "full listing"
            path = "index" if _uses_index(root) else "scan"
            return Plan(q, root, f"{kind} ({path})", [reason])

        k = q.limit or DEFAULT_K
        spaces = self._spaces_for(q)
        subplans, reasons, strategies = [], [], []
        for sp in spaces:
            node, why, strat = self._plan_similar(q, sp, k, hints)
            subplans.append(node)
            reasons.append(f"[{sp.name}] {why}")
            strategies.append(strat)
        if len(subplans) == 1:
            root = subplans[0]
        else:
            root = MergeTopK(est_rows=k, est_cost=sum(s.est_cost for s in subplans),
                             children=subplans, k=k)
        return Plan(q, root, " + ".join(dict.fromkeys(strategies)), reasons)

    def _spaces_for(self, q: FindQuery) -> list[VectorSpace]:
        spaces = self.db.spaces
        if q.media_type == "segment":
            names = ["segment"]
        elif q.media_type in ("image", "audio"):
            names = [q.media_type]
        else:
            s = q.similar
            if s.kind == "path":
                low = s.value.lower()
                names = ["audio"] if low.endswith((".wav", ".mp3", ".flac", ".ogg")) else ["image"]
            elif s.kind == "id":
                slot = self.db.slot_of(s.value)
                if slot is None:
                    raise PlanError(f"no object with id {s.value}")
                names = [self.db.catalog._heap[slot].media_type]
            elif s.kind == "vector":
                names = [n for n in ("image", "audio") if n in spaces and spaces[n].dim == len(s.value)]
            else:
                names = ["image", "audio"]
        found = [spaces[n] for n in names if n in spaces]
        if not found:
            raise PlanError(f"no embeddings loaded for {', '.join(names)}; run scripts/embed.py first")
        return found

    def _plan_similar(self, q: FindQuery, sp: VectorSpace, k: int, hints: set[str]):
        """Return (node, reason, strategy) for SIMILAR TO in one space."""
        parent_mt = "audio" if sp.name == "segment" else sp.name
        n = sp.n
        use_ann_ok = sp.ann is not None

        if not q.predicates:
            method, why = self._choose_knn(sp, k, hints, n)
            cost = self._knn_cost(sp, method, n, k)
            node = VectorSearch(est_rows=min(k, n), est_cost=cost, space=sp.name, method=method, k=k)
            return node, why, ("ANN" if method == "ann" else "exact kNN")

        sel = self._selectivity(parent_mt, q.predicates)
        matching = max(sel * n, 0.0)

        # Filter-first: WHERE via index or scan, then exact kNN over the survivors.
        filt, _ = self._access_path(parent_mt, q.predicates, hints)
        ff_cost = filt.est_cost + matching * DIST_COST
        ff = VectorSearch(est_rows=min(k, matching), est_cost=ff_cost, children=[filt],
                          space=sp.name, method="exact", k=k)

        # Vector-first: oversample, filter, widen.
        k_prime = min(n, max(k, math.ceil(k / max(sel, 1e-9) * OVERSAMPLE_SAFETY)))
        vf_method = "exact" if ("EXACT" in hints or not use_ann_ok or n <= EXACT_MAX_ROWS) else "ann"
        if "ANN" in hints:
            if not use_ann_ok:
                raise PlanError(f"USING ANN but no ANN index on {sp.name}")
            vf_method = "ann"
        vf_cost = self._knn_cost(sp, vf_method, n, k_prime) + k_prime * RANDOM_FETCH_COST
        vf = VectorFirst(est_rows=min(k, matching), est_cost=vf_cost, space=sp.name, method=vf_method,
                         k=k, k_prime=k_prime, predicates=q.predicates, media_type=parent_mt)

        detail = (f"est selectivity {sel:.2%} (~{matching:,.0f} of {n:,} rows); "
                  f"filter-first cost {ff_cost:,.0f} vs vector-first cost {vf_cost:,.0f}")
        if "FILTER_FIRST" in hints:
            return ff, "forced by USING FILTER_FIRST; " + detail, "hybrid filter-first"
        if "VECTOR_FIRST" in hints:
            return vf, "forced by USING VECTOR_FIRST; " + detail, "hybrid vector-first"
        if ff_cost <= vf_cost:
            return ff, "filter-first is cheaper: " + detail, "hybrid filter-first"
        return vf, "vector-first is cheaper: " + detail, "hybrid vector-first"

    def _choose_knn(self, sp: VectorSpace, k: int, hints: set[str], n: int) -> tuple[str, str]:
        if "EXACT" in hints:
            return "exact", "forced by USING EXACT"
        if "ANN" in hints:
            if sp.ann is None:
                raise PlanError(f"USING ANN but no ANN index on {sp.name}")
            return "ann", "forced by USING ANN"
        if sp.ann is None:
            return "exact", "no ANN index loaded, exact kNN"
        if n <= EXACT_MAX_ROWS:
            return "exact", f"{n:,} rows <= {EXACT_MAX_ROWS:,}, exact kNN is cheap and has perfect recall"
        exact_c = self._knn_cost(sp, "exact", n, k)
        ann_c = self._knn_cost(sp, "ann", n, k)
        if ann_c < exact_c:
            return "ann", f"{n:,} rows; ANN cost {ann_c:,.0f} < exact cost {exact_c:,.0f}"
        return "exact", f"exact cost {exact_c:,.0f} <= ANN cost {ann_c:,.0f}"

    def _knn_cost(self, sp: VectorSpace, method: str, n: int, k: int) -> float:
        if method == "exact":
            return n * DIST_COST
        ef = int(sp.ann_params.get("ef_search", 64)) if sp.ann_params else 64
        return ANN_COST * math.log2(max(n, 2)) * max(ef, k)

    # ---- access paths for WHERE ------------------------------------------
    def _selectivity(self, scope: Optional[str], preds) -> float:
        st = self.db.stats
        sel = 1.0
        for p in preds:
            sel *= st.selectivity(scope or "all", p)        # independence assumption
        return sel

    def _access_path(self, media_type: Optional[str], preds, hints) -> tuple[PlanNode, str]:
        """Best way to produce the slots that satisfy preds (and media_type)."""
        hints = set(hints)
        st = self.db.stats
        scope = media_type or "all"
        n_all = st.count("all")
        n_scope = st.count(scope)
        out_rows = self._selectivity(scope, preds) * n_scope
        scan_cost = n_all * SEQ_COST

        best = None   # (cost, pred, est_matches)
        for p in preds:
            if p.op == "=" and p.attr in self.db.hash_indexes:
                matches = st.selectivity("all", p) * n_all       # index spans all media
                cost = INDEX_PROBE_COST + matches * RANDOM_FETCH_COST
                if best is None or cost < best[0]:
                    best = (cost, p, matches)

        if "SCAN" in hints or best is None:
            if "INDEX" in hints:
                raise PlanError("USING INDEX but no '=' predicate on an indexed attribute "
                                f"(indexed: {', '.join(self.db.hash_indexes) or 'none'})")
            scan = FullScan(est_rows=n_scope, est_cost=scan_cost, media_type=media_type)
            if "SCAN" in hints:
                why = "forced by USING SCAN"
            elif any(p.op != "=" for p in preds) and not any(p.attr in self.db.hash_indexes for p in preds):
                why = "no indexed equality predicate (hash index cannot answer ranges), full scan"
            else:
                why = "no usable hash index, full scan"
            if not preds:
                return scan, why
            return Filter(est_rows=out_rows, est_cost=scan_cost, children=[scan], predicates=tuple(preds)), why

        cost, p, matches = best
        if "INDEX" not in hints and scan_cost <= cost:
            scan = FullScan(est_rows=n_scope, est_cost=scan_cost, media_type=media_type)
            why = (f"index on {p.attr} would fetch ~{matches:,.0f} rows (cost {cost:,.0f}) "
                   f">= scan cost {scan_cost:,.0f}, full scan")
            return Filter(est_rows=out_rows, est_cost=scan_cost, children=[scan], predicates=tuple(preds)), why
        look = IndexLookup(est_rows=matches, est_cost=cost, attr=p.attr, key=p.value)
        rest = tuple(x for x in preds if x is not p)
        why = (("forced by USING INDEX; " if "INDEX" in hints else "") +
               f"hash index on {p.attr} (~{matches:,.0f} rows, cost {cost:,.0f} vs scan {scan_cost:,.0f})")
        if rest or media_type:
            return Filter(est_rows=out_rows, est_cost=cost, children=[look], predicates=rest,
                          media_type=media_type), why
        return look, why


def _uses_index(node: PlanNode) -> bool:
    return isinstance(node, IndexLookup) or any(_uses_index(c) for c in node.children)


def _check_hints(hints: set[str], q: FindQuery) -> None:
    if {"SCAN", "INDEX"} <= hints:
        raise PlanError("USING SCAN and INDEX conflict")
    if {"EXACT", "ANN"} <= hints:
        raise PlanError("USING EXACT and ANN conflict")
    if {"FILTER_FIRST", "VECTOR_FIRST"} <= hints:
        raise PlanError("USING FILTER_FIRST and VECTOR_FIRST conflict")
    if {"FILTER_FIRST", "ANN"} <= hints:
        raise PlanError("FILTER_FIRST always runs exact kNN on the filtered rows; drop ANN")
    if hints & {"FILTER_FIRST", "VECTOR_FIRST"} and not (q.predicates and q.similar):
        raise PlanError("FILTER_FIRST / VECTOR_FIRST need both WHERE and SIMILAR TO")
    if hints & {"EXACT", "ANN"} and q.similar is None:
        raise PlanError("EXACT / ANN need SIMILAR TO")

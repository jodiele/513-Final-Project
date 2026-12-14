"""Tests for the query package: parser, planner choices and executor correctness.

They build a small synthetic catalog in memory, so they need neither the
datasets nor the real hash/vector index modules. Fake indexes below stand in
for workstreams A and C and follow the same API.
"""
from __future__ import annotations

import random
import sys
from pathlib import Path

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from catalog import Catalog                                  # noqa: E402
from query import Database, Executor, PlanError, QuerySyntaxError, parse  # noqa: E402
from query.ast import FindQuery, GetQuery, Predicate          # noqa: E402
from query.engine import NumpyExact, VectorSpace              # noqa: E402
from query.executor import eval_predicate                     # noqa: E402


# ---------------------------------------------------------------------------
# Fakes for the other workstreams' APIs
# ---------------------------------------------------------------------------
class FakeHashIndex:
    def __init__(self, attr):
        self.attr = attr
        self.table = {}
        self.last_probes = 0

    def build(self, catalog):
        for slot, obj in catalog.scan():
            v = obj.get(self.attr)
            if v is not None:
                self.table.setdefault(v, []).append(slot)

    def lookup(self, key):
        self.last_probes = 1
        return list(self.table.get(key, []))


class FakeANN(NumpyExact):
    """Exact search pretending to be ANN; reports fewer candidates like HNSW would."""

    def search(self, q, k, candidate_rows=None):
        r, s, _ = super().search(q, k, candidate_rows)
        return r, s, min(self.matrix.shape[0], 64 + k)


CAMERAS = ["phone"] * 40 + ["dslr"] * 25 + ["webcam"] * 15 + ["dashcam"] * 15 + ["drone"] * 5
CATS = ["dog", "cat", "car", "ship", "bird"]


def make_db(n_img=3000, n_audio=500, dim=16, seed=0, ann=True):
    rng = random.Random(seed)
    nrng = np.random.default_rng(seed)
    cat = Catalog()
    centers = nrng.normal(size=(len(CATS), dim))
    img_vecs, aud_vecs = [], []
    for i in range(n_img):
        c = rng.randrange(len(CATS))
        cat.add("image", f"images/{i}.png", 100, f"2025-{rng.randint(1, 12):02d}-15T00:00:00",
                {"category": CATS[c], "camera": rng.choice(CAMERAS)}, embedding_row=len(img_vecs))
        img_vecs.append(centers[c] + 0.3 * nrng.normal(size=dim))
    for i in range(n_audio):
        c = rng.randrange(len(CATS))
        cat.add("audio", f"audio/{i}.wav", 100, f"2025-{rng.randint(1, 12):02d}-15T00:00:00",
                {"category": CATS[c], "device": rng.choice(["phone", "laptop_mic"]), "fold": rng.randint(1, 5),
                 "esc10": rng.random() < 0.2}, embedding_row=len(aud_vecs))
        aud_vecs.append(centers[c] + 0.3 * nrng.normal(size=dim))

    def space(name, vecs, mt):
        m = np.asarray(vecs, dtype=np.float32)
        m /= np.linalg.norm(m, axis=1, keepdims=True)
        row_slot = np.full(len(m), -1, dtype=np.int64)
        for slot, obj in cat.scan(mt):
            row_slot[obj.embedding_row] = slot
        slot_rows = {int(s): [r] for r, s in enumerate(row_slot)}
        return VectorSpace(name, mt, m, row_slot, slot_rows, NumpyExact(m),
                           FakeANN(m) if ann else None, {"ef_search": 64} if ann else {})

    spaces = {"image": space("image", img_vecs, "image"), "audio": space("audio", aud_vecs, "audio")}
    # 5 one-second segments per clip, each a noisy copy of the clip vector
    seg_rows, seg_slot, seg_start = [], [], []
    a = spaces["audio"]
    for r in range(a.n):
        for t in range(5):
            v = a.matrix[r] + 0.05 * nrng.normal(size=dim)
            seg_rows.append(v / np.linalg.norm(v))
            seg_slot.append(int(a.row_slot[r]))
            seg_start.append(float(t))
    sm = np.asarray(seg_rows, dtype=np.float32)
    srs = np.asarray(seg_slot, dtype=np.int64)
    slot_rows = {}
    for r, s in enumerate(srs.tolist()):
        slot_rows.setdefault(s, []).append(r)
    spaces["segment"] = VectorSpace("segment", "audio", sm, srs, slot_rows, NumpyExact(sm), None, {},
                                    np.asarray(seg_start, dtype=np.float32))

    idx = {}
    for attr in ("object_id", "category", "camera", "device"):
        h = FakeHashIndex(attr)
        h.build(cat)
        idx[attr] = h
    cat.reset_stats()
    return Database(cat, idx, spaces, embedder=None)


@pytest.fixture(scope="module")
def db():
    return make_db()


@pytest.fixture
def ex(db):
    return Executor(db)


# ---------------------------------------------------------------------------
# Parser
# ---------------------------------------------------------------------------
def test_parse_full_find():
    q = parse("find image where category = 'dog' and size >= 10 and timestamp between '2025-01-01' "
              "and '2025-06-01' and source_name contains 'x' similar to 'a dog' limit 5 using vector_first, ann;")
    assert isinstance(q, FindQuery)
    assert q.media_type == "image"
    assert [p.op for p in q.predicates] == ["=", ">=", "BETWEEN", "CONTAINS"]
    assert q.predicates[2].value2 == "2025-06-01"
    assert q.similar.kind == "text" and q.limit == 5
    assert q.hints == ("VECTOR_FIRST", "ANN")


def test_parse_get_and_explain():
    q = parse("EXPLAIN GET 42")
    assert isinstance(q, GetQuery) and q.object_id == 42 and q.explain
    q = parse("EXPLAIN ANALYZE FIND AUDIO")
    assert q.analyze and not q.explain


def test_parse_targets():
    assert parse("FIND IMAGE SIMILAR TO 'x.png'").similar.kind == "path"
    assert parse("FIND IMAGE SIMILAR TO [1, -2.5, 3e-1]").similar.value == (1.0, -2.5, 0.3)
    assert parse("FIND OBJECT SIMILAR TO ID 7").similar.value == 7


def test_parse_clause_order_and_aliases():
    q = parse("FIND AUDIO LIMIT 3 WHERE metadata.device != phone AND esc10 = true")
    assert q.limit == 3
    assert q.predicates[0] == Predicate("device", "!=", "phone")
    assert q.predicates[1].value is True


@pytest.mark.parametrize("bad", [
    "FIND", "FIND VIDEO", "FIND IMAGE WHERE", "FIND IMAGE WHERE category", "FIND IMAGE LIMIT 0",
    "FIND IMAGE LIMIT 5 LIMIT 6", "GET", "GET 'x'", "FIND IMAGE USING FAST", "SELECT *",
    "FIND IMAGE WHERE a = 'unterminated", "FIND IMAGE SIMILAR 'x'", "FIND IMAGE WHERE a = 1 extra",
])
def test_parse_errors(bad):
    with pytest.raises(QuerySyntaxError) as e:
        parse(bad)
    assert "^" in e.value.pretty()


# ---------------------------------------------------------------------------
# Planner choices
# ---------------------------------------------------------------------------
def strategy(ex, text):
    return ex.planner.plan(parse(text)).strategy


def test_get_uses_index(ex):
    assert "index" in strategy(ex, "GET 5")
    assert "scan" in strategy(ex, "GET 5 USING SCAN")


def test_selective_equality_uses_index_range_uses_scan(ex):
    assert "index" in strategy(ex, "FIND IMAGE WHERE camera = 'drone'")
    assert "scan" in strategy(ex, "FIND IMAGE WHERE timestamp > '2025-06-01'")


def test_unselective_equality_prefers_scan(db):
    # camera = 'phone' is ~40% of images but the index spans all records; still cheaper by index?
    # Make sure the planner at least compares: with a huge random fetch cost it must scan.
    from query import planner as P
    old = P.RANDOM_FETCH_COST
    try:
        P.RANDOM_FETCH_COST = 100.0
        assert "scan" in Executor(db).planner.plan(parse("FIND IMAGE WHERE camera = 'phone'")).strategy
    finally:
        P.RANDOM_FETCH_COST = old


def test_similar_alone_exact_vs_ann(ex):
    assert strategy(ex, "FIND AUDIO SIMILAR TO ID 3000") == "exact kNN"   # 500 rows
    assert strategy(ex, "FIND IMAGE SIMILAR TO ID 0") == "ANN"            # 3000 rows
    assert strategy(ex, "FIND IMAGE SIMILAR TO ID 0 USING EXACT") == "exact kNN"


def test_hybrid_choice_follows_selectivity(ex):
    assert strategy(ex, "FIND IMAGE WHERE camera = 'drone' AND category = 'dog' SIMILAR TO ID 0") \
        == "hybrid filter-first"
    assert strategy(ex, "FIND IMAGE WHERE camera != 'drone' SIMILAR TO ID 0") == "hybrid vector-first"


def test_hint_conflicts(ex):
    for bad in ["FIND IMAGE SIMILAR TO ID 0 USING EXACT, ANN",
                "FIND IMAGE WHERE camera = 'x' USING SCAN, INDEX",
                "FIND IMAGE WHERE camera = 'x' USING FILTER_FIRST",
                "FIND IMAGE WHERE timestamp > '2025' USING INDEX",
                "FIND SEGMENT WHERE device = 'phone'"]:
        with pytest.raises(PlanError):
            ex.run(bad)


def test_explain_does_not_execute(ex):
    res = ex.run("EXPLAIN FIND IMAGE WHERE camera = 'drone'")
    assert not res.executed and res.rows == []
    assert "HashIndexLookup camera" in res.plan.explain()


# ---------------------------------------------------------------------------
# Executor correctness: every plan returns the same answer as brute force
# ---------------------------------------------------------------------------
def brute(db, mt, preds):
    return sorted(o.object_id for _, o in db.catalog.scan(None if mt == "object" else mt)
                  if all(eval_predicate(o, p) for p in preds))


@pytest.mark.parametrize("where", [
    "camera = 'drone'", "camera = 'drone' AND category = 'dog'", "category != 'dog'",
    "timestamp BETWEEN '2025-03-01' AND '2025-05-31'", "timestamp >= '2025-10-01' AND camera = 'phone'",
    "path CONTAINS '12'", "object_id < 50",
])
def test_metadata_scan_and_index_agree(ex, db, where):
    q = parse(f"FIND IMAGE WHERE {where}")
    expected = brute(db, "image", q.predicates)
    for hint in ("", " USING SCAN"):
        res = ex.run(f"FIND IMAGE WHERE {where}{hint}")
        assert sorted(r["object_id"] for r in res.rows) == expected


def test_index_reads_fewer_records(ex):
    idx = ex.run("FIND IMAGE WHERE camera = 'drone'")
    scan = ex.run("FIND IMAGE WHERE camera = 'drone' USING SCAN")
    assert idx.stats["records_examined"] < scan.stats["records_examined"]
    assert scan.stats["records_examined"] == 3500
    assert idx.stats["index_probes"] == 1


def test_get(ex):
    res = ex.run("GET 3001")
    assert len(res.rows) == 1 and res.rows[0]["media_type"] == "audio"
    assert ex.run("GET 99999").rows == []


def test_audio_bool_and_int_predicates(ex, db):
    res = ex.run("FIND AUDIO WHERE esc10 = TRUE AND fold = '3'")
    q = parse("FIND AUDIO WHERE esc10 = TRUE AND fold = 3")
    assert sorted(r["object_id"] for r in res.rows) == brute(db, "audio", q.predicates)


def exact_topk(db, mt, qv, k, preds=()):
    sp = db.spaces[mt]
    cands = []
    for slot, o in db.catalog.scan(mt):
        if all(eval_predicate(o, p) for p in preds):
            cands.append((float(sp.matrix[o.embedding_row] @ qv), o.object_id))
    cands.sort(reverse=True)
    return [oid for _, oid in cands[:k]]


@pytest.mark.parametrize("hint", ["FILTER_FIRST", "VECTOR_FIRST", "VECTOR_FIRST, EXACT"])
@pytest.mark.parametrize("where", ["camera = 'drone'", "camera != 'drone'", "category = 'cat' AND camera = 'webcam'"])
def test_hybrid_strategies_match_exact(ex, db, hint, where):
    qv = db.spaces["image"].matrix[0]
    q = parse(f"FIND IMAGE WHERE {where}")
    expected = exact_topk(db, "image", qv, 10, q.predicates)
    res = ex.run(f"FIND IMAGE WHERE {where} SIMILAR TO ID 0 LIMIT 10 USING {hint}")
    assert [r["object_id"] for r in res.rows] == expected
    scores = [r["score"] for r in res.rows]
    assert scores == sorted(scores, reverse=True)


def test_vector_first_widens_when_estimate_is_wrong(db):
    # category = 'dog' matches ~20% of images, so k' starts near k / 0.2 * 2. The query
    # vector is a cat, so almost none of the first k' neighbours are dogs and the
    # executor has to double k' (widen) before it finds 10 dogs.
    ex = Executor(db)
    cat_vec = db.spaces["image"].matrix[[o.embedding_row for _, o in db.catalog.scan("image")
                                         if o.metadata["category"] == "cat"][0]]
    vec = "[" + ",".join(f"{x:.6f}" for x in cat_vec) + "]"
    res = ex.run(f"FIND IMAGE WHERE category = 'dog' SIMILAR TO {vec} LIMIT 10 USING VECTOR_FIRST")
    q = parse("FIND IMAGE WHERE category = 'dog'")
    assert [r["object_id"] for r in res.rows] == exact_topk(db, "image", cat_vec, 10, q.predicates)
    note = res.plan.root.notes[0]
    assert not note.startswith("1 round"), note


def test_segments_return_start_times(ex, db):
    res = ex.run("FIND SEGMENT WHERE device = 'phone' SIMILAR TO ID 3000 LIMIT 5")
    assert len(res.rows) == 5
    assert all("start_sec" in r and r["device"] == "phone" for r in res.rows)


def test_object_text_without_embedder_errors(ex):
    from query import ExecutionError
    with pytest.raises(ExecutionError):
        ex.run("FIND OBJECT SIMILAR TO 'dog barking'")


def test_object_merges_spaces_with_embedder(db):
    db2 = make_db(n_img=300, n_audio=100)
    db2.embedder = lambda value, modality: np.ones(16, dtype=np.float32)
    res = Executor(db2).run("FIND OBJECT SIMILAR TO 'anything' LIMIT 8")
    assert len(res.rows) == 8
    assert {r["media_type"] for r in res.rows} <= {"image", "audio"}
    assert "MergeTopK" in res.plan.explain()


def test_deleted_records_are_skipped():
    db2 = make_db(n_img=200, n_audio=50)
    db2.catalog.delete(5)
    ex = Executor(db2)
    assert ex.run("GET 5").rows == []
    assert 5 not in [r["object_id"] for r in ex.run("FIND IMAGE").rows]
    assert 5 not in [r["object_id"] for r in ex.run("FIND IMAGE SIMILAR TO ID 6 LIMIT 200").rows]
    assert 5 not in [r["object_id"] for r in
                     ex.run("FIND IMAGE WHERE camera != 'x' SIMILAR TO ID 6 LIMIT 200 USING FILTER_FIRST").rows]


# ---------------------------------------------------------------------------
# End to end through Database.open with the real hash_index, vector_index and
# embeddings modules (skipped if they or hnswlib are not importable).
# ---------------------------------------------------------------------------
def _write_dataset(root: Path, db_src):
    import csv as _csv
    (root / "data" / "embeddings").mkdir(parents=True)
    db_src.catalog.save(root / "data" / "catalog.json")
    for name in ("image", "audio"):
        np.save(root / "data" / "embeddings" / f"{name}.npy", db_src.spaces[name].matrix)
    seg = db_src.spaces["segment"]
    np.save(root / "data" / "embeddings" / "audio_segments.npy", seg.matrix)
    with open(root / "data" / "embeddings" / "audio_segments_map.csv", "w", newline="") as f:
        w = _csv.writer(f)
        w.writerow(["row", "object_id", "start_sec", "end_sec"])
        for r in range(seg.n):
            oid = db_src.catalog._heap[int(seg.row_slot[r])].object_id
            w.writerow([r, oid, float(seg.row_start[r]), float(seg.row_start[r]) + 1])


def test_open_with_real_modules(tmp_path, monkeypatch):
    pytest.importorskip("hash_index")
    pytest.importorskip("hnswlib")
    vi = pytest.importorskip("vector_index")
    if not hasattr(vi, "HNSWIndex"):
        pytest.skip("vector_index has no HNSWIndex")
    monkeypatch.setenv("MMDB_EMBED_BACKEND", "fake")
    src = make_db(n_img=2500, n_audio=300, dim=512, seed=3)
    _write_dataset(tmp_path, src)
    db = Database.open(tmp_path)
    assert set(db.hash_indexes) == {"object_id", "category", "camera", "device"}, db.log
    assert db.spaces["image"].ann is not None and db.spaces["segment"].n == 1500, db.log
    ex = Executor(db)

    r = ex.run("GET 2600")
    assert r.rows[0]["object_id"] == 2600 and r.stats["index_probes"] >= 1

    q = parse("FIND IMAGE WHERE camera = 'drone'")
    assert sorted(x["object_id"] for x in ex.run("FIND IMAGE WHERE camera = 'drone'").rows) == \
        brute(db, "image", q.predicates)

    r = ex.run("FIND IMAGE SIMILAR TO ID 0 LIMIT 5")
    assert r.plan.strategy == "ANN" and r.rows[0]["object_id"] == 0

    qv = db.spaces["image"].matrix[0]
    for hint in ("FILTER_FIRST", "VECTOR_FIRST, EXACT"):
        r = ex.run(f"FIND IMAGE WHERE camera = 'drone' SIMILAR TO ID 0 LIMIT 10 USING {hint}")
        assert [x["object_id"] for x in r.rows] == exact_topk(db, "image", qv, 10, q.predicates)

    r = ex.run("FIND SEGMENT WHERE device = 'phone' SIMILAR TO 'dog barking' LIMIT 3")
    assert len(r.rows) == 3 and all("start_sec" in x for x in r.rows)
    r = ex.run("FIND OBJECT SIMILAR TO 'dog' LIMIT 4")
    assert len(r.rows) == 4

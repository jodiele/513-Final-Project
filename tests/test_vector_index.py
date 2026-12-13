"""Tests for vector_index.py on random vectors (no dataset needed)."""
import os
import sys

import numpy as np
import pytest

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from vector_index import (ExactIndex, HNSWIndex, IVFIndex, load_index, make_index,  # noqa: E402
                          recall_at_k)

try:
    import hnswlib  # noqa: F401
    HAS_HNSW = True
except ImportError:
    HAS_HNSW = False
needs_hnsw = pytest.mark.skipif(not HAS_HNSW, reason="hnswlib not installed")

N, D, K = 3000, 64, 10


def unit(x):
    return (x / np.linalg.norm(x, axis=-1, keepdims=True)).astype(np.float32)


@pytest.fixture(scope="module")
def data():
    rng = np.random.default_rng(42)
    # clustered data looks more like real embeddings than uniform noise
    centers = rng.normal(size=(30, D))
    X = unit(centers[rng.integers(0, 30, N)] + 0.4 * rng.normal(size=(N, D)))
    Q = unit(centers[rng.integers(0, 30, 50)] + 0.4 * rng.normal(size=(50, D)))
    return X, Q


@pytest.fixture(scope="module")
def exact(data):
    return ExactIndex(data[0])


def brute(X, q, k, rows=None):
    rows = np.arange(len(X)) if rows is None else np.asarray(rows)
    s = X[rows] @ q
    return rows[np.argsort(-s)[:k]]


# ---------------- recall helper
def test_recall_at_k():
    assert recall_at_k([1, 2, 3], [1, 2, 3]) == 1.0
    assert recall_at_k([1, 9, 8], [1, 2, 3]) == pytest.approx(1 / 3)
    assert recall_at_k([[1, 2], [3, 4]], [[1, 2], [3, 5]]) == pytest.approx(0.75)


# ---------------- exact
def test_exact_matches_bruteforce(data, exact):
    X, Q = data
    for q in Q[:10]:
        rows, scores, examined = exact.search(q, K)
        assert list(rows) == list(brute(X, q, K))
        assert examined == N
        assert np.all(np.diff(scores) <= 1e-6)  # best first
        assert np.allclose(scores, X[rows] @ q, atol=1e-5)


def test_exact_query_is_normalised(data, exact):
    X, Q = data
    a = exact.search(Q[0], K)[0]
    b = exact.search(Q[0] * 7.5, K)[0]
    assert list(a) == list(b)


def test_exact_candidate_rows(data, exact):
    X, Q = data
    cand = np.arange(0, N, 7)
    rows, _, examined = exact.search(Q[0], K, candidate_rows=cand)
    assert examined == len(cand)
    assert set(rows) <= set(cand)
    assert list(rows) == list(brute(X, Q[0], K, cand))


def test_exact_k_larger_than_candidates(exact, data):
    rows, scores, _ = exact.search(data[1][0], 50, candidate_rows=[1, 2, 3])
    assert sorted(rows) == [1, 2, 3]


def test_exact_self_is_top1(data, exact):
    X, _ = data
    rows, scores, _ = exact.search(X[123], 1)
    assert rows[0] == 123 and scores[0] == pytest.approx(1.0, abs=1e-5)


def test_exact_delete(data):
    X, _ = data
    idx = ExactIndex(X)
    idx.mark_deleted(123)
    rows, _, _ = idx.search(X[123], 5)
    assert 123 not in rows and len(rows) == 5


def test_dimension_mismatch(exact):
    with pytest.raises(ValueError):
        exact.search(np.ones(D + 1), K)


def test_exact_save_load(tmp_path, data, exact):
    exact.save(tmp_path / "ex")
    idx = load_index(tmp_path / "ex")
    assert isinstance(idx, ExactIndex)
    assert list(idx.search(data[1][0], K)[0]) == list(exact.search(data[1][0], K)[0])


# ---------------- HNSW
@pytest.fixture(scope="module")
def hnsw(data):
    return HNSWIndex(M=16, ef_construction=200, ef_search=64).build(data[0])


def mean_recall(index, exact, Q, **kw):
    return np.mean([recall_at_k(index.search(q, K, **kw)[0], exact.search(q, K)[0]) for q in Q])


@needs_hnsw
def test_hnsw_recall(data, exact, hnsw):
    assert mean_recall(hnsw, exact, data[1]) >= 0.9


@needs_hnsw
def test_hnsw_scores_and_examined(data, hnsw):
    X, Q = data
    rows, scores, examined = hnsw.search(Q[0], K)
    assert np.allclose(scores, X[rows] @ Q[0], atol=1e-4)
    assert 0 < examined < N  # ANN looks at far fewer vectors than a scan


@needs_hnsw
def test_hnsw_ef_tradeoff(data, exact):
    X, Q = data
    idx = HNSWIndex(M=4, ef_construction=20, ef_search=10).build(X)
    low = mean_recall(idx, exact, Q)
    low_visits = np.mean([idx.search(q, K)[2] for q in Q])
    idx.set_ef(200)
    high = mean_recall(idx, exact, Q)
    high_visits = np.mean([idx.search(q, K)[2] for q in Q])
    assert high >= low and high_visits > low_visits


@needs_hnsw
def test_hnsw_filtered(data, hnsw):
    X, Q = data
    cand = np.arange(0, N, 2)  # large set: in-graph filtering
    rows, _, _ = hnsw.search(Q[0], K, candidate_rows=cand)
    assert not hnsw.last_fallback
    assert set(rows) <= set(cand) and len(rows) == K


@needs_hnsw
def test_hnsw_small_filter_falls_back_to_exact(data, hnsw):
    X, Q = data
    cand = np.arange(0, N, 50)
    rows, _, examined = hnsw.search(Q[0], K, candidate_rows=cand)
    assert hnsw.last_fallback
    assert list(rows) == list(brute(X, Q[0], K, cand)) and examined == len(cand)


@needs_hnsw
def test_hnsw_delete_and_save_load(tmp_path, data):
    X, Q = data
    idx = HNSWIndex(ef_search=50).build(X)
    idx.mark_deleted(7)
    assert 7 not in idx.search(X[7], 5)[0]
    idx.save(tmp_path / "h")
    idx2 = load_index(tmp_path / "h")
    assert isinstance(idx2, HNSWIndex)
    assert list(idx2.search(Q[0], K)[0]) == list(idx.search(Q[0], K)[0])
    assert idx2.size_bytes > X.nbytes


# ---------------- IVF
@pytest.fixture(scope="module")
def ivf(data):
    return IVFIndex(nlist=50, nprobe=8).build(data[0])


def test_ivf_lists_partition_rows(ivf):
    assert ivf.list_sizes().sum() == N
    assert sorted(ivf.list_order) == list(range(N))


def test_ivf_recall_and_examined(data, exact, ivf):
    X, Q = data
    assert mean_recall(ivf, exact, Q) >= 0.8
    assert ivf.search(Q[0], K)[2] < N


def test_ivf_nprobe_all_is_exact(data, exact, ivf):
    X, Q = data
    for q in Q[:5]:
        rows, _, examined = ivf.search(q, K, nprobe=ivf.nlist)
        assert list(rows) == list(exact.search(q, K)[0]) and examined == N


def test_ivf_more_probes_more_recall(data, exact, ivf):
    Q = data[1]
    r1 = np.mean([recall_at_k(ivf.search(q, K, nprobe=1)[0], exact.search(q, K)[0]) for q in Q])
    r16 = np.mean([recall_at_k(ivf.search(q, K, nprobe=16)[0], exact.search(q, K)[0]) for q in Q])
    assert r16 >= r1


def test_ivf_candidates_delete_save_load(tmp_path, data):
    X, Q = data
    idx = IVFIndex(nlist=30, nprobe=30).build(X)
    cand = np.arange(0, N, 3)
    rows, _, _ = idx.search(Q[0], K, candidate_rows=cand)
    assert set(rows) <= set(cand)
    idx.mark_deleted(int(rows[0]))
    assert rows[0] not in idx.search(Q[0], K)[0]
    idx.save(tmp_path / "i")
    idx2 = load_index(tmp_path / "i")
    assert list(idx2.search(Q[1], K)[0]) == list(idx.search(Q[1], K)[0])
    assert idx2.overhead_bytes < X.nbytes


def test_make_index():
    assert isinstance(make_index("ivf", nlist=4), IVFIndex)
    with pytest.raises(ValueError):
        make_index("btree")


def test_unbuilt_index_raises():
    with pytest.raises(RuntimeError):
        ExactIndex().search(np.ones(4), 1)

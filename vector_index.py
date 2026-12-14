"""Vector indexes for similarity search: exact top-k, HNSW and IVF.

All three classes share one API so the planner can swap them freely:

    idx.build(matrix)                     # (n, d) float32 embedding matrix
    rows, scores, examined = idx.search(q, k, candidate_rows=None)
    idx.build_time, idx.size_bytes
    idx.save(dir) / Cls.load(dir)
    idx.mark_deleted(row)                 # mirrors catalog tombstones

"rows" are embedding rows (MediaObject.embedding_row), best first. "scores"
are similarities, higher is better. "examined" is how many vectors the search
actually compared against the query, which is the number the benchmarks report
as candidates examined.

Design choices and the alternatives we rejected:

1. Similarity = inner product on L2-normalised vectors, which equals cosine
   similarity. The embedding scripts already normalise, so we store vectors as
   is and only normalise the query (metric="cosine", the default). The
   alternative was Euclidean distance; on unit vectors it gives the same
   ranking (|a-b|^2 = 2 - 2 a.b), so inner product is the cheaper choice.

2. ExactIndex is brute force: one matrix-vector product, then
   np.argpartition to get the top k in O(n) instead of a full O(n log n) sort,
   then a sort of only those k. It is the ground truth for Recall@k. The
   alternative, a tree such as a KD tree, does not beat brute force at 512
   dimensions (curse of dimensionality), so we did not build one.
   candidate_rows restricts scoring to a subset, which is what the
   filter-first hybrid plan uses: examined == len(candidate_rows).

3. HNSWIndex wraps hnswlib (the spec allows a library for ANN). Parameters:
   M (graph degree: more memory and build time, better recall),
   ef_construction (build-time beam width), ef_search (query-time beam width,
   the main recall vs latency knob). hnswlib does not report how many
   distance computations a search did, so when count_visits is on we pass a
   filter callback and count how many base-layer nodes the search admitted to
   its candidate list. That is a lower bound on distance computations, but it
   is the same definition for every query, so it is fair to compare across
   ef_search values. The callback costs Python overhead per node, so turn
   count_visits off when you only measure latency.
   With candidate_rows the same callback rejects rows outside the set
   (in-graph filtering). If the set is small, graph search can fail to find
   k allowed nodes, so below small_filter_threshold rows, or if hnswlib gives
   up, we fall back to exact search over the candidates. That fallback is the
   classic rule "a selective filter makes brute force over the survivors
   cheaper than ANN".

4. IVFIndex (inverted file, IVF-Flat) is written by hand in NumPy instead of
   using faiss, so there is no extra native dependency and every step can be
   explained. Build: spherical k-means into nlist centroids, then each vector
   goes into the inverted list of its nearest centroid. The lists are stored
   CSR style (one permutation array plus offsets) rather than nlist separate
   Python lists, so memory is two int arrays. Search: score the query against
   the centroids, open the nprobe best lists and score only their vectors.
   Tradeoff against HNSW: IVF builds faster and uses less extra memory, but
   needs more vectors scored for the same recall, and a centroid count chosen
   for one dataset size must be retrained if the data grows a lot.

5. Deletes are tombstones, like the catalog: a deleted row is skipped by
   every index and never renumbered. Rebuilding is how space is reclaimed.

6. size_bytes counts the vectors plus the index structure, so the three
   indexes are compared on total memory. overhead_bytes is the structure alone.
"""
from __future__ import annotations

import json
import time
from pathlib import Path
from typing import Iterable, Optional, Sequence

import numpy as np

try:  # HNSW is optional so the exact path works without native packages
    import hnswlib
except ImportError:  # pragma: no cover
    hnswlib = None

SearchResult = tuple[np.ndarray, np.ndarray, int]


# ---------------------------------------------------------------- helpers
def _as_matrix(matrix: np.ndarray) -> np.ndarray:
    m = np.ascontiguousarray(matrix, dtype=np.float32)
    if m.ndim != 2:
        raise ValueError(f"expected a 2-D (n, d) matrix, got shape {m.shape}")
    return m


def _normalise_rows(m: np.ndarray) -> np.ndarray:
    norms = np.linalg.norm(m, axis=1, keepdims=True)
    norms[norms == 0] = 1.0
    return (m / norms).astype(np.float32)


def _prep_query(q: np.ndarray, dim: int, metric: str) -> np.ndarray:
    q = np.asarray(q, dtype=np.float32).reshape(-1)
    if q.shape[0] != dim:
        raise ValueError(f"query has dimension {q.shape[0]}, index has {dim}")
    if metric == "cosine":
        n = float(np.linalg.norm(q))
        if n > 0:
            q = q / n
    return q


def _top_k(scores: np.ndarray, k: int) -> np.ndarray:
    """Positions of the k largest scores, best first, in O(n + k log k)."""
    k = min(k, scores.shape[0])
    if k <= 0:
        return np.empty(0, dtype=np.int64)
    if k < scores.shape[0]:
        part = np.argpartition(-scores, k - 1)[:k]
    else:
        part = np.arange(scores.shape[0])
    return part[np.argsort(-scores[part], kind="stable")]


def _rows_array(candidate_rows: Optional[Iterable[int]]) -> Optional[np.ndarray]:
    if candidate_rows is None:
        return None
    rows = np.fromiter(candidate_rows, dtype=np.int64) if not isinstance(
        candidate_rows, np.ndarray) else candidate_rows.astype(np.int64, copy=False)
    return np.unique(rows)


def recall_at_k(approx_rows: Sequence, exact_rows: Sequence, k: Optional[int] = None) -> float:
    """Recall@k = |approx top k  intersect  exact top k| / k.

    Accepts one query (1-D sequences) or a batch (lists of sequences), in
    which case the mean recall over queries is returned.
    """
    if len(exact_rows) and np.ndim(exact_rows[0]) == 1:
        vals = [recall_at_k(a, e, k) for a, e in zip(approx_rows, exact_rows)]
        return float(np.mean(vals)) if vals else 0.0
    k = k if k is not None else len(exact_rows)
    if k == 0:
        return 1.0
    truth = set(int(r) for r in list(exact_rows)[:k])
    got = set(int(r) for r in list(approx_rows)[:k])
    return len(truth & got) / k


# ---------------------------------------------------------------- base
class VectorIndex:
    kind = "base"

    def __init__(self, metric: str = "cosine") -> None:
        if metric not in ("cosine", "ip"):
            raise ValueError("metric must be 'cosine' or 'ip'")
        self.metric = metric
        self.matrix: Optional[np.ndarray] = None
        self.deleted: Optional[np.ndarray] = None  # bool mask over rows
        self.build_time = 0.0

    # subclasses fill these in
    def build(self, matrix: np.ndarray) -> "VectorIndex":
        raise NotImplementedError

    def search(self, q, k: int, candidate_rows=None) -> SearchResult:
        raise NotImplementedError

    @property
    def overhead_bytes(self) -> int:
        return 0

    @property
    def size_bytes(self) -> int:
        vec = self.matrix.nbytes if self.matrix is not None else 0
        return vec + self.overhead_bytes

    @property
    def num_vectors(self) -> int:
        return 0 if self.matrix is None else self.matrix.shape[0]

    @property
    def dim(self) -> int:
        return 0 if self.matrix is None else self.matrix.shape[1]

    def mark_deleted(self, row: int) -> None:
        self._require_built()
        self.deleted[row] = True

    def _require_built(self) -> None:
        if self.matrix is None:
            raise RuntimeError(f"{type(self).__name__} is not built; call build() first")

    def _set_matrix(self, matrix: np.ndarray) -> None:
        m = _as_matrix(matrix)
        self.matrix = _normalise_rows(m) if self.metric == "cosine" else m
        self.deleted = np.zeros(m.shape[0], dtype=bool)

    def _exact_over(self, q: np.ndarray, k: int, rows: Optional[np.ndarray]) -> SearchResult:
        """Brute force over all rows, or only over `rows`. Skips tombstones."""
        if rows is None:
            scores = self.matrix @ q
            if self.deleted.any():
                scores = scores.copy()
                scores[self.deleted] = -np.inf
                live = int((~self.deleted).sum())
            else:
                live = scores.shape[0]
            order = _top_k(scores, min(k, live))
            return order.astype(np.int64), scores[order], int(scores.shape[0])
        rows = rows[(rows >= 0) & (rows < self.num_vectors)]
        rows = rows[~self.deleted[rows]]
        scores = self.matrix[rows] @ q
        order = _top_k(scores, k)
        return rows[order], scores[order], int(rows.shape[0])

    # persistence shared by all kinds
    def _save_common(self, directory: Path, extra: dict) -> None:
        directory.mkdir(parents=True, exist_ok=True)
        np.save(directory / "vectors.npy", self.matrix)
        np.save(directory / "deleted.npy", self.deleted)
        meta = {"kind": self.kind, "metric": self.metric, "build_time": self.build_time, **extra}
        (directory / "meta.json").write_text(json.dumps(meta, indent=2))

    @staticmethod
    def _load_common(directory: Path) -> tuple[dict, np.ndarray, np.ndarray]:
        meta = json.loads((directory / "meta.json").read_text())
        return meta, np.load(directory / "vectors.npy"), np.load(directory / "deleted.npy")


# ---------------------------------------------------------------- exact
class ExactIndex(VectorIndex):
    """Brute-force top-k. Ground truth for recall, and the filter-first scorer."""

    kind = "exact"

    def __init__(self, matrix: Optional[np.ndarray] = None, metric: str = "cosine") -> None:
        super().__init__(metric)
        if matrix is not None:
            self.build(matrix)

    def build(self, matrix: np.ndarray) -> "ExactIndex":
        t0 = time.perf_counter()
        self._set_matrix(matrix)
        self.build_time = time.perf_counter() - t0
        return self

    def search(self, q, k: int, candidate_rows=None) -> SearchResult:
        self._require_built()
        q = _prep_query(q, self.dim, self.metric)
        return self._exact_over(q, k, _rows_array(candidate_rows))

    def save(self, directory) -> None:
        self._save_common(Path(directory), {})

    @classmethod
    def load(cls, directory) -> "ExactIndex":
        meta, vecs, deleted = cls._load_common(Path(directory))
        idx = cls(metric=meta["metric"])
        idx.matrix, idx.deleted, idx.build_time = vecs, deleted, meta["build_time"]
        return idx


# ---------------------------------------------------------------- HNSW
class HNSWIndex(VectorIndex):
    """Approximate search with a hierarchical navigable small world graph (hnswlib)."""

    kind = "hnsw"

    def __init__(self, M: int = 16, ef_construction: int = 200, ef_search: int = 64,
                 metric: str = "cosine", seed: int = 0, num_threads: int = 1,
                 count_visits: bool = True, small_filter_threshold: int = 1000) -> None:
        if hnswlib is None:
            raise ImportError("HNSWIndex needs hnswlib: pip install hnswlib")
        super().__init__(metric)
        self.M = M
        self.ef_construction = ef_construction
        self.ef_search = ef_search
        self.seed = seed
        self.num_threads = num_threads
        self.count_visits = count_visits
        self.small_filter_threshold = small_filter_threshold
        self._graph = None
        self.last_fallback = False  # True if the last search fell back to exact

    def build(self, matrix: np.ndarray) -> "HNSWIndex":
        t0 = time.perf_counter()
        self._set_matrix(matrix)
        n, d = self.matrix.shape
        g = hnswlib.Index(space="ip", dim=d)
        g.init_index(max_elements=max(n, 1), M=self.M,
                     ef_construction=self.ef_construction, random_seed=self.seed)
        g.set_num_threads(self.num_threads)
        if n:
            g.add_items(self.matrix, np.arange(n))
        g.set_ef(self.ef_search)
        self._graph = g
        self.build_time = time.perf_counter() - t0
        return self

    def set_ef(self, ef_search: int) -> None:
        self.ef_search = ef_search
        if self._graph is not None:
            self._graph.set_ef(ef_search)

    def mark_deleted(self, row: int) -> None:
        super().mark_deleted(row)
        self._graph.mark_deleted(int(row))

    def search(self, q, k: int, candidate_rows=None) -> SearchResult:
        self._require_built()
        self.last_fallback = False
        q = _prep_query(q, self.dim, self.metric)
        rows = _rows_array(candidate_rows)
        live = int((~self.deleted).sum())
        k_eff = min(k, live if rows is None else rows.shape[0])
        if k_eff <= 0:
            return np.empty(0, np.int64), np.empty(0, np.float32), 0

        if rows is not None and rows.shape[0] <= self.small_filter_threshold:
            self.last_fallback = True
            return self._exact_over(q, k, rows)

        allowed = None
        if rows is not None:
            allowed = np.zeros(self.num_vectors, dtype=bool)
            allowed[rows[(rows >= 0) & (rows < self.num_vectors)]] = True

        visited = [0]
        flt = None
        if self.count_visits or allowed is not None:
            def flt(label: int) -> bool:
                visited[0] += 1
                return True if allowed is None else bool(allowed[label])

        # ef must be at least k or hnswlib cannot return k results
        if self.ef_search < k_eff:
            self._graph.set_ef(k_eff)
        try:
            labels, dists = self._graph.knn_query(q, k=k_eff, num_threads=1, filter=flt)
        except RuntimeError:
            # graph search could not find k allowed nodes: exact over candidates
            self.last_fallback = True
            res = self._exact_over(q, k, rows)
            return res[0], res[1], res[2] + visited[0]
        finally:
            self._graph.set_ef(self.ef_search)
        examined = visited[0] if flt is not None else -1  # -1 means "not measured"
        # hnswlib's ip distance is 1 - dot, so similarity = 1 - distance
        return labels[0].astype(np.int64), (1.0 - dists[0]).astype(np.float32), examined

    @property
    def overhead_bytes(self) -> int:
        if self._graph is None:
            return 0
        # index_file_size() includes the vectors hnswlib copies in; subtract them
        return max(int(self._graph.index_file_size()) - self.matrix.nbytes, 0)

    def save(self, directory) -> None:
        directory = Path(directory)
        self._save_common(directory, {
            "M": self.M, "ef_construction": self.ef_construction, "ef_search": self.ef_search,
            "seed": self.seed, "small_filter_threshold": self.small_filter_threshold})
        self._graph.save_index(str(directory / "hnsw.bin"))

    @classmethod
    def load(cls, directory) -> "HNSWIndex":
        directory = Path(directory)
        meta, vecs, deleted = cls._load_common(directory)
        idx = cls(M=meta["M"], ef_construction=meta["ef_construction"],
                  ef_search=meta["ef_search"], metric=meta["metric"], seed=meta["seed"],
                  small_filter_threshold=meta["small_filter_threshold"])
        idx.matrix, idx.deleted, idx.build_time = vecs, deleted, meta["build_time"]
        g = hnswlib.Index(space="ip", dim=vecs.shape[1])
        g.load_index(str(directory / "hnsw.bin"), max_elements=max(vecs.shape[0], 1))
        g.set_ef(idx.ef_search)
        idx._graph = g
        return idx


# ---------------------------------------------------------------- IVF
class IVFIndex(VectorIndex):
    """Inverted file index (IVF-Flat) built with our own spherical k-means."""

    kind = "ivf"

    def __init__(self, nlist: Optional[int] = None, nprobe: int = 8, metric: str = "cosine",
                 kmeans_iters: int = 20, train_sample: int = 50_000, seed: int = 0) -> None:
        super().__init__(metric)
        self.nlist = nlist          # None -> about sqrt(n), the usual rule of thumb
        self.nprobe = nprobe
        self.kmeans_iters = kmeans_iters
        self.train_sample = train_sample
        self.seed = seed
        self.centroids: Optional[np.ndarray] = None
        self.list_order: Optional[np.ndarray] = None    # rows grouped by list
        self.list_offsets: Optional[np.ndarray] = None  # list i = order[off[i]:off[i+1]]

    def _kmeans(self, data: np.ndarray, nlist: int, rng: np.random.Generator) -> np.ndarray:
        cent = data[rng.choice(data.shape[0], nlist, replace=False)].copy()
        for _ in range(self.kmeans_iters):
            assign = np.argmax(data @ cent.T, axis=1)
            new = np.zeros_like(cent)
            np.add.at(new, assign, data)
            counts = np.bincount(assign, minlength=nlist)
            empty = counts == 0
            if empty.any():  # reseed empty clusters with random points
                new[empty] = data[rng.choice(data.shape[0], int(empty.sum()), replace=False)]
            cent = _normalise_rows(new)
        return cent

    def build(self, matrix: np.ndarray) -> "IVFIndex":
        t0 = time.perf_counter()
        self._set_matrix(matrix)
        n = self.matrix.shape[0]
        if n == 0:
            raise ValueError("cannot build IVF on an empty matrix")
        nlist = self.nlist or max(1, int(round(np.sqrt(n))))
        nlist = min(nlist, n)
        self.nlist = nlist
        rng = np.random.default_rng(self.seed)
        train = self.matrix
        if n > self.train_sample:
            train = self.matrix[rng.choice(n, self.train_sample, replace=False)]
        self.centroids = self._kmeans(_normalise_rows(train), nlist, rng)
        # assign every vector in blocks so a 100k x nlist score matrix never exists at once
        assign = np.empty(n, dtype=np.int64)
        for s in range(0, n, 8192):
            assign[s:s + 8192] = np.argmax(self.matrix[s:s + 8192] @ self.centroids.T, axis=1)
        self.list_order = np.argsort(assign, kind="stable").astype(np.int64)
        counts = np.bincount(assign, minlength=nlist)
        self.list_offsets = np.concatenate([[0], np.cumsum(counts)]).astype(np.int64)
        self.build_time = time.perf_counter() - t0
        return self

    def list_sizes(self) -> np.ndarray:
        return np.diff(self.list_offsets)

    def search(self, q, k: int, candidate_rows=None, nprobe: Optional[int] = None) -> SearchResult:
        self._require_built()
        q = _prep_query(q, self.dim, self.metric)
        nprobe = min(nprobe or self.nprobe, self.nlist)
        cent_scores = self.centroids @ q
        probe = _top_k(cent_scores, nprobe)
        rows = np.concatenate([self.list_order[self.list_offsets[c]:self.list_offsets[c + 1]]
                               for c in probe])
        cand = _rows_array(candidate_rows)
        if cand is not None:
            rows = rows[np.isin(rows, cand, assume_unique=False)]
        rows = rows[~self.deleted[rows]]
        scores = self.matrix[rows] @ q
        order = _top_k(scores, k)
        return rows[order], scores[order], int(rows.shape[0])

    @property
    def overhead_bytes(self) -> int:
        if self.centroids is None:
            return 0
        return self.centroids.nbytes + self.list_order.nbytes + self.list_offsets.nbytes

    def save(self, directory) -> None:
        directory = Path(directory)
        self._save_common(directory, {"nlist": self.nlist, "nprobe": self.nprobe,
                                      "kmeans_iters": self.kmeans_iters, "seed": self.seed})
        np.savez(directory / "ivf.npz", centroids=self.centroids,
                 order=self.list_order, offsets=self.list_offsets)

    @classmethod
    def load(cls, directory) -> "IVFIndex":
        directory = Path(directory)
        meta, vecs, deleted = cls._load_common(directory)
        idx = cls(nlist=meta["nlist"], nprobe=meta["nprobe"], metric=meta["metric"],
                  kmeans_iters=meta["kmeans_iters"], seed=meta["seed"])
        idx.matrix, idx.deleted, idx.build_time = vecs, deleted, meta["build_time"]
        z = np.load(directory / "ivf.npz")
        idx.centroids, idx.list_order, idx.list_offsets = z["centroids"], z["order"], z["offsets"]
        return idx


# ---------------------------------------------------------------- factory
INDEX_KINDS = {"exact": ExactIndex, "hnsw": HNSWIndex, "ivf": IVFIndex}


def make_index(kind: str, **params) -> VectorIndex:
    """make_index('hnsw', M=16, ef_search=64) etc. Used by the planner and benchmarks."""
    try:
        return INDEX_KINDS[kind](**params)
    except KeyError:
        raise ValueError(f"unknown index kind {kind!r}; choose from {list(INDEX_KINDS)}")


def load_index(directory) -> VectorIndex:
    """Load any saved index; the kind is read from meta.json."""
    kind = json.loads((Path(directory) / "meta.json").read_text())["kind"]
    return INDEX_KINDS[kind].load(directory)

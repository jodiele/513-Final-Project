"""Benchmarks for the multimodal database.

Runs the workloads below over the real catalog (data/) and the synthetic
100k scale-up (data/synthetic/) and writes:
    results/*.csv        one file per workload, one row per configuration
    results/*.png        charts
    results/summary.md   all tables in markdown

Workloads
    W1  GET by id: hash index vs full scan
    W2  metadata filter: camera = 'drone' AND timestamp >= '2026-01-01'
        (selective) and camera = 'phone' (not selective), index vs scan
    W3  exact top-10 image similarity
    W4  HNSW top-10 at several ef_search values and two M values:
        latency, Recall@10 against exact, build time, index size
    W5  hybrid WHERE + SIMILAR TO, filter-first vs vector-first, for a
        selective (drone, ~5%) and an unselective (phone, ~40%) predicate
    Scaling      exact vs HNSW latency at 10k, 25k, 50k, 100k vectors
    Granularity  audio whole-clip index vs 1 s segment index
    Storage, memory, and hardware/software info

W1, W2 and W5 go through the query engine (parser, planner, executor) with
USING hints to force each plan, so their latency is end-to-end query time.
W3, W4, scaling and granularity call the vector indexes directly, so they
measure search alone. Similarity queries use stored vectors (query by
example) so model inference is not part of the measured time.

Usage (from the repo root, after load_data.py, embed.py, synthesize.py):
    python bench/run_benchmarks.py
    python bench/run_benchmarks.py --queries 50 --data-root /path/to/repo
"""
from __future__ import annotations

import argparse
import csv
import json
import os
import platform
import random
import resource
import subprocess
import sys
import time
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from query import Database, Executor          # noqa: E402
from vector_index import ExactIndex, HNSWIndex, recall_at_k  # noqa: E402

K = 10
SEED = 513


# ---------------------------------------------------------------- helpers
def pct(xs, p):
    return float(np.percentile(np.asarray(xs, dtype=float), p)) if len(xs) else float("nan")


def summarise(lat_ms, **extra):
    row = {"p50_ms": round(pct(lat_ms, 50), 4), "p95_ms": round(pct(lat_ms, 95), 4),
           "mean_ms": round(float(np.mean(lat_ms)), 4), "n": len(lat_ms)}
    row.update(extra)
    return row


def write_csv(path: Path, rows: list[dict]) -> None:
    keys: list[str] = []
    for r in rows:
        for k in r:
            if k not in keys:
                keys.append(k)
    with open(path, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=keys)
        w.writeheader()
        w.writerows(rows)


def md_table(rows: list[dict]) -> str:
    if not rows:
        return "_no rows_\n"
    keys: list[str] = []
    for r in rows:
        for k in r:
            if k not in keys:
                keys.append(k)

    def fmt(v):
        if isinstance(v, float):
            if v.is_integer():
                return f"{int(v):,}"
            return f"{v:,.4g}" if abs(v) < 10 else f"{v:,.1f}"
        if isinstance(v, int):
            return f"{v:,}"
        return str(v)
    out = ["| " + " | ".join(keys) + " |", "|" + "|".join("---" for _ in keys) + "|"]
    for r in rows:
        out.append("| " + " | ".join(fmt(r.get(k, "")) for k in keys) + " |")
    return "\n".join(out) + "\n"


def du(path: Path) -> int:
    if path.is_file():
        return path.stat().st_size
    return sum(p.stat().st_size for p in path.rglob("*") if p.is_file())


def mb(n_bytes: float) -> float:
    return round(n_bytes / 1e6, 2)


def peak_rss_mb() -> float:
    r = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
    return round(r / 1e6 if sys.platform == "darwin" else r / 1e3, 1)   # bytes on macOS, KiB on Linux


def run_engine(ex: Executor, queries: list[str]):
    """Run each query once to warm up, then once timed. Returns stats dicts and results."""
    for q in queries[: min(5, len(queries))]:
        ex.run(q)
    stats, results = [], []
    for q in queries:
        r = ex.run(q)
        stats.append(r.stats)
        results.append(r)
    return stats, results


def engine_row(name, plan, stats, **extra):
    lat = [s["latency_ms"] for s in stats]
    return summarise(lat, workload=name, plan=plan,
                     avg_records_examined=round(float(np.mean([s["records_examined"] for s in stats])), 1),
                     avg_candidates=round(float(np.mean([s["candidates_examined"] for s in stats])), 1),
                     avg_rows=round(float(np.mean([s["rows"] for s in stats])), 1), **extra)


def time_search(index, queries: np.ndarray, k: int = K):
    lat, rows = [], []
    for q in queries[:5]:
        index.search(q, k)
    for q in queries:
        t0 = time.perf_counter()
        r, _, _ = index.search(q, k)
        lat.append((time.perf_counter() - t0) * 1e3)
        rows.append(r)
    return lat, rows


def hnsw_candidates(index: HNSWIndex, queries: np.ndarray, k: int = K) -> float:
    """Distance computations per query, counted in a separate pass so the
    counting callback does not slow the timed pass."""
    index.count_visits = True
    seen = [index.search(q, k)[2] for q in queries]
    index.count_visits = False
    return round(float(np.mean(seen)), 1)


def mean_recall(approx, exact) -> float:
    return round(float(np.mean([recall_at_k(a, e, K) for a, e in zip(approx, exact)])), 4)


# ---------------------------------------------------------------- workloads
def w1_get(ex, db, nq, rng):
    ids = rng.sample([o.object_id for _, o in db.catalog.scan()], nq)
    out = []
    for plan, hint in (("hash index", ""), ("full scan", " USING SCAN")):
        stats, _ = run_engine(ex, [f"GET {i}{hint}" for i in ids])
        out.append(engine_row("W1 GET by id", plan, stats))
    return out


def w2_filter(ex, nq):
    out = []
    cases = [("drone AND ts>=2026-01-01",
              "FIND IMAGE WHERE camera = 'drone' AND timestamp >= '2026-01-01' LIMIT 100"),
             ("phone", "FIND IMAGE WHERE camera = 'phone' LIMIT 100")]
    for label, q in cases:
        for plan, hint in (("hash index", " USING INDEX"), ("full scan", " USING SCAN")):
            stats, _ = run_engine(ex, [q + hint] * nq)
            out.append(engine_row(f"W2 {label}", plan, stats))
    return out


def w3_w4(img: np.ndarray, qidx: np.ndarray):
    queries = img[qidx]
    exact = ExactIndex(img)
    lat, exact_rows = time_search(exact, queries)
    w3 = [summarise(lat, workload="W3 exact top-10", n_vectors=img.shape[0],
                    avg_candidates=img.shape[0], recall_at_10=1.0,
                    build_s=round(exact.build_time, 4), index_mb=mb(exact.size_bytes))]
    w4 = []
    for M in (16, 32):
        h = HNSWIndex(M=M, ef_construction=200, ef_search=64, count_visits=False).build(img)
        for ef in (16, 32, 64, 128, 256):
            h.set_ef(ef)
            lat, rows = time_search(h, queries)
            w4.append(summarise(lat, workload="W4 HNSW top-10", M=M, ef_search=ef,
                                recall_at_10=mean_recall(rows, exact_rows),
                                avg_candidates=hnsw_candidates(h, queries),
                                build_s=round(h.build_time, 3), index_mb=mb(h.size_bytes),
                                graph_overhead_mb=mb(h.overhead_bytes)))
    return w3, w4, exact_rows


def w5_hybrid(ex, db, nq, rng):
    out = []
    img_ids = [o.object_id for _, o in db.catalog.scan("image")]
    ids = rng.sample(img_ids, nq)
    for label, pred in (("drone (~5%)", "camera = 'drone'"), ("phone (~40%)", "camera = 'phone'")):
        qs = [f"FIND IMAGE WHERE {pred} SIMILAR TO ID {i} LIMIT {K}" for i in ids]
        ff_stats, ff_res = run_engine(ex, [q + " USING FILTER_FIRST" for q in qs])
        vf_stats, vf_res = run_engine(ex, [q + " USING VECTOR_FIRST" for q in qs])
        auto_stats, auto_res = run_engine(ex, qs)
        truth = [[r["object_id"] for r in res.rows] for res in ff_res]   # filter-first is exact

        def rec(results):
            return mean_recall([[r["object_id"] for r in res.rows] for res in results], truth)
        chosen = auto_res[0].plan.strategy if hasattr(auto_res[0].plan, "strategy") else ""
        out.append(engine_row(f"W5 {label}", "filter-first", ff_stats, recall_at_10=rec(ff_res)))
        out.append(engine_row(f"W5 {label}", "vector-first", vf_stats, recall_at_10=rec(vf_res)))
        out.append(engine_row(f"W5 {label}", f"planner choice: {chosen}", auto_stats,
                              recall_at_10=rec(auto_res)))
    return out


def scaling(synth_dir: Path, nq: int, rng_np):
    emb = synth_dir / "embeddings"
    pool = np.concatenate([np.load(emb / "image.npy"), np.load(emb / "audio.npy")]).astype(np.float32)
    pool = pool[rng_np.permutation(pool.shape[0])]
    out = []
    threads = os.cpu_count() or 1
    for n in (10_000, 25_000, 50_000, 100_000):
        n = min(n, pool.shape[0])
        m = pool[:n]
        q = m[rng_np.choice(n, nq, replace=False)]
        exact = ExactIndex(m)
        e_lat, e_rows = time_search(exact, q)
        h = HNSWIndex(M=16, ef_construction=200, ef_search=64, num_threads=threads,
                      count_visits=False).build(m)
        h_lat, h_rows = time_search(h, q)
        out.append({"n_vectors": n,
                    "exact_p50_ms": round(pct(e_lat, 50), 4), "exact_p95_ms": round(pct(e_lat, 95), 4),
                    "hnsw_p50_ms": round(pct(h_lat, 50), 4), "hnsw_p95_ms": round(pct(h_lat, 95), 4),
                    "speedup_p50": round(pct(e_lat, 50) / max(pct(h_lat, 50), 1e-9), 1),
                    "hnsw_recall_at_10": mean_recall(h_rows, e_rows),
                    "hnsw_candidates": hnsw_candidates(h, q),
                    "hnsw_build_s": round(h.build_time, 2), "hnsw_build_threads": threads,
                    "exact_mb": mb(exact.size_bytes), "hnsw_mb": mb(h.size_bytes)})
        print(f"  scaling {n:>7,}: exact p50 {out[-1]['exact_p50_ms']} ms, "
              f"hnsw p50 {out[-1]['hnsw_p50_ms']} ms, recall {out[-1]['hnsw_recall_at_10']}")
    return out


def granularity(emb_dir: Path, nq: int, rng_np):
    clips = np.load(emb_dir / "audio.npy").astype(np.float32)
    segs = np.load(emb_dir / "audio_segments.npy").astype(np.float32)
    q = clips[rng_np.choice(clips.shape[0], nq, replace=False)]
    out = []
    for name, m in (("whole clip (5 s)", clips), ("segment (1 s)", segs)):
        exact = ExactIndex(m)
        e_lat, e_rows = time_search(exact, q)
        h = HNSWIndex(M=16, ef_construction=200, ef_search=64, count_visits=False).build(m)
        h_lat, h_rows = time_search(h, q)
        out.append({"granularity": name, "n_vectors": m.shape[0],
                    "exact_p50_ms": round(pct(e_lat, 50), 4), "hnsw_p50_ms": round(pct(h_lat, 50), 4),
                    "hnsw_recall_at_10": mean_recall(h_rows, e_rows),
                    "hnsw_build_s": round(h.build_time, 3),
                    "vectors_mb": mb(m.nbytes), "hnsw_mb": mb(h.size_bytes)})
    return out


def storage(data_root: Path, db: Database):
    d = data_root / "data"
    rows = [{"item": "media: audio (ESC-50 wav)", "mb": mb(du(d / "audio"))},
            {"item": "media: images (CIFAR-10 png)", "mb": mb(du(d / "images"))},
            {"item": "catalog.json (7,000 records)", "mb": mb(du(d / "catalog.json"))},
            {"item": "embeddings (image, audio, segments)", "mb": mb(du(d / "embeddings"))},
            {"item": "synthetic 100k (catalog + embeddings)", "mb": mb(du(d / "synthetic"))}]
    for attr, idx in db.hash_indexes.items():
        rows.append({"item": f"hash index on {attr} (in memory)", "mb": mb(idx.size_bytes())})
    for name, sp in db.spaces.items():
        if sp.ann is not None:
            rows.append({"item": f"HNSW {name} graph overhead (in memory)", "mb": mb(sp.ann.overhead_bytes)})
    return rows


def env_info() -> list[dict]:
    import hnswlib
    cpu = platform.processor()
    if sys.platform == "darwin":
        try:
            cpu = subprocess.check_output(["sysctl", "-n", "machdep.cpu.brand_string"], text=True).strip()
            mem = int(subprocess.check_output(["sysctl", "-n", "hw.memsize"], text=True))
        except Exception:  # noqa: BLE001
            mem = 0
    else:
        mem = os.sysconf("SC_PAGE_SIZE") * os.sysconf("SC_PHYS_PAGES")
    return [{"key": "cpu", "value": cpu}, {"key": "cores", "value": str(os.cpu_count())},
            {"key": "memory_gb", "value": f"{mem / 2**30:.0f}"},
            {"key": "os", "value": platform.platform()},
            {"key": "python", "value": platform.python_version()},
            {"key": "numpy", "value": np.__version__},
            {"key": "hnswlib", "value": getattr(hnswlib, "__version__", "0.8.0")}]


# ---------------------------------------------------------------- charts
def charts(out: Path, w1, w2, w4, w3, w5, sc, gr):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    def bars(rows, fname, title):
        labels = [f"{r['workload'].split(' ', 1)[1]}\n{r['plan']}" for r in rows]
        fig, ax = plt.subplots(figsize=(max(6, 1.3 * len(rows)), 4))
        ax.bar(range(len(rows)), [r["p50_ms"] for r in rows], color="#4C78A8", label="p50")
        ax.scatter(range(len(rows)), [r["p95_ms"] for r in rows], color="#E45756", zorder=3, label="p95")
        ax.set_xticks(range(len(rows)), labels, fontsize=8)
        ax.set_ylabel("latency (ms)")
        ax.set_yscale("log")
        ax.set_title(title)
        ax.legend()
        fig.tight_layout()
        fig.savefig(out / fname, dpi=150)
        plt.close(fig)

    bars(w1 + w2, "w1_w2_metadata_latency.png", "W1/W2: hash index vs full scan")
    bars(w5, "w5_hybrid_latency.png", "W5: hybrid filter-first vs vector-first")

    fig, ax = plt.subplots(figsize=(6, 4))
    for M in sorted({r["M"] for r in w4}):
        rs = [r for r in w4 if r["M"] == M]
        ax.plot([r["p50_ms"] for r in rs], [r["recall_at_10"] for r in rs], "o-", label=f"HNSW M={M}")
        for r in rs:
            ax.annotate(f"ef={r['ef_search']}", (r["p50_ms"], r["recall_at_10"]), fontsize=7,
                        xytext=(3, -8), textcoords="offset points")
    ax.axvline(w3[0]["p50_ms"], color="gray", ls="--", label="exact (recall 1.0)")
    ax.set_xscale("log")
    ax.set_xlabel("p50 latency (ms)")
    ax.set_ylabel("Recall@10")
    ax.set_title("W3/W4: recall vs latency, 5,000 CLIP image vectors")
    ax.legend()
    fig.tight_layout()
    fig.savefig(out / "w4_recall_latency.png", dpi=150)
    plt.close(fig)

    fig, ax = plt.subplots(figsize=(6, 4))
    ns = [r["n_vectors"] for r in sc]
    ax.plot(ns, [r["exact_p50_ms"] for r in sc], "o-", label="exact p50")
    ax.plot(ns, [r["hnsw_p50_ms"] for r in sc], "o-", label="HNSW p50 (M=16, ef=64)")
    ax.set_xlabel("vectors")
    ax.set_ylabel("latency (ms)")
    ax.set_yscale("log")
    ax.set_title("Scaling: top-10 latency vs collection size")
    ax.legend()
    fig.tight_layout()
    fig.savefig(out / "scaling_latency.png", dpi=150)
    plt.close(fig)

    fig, ax = plt.subplots(figsize=(6, 4))
    x = np.arange(len(gr))
    ax.bar(x - 0.2, [r["exact_p50_ms"] for r in gr], 0.4, label="exact p50")
    ax.bar(x + 0.2, [r["hnsw_p50_ms"] for r in gr], 0.4, label="HNSW p50")
    ax.set_xticks(x, [f"{r['granularity']}\n{r['n_vectors']:,} vectors" for r in gr])
    ax.set_ylabel("latency (ms)")
    ax.set_title("Granularity: whole-clip vs 1 s segment index")
    ax.legend()
    fig.tight_layout()
    fig.savefig(out / "granularity.png", dpi=150)
    plt.close(fig)


# ---------------------------------------------------------------- main
def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--data-root", default=str(ROOT), help="repo root holding data/ (default: this repo)")
    ap.add_argument("--out", default=str(ROOT / "results"))
    ap.add_argument("--queries", type=int, default=100, help="queries per configuration")
    args = ap.parse_args()

    data_root = Path(args.data_root)
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    rng = random.Random(SEED)
    rng_np = np.random.default_rng(SEED)
    nq = args.queries
    t_all = time.perf_counter()

    print("opening database ...")
    t0 = time.perf_counter()
    db = Database.open(data_root, index_dir=str(out / "_unused_indexes"))
    open_s = time.perf_counter() - t0
    ex = Executor(db)
    rss_after_open = peak_rss_mb()

    print("W1 ..."); w1 = w1_get(ex, db, nq, rng)
    print("W2 ..."); w2 = w2_filter(ex, nq)
    print("W3/W4 ...")
    img = db.spaces["image"].matrix
    qidx = rng_np.choice(img.shape[0], nq, replace=False)
    w3, w4, _ = w3_w4(img, qidx)
    print("W5 ..."); w5 = w5_hybrid(ex, db, nq, rng)
    print("scaling ..."); sc = scaling(data_root / "data" / "synthetic", nq, rng_np)
    print("granularity ..."); gr = granularity(data_root / "data" / "embeddings", nq, rng_np)
    st = storage(data_root, db)
    mem = [{"item": "database open time (s), incl. HNSW builds", "value": round(open_s, 2)},
           {"item": "peak RSS after opening real database (MB)", "value": rss_after_open},
           {"item": "peak RSS at end of benchmark (MB)", "value": peak_rss_mb()}]
    env = env_info()

    tables = {"w1_get": w1, "w2_filter": w2, "w3_exact": w3, "w4_hnsw": w4, "w5_hybrid": w5,
              "scaling": sc, "granularity": gr, "storage": st, "memory": mem, "environment": env}
    for name, rows in tables.items():
        write_csv(out / f"{name}.csv", rows)
    charts(out, w1, w2, w4, w3, w5, sc, gr)

    titles = {"w1_get": "W1: GET by id (query engine, hash index vs full scan)",
              "w2_filter": "W2: metadata filter, LIMIT 100 (query engine)",
              "w3_exact": "W3: exact top-10 image similarity (5,000 CLIP vectors)",
              "w4_hnsw": "W4: HNSW top-10 image similarity, Recall@10 vs exact",
              "w5_hybrid": "W5: hybrid WHERE + SIMILAR TO, top-10 (query engine)",
              "scaling": "Scaling: exact vs HNSW on the synthetic set",
              "granularity": "Granularity: audio whole clip vs 1 s segments",
              "storage": "Storage", "memory": "Memory and load time",
              "environment": "Hardware and software"}
    md = ["# Benchmark results", "",
          f"Generated by `bench/run_benchmarks.py` with {nq} queries per configuration "
          f"(seed {SEED}), k = {K}. Latencies are per query, in milliseconds. "
          "W1, W2 and W5 are end-to-end query-engine times (parse, plan, execute); "
          "W3, W4, scaling and granularity time the vector index search alone. "
          "Similarity queries use stored vectors, so model inference is excluded. "
          "Scaling uses the synthetic set (noisy copies of real CLIP and CLAP vectors, "
          "image and audio pooled into one matrix).", ""]
    for name, rows in tables.items():
        md += [f"## {titles[name]}", "", md_table(rows)]
    md += ["## Charts", ""] + [f"![{p.stem}]({p.name})" for p in sorted(out.glob("*.png"))]
    (out / "summary.md").write_text("\n".join(md) + "\n")
    meta = {"queries": nq, "seed": SEED, "k": K, "total_s": round(time.perf_counter() - t_all, 1)}
    (out / "run.json").write_text(json.dumps(meta, indent=2) + "\n")
    print(f"done in {meta['total_s']} s -> {out}")


if __name__ == "__main__":
    main()

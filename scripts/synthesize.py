"""Scale the dataset up to about 100k records for benchmarks.

Reads the real catalog and embeddings (after scripts/load_data.py and
scripts/embed.py) and writes a separate database under data/synthetic/:
    catalog.json
    embeddings/image.npy, image_ids.npy, audio.npy, audio_ids.npy, manifest.json
The real catalog in data/ is never touched.

How a synthetic record is made
    1. Pick a real "parent" record uniformly at random, so the image/audio mix
       and the category mix match the real data.
    2. Copy the parent's dataset attributes (category, group, fold, esc10,
       duration, width, height). Redraw the attributes that load_data.py
       generates (timestamp, camera, device) from the same skewed
       distributions, so predicate selectivities stay the same at 100k
       (camera='drone' is still about 5% of images, and so on).
    3. Embedding = normalise(parent vector + Gaussian noise). The noise scale
       is chosen so the expected cosine to the parent is --cosine (default
       0.9). For a unit vector u and noise with per-dimension std s in d
       dimensions, cos(u, u + n) is about 1 / sqrt(1 + s^2 d), so
       s = sqrt((1 / c^2 - 1) / d).
    4. path and size point at the parent's media file. No media bytes are
       duplicated; the record is marked synthetic=True with parent_id.
The real records are copied in first, with their original ids, so ground truth
queries on real objects still work at 100k.

Design choices and tradeoffs
    * Noisy copies of real vectors vs. purely random vectors. Random Gaussian
      vectors in 512-d are almost orthogonal to each other and have no cluster
      structure, which makes ANN behave unrealistically (recall vs. ef curves
      look nothing like real data). Noisy copies keep the real category
      clusters and the real distance distribution. The cost is that each real
      vector gets a tight cloud of near duplicates around it; that makes the
      top few neighbours easy and is worth stating in the report.
    * Fitting a per-category Gaussian and sampling from it was the other
      option. It spreads points more evenly inside a category but needs a
      512x512 covariance per class (from only 200 to 500 samples each), and it
      loses the link to a concrete parent, which we use to explain results.
    * No synthetic audio segments: segments are a feature demo, while the
      scale-up exists for the five benchmark workloads on whole objects.

Usage (from the repo root):
    python scripts/synthesize.py                     # 100,000 records total
    python scripts/synthesize.py --total 20000 --cosine 0.85
"""
from __future__ import annotations

import argparse
import json
import random
import sys
import time
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "scripts"))

from catalog import Catalog                                  # noqa: E402
from embeddings import EmbeddingStore, l2_normalize          # noqa: E402
from load_data import CAMERAS, DEVICES, random_timestamp     # noqa: E402

COPIED_ATTRS = ("category", "group", "fold", "esc10", "duration", "width", "height")


def noise_std(cosine: float, dim: int) -> float:
    return float(np.sqrt((1.0 / cosine ** 2 - 1.0) / dim))


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--catalog", default=ROOT / "data/catalog.json", type=Path)
    ap.add_argument("--emb-dir", default=ROOT / "data/embeddings", type=Path)
    ap.add_argument("--out", default=ROOT / "data/synthetic", type=Path)
    ap.add_argument("--total", default=100_000, type=int, help="records in the output, real ones included")
    ap.add_argument("--cosine", default=0.9, type=float, help="expected cosine between a copy and its parent")
    ap.add_argument("--seed", default=513, type=int)
    args = ap.parse_args()

    t0 = time.time()
    real = Catalog.load(args.catalog)
    emb = EmbeddingStore(args.emb_dir)
    mats = {m: np.asarray(emb.matrix(m)) for m in ("image", "audio")}
    dim = next(iter(mats.values())).shape[1]

    parents = [o for _, o in real.scan() if o.embedding_row is not None]
    if not parents:
        sys.exit("no embedded records found; run scripts/embed.py first")
    if args.total < real.num_slots:
        sys.exit(f"--total must be at least the {real.num_slots} real records")

    rng = random.Random(args.seed)
    nrng = np.random.default_rng(args.seed)
    sigma = noise_std(args.cosine, dim)

    out_cat = Catalog()
    rows: dict[str, list[np.ndarray]] = {"image": [], "audio": []}
    ids: dict[str, list[int]] = {"image": [], "audio": []}

    # 1. Real records keep their ids (slots), so ground truth carries over.
    for o in real._heap:
        new = out_cat.add(o.media_type, o.path, o.size, o.timestamp, dict(o.metadata))
        new.deleted = o.deleted
        if o.embedding_row is not None:
            new.embedding_row = len(ids[o.media_type])
            rows[o.media_type].append(mats[o.media_type][o.embedding_row][None, :])
            ids[o.media_type].append(new.object_id)

    # 2. Synthetic records, generated in chunks so memory stays flat.
    n_new = args.total - out_cat.num_slots
    chunk = 10_000
    for start in range(0, n_new, chunk):
        size = min(chunk, n_new - start)
        picks = [parents[rng.randrange(len(parents))] for _ in range(size)]
        for mod in ("image", "audio"):
            sel = [p for p in picks if p.media_type == mod]
            if not sel:
                continue
            base = mats[mod][[p.embedding_row for p in sel]]
            vecs = l2_normalize(base + nrng.normal(0.0, sigma, base.shape).astype(np.float32))
            for p, v in zip(sel, vecs):
                md = {k: p.metadata[k] for k in COPIED_ATTRS if k in p.metadata}
                if mod == "image":
                    md["camera"] = rng.choice(CAMERAS)
                else:
                    md["device"] = rng.choice(DEVICES)
                md["synthetic"] = True
                md["parent_id"] = p.object_id
                new = out_cat.add(mod, p.path, p.size, random_timestamp(rng), md,
                                  embedding_row=len(ids[mod]))
                ids[mod].append(new.object_id)
            rows[mod].append(vecs)
        print(f"\r  generated {min(start + size, n_new)}/{n_new}", end="", flush=True)
    print()

    emb_out = args.out / "embeddings"
    emb_out.mkdir(parents=True, exist_ok=True)
    manifest = {"dim": dim, "normalized": True, "synthetic": True, "seed": args.seed,
                "target_cosine": args.cosine, "noise_std": sigma,
                "source_catalog": str(args.catalog), "total_records": out_cat.num_slots}
    for mod in ("image", "audio"):
        mat = np.concatenate(rows[mod]) if rows[mod] else np.zeros((0, dim), np.float32)
        np.save(emb_out / f"{mod}.npy", mat.astype(np.float32))
        np.save(emb_out / f"{mod}_ids.npy", np.array(ids[mod], dtype=np.int64))
        manifest[mod] = {"count": int(mat.shape[0])}
    (emb_out / "manifest.json").write_text(json.dumps(manifest, indent=2))
    out_cat.save(args.out / "catalog.json")

    # Sanity check: measured cosine between synthetic rows and their parents.
    check = []
    for mod in ("image", "audio"):
        m = np.concatenate(rows[mod]) if rows[mod] else None
        n_real = sum(1 for o in real._heap if o.media_type == mod and o.embedding_row is not None)
        for r in range(n_real, min(n_real + 500, len(ids[mod]))):
            p = out_cat._heap[ids[mod][r]].metadata["parent_id"]
            check.append(float(m[r] @ m[out_cat._heap[p].embedding_row]))
    if check:
        manifest["measured_mean_cosine"] = round(float(np.mean(check)), 4)
        (emb_out / "manifest.json").write_text(json.dumps(manifest, indent=2))

    print(json.dumps(manifest, indent=2))
    print(f"done in {time.time() - t0:.1f}s -> {args.out}")


if __name__ == "__main__":
    main()

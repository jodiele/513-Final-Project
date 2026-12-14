"""Compute embeddings for every catalog record and save them next to the catalog.

Writes to data/embeddings/:
    image.npy, image_ids.npy            CLIP vectors of all images (row -> object_id)
    audio.npy, audio_ids.npy            CLAP vectors of whole 5 s clips
    audio_segments.npy                  CLAP vectors of 1 s windows of each clip
    audio_segments_map.csv              row, object_id, start_sec, end_sec
    manifest.json                       models, dims, counts, timing
and sets embedding_row on each record in data/catalog.json.

Design choices
    * Whole clip AND segments. The clip vector answers "which recording sounds
      like X". Segment vectors answer "where in a recording does X happen" and
      are the segment granularity the spec asks for. Segments go in their own
      matrix with a row -> (object_id, start_sec) map instead of becoming
      catalog records, so the catalog stays one record per media object and
      segment hits can be grouped back to their parent clip.
    * 1 s windows with no overlap (5 per ESC-50 clip, 10,000 in total). Overlap
      (for example a 0.5 s hop) would localise events more precisely but
      doubles the rows and the embedding time. --hop changes it.
    * Media type order follows slot order, so embedding_row is monotonic in
      object_id and the run is deterministic.
    * Everything is computed in one batch job and written at the end with an
      atomic rename of the catalog. Incremental embedding on insert would be
      needed for a live system; for a fixed benchmark dataset a batch job is
      simpler and keeps the encoder out of the query path except for queries.

Usage (from the repo root, after scripts/load_data.py):
    python scripts/embed.py                         # images, clips, segments
    python scripts/embed.py --skip-segments
    python scripts/embed.py --limit 50              # quick check on a few records
    MMDB_EMBED_BACKEND=fake python scripts/embed.py # no models, for pipeline tests
"""
from __future__ import annotations

import argparse
import csv
import json
import os
import sys
import time
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from catalog import Catalog                       # noqa: E402
from storage import MediaStore                    # noqa: E402
import embeddings as E                            # noqa: E402


def batched(seq, n):
    for i in range(0, len(seq), n):
        yield i, seq[i:i + n]


def progress(label: str, done: int, total: int, t0: float) -> None:
    rate = done / max(time.time() - t0, 1e-9)
    eta = (total - done) / rate if rate else 0
    print(f"\r  {label}: {done}/{total}  {rate:6.1f}/s  eta {eta:5.0f}s", end="", flush=True)
    if done == total:
        print()


def save_npy(path: Path, arr: np.ndarray) -> None:
    tmp = path.with_suffix(".tmp.npy")
    np.save(tmp, arr)
    os.replace(tmp, path)


def embed_images(cat: Catalog, store: MediaStore, out: Path, bs: int, limit: int | None) -> dict:
    items = [(slot, o) for slot, o in cat.scan("image")][:limit]
    if not items:
        return {"count": 0}
    enc = E.get_encoder("image")
    mat = np.zeros((len(items), E.DIM), dtype=np.float32)
    t0 = time.time()
    for i, chunk in batched(items, bs):
        mat[i:i + len(chunk)] = enc.embed_images([store.abspath(o.path) for _, o in chunk])
        progress("images", i + len(chunk), len(items), t0)
    ids = np.array([o.object_id for _, o in items], dtype=np.int64)
    for row, (_, o) in enumerate(items):
        o.embedding_row = row
    save_npy(out / "image.npy", mat)
    save_npy(out / "image_ids.npy", ids)
    return {"count": len(items), "model": E.model_name("image"), "seconds": round(time.time() - t0, 1)}


def embed_audio(cat: Catalog, store: MediaStore, out: Path, bs: int, limit: int | None,
                segments: bool, seg_sec: float, hop_sec: float) -> tuple[dict, dict]:
    items = [(slot, o) for slot, o in cat.scan("audio")][:limit]
    if not items:
        return {"count": 0}, {"count": 0}
    enc = E.get_encoder("audio")
    clip_mat = np.zeros((len(items), E.DIM), dtype=np.float32)
    seg_vecs: list[np.ndarray] = []
    seg_rows: list[tuple[int, float, float]] = []
    t0 = time.time()
    for i, chunk in batched(items, bs):
        waves = [E.load_audio(store.abspath(o.path)) for _, o in chunk]
        clip_mat[i:i + len(chunk)] = enc.embed_waveforms(waves)
        if segments:
            seg_waves = []
            for (_, o), y in zip(chunk, waves):
                for start, w in E.segment_waveform(y, E.CLAP_SR, seg_sec, hop_sec):
                    seg_waves.append(w)
                    seg_rows.append((o.object_id, start, round(start + seg_sec, 3)))
            for _, sb in batched(seg_waves, bs * 2):
                seg_vecs.append(enc.embed_waveforms(sb))
        progress("audio clips" + (" + segments" if segments else ""), i + len(chunk), len(items), t0)

    ids = np.array([o.object_id for _, o in items], dtype=np.int64)
    for row, (_, o) in enumerate(items):
        o.embedding_row = row
    save_npy(out / "audio.npy", clip_mat)
    save_npy(out / "audio_ids.npy", ids)
    clip_info = {"count": len(items), "model": E.model_name("audio"), "seconds": round(time.time() - t0, 1)}

    seg_info = {"count": 0}
    if segments:
        seg_mat = np.concatenate(seg_vecs) if seg_vecs else np.zeros((0, E.DIM), np.float32)
        save_npy(out / "audio_segments.npy", seg_mat)
        with open(out / "audio_segments_map.csv", "w", newline="") as f:
            w = csv.writer(f)
            w.writerow(["row", "object_id", "start_sec", "end_sec"])
            for row, (oid, s, e) in enumerate(seg_rows):
                w.writerow([row, oid, s, e])
        seg_info = {"count": len(seg_rows), "model": E.model_name("audio"),
                    "segment_sec": seg_sec, "hop_sec": hop_sec}
    return clip_info, seg_info


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--catalog", default=ROOT / "data/catalog.json", type=Path)
    ap.add_argument("--data-root", default=ROOT / "data", type=Path)
    ap.add_argument("--out", default=E.DEFAULT_EMB_DIR, type=Path)
    ap.add_argument("--only", choices=["image", "audio"], help="embed one media type only")
    ap.add_argument("--skip-segments", action="store_true")
    ap.add_argument("--segment-sec", default=1.0, type=float)
    ap.add_argument("--hop", default=None, type=float, help="segment hop in seconds (default = segment length)")
    ap.add_argument("--batch-size", default=32, type=int)
    ap.add_argument("--limit", default=None, type=int, help="embed only the first N records of each type")
    args = ap.parse_args()

    cat = Catalog.load(args.catalog)
    store = MediaStore(args.data_root)
    args.out.mkdir(parents=True, exist_ok=True)
    hop = args.hop if args.hop is not None else args.segment_sec
    print(f"backend: {E._backend()}   records: {len(cat)}")

    mf_path = args.out / "manifest.json"
    manifest = json.loads(mf_path.read_text()) if mf_path.exists() else {}
    manifest.update({"dim": E.DIM, "normalized": True, "backend": E._backend()})
    if args.only in (None, "image"):
        manifest["image"] = embed_images(cat, store, args.out, args.batch_size, args.limit)
    if args.only in (None, "audio"):
        manifest["audio"], seg = embed_audio(cat, store, args.out, max(1, args.batch_size // 2),
                                             args.limit, not args.skip_segments,
                                             args.segment_sec, hop)
        if not args.skip_segments:
            manifest["audio_segments"] = seg

    cat.save(args.catalog)
    mf_path.write_text(json.dumps(manifest, indent=2))
    print(json.dumps(manifest, indent=2))


if __name__ == "__main__":
    main()

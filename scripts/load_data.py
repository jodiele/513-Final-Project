"""Ingest ESC-50 audio and CIFAR-10 images into the media store and catalog.

Real metadata comes from the datasets (category, fold, esc10, src_file for
audio; category and source batch for images). Extra attributes that the
datasets do not have (timestamp, camera, device) are generated with a fixed
random seed so every run produces the same catalog.

Embeddings are NOT computed here; a later step fills in embedding_row.

Usage (from the repo root):
    python scripts/load_data.py                     # all 2,000 clips + 5,000 images
    python scripts/load_data.py --cifar-limit 60000 # every CIFAR image
"""
from __future__ import annotations

import argparse
import csv
import io
import pickle
import random
import shutil
import sys
import wave
from datetime import datetime, timedelta
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from catalog import Catalog          # noqa: E402
from storage import MediaStore       # noqa: E402

TIME_START = datetime(2025, 1, 1)
TIME_SPAN_SECONDS = int((datetime(2026, 12, 31) - TIME_START).total_seconds())

# Skewed on purpose so predicates have different selectivities:
# camera='drone' matches about 5% of images, camera='phone' about 40%.
CAMERAS = (["phone"] * 40 + ["dslr"] * 25 + ["webcam"] * 15 + ["dashcam"] * 15 + ["drone"] * 5)
DEVICES = (["phone"] * 50 + ["field_recorder"] * 30 + ["laptop_mic"] * 15 + ["unknown"] * 5)

# Coarse groups shared by both datasets, so cross-modal demos make sense.
GROUPS = {
    "dog": "animal", "cat": "animal", "bird": "animal", "deer": "animal", "frog": "animal",
    "horse": "animal", "rooster": "animal", "hen": "animal", "crow": "animal", "cow": "animal",
    "pig": "animal", "sheep": "animal", "chirping_birds": "animal", "insects": "animal",
    "crickets": "animal",
    "airplane": "vehicle", "automobile": "vehicle", "ship": "vehicle", "truck": "vehicle",
    "car_horn": "vehicle", "engine": "vehicle", "train": "vehicle", "siren": "vehicle",
    "helicopter": "vehicle",
}


def random_timestamp(rng: random.Random) -> str:
    return (TIME_START + timedelta(seconds=rng.randrange(TIME_SPAN_SECONDS))).isoformat()


def wav_duration(path: Path) -> float:
    with wave.open(str(path)) as w:
        return round(w.getnframes() / w.getframerate(), 3)


def load_esc50(esc_dir: Path, store: MediaStore, cat: Catalog, rng: random.Random) -> int:
    meta = esc_dir / "meta" / "esc50.csv"
    n = 0
    with open(meta, newline="") as f:
        for row in csv.DictReader(f):
            src = esc_dir / "audio" / row["filename"]
            object_id = cat.num_slots
            rel, size = store.put_file(src, "audio", object_id)
            cat.add("audio", rel, size, random_timestamp(rng), metadata={
                "category": row["category"],
                "group": GROUPS.get(row["category"], "other"),
                "fold": int(row["fold"]),
                "esc10": row["esc10"] == "True",
                "src_file": row["src_file"],
                "source_name": row["filename"],
                "duration": wav_duration(src),
                "device": rng.choice(DEVICES),
            })
            n += 1
    return n


def load_cifar(cifar_dir: Path, store: MediaStore, cat: Catalog, rng: random.Random,
               limit: int) -> int:
    from PIL import Image
    with open(cifar_dir / "batches.meta", "rb") as f:
        label_names = [s.decode() for s in pickle.load(f, encoding="bytes")[b"label_names"]]

    batches = [f"data_batch_{i}" for i in range(1, 6)] + ["test_batch"]
    n = 0
    for batch in batches:
        with open(cifar_dir / batch, "rb") as f:
            d = pickle.load(f, encoding="bytes")
        pixels = d[b"data"].reshape(-1, 3, 32, 32).transpose(0, 2, 3, 1)  # N,H,W,C uint8
        for img, label, fname in zip(pixels, d[b"labels"], d[b"filenames"]):
            if n >= limit:
                return n
            buf = io.BytesIO()
            Image.fromarray(img).save(buf, format="PNG")
            object_id = cat.num_slots
            rel, size = store.put_bytes(buf.getvalue(), "image", object_id, ".png")
            category = label_names[label]
            cat.add("image", rel, size, random_timestamp(rng), metadata={
                "category": category,
                "group": GROUPS.get(category, "other"),
                "source_name": fname.decode(),
                "source_batch": batch,
                "width": 32,
                "height": 32,
                "camera": rng.choice(CAMERAS),
            })
            n += 1
    return n


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--esc50-dir", default=ROOT / "data/raw/ESC-50-master", type=Path)
    ap.add_argument("--cifar-dir", default=ROOT / "data/raw/cifar-10-batches-py", type=Path)
    ap.add_argument("--data-root", default=ROOT / "data", type=Path)
    ap.add_argument("--catalog", default=ROOT / "data/catalog.json", type=Path)
    ap.add_argument("--cifar-limit", default=5000, type=int)
    ap.add_argument("--seed", default=513, type=int)
    args = ap.parse_args()

    # Start clean so ids are deterministic.
    for sub in ("images", "audio"):
        d = args.data_root / sub
        if d.exists():
            for p in d.iterdir():
                if p.name != ".gitkeep":
                    p.unlink() if p.is_file() else shutil.rmtree(p)

    rng = random.Random(args.seed)
    store = MediaStore(args.data_root)
    cat = Catalog()
    n_audio = load_esc50(args.esc50_dir, store, cat, rng)
    n_img = load_cifar(args.cifar_dir, store, cat, rng, args.cifar_limit)
    cat.save(args.catalog)

    print(f"audio objects : {n_audio}")
    print(f"image objects : {n_img}")
    print(f"catalog       : {args.catalog} ({args.catalog.stat().st_size / 1e6:.2f} MB)")
    print(f"media on disk : {store.total_bytes() / 1e6:.1f} MB")


if __name__ == "__main__":
    main()

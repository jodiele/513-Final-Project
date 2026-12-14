# Multimodal Database Engine (CPSC 513 Final Project)

A small database engine for images and audio. It stores media files, keeps a
metadata catalog, answers equality lookups with a hand-built hash index,
answers similarity queries with exact and approximate nearest neighbor search,
and exposes all of it through a small query language with a cost-based planner.

## Overview and architecture

```
                 main.py  (interactive shell, -c for one-shot queries)
                    |
     query/  lexer -> parser -> planner -> executor   (engine.py opens the database)
        |                |                     |
  hash_index.py    catalog.py            vector_index.py         embeddings.py
  (equality on     (record heap,         (ExactIndex, HNSWIndex,  (CLIP / CLAP encoders,
  object_id,       slots as RIDs,        IVFIndex)                stored .npy matrices)
  category,        tombstone deletes)
  camera, device)       |
                   storage.py  (media files under data/images/ and data/audio/)
```

| Component | File | What it does |
|-----------|------|--------------|
| Storage layer | `storage.py` | Media payloads are plain files under `data/images/` and `data/audio/`. The catalog only stores a relative path and a size, so metadata scans never touch media bytes. |
| Metadata catalog | `catalog.py` | One `MediaObject` record per media object (id, type, path, size, timestamp, metadata attributes, embedding row). Records live in a heap; a record's position is its slot (record id). Saved to `data/catalog.json` with an atomic rename. Deletes are tombstones. |
| Traditional index | `hash_index.py` | Hash index written from scratch: separate chaining, one node per distinct key with a posting list of slots, 64-bit FNV-1a hash, power-of-two buckets that double past load factor 0.75. Built on `object_id`, `category`, `camera` and `device` when the database opens. |
| Embeddings | `embeddings.py` | CLIP (`openai/clip-vit-base-patch32`) for images and CLAP (`laion/clap-htsat-unfused`) for audio, both 512-d and L2-normalised. The two spaces are kept separate. Text queries work against both because each model has a text tower. Vectors live in `.npy` files, not in the catalog. |
| Vector indexes | `vector_index.py` | `ExactIndex` (brute force matrix product with `argpartition`, the ground truth for Recall@k), `HNSWIndex` (wraps `hnswlib`, supports in-graph filtering), and `IVFIndex` (IVF-Flat written by hand in NumPy). All share one `build` / `search` API. |
| Query language | `query/` | Lexer, parser, AST, cost-based planner and executor. Grammar and semantics are in [`query/GRAMMAR.md`](query/GRAMMAR.md). |
| Shell | `main.py` | Interactive `db>` prompt that prints rows, the chosen plan, latency and work done for every query. |

### How the planner chooses

| Query shape | Plan |
|-------------|------|
| `GET n` | Hash index on `object_id`, else scan |
| `WHERE` only | Hash index on the cheapest indexed `=` predicate plus a residual filter, or a full scan if that is cheaper |
| `SIMILAR TO` only | Exact kNN if the space has at most 2,000 rows, else HNSW if cheaper |
| `WHERE` and `SIMILAR TO` | Filter-first (WHERE, then exact kNN over the matches) or vector-first (kNN with oversampling, then WHERE, widening if short), whichever has the lower estimated cost |

Selectivity estimates come from value counts collected when the database
opens. The cost constants are in `query/planner.py`.

### Audio segments

Each ESC-50 clip is also embedded as 1 second windows (5 per clip, 10,000 in
total). Segments live in their own matrix with a row to (object_id, start_sec)
map, so `FIND SEGMENT ... SIMILAR TO 'siren'` returns the clip and the second
where the sound happens, while the catalog stays one record per media object.

## Datasets

| Dataset | Modality | Size used | Real metadata |
|---------|----------|-----------|---------------|
| ESC-50 | Audio | All 2,000 five-second clips, 50 classes | category, fold, esc10, src_file, duration |
| CIFAR-10 | Images | First 5,000 of 60,000 32x32 images by default, 10 classes | category, source batch, width, height |

`scripts/load_data.py` adds attributes the datasets do not have (`timestamp`,
`camera` for images, `device` for audio) from fixed, skewed distributions with
a fixed seed, so every run builds the same catalog and predicates have
different selectivities (for example `camera = 'drone'` matches about 5% of
images and `camera = 'phone'` about 40%). It also adds a coarse `group`
attribute (animal, vehicle, other) shared by both datasets.

For benchmarks, `scripts/synthesize.py` scales the data to about 100,000
records by making noisy copies of real records and their vectors (expected
cosine 0.9 to the parent). It writes a separate database under
`data/synthetic/` and never changes the real catalog.

Citations:

- K. J. Piczak. "ESC: Dataset for Environmental Sound Classification." In
  *Proceedings of the 23rd ACM International Conference on Multimedia*,
  pp. 1015-1018, 2015. https://github.com/karolpiczak/ESC-50 (CC BY-NC 3.0)
- A. Krizhevsky. "Learning Multiple Layers of Features from Tiny Images."
  Technical report, University of Toronto, 2009.
  https://www.cs.toronto.edu/~kriz/cifar.html

## Setup and requirements

The project was developed with Python 3.15 on macOS. Create a virtual
environment and install the dependencies:

```bash
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
```

Main dependencies: `numpy`, `pillow`, `hnswlib` (HNSW index), `torch`,
`transformers` (CLIP and CLAP), `librosa` and `soundfile` (audio loading),
`pytest`. The first embedding run downloads the CLIP and CLAP weights from
Hugging Face, so it needs network access.

All commands below are run from the repository root.

## Building the database

### 1. Download the raw data

```bash
bash scripts/download_data.sh
```

This puts ESC-50 in `data/raw/ESC-50-master/` and CIFAR-10 in
`data/raw/cifar-10-batches-py/`. Both folders are ignored by git.

### 2. Load media and build the catalog

```bash
python scripts/load_data.py                      # 2,000 audio clips + 5,000 images
python scripts/load_data.py --cifar-limit 60000  # every CIFAR-10 image
```

This copies media into `data/audio/` and `data/images/` (images are saved as
PNG) and writes `data/catalog.json`. It starts from a clean media store each
time so object ids are deterministic. `--seed` (default 513) controls the
generated attributes.

### 3. Compute embeddings

```bash
python scripts/embed.py                   # images, whole clips and 1 s segments
python scripts/embed.py --skip-segments   # no segment vectors
python scripts/embed.py --limit 50        # quick check on the first 50 records of each type
```

This writes `data/embeddings/` (`image.npy`, `audio.npy`,
`audio_segments.npy`, the row to object id maps, and `manifest.json`) and sets
`embedding_row` on each catalog record. Other options: `--only image|audio`,
`--segment-sec`, `--hop`, `--batch-size`. Our run, recorded in `manifest.json`,
took about 31 s for 5,000 images and about 275 s for 2,000 clips.

To test the pipeline without downloading models, set
`MMDB_EMBED_BACKEND=fake`. It produces deterministic random vectors, so
similarity results are meaningless, but every other part of the engine runs.

```bash
MMDB_EMBED_BACKEND=fake python scripts/embed.py
```

### 4. (Optional) Build the 100k synthetic database for benchmarks

```bash
python scripts/synthesize.py                     # 100,000 records, cosine 0.9
python scripts/synthesize.py --total 50000 --cosine 0.85
```

Output goes to `data/synthetic/catalog.json` and `data/synthetic/embeddings/`.

## Running the CLI

```bash
python main.py
```

This opens the database, builds the hash indexes and HNSW graphs, prints what
it loaded, and shows a `db>` prompt. A query ends at `;` or at the end of the
line. Every query prints its rows, the plan the planner picked, the latency,
and the work done (records examined, vector candidates examined, index
probes).

Useful flags:

| Flag | Effect |
|------|--------|
| `-c "QUERY"` | Run one query and exit. Repeat for several queries. |
| `--catalog PATH`, `--embeddings DIR` | Open another database, for example the synthetic one |
| `--no-ann` | Do not build or load HNSW indexes (exact search only) |
| `--save-ann` | Save the HNSW graphs to `indexes/hnsw_<space>/` so the next start loads them instead of rebuilding |
| `--rows N` | Print at most N result rows (default 20) |
| `--no-plan` | Do not print the plan after each query |

Examples:

```bash
python main.py -c "FIND IMAGE WHERE camera = 'drone' LIMIT 5"
python main.py --catalog data/synthetic/catalog.json --embeddings data/synthetic/embeddings
```

Shell commands inside the prompt:

| Command | Effect |
|---------|--------|
| `\help` | Show example queries and shell commands |
| `\info` | Show what was loaded (indexes, vector spaces, embedder) |
| `\stats ATTR` | Show the value counts the planner uses for ATTR |
| `\rows N` | Show at most N result rows |
| `\plan on` or `\plan off` | Print the plan after every query, or not |
| `\q` | Quit |

### Query language

Two statements, `FIND` and `GET`, plus an `EXPLAIN` or `EXPLAIN ANALYZE`
prefix. Keywords are case-insensitive. The full grammar is in
[`query/GRAMMAR.md`](query/GRAMMAR.md).

```
FIND <IMAGE | AUDIO | OBJECT | SEGMENT> [WHERE ...] [SIMILAR TO ...] [LIMIT n] [USING hint, ...]
GET <id>
```

Example queries:

```sql
GET 42
FIND IMAGE WHERE category = 'dog' AND camera = 'drone' LIMIT 5
FIND AUDIO WHERE timestamp BETWEEN '2025-03-01' AND '2025-06-01' AND esc10 = TRUE
FIND AUDIO WHERE source_name CONTAINS '1-100'
FIND IMAGE SIMILAR TO 'a red sports car' LIMIT 5
FIND IMAGE SIMILAR TO 'data/images/17.png' LIMIT 5
FIND AUDIO WHERE device = 'phone' SIMILAR TO 'dog barking' LIMIT 10
FIND SEGMENT WHERE category = 'siren' SIMILAR TO 'siren wailing' LIMIT 5
FIND OBJECT SIMILAR TO 'rooster' LIMIT 10
FIND IMAGE WHERE camera = 'phone' SIMILAR TO ID 3 LIMIT 10 USING FILTER_FIRST
EXPLAIN ANALYZE FIND IMAGE WHERE camera = 'drone' SIMILAR TO 'a ship at sea' LIMIT 10
```

`SIMILAR TO` accepts free text, a path to an image or audio file, a raw vector
like `[0.1, 0.2, ...]`, or `ID n` to reuse a stored object's vector. Hints
(`SCAN`, `INDEX`, `EXACT`, `ANN`, `FILTER_FIRST`, `VECTOR_FIRST`) override the
planner, which is how the benchmarks force each strategy.

## Running the tests

```bash
python -m pytest tests/
```

| File | Covers |
|------|--------|
| `tests/test_hash_index.py` | Hash function, inserts, lookups, deletes, resizing, save and load |
| `tests/test_vector_index.py` | Exact, HNSW and IVF search, filtering, save and load |
| `tests/test_query.py` | Parser, planner choices and executor results on a small in-memory catalog |

The tests do not need the datasets or the CLIP and CLAP models. Tests that
need `hnswlib` are skipped if it is not installed.

## Benchmarks

The benchmark code is in `bench/`. It covers the five workloads from the
spec: point lookup, metadata query (indexed versus scan), exact similarity,
ANN versus exact (Recall@k), and hybrid queries (filter-first versus
vector-first). Results are written to `results/`.

Run it from the repo root after steps 1 to 4 (load, embed, synthesize):

```bash
python bench/run_benchmarks.py
```

A full run takes under 1 minute on an Apple M3 (100 queries per
configuration; `--queries 50` halves it). It writes:

- `results/summary.md`: every table in markdown (latency p50/p95,
  Recall@10, records and candidates examined, build time, index sizes,
  storage, memory, hardware and software)
- `results/*.csv`: one file per workload (`w1_get`, `w2_filter`,
  `w3_exact`, `w4_hnsw`, `w5_hybrid`, `scaling`, `granularity`,
  `storage`, `memory`, `environment`)
- `results/*.png`: charts (index vs scan latency, HNSW recall vs latency,
  hybrid plans, scaling, segment granularity)

W1 to W5 run on the real 7,000-record database. The scaling workload
(exact vs HNSW at 10k, 25k, 50k and 100k vectors) uses the synthetic
database from step 4.

## Repository layout

```
storage.py            media file store
catalog.py            metadata catalog (heap of records, JSON persistence)
hash_index.py         hand-built hash index
vector_index.py       ExactIndex, HNSWIndex, IVFIndex
embeddings.py         CLIP / CLAP encoders and embedding store
query/                lexer, parser, planner, executor, engine, GRAMMAR.md
main.py               interactive shell
scripts/              download_data.sh, load_data.py, embed.py, synthesize.py
bench/                benchmark workloads
tests/                pytest suites
data/                 raw data, media, catalog.json, embeddings (ignored by git)
indexes/              saved HNSW graphs (ignored by git)
results/              benchmark output
```

"""Embedding models and the stored embedding matrices.

What this module does
    * Wraps the two encoders the engine uses: CLIP for images and CLAP for
      audio. Each can embed media files and free text into its own space.
    * Loads the matrices written by scripts/embed.py (data/embeddings/).
    * embed_query() turns a SIMILAR TO argument (a file path, free text, or a
      raw vector) into one L2-normalised float32 query vector.

Design choices (and what we gave up)
    * Models: openai/clip-vit-base-patch32 for images and
      laion/clap-htsat-unfused for audio. Both are pretrained contrastive
      models with a text tower, so text queries ("a dog barking") work with
      no training. Both give 512-d vectors. The alternative was a
      single-modality model per type (for example ResNet features for images
      and MFCC statistics for audio). Those are smaller and faster but cannot
      embed text, so SIMILAR TO 'some words' would be impossible.
    * Two separate spaces. A CLIP vector and a CLAP vector are NOT comparable,
      even though both are 512-d. Image rows live in image.npy and audio rows
      in audio.npy, and a query is embedded with the encoder of the modality
      it searches. Text can query both spaces (each model has a text tower);
      an image file can only query images and an audio file only audio. A
      shared space (for example ImageBind) would allow image to audio search,
      but it is a much larger model and harder to run on a laptop.
    * Vectors are L2-normalised when stored, so cosine similarity is a plain
      dot product. That is what lets exact search be one matrix multiply, and
      inner-product ANN indexes return the same ranking as cosine.
    * Embeddings live in NumPy files, not in the catalog records. A record
      only keeps embedding_row, its row in the matrix of its media type. The
      files *_ids.npy map each row back to its object_id (equal to its slot).
    * We compute the projection explicitly (vision/text/audio tower, then the
      projection layer) instead of calling get_*_features(). That is what
      those helpers do internally, and it does not depend on how a given
      transformers version wraps their return value.
    * A "fake" backend (MMDB_EMBED_BACKEND=fake) gives deterministic hashed
      random vectors with no model download. It exists only so the rest of
      the pipeline (indexes, planner, tests) can run without torch. Results
      from it are meaningless for similarity quality.
"""
from __future__ import annotations

import csv
import hashlib
import json
import os
from pathlib import Path
from typing import Iterable, Sequence

import numpy as np

ROOT = Path(__file__).resolve().parent
DEFAULT_EMB_DIR = ROOT / "data" / "embeddings"

CLIP_MODEL = "openai/clip-vit-base-patch32"
CLAP_MODEL = "laion/clap-htsat-unfused"
DIM = 512
CLAP_SR = 48_000            # CLAP was trained on 48 kHz audio

IMAGE_EXTS = {".png", ".jpg", ".jpeg", ".bmp", ".gif", ".webp"}
AUDIO_EXTS = {".wav", ".flac", ".ogg", ".mp3"}


# ---------------------------------------------------------------------------
# small helpers
# ---------------------------------------------------------------------------
def l2_normalize(x: np.ndarray) -> np.ndarray:
    """Row-wise L2 normalisation (works for one vector or a matrix)."""
    x = np.asarray(x, dtype=np.float32)
    norms = np.linalg.norm(x, axis=-1, keepdims=True)
    norms[norms == 0] = 1.0
    return (x / norms).astype(np.float32)


def modality_of_path(path: str | os.PathLike) -> str | None:
    ext = Path(path).suffix.lower()
    if ext in IMAGE_EXTS:
        return "image"
    if ext in AUDIO_EXTS:
        return "audio"
    return None


def load_audio(path: str | os.PathLike, sr: int = CLAP_SR) -> np.ndarray:
    """Mono float32 waveform at `sr` Hz.

    Uses librosa when installed (proper resampling, any format). Falls back to
    the stdlib wave module plus linear interpolation for 16-bit PCM WAV, which
    is enough for ESC-50 and for running tests without librosa.
    """
    try:
        import librosa
        y, _ = librosa.load(str(path), sr=sr, mono=True)
        return y.astype(np.float32)
    except ImportError:
        import wave
        with wave.open(str(path)) as w:
            n, ch, width, src_sr = w.getnframes(), w.getnchannels(), w.getsampwidth(), w.getframerate()
            raw = w.readframes(n)
        if width != 2:
            raise RuntimeError("install librosa to read non 16-bit audio")
        y = np.frombuffer(raw, dtype="<i2").astype(np.float32) / 32768.0
        y = y.reshape(-1, ch).mean(axis=1)
        if src_sr != sr and len(y) > 1:
            t_new = np.arange(int(round(len(y) * sr / src_sr))) / sr
            y = np.interp(t_new, np.arange(len(y)) / src_sr, y).astype(np.float32)
        return y


def segment_waveform(y: np.ndarray, sr: int, seg_sec: float = 1.0,
                     hop_sec: float | None = None) -> list[tuple[float, np.ndarray]]:
    """Cut a waveform into fixed windows. Returns [(start_sec, window), ...].

    The last partial window is kept and zero padded if it is at least half a
    window long, otherwise dropped. ESC-50 clips are exactly 5 s, so with 1 s
    windows and no overlap every clip gives exactly 5 segments.
    """
    hop_sec = seg_sec if hop_sec is None else hop_sec
    win, hop = int(round(seg_sec * sr)), int(round(hop_sec * sr))
    out = []
    start = 0
    while start < len(y):
        chunk = y[start:start + win]
        if len(chunk) < win:
            if len(chunk) < win // 2:
                break
            chunk = np.pad(chunk, (0, win - len(chunk)))
        out.append((round(start / sr, 3), chunk))
        start += hop
    return out


def pick_device() -> str:
    import torch
    if torch.cuda.is_available():
        return "cuda"
    if getattr(torch.backends, "mps", None) and torch.backends.mps.is_available():
        return "mps"
    return "cpu"


# ---------------------------------------------------------------------------
# encoders
# ---------------------------------------------------------------------------
class ClipEncoder:
    """CLIP image and text towers. Output: (n, 512) float32, L2-normalised."""

    def __init__(self, model_name: str = CLIP_MODEL, device: str | None = None):
        import torch
        from transformers import CLIPModel, CLIPProcessor
        self.torch = torch
        self.device = device or pick_device()
        self.model = CLIPModel.from_pretrained(model_name).to(self.device).eval()
        self.processor = CLIPProcessor.from_pretrained(model_name)

    def embed_images(self, images: Sequence) -> np.ndarray:
        """images: PIL images or file paths."""
        from PIL import Image
        pil = [Image.open(im).convert("RGB") if isinstance(im, (str, os.PathLike)) else im.convert("RGB")
               for im in images]
        inputs = self.processor.image_processor(images=pil, return_tensors="pt")
        with self.torch.no_grad():
            pv = inputs["pixel_values"].to(self.device)
            pooled = self.model.vision_model(pixel_values=pv).pooler_output
            feats = self.model.visual_projection(pooled)
        return l2_normalize(feats.float().cpu().numpy())

    def embed_texts(self, texts: Sequence[str]) -> np.ndarray:
        tok = self.processor.tokenizer(list(texts), padding=True, truncation=True, return_tensors="pt")
        with self.torch.no_grad():
            tok = {k: v.to(self.device) for k, v in tok.items()}
            pooled = self.model.text_model(**tok).pooler_output
            feats = self.model.text_projection(pooled)
        return l2_normalize(feats.float().cpu().numpy())


class ClapEncoder:
    """CLAP audio and text towers. Output: (n, 512) float32, L2-normalised."""

    def __init__(self, model_name: str = CLAP_MODEL, device: str | None = None):
        import torch
        from transformers import ClapModel, ClapProcessor
        self.torch = torch
        self.device = device or pick_device()
        self.model = ClapModel.from_pretrained(model_name).to(self.device).eval()
        self.processor = ClapProcessor.from_pretrained(model_name)

    def embed_waveforms(self, waves: Sequence[np.ndarray]) -> np.ndarray:
        """waves: mono float32 arrays at 48 kHz. Short inputs (like 1 s
        segments) are repeat-padded by the feature extractor to the model's
        10 s input length, which is how the unfused model handles them."""
        feats_in = self.processor.feature_extractor(list(waves), sampling_rate=CLAP_SR,
                                                    return_tensors="pt")
        with self.torch.no_grad():
            kwargs = {"input_features": feats_in["input_features"].to(self.device)}
            if "is_longer" in feats_in:
                kwargs["is_longer"] = feats_in["is_longer"].to(self.device)
            pooled = self.model.audio_model(**kwargs).pooler_output
            feats = self.model.audio_projection(pooled)
        return l2_normalize(feats.float().cpu().numpy())

    def embed_audio_files(self, paths: Sequence[str | os.PathLike]) -> np.ndarray:
        return self.embed_waveforms([load_audio(p) for p in paths])

    def embed_texts(self, texts: Sequence[str]) -> np.ndarray:
        tok = self.processor.tokenizer(list(texts), padding=True, truncation=True, return_tensors="pt")
        with self.torch.no_grad():
            tok = {k: v.to(self.device) for k, v in tok.items()}
            pooled = self.model.text_model(**tok).pooler_output
            feats = self.model.text_projection(pooled)
        return l2_normalize(feats.float().cpu().numpy())


class FakeEncoder:
    """Deterministic stand-in with the same interface as the real encoders.

    A vector is a seeded Gaussian draw, seeded by a hash of the input (file
    bytes, waveform bytes or text). Same input gives the same vector, so the
    pipeline is reproducible, but similarity carries no meaning.
    """

    def __init__(self, *_, **__):
        self.device = "cpu"

    @staticmethod
    def _vec(key: bytes) -> np.ndarray:
        seed = int.from_bytes(hashlib.sha256(key).digest()[:8], "little")
        return np.random.default_rng(seed).standard_normal(DIM).astype(np.float32)

    def _many(self, keys: Iterable[bytes]) -> np.ndarray:
        return l2_normalize(np.stack([self._vec(k) for k in keys]))

    def embed_images(self, images):
        return self._many(Path(p).read_bytes() if isinstance(p, (str, os.PathLike)) else p.tobytes()
                          for p in images)

    def embed_waveforms(self, waves):
        return self._many(np.asarray(w, dtype=np.float32).tobytes() for w in waves)

    def embed_audio_files(self, paths):
        return self._many(Path(p).read_bytes() for p in paths)

    def embed_texts(self, texts):
        return self._many(t.encode() for t in texts)


def _backend() -> str:
    return os.environ.get("MMDB_EMBED_BACKEND", "hf").lower()


def model_name(modality: str) -> str:
    """Name recorded in manifest.json for the encoder of `modality`."""
    if _backend() == "fake":
        return "fake"
    return CLIP_MODEL if modality == "image" else CLAP_MODEL


_ENCODERS: dict[str, object] = {}


def get_encoder(modality: str):
    """Lazily build and cache the encoder for 'image' or 'audio'."""
    if modality not in ("image", "audio"):
        raise ValueError(f"no encoder for modality {modality!r}")
    key = f"{_backend()}:{modality}"
    if key not in _ENCODERS:
        if _backend() == "fake":
            _ENCODERS[key] = FakeEncoder()
        else:
            _ENCODERS[key] = ClipEncoder() if modality == "image" else ClapEncoder()
    return _ENCODERS[key]


# ---------------------------------------------------------------------------
# query embedding
# ---------------------------------------------------------------------------
def embed_query(query, modality: str) -> np.ndarray:
    """Embed a SIMILAR TO argument for searching the `modality` space.

    query may be
      * a vector (list / tuple / ndarray of length 512): normalised and returned,
      * a path to an existing image or audio file: embedded with that file's
        encoder; it must match `modality` (spaces are separate),
      * anything else: treated as free text and embedded with the text tower
        of the target modality's model (CLIP text for images, CLAP text for audio).
    Returns a 1-D float32 vector of length 512 with unit norm.
    """
    if modality not in ("image", "audio"):
        raise ValueError("modality must be 'image' or 'audio'")
    if isinstance(query, (list, tuple, np.ndarray)):
        v = np.asarray(query, dtype=np.float32).reshape(-1)
        if v.shape[0] != DIM:
            raise ValueError(f"query vector has {v.shape[0]} dims, expected {DIM}")
        return l2_normalize(v)

    enc = get_encoder(modality)
    q = str(query)
    p = Path(q)
    if p.suffix and p.exists() and p.is_file():
        file_mod = modality_of_path(p)
        if file_mod is None:
            raise ValueError(f"unsupported file type: {p.suffix}")
        if file_mod != modality:
            raise ValueError(f"a {file_mod} file cannot query the {modality} space "
                             "(CLIP and CLAP vectors are not comparable); use text instead")
        vec = enc.embed_images([p]) if modality == "image" else enc.embed_audio_files([p])
        return vec[0]
    return enc.embed_texts([q])[0]


def embed_query_all(query) -> dict[str, np.ndarray]:
    """For FIND OBJECT: embed the query into every space it can reach.
    Text reaches both; a file only its own modality."""
    if isinstance(query, str):
        p = Path(query)
        mod = modality_of_path(p) if p.suffix and p.exists() else None
        if mod is not None:
            return {mod: embed_query(query, mod)}
    return {m: embed_query(query, m) for m in ("image", "audio")}


# ---------------------------------------------------------------------------
# stored matrices
# ---------------------------------------------------------------------------
class EmbeddingStore:
    """Read access to the files written by scripts/embed.py.

    Layout of data/embeddings/:
        image.npy, audio.npy           (n, 512) float32, L2-normalised
        image_ids.npy, audio_ids.npy   (n,) int64, row -> object_id
        audio_segments.npy             (m, 512) float32, 1 s windows
        audio_segments_map.csv         row, object_id, start_sec, end_sec
        manifest.json                  models, dims, counts, segment settings
    """

    def __init__(self, emb_dir: str | os.PathLike = DEFAULT_EMB_DIR, mmap: bool = False):
        self.dir = Path(emb_dir)
        self.mmap = "r" if mmap else None
        self._cache: dict[str, np.ndarray] = {}
        mf = self.dir / "manifest.json"
        self.manifest = json.loads(mf.read_text()) if mf.exists() else {}

    def _load(self, name: str) -> np.ndarray:
        if name not in self._cache:
            self._cache[name] = np.load(self.dir / f"{name}.npy", mmap_mode=self.mmap)
        return self._cache[name]

    def matrix(self, modality: str) -> np.ndarray:
        """'image', 'audio' or 'audio_segments'."""
        return self._load(modality)

    def row_ids(self, modality: str) -> np.ndarray:
        """object_id of each row of matrix(modality)."""
        if modality == "audio_segments":
            return self.segment_map()[0]
        return self._load(f"{modality}_ids")

    def vector_for(self, obj) -> np.ndarray:
        """Stored vector of a catalog record (uses its embedding_row)."""
        if obj.embedding_row is None:
            raise ValueError(f"object {obj.object_id} has no embedding")
        return np.asarray(self.matrix(obj.media_type)[obj.embedding_row])

    def segment_map(self) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        """(object_ids, start_secs, end_secs), one entry per segment row."""
        if "_segmap" not in self._cache:
            ids, starts, ends = [], [], []
            with open(self.dir / "audio_segments_map.csv") as f:
                for r in csv.DictReader(f):
                    ids.append(int(r["object_id"]))
                    starts.append(float(r["start_sec"]))
                    ends.append(float(r["end_sec"]))
            self._cache["_segmap"] = (np.array(ids, dtype=np.int64),
                                      np.array(starts, dtype=np.float32),
                                      np.array(ends, dtype=np.float32))
        return self._cache["_segmap"]

    def size_bytes(self) -> int:
        return sum(p.stat().st_size for p in self.dir.glob("*") if p.is_file())

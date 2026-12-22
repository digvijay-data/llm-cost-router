"""Local sentence embeddings (all-MiniLM-L6-v2, ONNX, CPU). No embedding API bill, no data leaving the box."""

from __future__ import annotations

import hashlib
import os
import tarfile
import threading
import urllib.request
from functools import lru_cache
from pathlib import Path

import numpy as np

URL = "https://chroma-onnx-models.s3.amazonaws.com/all-MiniLM-L6-v2/onnx.tar.gz"
SHA256 = "913d7300ceae3b2dbc2c50d1de4baacab4be7b9380491c27fab7418616a16ec3"
DIM = 384
MAX_TOKENS = 256


def model_dir() -> Path:
    default = Path.home() / ".cache" / "llm-cost-router"
    return Path(os.environ.get("COSTROUTER_MODEL_DIR", default)) / "all-MiniLM-L6-v2"


def download() -> Path:
    target = model_dir() / "onnx"
    if (target / "model.onnx").exists():
        return target
    model_dir().mkdir(parents=True, exist_ok=True)
    archive = model_dir() / f"onnx.{os.getpid()}.tar.gz"
    urllib.request.urlretrieve(URL, archive)
    digest = hashlib.sha256(archive.read_bytes()).hexdigest()
    if digest != SHA256:
        archive.unlink()
        raise RuntimeError(f"embedding model checksum mismatch: {digest}")
    with tarfile.open(archive) as tar:
        tar.extractall(model_dir(), filter="data")
    archive.unlink()
    return target


class Embedder:
    def __init__(self, threads: int | None = None):
        import onnxruntime as ort
        from tokenizers import Tokenizer

        path = download()
        options = ort.SessionOptions()
        options.intra_op_num_threads = threads or min(4, os.cpu_count() or 1)
        self._session = ort.InferenceSession(str(path / "model.onnx"), options, providers=["CPUExecutionProvider"])
        self._tokenizer = Tokenizer.from_file(str(path / "tokenizer.json"))
        self._tokenizer.enable_truncation(MAX_TOKENS)
        self._tokenizer.enable_padding()
        self._lock = threading.Lock()

    def encode(self, texts: list[str], batch_size: int = 32) -> np.ndarray:
        """Unit-length vectors, one row per text."""
        out = np.zeros((len(texts), DIM), dtype=np.float32)
        order = np.argsort([len(t) for t in texts])  # similar lengths together: less padding
        for start in range(0, len(texts), batch_size):
            idx = order[start : start + batch_size]
            with self._lock:  # padding state on the tokenizer is shared
                enc = self._tokenizer.encode_batch([texts[i][:4000] for i in idx])
            ids = np.array([e.ids for e in enc], dtype=np.int64)
            mask = np.array([e.attention_mask for e in enc], dtype=np.int64)
            hidden = self._session.run(
                None,
                {"input_ids": ids, "attention_mask": mask, "token_type_ids": np.zeros_like(ids)},
            )[0]
            weights = mask[..., None].astype(np.float32)
            pooled = (hidden * weights).sum(1) / np.clip(weights.sum(1), 1e-9, None)
            out[idx] = pooled / np.linalg.norm(pooled, axis=1, keepdims=True)
        return out


@lru_cache(maxsize=1)
def get_embedder() -> Embedder:
    return Embedder()

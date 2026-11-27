"""Persistent on-disk index: ``index.json`` (chunks + metadata) and optional ``embeddings.npz``.

BM25 statistics are cheap to recompute, so only the chunks are stored and the
BM25 model is rebuilt on load. This keeps the format human-readable and makes
tokenizer changes safe (a version mismatch is reported, not silently used).
"""

from __future__ import annotations

import json
import logging
from dataclasses import dataclass, field
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

from bharat_rag.documents import Chunk, chunk_pages, load_directory
from bharat_rag.retrieval import (
    DEFAULT_DENSE_MODEL,
    DenseRetriever,
    Encoder,
    HybridRetriever,
    SentenceTransformerEncoder,
    chunk_search_text,
)
from bharat_rag.tokenize import TOKENIZER_VERSION

log = logging.getLogger(__name__)

FORMAT_VERSION = 1
INDEX_FILE = "index.json"
EMBEDDINGS_FILE = "embeddings.npz"
DEFAULT_INDEX_DIR = Path(".bharat_rag")


class IndexNotFoundError(FileNotFoundError):
    pass


@dataclass
class Index:
    chunks: list[Chunk]
    meta: dict[str, Any] = field(default_factory=dict)
    embeddings: Any = None  # numpy array when dense retrieval is enabled

    @property
    def dense_model(self) -> str | None:
        value = self.meta.get("dense_model")
        return str(value) if value else None

    def save(self, directory: Path) -> None:
        directory.mkdir(parents=True, exist_ok=True)
        payload = {**self.meta, "chunks": [c.to_dict() for c in self.chunks]}
        (directory / INDEX_FILE).write_text(
            json.dumps(payload, ensure_ascii=False, indent=1), encoding="utf-8"
        )
        emb_path = directory / EMBEDDINGS_FILE
        if self.embeddings is not None:
            import numpy as np

            np.savez_compressed(emb_path, embeddings=self.embeddings)
        elif emb_path.exists():
            emb_path.unlink()  # stale vectors from an earlier --dense ingest

    @classmethod
    def load(cls, directory: Path) -> Index:
        path = directory / INDEX_FILE
        if not path.exists():
            raise IndexNotFoundError(
                f"No index at {directory}. Run `bharat-rag ingest <docs-dir>` first."
            )
        data = json.loads(path.read_text(encoding="utf-8"))
        chunks = [Chunk.from_dict(c) for c in data.pop("chunks")]
        if data.get("format_version") != FORMAT_VERSION:
            raise ValueError(f"Unsupported index format: {data.get('format_version')}")
        if data.get("tokenizer_version") != TOKENIZER_VERSION:
            log.warning(
                "Index was built with tokenizer v%s, current is v%s; consider re-ingesting.",
                data.get("tokenizer_version"),
                TOKENIZER_VERSION,
            )
        embeddings = None
        emb_path = directory / EMBEDDINGS_FILE
        if data.get("dense_model") and emb_path.exists():
            import numpy as np

            with np.load(emb_path) as npz:
                embeddings = npz["embeddings"]
        return cls(chunks=chunks, meta=data, embeddings=embeddings)

    def retriever(
        self, *, use_dense: bool = True, encoder: Encoder | None = None
    ) -> HybridRetriever:
        """Build a retriever. Dense is used only if the index has vectors and it is requested."""
        dense = None
        if use_dense and self.embeddings is not None and self.dense_model:
            try:
                enc = encoder or SentenceTransformerEncoder(self.dense_model)
                dense = DenseRetriever(self.embeddings, enc)
            except RuntimeError as exc:
                log.warning("%s Falling back to BM25 only.", exc)
        return HybridRetriever.build(self.chunks, dense=dense)


def build_index(
    docs: Path,
    *,
    max_chars: int = 700,
    overlap_sentences: int = 1,
    dense: bool = False,
    dense_model: str = DEFAULT_DENSE_MODEL,
    encoder: Encoder | None = None,
) -> Index:
    pages = load_directory(docs)
    chunks = chunk_pages(pages, max_chars=max_chars, overlap_sentences=overlap_sentences)
    embeddings = None
    model_name: str | None = None
    if dense:
        enc = encoder or SentenceTransformerEncoder(dense_model)
        embeddings = enc.encode([chunk_search_text(c) for c in chunks])
        model_name = enc.model_name
    meta = {
        "format_version": FORMAT_VERSION,
        "tokenizer_version": TOKENIZER_VERSION,
        "created_at": datetime.now(UTC).isoformat(timespec="seconds"),
        "chunking": {"max_chars": max_chars, "overlap_sentences": overlap_sentences},
        "dense_model": model_name,
        "num_sources": len({p.source for p in pages}),
        "num_pages": len(pages),
        "num_chunks": len(chunks),
    }
    return Index(chunks=chunks, meta=meta, embeddings=embeddings)

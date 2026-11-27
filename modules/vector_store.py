"""Per-session FAISS vector store with safe (pickle-free) persistence.

Layout on disk (one folder per browser session)::

    vector_db/<session_id>/index.faiss      # serialised FAISS index
    vector_db/<session_id>/embeddings.npy   # raw vectors (lets us rebuild without re-embedding)
    vector_db/<session_id>/chunks.json      # chunk text + metadata, same order as vectors

Only JSON and NumPy arrays (``allow_pickle=False``) are read back, so loading an
index can never execute code.
"""

from __future__ import annotations

import json
import logging
import os
import shutil
import threading
from pathlib import Path
from typing import Iterable, Optional

import faiss
import numpy as np

from modules.text_chunker import Chunk
from utils.exceptions import VectorStoreError
from utils.helpers import is_valid_session_id, safe_child_path

logger = logging.getLogger(__name__)

INDEX_FILE = "index.faiss"
EMB_FILE = "embeddings.npy"
CHUNKS_FILE = "chunks.json"


def _atomic_write_bytes(path: Path, data: bytes) -> None:
    tmp = path.with_suffix(path.suffix + ".tmp")
    with open(tmp, "wb") as fh:
        fh.write(data)
    os.replace(tmp, path)


class SessionVectorStore:
    """FAISS inner-product index over normalised embeddings for a single session."""

    def __init__(self, root_dir: Path | str, session_id: str):
        if not is_valid_session_id(session_id):
            raise VectorStoreError("Invalid session identifier.")
        self.session_id = session_id
        self.dir = safe_child_path(Path(root_dir), session_id)
        self._lock = threading.RLock()
        self._chunks: list[Chunk] = []
        self._embeddings: Optional[np.ndarray] = None
        self._index: Optional[faiss.Index] = None
        self.version = 0  # bumps on every change; used to cache derived indexes (BM25)
        self._load()

    # ------------------------------------------------------------------
    # Persistence
    # ------------------------------------------------------------------
    def _load(self) -> None:
        chunks_path = self.dir / CHUNKS_FILE
        emb_path = self.dir / EMB_FILE
        if not chunks_path.exists() or not emb_path.exists():
            return
        try:
            chunks = [Chunk(**c) for c in json.loads(chunks_path.read_text(encoding="utf-8"))]
            embeddings = np.load(emb_path, allow_pickle=False).astype("float32")
            if len(chunks) != embeddings.shape[0]:
                raise ValueError("chunk/vector count mismatch")
            index_path = self.dir / INDEX_FILE
            index = None
            if index_path.exists():
                buf = np.frombuffer(index_path.read_bytes(), dtype="uint8")
                index = faiss.deserialize_index(buf)
                if index.ntotal != len(chunks):
                    index = None  # stale index -> rebuild from stored vectors
            self._chunks = chunks
            self._embeddings = embeddings if len(chunks) else None
            self._index = index if index is not None else self._build_index(self._embeddings)
            logger.info("Loaded vector index with %d chunks", len(chunks))
        except Exception as exc:  # noqa: BLE001
            logger.error("Vector index for session could not be loaded: %s", exc.__class__.__name__)
            raise VectorStoreError(
                "The saved document index is damaged. Remove and re-upload your documents."
            ) from exc

    def _save(self) -> None:
        try:
            self.dir.mkdir(parents=True, exist_ok=True)
            if not self._chunks:
                for name in (INDEX_FILE, EMB_FILE, CHUNKS_FILE):
                    (self.dir / name).unlink(missing_ok=True)
                return
            payload = json.dumps([c.model_dump() for c in self._chunks], ensure_ascii=False)
            _atomic_write_bytes(self.dir / CHUNKS_FILE, payload.encode("utf-8"))
            tmp_emb = self.dir / (EMB_FILE + ".tmp")
            with open(tmp_emb, "wb") as fh:
                np.save(fh, self._embeddings, allow_pickle=False)
            os.replace(tmp_emb, self.dir / EMB_FILE)
            _atomic_write_bytes(self.dir / INDEX_FILE, faiss.serialize_index(self._index).tobytes())
        except Exception as exc:  # noqa: BLE001
            logger.error("Saving vector index failed: %s", exc.__class__.__name__)
            raise VectorStoreError("The document index could not be saved.") from exc

    @staticmethod
    def _build_index(embeddings: Optional[np.ndarray]) -> Optional[faiss.Index]:
        if embeddings is None or len(embeddings) == 0:
            return None
        index = faiss.IndexFlatIP(embeddings.shape[1])
        index.add(np.ascontiguousarray(embeddings, dtype="float32"))
        return index

    # ------------------------------------------------------------------
    # Queries
    # ------------------------------------------------------------------
    @property
    def chunks(self) -> list[Chunk]:
        return list(self._chunks)

    @property
    def size(self) -> int:
        return len(self._chunks)

    def document_ids(self) -> set[str]:
        return {c.document_id for c in self._chunks}

    def has_document(self, document_id: str) -> bool:
        return any(c.document_id == document_id for c in self._chunks)

    def add(self, chunks: list[Chunk], embeddings: np.ndarray) -> None:
        if not chunks:
            return
        embeddings = np.asarray(embeddings, dtype="float32")
        if embeddings.ndim != 2 or embeddings.shape[0] != len(chunks):
            raise VectorStoreError("Embedding count does not match chunk count.")
        with self._lock:
            if self._embeddings is not None and self._embeddings.shape[1] != embeddings.shape[1]:
                raise VectorStoreError(
                    "Embedding dimension changed. Remove existing documents before switching models."
                )
            new_ids = {c.document_id for c in chunks}
            if new_ids & self.document_ids():
                raise VectorStoreError("This document is already indexed.")
            self._chunks.extend(chunks)
            self._embeddings = embeddings if self._embeddings is None else np.vstack([self._embeddings, embeddings])
            if self._index is None:
                self._index = self._build_index(embeddings)
            else:
                self._index.add(np.ascontiguousarray(embeddings))
            self.version += 1
            self._save()

    def remove_document(self, document_id: str) -> int:
        """Delete all vectors for a document. Returns the number of chunks removed."""
        with self._lock:
            keep = [i for i, c in enumerate(self._chunks) if c.document_id != document_id]
            removed = len(self._chunks) - len(keep)
            if removed == 0:
                return 0
            self._chunks = [self._chunks[i] for i in keep]
            self._embeddings = self._embeddings[keep] if keep else None
            self._index = self._build_index(self._embeddings)
            self.version += 1
            self._save()
            return removed

    def clear(self) -> None:
        with self._lock:
            self._chunks, self._embeddings, self._index = [], None, None
            self.version += 1
            shutil.rmtree(self.dir, ignore_errors=True)

    def search(self, query_vector: np.ndarray, k: int,
               document_ids: Optional[Iterable[str]] = None) -> list[tuple[Chunk, float]]:
        """Return up to ``k`` (chunk, cosine similarity) pairs, best first."""
        with self._lock:
            if self._index is None or not self._chunks or k <= 0:
                return []
            allowed = set(document_ids) if document_ids is not None else None
            query = np.asarray(query_vector, dtype="float32").reshape(1, -1)
            if query.shape[1] != self._index.d:
                raise VectorStoreError("Query embedding dimension does not match the index.")
            # When filtering by document, scan everything so filtered results are not starved.
            n = self._index.ntotal if allowed is not None else min(k, self._index.ntotal)
            scores, ids = self._index.search(query, n)
            results: list[tuple[Chunk, float]] = []
            for score, idx in zip(scores[0], ids[0]):
                if idx < 0:
                    continue
                chunk = self._chunks[idx]
                if allowed is not None and chunk.document_id not in allowed:
                    continue
                results.append((chunk, float(score)))
                if len(results) >= k:
                    break
            return results

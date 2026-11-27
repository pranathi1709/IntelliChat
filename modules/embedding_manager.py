"""Sentence-Transformer embeddings (via LangChain's Hugging Face integration)."""

from __future__ import annotations

import logging
import threading
from typing import Any, Optional, Sequence

import numpy as np

from utils.exceptions import EmbeddingError

logger = logging.getLogger(__name__)

_MODEL_CACHE: dict[str, Any] = {}
_MODEL_LOCK = threading.Lock()


def _load_hf_embeddings(model_name: str) -> Any:
    with _MODEL_LOCK:
        if model_name not in _MODEL_CACHE:
            from langchain_huggingface import HuggingFaceEmbeddings

            logger.info("Loading embedding model %s (first run downloads it)", model_name)
            _MODEL_CACHE[model_name] = HuggingFaceEmbeddings(
                model_name=model_name,
                model_kwargs={"device": "cpu"},
                encode_kwargs={"normalize_embeddings": True, "batch_size": 32},
            )
        return _MODEL_CACHE[model_name]


class EmbeddingManager:
    """Generates L2-normalised float32 embeddings.

    ``embeddings`` may be any object implementing LangChain's ``Embeddings``
    interface (``embed_documents`` / ``embed_query``); tests inject a light fake.
    """

    def __init__(self, model_name: str = "sentence-transformers/all-MiniLM-L6-v2",
                 embeddings: Optional[Any] = None):
        self.model_name = model_name
        self._embeddings = embeddings

    @property
    def embeddings(self) -> Any:
        if self._embeddings is None:
            try:
                self._embeddings = _load_hf_embeddings(self.model_name)
            except Exception as exc:  # noqa: BLE001
                logger.error("Embedding model failed to load: %s", exc.__class__.__name__)
                raise EmbeddingError(
                    "The embedding model could not be loaded. Check your internet connection for the "
                    "first download, then try again."
                ) from exc
        return self._embeddings

    @staticmethod
    def _normalise(vectors: np.ndarray) -> np.ndarray:
        vectors = np.asarray(vectors, dtype="float32")
        if vectors.ndim == 1:
            vectors = vectors.reshape(1, -1)
        norms = np.linalg.norm(vectors, axis=1, keepdims=True)
        norms[norms == 0] = 1.0
        return (vectors / norms).astype("float32")

    def embed_documents(self, texts: Sequence[str]) -> np.ndarray:
        if not texts:
            return np.zeros((0, 0), dtype="float32")
        try:
            vectors = self.embeddings.embed_documents(list(texts))
        except EmbeddingError:
            raise
        except Exception as exc:  # noqa: BLE001
            raise EmbeddingError(detail=str(exc)) from exc
        return self._normalise(np.asarray(vectors))

    def embed_query(self, text: str) -> np.ndarray:
        try:
            vector = self.embeddings.embed_query(text)
        except EmbeddingError:
            raise
        except Exception as exc:  # noqa: BLE001
            raise EmbeddingError("Failed to embed the question.", detail=str(exc)) from exc
        return self._normalise(np.asarray(vector))[0]

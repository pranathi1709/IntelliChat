"""Hybrid retrieval: FAISS semantic search + BM25 keyword search fused with RRF."""

from __future__ import annotations

import hashlib
import logging
from dataclasses import dataclass, field
from typing import Iterable, Optional

from modules.embedding_manager import EmbeddingManager
from modules.keyword_search import BM25Index
from modules.text_chunker import Chunk
from modules.vector_store import SessionVectorStore

logger = logging.getLogger(__name__)


@dataclass
class RetrievedChunk:
    chunk: Chunk
    score: float                       # fused RRF score
    semantic_rank: Optional[int] = None  # 1-based rank in FAISS results
    keyword_rank: Optional[int] = None   # 1-based rank in BM25 results
    semantic_score: Optional[float] = None
    keyword_score: Optional[float] = None
    retrievers: list[str] = field(default_factory=list)


def reciprocal_rank_fusion(rankings: list[list[str]], k: int = 60) -> dict[str, float]:
    """Combine several ranked id lists: score(d) = sum(1 / (k + rank_d))."""
    scores: dict[str, float] = {}
    for ranking in rankings:
        seen = set()
        for rank, item_id in enumerate(ranking, start=1):
            if item_id in seen:  # an id counts once per ranking
                continue
            seen.add(item_id)
            scores[item_id] = scores.get(item_id, 0.0) + 1.0 / (k + rank)
    return scores


def _text_key(text: str) -> str:
    return hashlib.md5(" ".join(text.lower().split()).encode("utf-8")).hexdigest()


class HybridRetriever:
    def __init__(self, vector_store: SessionVectorStore, embedder: EmbeddingManager, *,
                 semantic_k: int = 10, keyword_k: int = 10, rrf_k: int = 60,
                 min_semantic_score: float = 0.2):
        self.vector_store = vector_store
        self.embedder = embedder
        self.semantic_k = semantic_k
        self.keyword_k = keyword_k
        self.rrf_k = rrf_k
        self.min_semantic_score = min_semantic_score
        self._bm25: Optional[BM25Index] = None
        self._bm25_version = -1

    def _bm25_index(self) -> BM25Index:
        if self._bm25 is None or self._bm25_version != self.vector_store.version:
            self._bm25 = BM25Index(self.vector_store.chunks)
            self._bm25_version = self.vector_store.version
        return self._bm25

    # Individual retrievers -------------------------------------------------
    def semantic_search(self, query: str, k: int,
                        document_ids: Optional[Iterable[str]] = None) -> list[tuple[Chunk, float]]:
        if self.vector_store.size == 0:
            return []
        query_vec = self.embedder.embed_query(query)
        hits = self.vector_store.search(query_vec, k, document_ids)
        # Nearest neighbours always exist; drop the ones that are not actually similar.
        return [(c, s) for c, s in hits if s >= self.min_semantic_score]

    def keyword_search(self, query: str, k: int,
                       document_ids: Optional[Iterable[str]] = None) -> list[tuple[Chunk, float]]:
        return self._bm25_index().search(query, k, document_ids)

    # Hybrid --------------------------------------------------------------
    def retrieve(self, query: str, top_k: int = 6,
                 document_ids: Optional[Iterable[str]] = None) -> list[RetrievedChunk]:
        """Return the ``top_k`` most relevant, de-duplicated chunks."""
        if not query.strip() or self.vector_store.size == 0:
            return []
        doc_filter = list(document_ids) if document_ids is not None else None
        semantic = self.semantic_search(query, self.semantic_k, doc_filter)
        keyword = self.keyword_search(query, self.keyword_k, doc_filter)

        by_id: dict[str, RetrievedChunk] = {}
        for rank, (chunk, score) in enumerate(semantic, start=1):
            item = by_id.setdefault(chunk.chunk_id, RetrievedChunk(chunk=chunk, score=0.0))
            item.semantic_rank, item.semantic_score = rank, score
            item.retrievers.append("semantic")
        for rank, (chunk, score) in enumerate(keyword, start=1):
            item = by_id.setdefault(chunk.chunk_id, RetrievedChunk(chunk=chunk, score=0.0))
            item.keyword_rank, item.keyword_score = rank, score
            item.retrievers.append("keyword")

        fused = reciprocal_rank_fusion(
            [[c.chunk_id for c, _ in semantic], [c.chunk_id for c, _ in keyword]], k=self.rrf_k
        )
        for chunk_id, score in fused.items():
            by_id[chunk_id].score = score

        ordered = sorted(by_id.values(), key=lambda r: r.score, reverse=True)
        # Remove duplicate text (e.g. the same paragraph repeated on several pages).
        results, seen_text = [], set()
        for item in ordered:
            key = _text_key(item.chunk.text)
            if key in seen_text:
                continue
            seen_text.add(key)
            results.append(item)
            if len(results) >= top_k:
                break
        return results

    def retrieve_per_document(self, query: str, document_ids: Iterable[str],
                              per_document_k: int = 4) -> dict[str, list[RetrievedChunk]]:
        """Run hybrid retrieval separately inside each document (used for comparisons)."""
        return {
            doc_id: self.retrieve(query, top_k=per_document_k, document_ids=[doc_id])
            for doc_id in document_ids
        }

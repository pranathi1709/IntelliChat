"""Embedding, FAISS, BM25, RRF, hybrid and multi-document retrieval tests."""

from __future__ import annotations

import os

import numpy as np
import pytest

from modules.embedding_manager import EmbeddingManager
from modules.hybrid_retriever import HybridRetriever, reciprocal_rank_fusion
from modules.keyword_search import BM25Index, tokenize
from modules.text_chunker import Chunk
from modules.vector_store import SessionVectorStore
from utils.exceptions import VectorStoreError
from utils.helpers import new_id

DOC_A = [
    "Company A reported annual revenue of 120 million dollars in 2024.",
    "Company A employs 800 people across Europe and focuses on cloud software.",
    "The CEO of Company A is Maria Lopez, appointed in 2021.",
]
DOC_B = [
    "Company B annual revenue reached 95 million dollars in fiscal 2024.",
    "Company B manufactures electric bicycles in Vietnam.",
    "Company B plans an IPO next year according to its board.",
]


def _chunks(doc_id: str, name: str, texts: list[str]) -> list[Chunk]:
    return [Chunk(chunk_id=f"{doc_id}:{i}", document_id=doc_id, document_name=name,
                  page_number=i + 1, chunk_index=i, text=t) for i, t in enumerate(texts)]


@pytest.fixture
def store_with_docs(settings, embedder):
    store = SessionVectorStore(settings.vector_db_dir, new_id())
    for doc_id, name, texts in (("docA", "Company_A_Report.pdf", DOC_A), ("docB", "Company_B_Report.pdf", DOC_B)):
        chunks = _chunks(doc_id, name, texts)
        store.add(chunks, embedder.embed_documents([c.text for c in chunks]))
    return store


# --- Embeddings ---------------------------------------------------------------
def test_embedding_generation_is_normalised(embedder):
    vectors = embedder.embed_documents(["hello world", "another text"])
    assert vectors.shape == (2, 256) and vectors.dtype == np.float32
    assert np.allclose(np.linalg.norm(vectors, axis=1), 1.0)
    assert embedder.embed_query("hello").shape == (256,)


@pytest.mark.skipif(os.getenv("SKIP_MODEL_TESTS") == "1", reason="model tests disabled")
def test_real_sentence_transformer_embeddings():
    manager = EmbeddingManager("sentence-transformers/all-MiniLM-L6-v2")
    try:
        vectors = manager.embed_documents(["The cat sits on the mat.", "A feline rests on a rug.",
                                           "Quarterly revenue increased."])
    except Exception as exc:  # noqa: BLE001 - offline machines
        pytest.skip(f"embedding model unavailable: {exc}")
    assert vectors.shape == (3, 384)
    sims = vectors @ vectors.T
    assert sims[0, 1] > sims[0, 2]  # semantically similar sentences are closer


# --- FAISS ------------------------------------------------------------------------
def test_faiss_semantic_retrieval(store_with_docs, embedder):
    results = store_with_docs.search(embedder.embed_query("Who is the CEO of Company A?"), k=2)
    assert results[0][0].text == DOC_A[2]
    assert results[0][1] >= results[1][1]


def test_faiss_filter_by_document(store_with_docs, embedder):
    results = store_with_docs.search(embedder.embed_query("annual revenue"), k=5, document_ids=["docB"])
    assert results and all(c.document_id == "docB" for c, _ in results)


def test_faiss_persistence_and_reload(store_with_docs, settings, embedder):
    reloaded = SessionVectorStore(settings.vector_db_dir, store_with_docs.session_id)
    assert reloaded.size == 6
    hit = reloaded.search(embedder.embed_query("electric bicycles Vietnam"), k=1)[0][0]
    assert hit.document_name == "Company_B_Report.pdf" and hit.page_number == 2


def test_remove_document_removes_it_from_retrieval(store_with_docs, settings, embedder):
    assert store_with_docs.remove_document("docA") == 3
    results = store_with_docs.search(embedder.embed_query("Company A CEO Maria Lopez"), k=10)
    assert all(c.document_id == "docB" for c, _ in results)
    reloaded = SessionVectorStore(settings.vector_db_dir, store_with_docs.session_id)
    assert reloaded.document_ids() == {"docB"}


def test_vector_store_rejects_bad_session_and_duplicates(settings, embedder, store_with_docs):
    with pytest.raises(VectorStoreError):
        SessionVectorStore(settings.vector_db_dir, "../../etc")
    chunks = _chunks("docA", "dup.pdf", ["x y z"])
    with pytest.raises(VectorStoreError):
        store_with_docs.add(chunks, embedder.embed_documents(["x y z"]))


def test_vector_store_session_isolation(store_with_docs, settings, embedder):
    other = SessionVectorStore(settings.vector_db_dir, new_id())
    assert other.size == 0
    assert other.search(embedder.embed_query("revenue"), k=5) == []


# --- BM25 ---------------------------------------------------------------------------
def test_bm25_keyword_retrieval(store_with_docs):
    index = BM25Index(store_with_docs.chunks)
    results = index.search("IPO board", k=3)
    assert results[0][0].text == DOC_B[2]
    assert index.search("zzz nonexistent", k=3) == []
    assert BM25Index([]).search("anything", k=3) == []


def test_tokenize_removes_stopwords():
    assert tokenize("What is the Revenue of Company-A in 2024?") == ["revenue", "company", "2024"]


# --- RRF and hybrid -------------------------------------------------------------------
def test_reciprocal_rank_fusion_math():
    scores = reciprocal_rank_fusion([["a", "b", "c"], ["b", "c", "d"]], k=60)
    assert scores["b"] == pytest.approx(1 / 62 + 1 / 61)
    assert scores["a"] == pytest.approx(1 / 61)
    assert max(scores, key=scores.get) == "b"
    assert reciprocal_rank_fusion([["x", "x"]], k=60)["x"] == pytest.approx(1 / 61)


def test_hybrid_search_combines_and_preserves_metadata(store_with_docs, embedder):
    retriever = HybridRetriever(store_with_docs, embedder, semantic_k=5, keyword_k=5, rrf_k=60,
                                min_semantic_score=-1.0)  # keep all neighbours to test fusion
    results = retriever.retrieve("Maria Lopez CEO", top_k=3)
    assert len(results) == 3
    top = results[0]
    assert top.chunk.text == DOC_A[2]
    assert set(top.retrievers) == {"semantic", "keyword"}
    assert top.chunk.document_name == "Company_A_Report.pdf" and top.chunk.page_number == 3
    assert [r.score for r in results] == sorted([r.score for r in results], reverse=True)
    assert len({r.chunk.chunk_id for r in results}) == len(results)


def test_hybrid_removes_duplicate_text(settings, embedder):
    store = SessionVectorStore(settings.vector_db_dir, new_id())
    texts = ["Identical disclaimer text on every page.", "Identical disclaimer text on every page.",
             "Unique content about pricing."]
    chunks = _chunks("d", "dup.pdf", texts)
    store.add(chunks, embedder.embed_documents(texts))
    results = HybridRetriever(store, embedder).retrieve("disclaimer text", top_k=5)
    assert sum(r.chunk.text.startswith("Identical") for r in results) == 1


def test_multi_document_retrieval(store_with_docs, embedder):
    retriever = HybridRetriever(store_with_docs, embedder)
    per_doc = retriever.retrieve_per_document("annual revenue 2024", ["docA", "docB"], per_document_k=2)
    assert set(per_doc) == {"docA", "docB"}
    assert per_doc["docA"][0].chunk.text == DOC_A[0]
    assert per_doc["docB"][0].chunk.text == DOC_B[0]
    assert all(r.chunk.document_id == "docB" for r in per_doc["docB"])


def test_bm25_cache_refreshes_after_document_removal(store_with_docs, embedder):
    retriever = HybridRetriever(store_with_docs, embedder)
    assert retriever.keyword_search("Maria Lopez", k=3)
    store_with_docs.remove_document("docA")
    assert retriever.keyword_search("Maria Lopez", k=3) == []


def test_irrelevant_semantic_neighbours_are_filtered(store_with_docs, embedder):
    strict = HybridRetriever(store_with_docs, embedder, min_semantic_score=0.99)
    assert strict.semantic_search("Maria Lopez CEO", k=5) == []
    assert strict.retrieve("quantum chromodynamics", top_k=5) == []


def test_bm25_matches_terms_common_in_small_corpus():
    # "acme" occurs in half of the chunks: BM25Okapi would give it zero IDF and no hits.
    chunks = _chunks("d", "a.pdf", ["Acme revenue grew.", "Acme hired a CEO.", "Globex builds bikes.", "Globex sells."])
    hits = BM25Index(chunks).search("Who runs Acme?", k=5)
    assert {c.text for c, _ in hits} == {"Acme revenue grew.", "Acme hired a CEO."}

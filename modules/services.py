"""Wires all modules together for one browser session."""

from __future__ import annotations

from dataclasses import dataclass
from functools import lru_cache
from pathlib import Path
from typing import Any, Optional, Union

from config.settings import Settings
from database.db_manager import DatabaseManager
from modules.answer_verifier import AnswerVerifier
from modules.chat_router import ChatRouter
from modules.claude_client import ClaudeClient
from modules.conversation_memory import ConversationMemory
from modules.document_service import DocumentService
from modules.embedding_manager import EmbeddingManager
from modules.hybrid_retriever import HybridRetriever
from modules.ollama_client import OllamaClient
from modules.query_rewriter import QueryRewriter
from modules.rag_pipeline import RAGPipeline
from modules.vector_store import SessionVectorStore


@lru_cache(maxsize=16)
def _read_prompt(path: str) -> str:
    return Path(path).read_text(encoding="utf-8")


def load_prompt(settings: Settings, name: str) -> str:
    return _read_prompt(str(Path(settings.prompts_dir) / name))


LLMClient = Union[ClaudeClient, OllamaClient]


def create_llm_client(settings: Settings, *, anthropic_client: Any = None,
                      ollama_client: Any = None) -> LLMClient:
    """Pick the chat model backend from LLM_PROVIDER (claude | ollama)."""
    if settings.llm_provider == "ollama":
        return OllamaClient(settings, client=ollama_client)
    return ClaudeClient(settings, client=anthropic_client)


@dataclass
class SessionServices:
    session_id: str
    llm: LLMClient
    memory: ConversationMemory
    documents: DocumentService
    retriever: HybridRetriever
    rag: RAGPipeline
    router: ChatRouter


def build_session_services(settings: Settings, db: DatabaseManager, session_id: str, *,
                           embedder: Optional[EmbeddingManager] = None,
                           anthropic_client: Any = None,
                           ollama_client: Any = None) -> SessionServices:
    claude = create_llm_client(settings, anthropic_client=anthropic_client, ollama_client=ollama_client)
    embedder = embedder or EmbeddingManager(settings.embedding_model)
    memory = ConversationMemory(db, session_id, settings.history_max_messages)
    store = SessionVectorStore(settings.vector_db_dir, session_id)
    documents = DocumentService(settings, db, session_id, store, embedder)
    retriever = HybridRetriever(store, embedder, semantic_k=settings.semantic_top_k,
                                keyword_k=settings.keyword_top_k, rrf_k=settings.rrf_k,
                                min_semantic_score=settings.min_semantic_score)
    rewriter = QueryRewriter(claude, load_prompt(settings, "query_rewrite.txt"),
                             effort=settings.claude_helper_effort)
    verifier = AnswerVerifier(claude, load_prompt(settings, "verification_prompt.txt"),
                              effort=settings.claude_helper_effort)
    rag = RAGPipeline(
        claude, retriever, rewriter, verifier,
        system_template=load_prompt(settings, "rag_prompt.txt"),
        comparison_instructions=load_prompt(settings, "comparison_instructions.txt"),
        top_k=settings.final_top_k, per_document_k=settings.per_document_top_k,
        summary_instructions=load_prompt(settings, "summary_instructions.txt"),
        summary_chunks_per_document=settings.summary_chunks_per_document,
        summary_max_chunks=settings.summary_max_chunks,
    )
    router = ChatRouter(claude, memory, rag, load_prompt(settings, "general_chat.txt"),
                        verify_answers=settings.enable_verification)
    return SessionServices(session_id, claude, memory, documents, retriever, rag, router)

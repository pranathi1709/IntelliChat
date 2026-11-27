"""Routes user messages to General Chat or Document Chat (RAG) and persists the turn."""

from __future__ import annotations

import logging
import re
from pathlib import Path
from typing import Iterator, Optional

from database.models import ChatMode, DocumentRecord
from modules.claude_client import ClaudeClient
from modules.conversation_memory import ConversationMemory
from modules.rag_pipeline import RAGAnswer, RAGPipeline
from utils.exceptions import EmptyMessageError

logger = logging.getLogger(__name__)

MAX_MESSAGE_CHARS = 20_000

_COMPARISON_RE = re.compile(
    r"\b(compare|comparison|comparing|contrast|versus|vs\.?|differences?|differ|similarit(y|ies)|"
    r"both (documents|reports|files|papers|companies)|across (the |all )?(documents|reports|files)|"
    r"each (document|report|file)|which (one|document|report|company) (has|is|was))\b",
    re.IGNORECASE,
)


_SUMMARY_RE = re.compile(
    r"\b(summar(y|ies|ise|ize|ised|ized|ising|izing)|overview|tl;?dr|gist|key (points|takeaways)|"
    r"main (points|ideas|takeaways)|what('s| is) (this|the|that) (document|pdf|file|paper|report|book) about|"
    r"what (are|is) (these|the) (documents|pdfs|files) about|"
    r"(explain|describe|outline) (the |this |that |these |its )?(whole |entire )?"
    r"(document|pdf|file|paper|report|presentation|slides?|contents?|content)s?|"
    r"contents? of (the|this|that|these) (document|pdf|file|paper|report|presentation|slides?)|"
    r"what does (it|this|the (document|pdf|file|paper|report)) (say|contain|cover|talk about))\b",
    re.IGNORECASE,
)


def is_summary_query(question: str) -> bool:
    """Requests about the document as a whole (summaries, overviews, key points)."""
    return bool(_SUMMARY_RE.search(question or ""))


_VAGUE_WORDS = frozenset(
    """explain describe summarise summarize read check look analyse analyze review help please tell
    me us give show about document documents pdf pdfs file files paper report this that these it its
    the a an of in on what whats is are content contents details detail info information go through
    thru over can could would you kindly""".split()
)


def is_vague_query(question: str) -> bool:
    """True for requests with no specific topic, e.g. "explain" or "can you go through this?"."""
    words = re.findall(r"[a-z']+", (question or "").lower())
    return bool(words) and all(w.strip("'") in _VAGUE_WORDS for w in words)


def is_comparison_query(question: str, document_count: int) -> bool:
    """A comparison needs 2+ documents and comparison wording."""
    return document_count >= 2 and bool(_COMPARISON_RE.search(question or ""))


def _name_variants(filename: str) -> set[str]:
    stem = Path(filename).stem.lower()
    spaced = re.sub(r"[_\-.]+", " ", stem).strip()
    return {v for v in (filename.lower(), stem, spaced) if len(v) >= 3}


def documents_mentioned(question: str, documents: list[DocumentRecord]) -> list[DocumentRecord]:
    q = (question or "").lower()
    return [d for d in documents if any(v in q for v in _name_variants(d.filename))]


def validate_user_message(text: Optional[str]) -> str:
    text = (text or "").strip()
    if not text:
        raise EmptyMessageError()
    if len(text) > MAX_MESSAGE_CHARS:
        raise EmptyMessageError(f"Messages are limited to {MAX_MESSAGE_CHARS:,} characters.")
    return text


class ChatRouter:
    def __init__(self, claude: ClaudeClient, memory: ConversationMemory, rag: Optional[RAGPipeline],
                 general_system_prompt: str, *, verify_answers: bool = True):
        self.claude = claude
        self.memory = memory
        self.rag = rag
        self.general_system_prompt = general_system_prompt
        self.verify_answers = verify_answers

    def submit_user_message(self, conversation_id: str, text: str, mode: ChatMode,
                            attachments: Optional[list[str]] = None) -> str:
        """Validate and store the user's message; returns the cleaned text.

        ``attachments`` are names of files sent with the message (shown as chips in
        the chat). A message may consist of attachments only.
        """
        if attachments and not (text or "").strip():
            text = "Uploaded " + ", ".join(attachments)
        text = validate_user_message(text)
        self.memory.set_mode(conversation_id, mode)
        metadata = {"attachments": list(attachments)} if attachments else None
        self.memory.add_user_message(conversation_id, text, metadata)
        return text

    # --- General chat -------------------------------------------------------
    def stream_general_reply(self, conversation_id: str) -> Iterator[str]:
        """Stream Claude's reply to the stored history, then persist the full reply."""
        history = self.memory.get_history_for_llm(conversation_id)
        parts: list[str] = []
        for piece in self.claude.stream(self.general_system_prompt, history):
            parts.append(piece)
            yield piece
        reply = "".join(parts).strip()
        if reply:
            self.memory.add_assistant_message(conversation_id, reply, {"type": "general"})

    def general_reply(self, conversation_id: str) -> str:
        return "".join(self.stream_general_reply(conversation_id))

    # --- Document chat ------------------------------------------------------
    def document_reply(self, conversation_id: str, question: str, documents: list[DocumentRecord],
                       focus_documents: Optional[list[DocumentRecord]] = None) -> RAGAnswer:
        """Answer from the documents. ``focus_documents`` (e.g. files attached to this very
        message) restricts the answer to those documents."""
        if self.rag is None:
            raise RuntimeError("Document chat is not configured")
        history = self.memory.get_history_for_llm(conversation_id, exclude_last_user=True,
                                                  documents_only=True)
        ready = [d for d in (focus_documents or documents) if d.status == "ready"]
        mentioned = documents_mentioned(question, ready)
        # Whole-document requests ("summarize", "explain the contents", or just "explain")
        # read the entire document instead of searching for keywords.
        summary = is_summary_query(question) or is_vague_query(question)
        comparison = not summary and is_comparison_query(question, len(ready))
        if (comparison and len(mentioned) >= 2) or (summary and mentioned):
            scope = mentioned
        else:
            scope = ready
        result = self.rag.answer(question, history, scope, comparison=comparison, summary=summary,
                                 verify=self.verify_answers)
        self.memory.add_assistant_message(conversation_id, result.answer, result.to_metadata())
        return result

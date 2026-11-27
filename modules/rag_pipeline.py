"""Retrieval-Augmented Generation pipeline.

    question -> query rewriting -> hybrid retrieval (FAISS + BM25 + RRF)
             -> labelled context prompt -> Claude -> citation validation
             -> evidence verification -> answer with sources
"""

from __future__ import annotations

import logging
import re
from dataclasses import asdict, dataclass, field
from typing import Optional

from database.models import DocumentRecord
from modules.answer_verifier import AnswerVerifier, VerificationResult
from modules.claude_client import ClaudeClient
from modules.hybrid_retriever import HybridRetriever, RetrievedChunk
from modules.query_rewriter import QueryRewriter
from utils.exceptions import ClaudeError, NoDocumentsError

logger = logging.getLogger(__name__)

_CITATION_GROUP_RE = re.compile(r"\[((?:S\d+\s*[,;]\s*)*S\d+)\]")
NO_CONTEXT_ANSWER = (
    "I couldn't find information relevant to your question in the uploaded documents. "
    "Try rephrasing the question, or check that the right documents are uploaded."
)


@dataclass
class SourceReference:
    label: str
    document_id: str
    document_name: str
    page_number: int
    excerpt: str
    score: float
    retrievers: list[str] = field(default_factory=list)


@dataclass
class RAGAnswer:
    answer: str
    original_question: str
    rewritten_question: str
    sources: list[SourceReference] = field(default_factory=list)        # cited by the answer
    retrieved: list[SourceReference] = field(default_factory=list)      # everything given to Claude
    verification: Optional[VerificationResult] = None
    verification_error: Optional[str] = None
    is_comparison: bool = False
    is_summary: bool = False
    documents_without_results: list[str] = field(default_factory=list)
    invalid_citations: list[str] = field(default_factory=list)

    def to_metadata(self) -> dict:
        return {
            "type": "rag",
            "original_question": self.original_question,
            "rewritten_question": self.rewritten_question,
            "sources": [asdict(s) for s in self.sources],
            "retrieved": [asdict(s) for s in self.retrieved],
            "verification": self.verification.model_dump() if self.verification else None,
            "verification_error": self.verification_error,
            "is_comparison": self.is_comparison,
            "is_summary": self.is_summary,
            "documents_without_results": self.documents_without_results,
            "invalid_citations": self.invalid_citations,
        }


def build_context(chunks: list[RetrievedChunk]) -> tuple[str, list[SourceReference]]:
    """Label each chunk S1..Sn and render the context block given to Claude."""
    refs: list[SourceReference] = []
    blocks: list[str] = []
    for i, item in enumerate(chunks, start=1):
        label = f"S{i}"
        c = item.chunk
        refs.append(SourceReference(label=label, document_id=c.document_id, document_name=c.document_name,
                                    page_number=c.page_number, excerpt=c.text, score=round(item.score, 5),
                                    retrievers=list(item.retrievers)))
        blocks.append(f"[{label}] Document: {c.document_name} | Page: {c.page_number}\n{c.text}")
    return "\n\n---\n\n".join(blocks), refs


def validate_citations(answer: str, refs: list[SourceReference]) -> tuple[str, list[SourceReference], list[str]]:
    """Keep only citation labels that exist; return (clean answer, cited refs, invalid labels)."""
    valid = {r.label: r for r in refs}
    cited: list[str] = []
    invalid: list[str] = []

    def _replace(match: re.Match) -> str:
        labels = [l.strip() for l in re.split(r"[,;]", match.group(1))]
        kept = []
        for label in labels:
            if label in valid:
                kept.append(label)
                if label not in cited:
                    cited.append(label)
            elif label not in invalid:
                invalid.append(label)
        return "".join(f"[{l}]" for l in kept)

    cleaned = _CITATION_GROUP_RE.sub(_replace, answer)
    return cleaned, [valid[l] for l in cited], invalid


class RAGPipeline:
    def __init__(self, claude: ClaudeClient, retriever: HybridRetriever, rewriter: QueryRewriter,
                 verifier: Optional[AnswerVerifier], system_template: str, comparison_instructions: str,
                 *, top_k: int = 6, per_document_k: int = 4, max_tokens: Optional[int] = None,
                 summary_instructions: str = "", summary_chunks_per_document: int = 8,
                 summary_max_chunks: int = 16):
        self.claude = claude
        self.retriever = retriever
        self.rewriter = rewriter
        self.verifier = verifier
        self.system_template = system_template
        self.comparison_instructions = comparison_instructions
        self.top_k = top_k
        self.per_document_k = per_document_k
        self.max_tokens = max_tokens
        self.summary_instructions = summary_instructions
        self.summary_chunks_per_document = summary_chunks_per_document
        self.summary_max_chunks = summary_max_chunks

    # ------------------------------------------------------------------
    def overview_chunks(self, documents: list[DocumentRecord]) -> list[RetrievedChunk]:
        """Pick excerpts spread evenly through each document, in reading order (for summaries)."""
        per_doc = max(2, min(self.summary_chunks_per_document,
                             self.summary_max_chunks // max(1, len(documents))))
        all_chunks = self.retriever.vector_store.chunks
        selected: list[RetrievedChunk] = []
        for doc in documents:
            doc_chunks = sorted((c for c in all_chunks if c.document_id == doc.id), key=lambda c: c.chunk_index)
            if len(doc_chunks) > per_doc:
                step = (len(doc_chunks) - 1) / (per_doc - 1)
                doc_chunks = [doc_chunks[round(i * step)] for i in range(per_doc)]
            selected.extend(RetrievedChunk(chunk=c, score=0.0, retrievers=["overview"]) for c in doc_chunks)
        return selected

    def retrieve(self, query: str, documents: list[DocumentRecord], comparison: bool
                 ) -> tuple[list[RetrievedChunk], list[str]]:
        """Return (chunks, names of documents that produced no results)."""
        if not comparison:
            doc_ids = [d.id for d in documents]
            return self.retriever.retrieve(query, top_k=self.top_k, document_ids=doc_ids), []
        per_doc = self.retriever.retrieve_per_document(query, [d.id for d in documents], self.per_document_k)
        names = {d.id: d.filename for d in documents}
        chunks: list[RetrievedChunk] = []
        missing: list[str] = []
        for doc_id, results in per_doc.items():
            if results:
                chunks.extend(results)
            else:
                missing.append(names[doc_id])
        return chunks, missing

    def answer(self, question: str, history: list[dict], documents: list[DocumentRecord],
               *, comparison: bool = False, summary: bool = False, verify: bool = True) -> RAGAnswer:
        documents = [d for d in documents if d.status == "ready"]
        if not documents:
            raise NoDocumentsError()

        if summary:
            # No search needed: read excerpts from across the whole document(s).
            rewritten, missing, comparison = question, [], False
            chunks = self.overview_chunks(documents)
        else:
            rewritten = self.rewriter.rewrite(question, history)
            chunks, missing = self.retrieve(rewritten, documents, comparison)
        result = RAGAnswer(answer="", original_question=question, rewritten_question=rewritten,
                           is_comparison=comparison, is_summary=summary,
                           documents_without_results=missing)
        if not chunks:
            result.answer = NO_CONTEXT_ANSWER
            return result

        context, refs = build_context(chunks)
        result.retrieved = refs
        system = self.system_template.format(
            task_instructions=(self.summary_instructions if summary
                               else self.comparison_instructions if comparison else ""),
            document_names=", ".join(d.filename for d in documents),
            context=context,
        )
        user_content = question
        if rewritten and rewritten != question:
            user_content += f"\n\n(Standalone version of this question used for search: {rewritten})"
        if missing:
            user_content += ("\n\n(Note: no relevant excerpts were found in: " + ", ".join(missing)
                             + ". State that these documents do not contain the information.)")
        messages = history + [{"role": "user", "content": user_content}]

        response = self.claude.complete(system=system, messages=messages, max_tokens=self.max_tokens)
        answer, cited, invalid = validate_citations(response.text, refs)
        if invalid:
            logger.warning("Removed %d invented citation label(s) from the answer", len(invalid))
        result.answer, result.sources, result.invalid_citations = answer, cited, invalid

        if verify and self.verifier is not None and answer.strip():
            try:
                result.verification = self.verifier.verify(answer, context)
            except ClaudeError as exc:
                result.verification_error = exc.user_message
        return result

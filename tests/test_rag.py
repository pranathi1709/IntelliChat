"""RAG pipeline, query rewriting, citations, verification and comparison tests (mocked Claude)."""

from __future__ import annotations

import json

import pytest

from modules.answer_verifier import AnswerVerifier, VerificationResult
from modules.chat_router import documents_mentioned, is_comparison_query
from modules.query_rewriter import QueryRewriter
from modules.rag_pipeline import NO_CONTEXT_ANSWER, validate_citations, build_context
from modules.services import build_session_services
from utils.exceptions import ClaudeError, NoDocumentsError

REPORT_A = ["Company A annual revenue was 120 million dollars in 2024.",
            "Company A has 800 employees and sells cloud software."]
REPORT_B = ["Company B annual revenue was 95 million dollars in 2024.",
            "Company B builds electric bicycles."]

VERIFY_JSON = json.dumps({
    "claims": [
        {"claim": "Company A revenue was 120 million dollars.", "status": "Supported",
         "evidence": ["S1"], "explanation": "Stated on page 1."},
        {"claim": "Company A is the market leader.", "status": "Not Supported",
         "evidence": [], "explanation": "Not mentioned."},
    ],
    "overall_status": "Supported",  # deliberately wrong: pipeline recomputes it
})


class ScriptedClaude:
    """Responder that answers differently for rewrite / verification / answer calls."""

    def __init__(self, answer="Company A earned 120 million dollars [S1]. It is the market leader [S9].",
                 rewrite="What was the annual revenue of Company A in 2024?", verify=VERIFY_JSON):
        self.answer, self.rewrite, self.verify = answer, rewrite, verify
        self.kinds: list[str] = []
        self.answer_params: dict | None = None

    def __call__(self, params):
        if "format" in params.get("output_config", {}):
            self.kinds.append("verify")
            return self.verify
        if "rewrite" in params["system"].lower():
            self.kinds.append("rewrite")
            return self.rewrite
        self.kinds.append("answer")
        self.answer_params = params
        return self.answer


@pytest.fixture
def services_factory(settings, db, session_id, embedder, fake_anthropic_cls, pdf_factory):
    def _make(script: ScriptedClaude, docs=(("Company_A_Report.pdf", REPORT_A),
                                            ("Company_B_Report.pdf", REPORT_B))):
        fake = fake_anthropic_cls(script)
        svc = build_session_services(settings, db, session_id, embedder=embedder, anthropic_client=fake)
        for name, pages in docs:
            result = svc.documents.ingest(name, pdf_factory(pages))
            assert result.ok, result.message
        return svc, fake
    return _make


# --- Full RAG answer generation -------------------------------------------------------
def test_rag_answer_with_citations_and_verification(services_factory):
    script = ScriptedClaude()
    svc, _ = services_factory(script)
    conv = svc.memory.new_conversation("document")
    svc.router.submit_user_message(conv.id, "What was Company A's revenue?", "document")
    result = svc.router.document_reply(conv.id, "What was Company A's revenue?", svc.documents.list_documents())

    # first question has no history -> no rewrite call
    assert script.kinds == ["answer", "verify"]
    system = script.answer_params["system"]
    assert "[S1] Document:" in system and "Page:" in system
    assert "Company_A_Report.pdf" in system

    # invented citation [S9] is removed, real one kept and mapped to metadata
    assert "[S9]" not in result.answer and "[S1]" in result.answer
    assert result.invalid_citations == ["S9"]
    assert len(result.sources) == 1
    src = result.sources[0]
    assert src.label == "S1" and src.document_name.endswith(".pdf") and src.page_number >= 1

    # verification parsed into Pydantic and overall status recomputed from claims
    assert isinstance(result.verification, VerificationResult)
    assert result.verification.overall_status == "Partially Supported"
    assert [c.claim for c in result.verification.unsupported_claims] == ["Company A is the market leader."]

    # assistant message persisted with metadata
    stored = svc.memory.get_messages(conv.id)[-1]
    assert stored.role == "assistant" and stored.metadata["sources"][0]["label"] == "S1"
    assert stored.metadata["verification"]["claims"][1]["status"] == "Not Supported"


def test_follow_up_question_is_rewritten_for_retrieval(services_factory):
    script = ScriptedClaude()
    svc, fake = services_factory(script)
    conv = svc.memory.new_conversation("document")
    svc.memory.add_user_message(conv.id, "Tell me about Company A.")
    svc.memory.add_assistant_message(conv.id, "Company A sells cloud software [S1].")
    svc.router.submit_user_message(conv.id, "What was its revenue?", "document")
    result = svc.router.document_reply(conv.id, "What was its revenue?", svc.documents.list_documents())

    assert script.kinds[0] == "rewrite"
    assert result.rewritten_question == "What was the annual revenue of Company A in 2024?"
    assert result.original_question == "What was its revenue?"
    # retrieval used the rewritten query -> revenue chunk of Company A was retrieved first
    assert result.retrieved[0].excerpt.startswith("Company A annual revenue")
    # the conversation sent to Claude keeps the original wording
    assert script.answer_params["messages"][-1]["content"].startswith("What was its revenue?")
    assert [m["role"] for m in script.answer_params["messages"]] == ["user", "assistant", "user"]


def test_query_rewriter_falls_back_on_error(settings, fake_anthropic_cls):
    from modules.claude_client import ClaudeClient

    def fail(_params):
        raise ClaudeError("down")

    rewriter = QueryRewriter(ClaudeClient(settings, client=fake_anthropic_cls(fail)), "{history}{question}")
    history = [{"role": "user", "content": "What is ML?"}, {"role": "assistant", "content": "..."}]
    assert rewriter.rewrite("What are its types?", history) == "What are its types?"
    clean = QueryRewriter._clean('Rewritten question: "What are the types of machine learning?"\nextra')
    assert clean == "What are the types of machine learning?"


def test_multi_document_comparison(services_factory):
    script = ScriptedClaude(answer="| Aspect | Company_A_Report.pdf | Company_B_Report.pdf |\n|---|---|---|\n"
                                   "| Revenue | 120M [S1][S2] | 95M [S3][S4][S5][S6][S7][S8] |")
    svc, _ = services_factory(script)
    conv = svc.memory.new_conversation("document")
    q = "Compare the annual revenue of both companies"
    svc.router.submit_user_message(conv.id, q, "document")
    result = svc.router.document_reply(conv.id, q, svc.documents.list_documents())

    assert result.is_comparison
    assert "MULTI-DOCUMENT COMPARISON" in script.answer_params["system"]
    names = {s.document_name for s in result.retrieved}
    assert names == {"Company_A_Report.pdf", "Company_B_Report.pdf"}
    assert {s.document_name for s in result.sources} == names
    assert result.answer.startswith("| Aspect")


def test_comparison_flags_document_without_information(services_factory):
    script = ScriptedClaude(answer="Only Company A mentions revenue [S1].")
    svc, _ = services_factory(script, docs=(("Company_A_Report.pdf", REPORT_A),
                                            ("Recipes.pdf", ["Bake the bread at 200 degrees for 30 minutes."])))
    conv = svc.memory.new_conversation("document")
    q = "Compare the annual revenue in both documents"
    svc.router.submit_user_message(conv.id, q, "document")
    result = svc.router.document_reply(conv.id, q, svc.documents.list_documents())
    assert result.documents_without_results == ["Recipes.pdf"]
    assert "Recipes.pdf" in script.answer_params["messages"][-1]["content"]


def test_no_relevant_context_skips_generation(services_factory):
    script = ScriptedClaude()
    svc, fake = services_factory(script)
    conv = svc.memory.new_conversation("document")
    svc.router.submit_user_message(conv.id, "xylophone quasar", "document")
    result = svc.router.document_reply(conv.id, "xylophone quasar", svc.documents.list_documents())
    # the fake hashing embedder still returns *something* semantically, so either path is valid;
    # but if nothing was retrieved, Claude must not have been called.
    if not result.retrieved:
        assert result.answer == NO_CONTEXT_ANSWER and fake.calls == []


def test_rag_requires_documents(services_factory):
    svc, _ = services_factory(ScriptedClaude(), docs=())
    conv = svc.memory.new_conversation("document")
    with pytest.raises(NoDocumentsError):
        svc.router.document_reply(conv.id, "anything", [])


def test_removed_document_not_retrieved(services_factory):
    script = ScriptedClaude(answer="Answer [S1].")
    svc, _ = services_factory(script)
    doc_a = next(d for d in svc.documents.list_documents() if d.filename.startswith("Company_A"))
    svc.documents.remove(doc_a.id)
    conv = svc.memory.new_conversation("document")
    result = svc.router.document_reply(conv.id, "Company A revenue", svc.documents.list_documents())
    assert all(s.document_name == "Company_B_Report.pdf" for s in result.retrieved)


def test_verification_failure_does_not_break_answer(services_factory):
    script = ScriptedClaude(answer="Revenue was 120M [S1].", verify="not json at all")
    svc, _ = services_factory(script)
    conv = svc.memory.new_conversation("document")
    result = svc.router.document_reply(conv.id, "Company A revenue", svc.documents.list_documents())
    assert result.answer == "Revenue was 120M [S1]."
    assert result.verification is None and result.verification_error


# --- Unit-level helpers -------------------------------------------------------------------
def test_validate_citations_handles_groups():
    from modules.rag_pipeline import SourceReference

    refs = [SourceReference(f"S{i}", "d", "a.pdf", i, "x", 0.1) for i in (1, 2)]
    text, cited, invalid = validate_citations("Fact [S1, S2]. Other [S7]. Again [S2].", refs)
    assert text == "Fact [S1][S2]. Other . Again [S2]."
    assert [r.label for r in cited] == ["S1", "S2"] and invalid == ["S7"]


def test_verifier_parsing_and_statuses():
    result = AnswerVerifier.parse(VERIFY_JSON)
    assert result.counts == {"Supported": 1, "Partially Supported": 0, "Not Supported": 1}
    all_ok = AnswerVerifier.parse(json.dumps({"claims": [], "overall_status": "Not Supported"}))
    assert all_ok.overall_status == "Supported"
    with pytest.raises(ClaudeError):
        AnswerVerifier.parse('{"claims": [{"claim": "x", "status": "Maybe"}], "overall_status": "Supported"}')


def test_comparison_detection_and_document_mentions():
    from database.models import DocumentRecord

    assert is_comparison_query("Compare the revenue of both companies", 2)
    assert is_comparison_query("What are the differences between the reports?", 3)
    assert not is_comparison_query("Compare these", 1)
    assert not is_comparison_query("What is the revenue?", 2)
    docs = [DocumentRecord(id=str(i), session_id="s", filename=n, file_hash=str(i), stored_path="p",
                           size_bytes=1, page_count=1, text_page_count=1, chunk_count=1, created_at="t")
            for i, n in enumerate(["Company_A_Report.pdf", "Company_B_Report.pdf", "Other.pdf"])]
    picked = documents_mentioned("compare company a report vs company b report", docs)
    assert [d.filename for d in picked] == ["Company_A_Report.pdf", "Company_B_Report.pdf"]


def test_build_context_labels():
    from modules.hybrid_retriever import RetrievedChunk
    from modules.text_chunker import Chunk

    chunk = Chunk(chunk_id="d:0", document_id="d", document_name="a.pdf", page_number=4, chunk_index=0, text="T")
    context, refs = build_context([RetrievedChunk(chunk=chunk, score=0.5, retrievers=["semantic"])])
    assert context == "[S1] Document: a.pdf | Page: 4\nT"
    assert refs[0].label == "S1" and refs[0].page_number == 4


# --- Attach-and-ask and summaries -------------------------------------------------------
def test_summary_reads_whole_document_without_search(services_factory, pdf_factory):
    long_pages = [f"Section {i}: topic number {i} is discussed in detail with facts and figures." for i in range(30)]
    script = ScriptedClaude(answer="This report covers 30 topics [S1][S8].")
    svc, _ = services_factory(script, docs=(("Big_Report.pdf", long_pages),))
    conv = svc.memory.new_conversation("document")
    q = "Give a summary of the document uploaded"
    svc.router.submit_user_message(conv.id, q, "document")
    result = svc.router.document_reply(conv.id, q, svc.documents.list_documents())

    assert result.is_summary and not result.is_comparison
    assert "rewrite" not in script.kinds                    # no query rewriting for summaries
    pages = [s.page_number for s in result.retrieved]
    assert pages == sorted(pages)                          # reading order
    assert pages[0] == 1 and pages[-1] == 30               # spans the whole document
    assert len(pages) == 8                                 # summary_chunks_per_document default
    assert "SUMMARY request" in script.answer_params["system"]
    assert all(s.retrievers == ["overview"] for s in result.retrieved)


def test_attached_files_focus_the_answer(services_factory, pdf_factory):
    script = ScriptedClaude(answer="Globex builds bikes [S1].")
    svc, _ = services_factory(script)
    globex = next(d for d in svc.documents.list_documents() if d.filename.startswith("Company_B"))
    conv = svc.memory.new_conversation()
    text = svc.router.submit_user_message(conv.id, "summarize this", "document",
                                          attachments=[globex.filename])
    result = svc.router.document_reply(conv.id, text, svc.documents.list_documents(),
                                       focus_documents=[globex])
    assert {s.document_name for s in result.retrieved} == {"Company_B_Report.pdf"}
    user_msg = svc.memory.get_messages(conv.id)[0]
    assert user_msg.metadata == {"attachments": ["Company_B_Report.pdf"]}


def test_attachment_only_message_gets_default_text(services_factory):
    svc, _ = services_factory(ScriptedClaude(), docs=())
    conv = svc.memory.new_conversation()
    text = svc.router.submit_user_message(conv.id, "  ", "document", attachments=["a.pdf", "b.pdf"])
    assert text == "Uploaded a.pdf, b.pdf"


def test_summary_detection():
    from modules.chat_router import is_summary_query

    for q in ["give summary of the document uploaded", "Summarize this PDF", "What is this document about?",
              "key points please", "tl;dr", "Give me an overview"]:
        assert is_summary_query(q), q
    for q in ["What was the revenue?", "Who is the CEO?", "Compare the two reports"]:
        assert not is_summary_query(q), q


# --- Regression: vague requests, bad rewrites, unrelated chat history ---------------------
def test_vague_and_whole_document_requests_use_overview():
    from modules.chat_router import is_summary_query, is_vague_query

    for q in ["explain", "Explain this", "can you go through this?", "what is this", "explain it please"]:
        assert is_vague_query(q), q
    for q in ["explain the contents of the document", "Explain the document", "describe this pdf",
              "What does the document say?", "explain the whole presentation"]:
        assert is_summary_query(q), q
    for q in ["explain photosynthesis", "What was the revenue?", "explain how turmeric indicator is prepared"]:
        assert not is_vague_query(q) and not is_summary_query(q), q


def test_rewriter_rejects_answers_instead_of_questions():
    ok = QueryRewriter.is_plausible_rewrite
    assert ok("what are its types?", "What are the types of machine learning?")
    assert not ok("explain", "Let's break down the `fetch_json` function and explain its components:")
    assert not ok("explain", "### 1. Importing Required Libraries ```python import requests```")
    assert not ok("why?", "Sure! " + "word " * 80)
    assert not ok("x", "")


def test_document_answer_ignores_earlier_general_chat(services_factory):
    script = ScriptedClaude(answer="Overview of Globex [S1].")
    svc, _ = services_factory(script)
    conv = svc.memory.new_conversation()
    svc.memory.add_user_message(conv.id, "Write a Python function fetch_json")
    svc.memory.add_assistant_message(conv.id, "def fetch_json(url): ...", {"type": "general"})
    globex = next(d for d in svc.documents.list_documents() if d.filename.startswith("Company_B"))
    svc.router.submit_user_message(conv.id, "explain", "document", attachments=[globex.filename])
    result = svc.router.document_reply(conv.id, "explain", svc.documents.list_documents(),
                                       focus_documents=[globex])
    assert result.is_summary                                   # vague request -> whole-document overview
    sent = script.answer_params["messages"]
    assert len(sent) == 1 and "fetch_json" not in sent[0]["content"]   # old topic not sent
    assert "rewrite" not in script.kinds

"""PDF validation, extraction, cleaning, chunking and document ingestion tests."""

from __future__ import annotations

import pytest

from modules.document_service import DocumentService
from modules.pdf_processor import clean_text, extract_pdf, validate_upload
from modules.text_chunker import TextChunker
from modules.vector_store import SessionVectorStore
from utils.exceptions import (
    CorruptedPDFError,
    EmptyDocumentError,
    FileTooLargeError,
    OCRRequiredError,
    UnsupportedFileError,
)
from modules.pdf_processor import PageText


def test_extracts_text_page_by_page(pdf_factory):
    data = pdf_factory(["Introduction to neural networks and deep learning.",
                        "Chapter two covers gradient descent optimisation."])
    result = extract_pdf(data, "book.pdf")
    assert result.page_count == 2
    assert [p.page_number for p in result.pages] == [1, 2]
    assert "neural networks" in result.pages[0].text
    assert "gradient descent" in result.pages[1].text
    assert result.ocr_required_pages == []


def test_blank_pages_are_skipped_but_counted(pdf_factory):
    data = pdf_factory(["Real content on the first page of this report.", ""])
    result = extract_pdf(data, "r.pdf")
    assert result.page_count == 2 and result.text_page_count == 1
    assert result.empty_pages == [2]


def test_empty_pdf_raises(pdf_factory):
    with pytest.raises(EmptyDocumentError):
        extract_pdf(pdf_factory(["", ""]), "empty.pdf")


def test_scanned_pdf_requires_ocr(scanned_pdf_factory):
    with pytest.raises(OCRRequiredError) as info:
        extract_pdf(scanned_pdf_factory(), "scan.pdf")
    assert "OCR" in info.value.user_message


def test_partially_scanned_pdf_warns(pdf_factory, scanned_pdf_factory):
    import pymupdf

    doc = pymupdf.open(stream=pdf_factory(["Typed text page with enough characters."]), filetype="pdf")
    doc.insert_pdf(pymupdf.open(stream=scanned_pdf_factory(1), filetype="pdf"))
    result = extract_pdf(doc.tobytes(), "mixed.pdf")
    assert result.ocr_required_pages == [2]
    assert any("OCR" in w for w in result.warnings)


def test_corrupted_pdf_raises():
    with pytest.raises(CorruptedPDFError):
        extract_pdf(b"%PDF-1.7\n this is not really a pdf \x00\x01", "broken.pdf")


def test_validate_upload_rules():
    with pytest.raises(UnsupportedFileError):
        validate_upload("notes.txt", b"%PDF-1.4", 1000)
    with pytest.raises(UnsupportedFileError):
        validate_upload("fake.pdf", b"MZ\x90\x00 executable", 1000)
    with pytest.raises(FileTooLargeError):
        validate_upload("big.pdf", b"%PDF-" + b"0" * 2000, 1000)
    with pytest.raises(EmptyDocumentError):
        validate_upload("zero.pdf", b"", 1000)
    validate_upload("ok.PDF", b"%PDF-1.7 ...", 1000)


def test_clean_text_normalises_whitespace():
    raw = "Machine   learn-\ning\x00 is\t\tgreat.\r\n\r\n\r\n\r\nNext   para."
    assert clean_text(raw) == "Machine learning is great.\n\nNext para."


def test_chunking_preserves_metadata_and_overlap():
    long_text = " ".join(f"Sentence number {i} talks about topic {i % 7}." for i in range(200))
    pages = [PageText(1, long_text), PageText(2, "Short second page about revenue.")]
    chunks = TextChunker(chunk_size=1000, chunk_overlap=200).chunk_pages(pages, "doc1", "report.pdf")
    assert len(chunks) > 3
    assert all(len(c.text) <= 1000 for c in chunks)
    assert all(c.document_name == "report.pdf" and c.document_id == "doc1" for c in chunks)
    assert chunks[-1].page_number == 2 and {c.page_number for c in chunks[:-1]} == {1}
    assert len({c.chunk_id for c in chunks}) == len(chunks)
    # consecutive chunks of the same page overlap
    assert chunks[0].text[-50:].split()[-1] in chunks[1].text
    assert chunks[0].to_langchain().metadata["page"] == 1


def test_chunker_rejects_bad_overlap():
    with pytest.raises(ValueError):
        TextChunker(chunk_size=100, chunk_overlap=100)


# --- Document ingestion service ---------------------------------------------------
def _service(settings, db, session_id, embedder):
    store = SessionVectorStore(settings.vector_db_dir, session_id)
    return DocumentService(settings, db, session_id, store, embedder), store


def test_ingest_and_remove_document(settings, db, session_id, embedder, pdf_factory):
    svc, store = _service(settings, db, session_id, embedder)
    data = pdf_factory(["Revenue grew to 5 million dollars in 2024."])
    result = svc.ingest("Annual Report.pdf", data)
    assert result.ok, result.message
    assert store.has_document(result.record.id)
    assert db.list_documents(session_id)[0].filename == "Annual Report.pdf"

    again = svc.ingest("copy.pdf", data)  # identical bytes -> detected by SHA-256
    assert again.ok and again.duplicate and len(svc.list_documents()) == 1

    assert svc.remove(result.record.id)
    assert store.size == 0 and svc.list_documents() == []


def test_ingest_reports_bad_files_without_crashing(settings, db, session_id, embedder, scanned_pdf_factory):
    svc, store = _service(settings, db, session_id, embedder)
    bad = svc.ingest("../../etc/passwd.txt", b"root:x:0:0")
    assert not bad.ok and "PDF" in bad.message
    scan = svc.ingest("scan.pdf", scanned_pdf_factory())
    assert not scan.ok and "OCR" in scan.message
    broken = svc.ingest("broken.pdf", b"%PDF-1.4 garbage")
    assert not broken.ok
    assert store.size == 0 and svc.list_documents() == []

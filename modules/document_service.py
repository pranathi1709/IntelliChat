"""Document ingestion and removal for one session.

upload -> validate -> extract text (PyMuPDF) -> clean -> chunk -> embed -> FAISS
       -> metadata in SQLite (PDF bytes stay on disk, never in the database)
"""

from __future__ import annotations

import logging
from dataclasses import dataclass, field
from pathlib import Path
from typing import Optional

from config.settings import Settings
from database.db_manager import DatabaseManager
from database.models import DocumentRecord
from modules.embedding_manager import EmbeddingManager
from modules.pdf_processor import extract_pdf, validate_upload
from modules.text_chunker import TextChunker
from modules.vector_store import SessionVectorStore
from utils.exceptions import DocumentError, IntelliChatError
from utils.helpers import new_id, safe_child_path, sanitize_filename, sha256_bytes, utc_now_iso

logger = logging.getLogger(__name__)


@dataclass
class IngestResult:
    filename: str
    ok: bool
    message: str
    record: Optional[DocumentRecord] = None
    warnings: list[str] = field(default_factory=list)
    duplicate: bool = False


class DocumentService:
    def __init__(self, settings: Settings, db: DatabaseManager, session_id: str,
                 vector_store: SessionVectorStore, embedder: EmbeddingManager,
                 chunker: Optional[TextChunker] = None):
        self.settings = settings
        self.db = db
        self.session_id = session_id
        self.vector_store = vector_store
        self.embedder = embedder
        self.chunker = chunker or TextChunker(settings.chunk_size, settings.chunk_overlap)
        self.upload_dir = safe_child_path(Path(settings.upload_dir), session_id)

    def list_documents(self) -> list[DocumentRecord]:
        return self.db.list_documents(self.session_id)

    def ingest(self, filename: str, data: bytes) -> IngestResult:
        """Process one uploaded PDF. Never raises for user-caused problems."""
        display_name = sanitize_filename(filename)
        try:
            validate_upload(display_name, data, self.settings.max_upload_bytes)
            file_hash = sha256_bytes(data)
            existing = self.db.find_document_by_hash(self.session_id, file_hash)
            if existing and self.vector_store.has_document(existing.id):
                return IngestResult(display_name, True, f"'{existing.filename}' is already uploaded.",
                                    record=existing, duplicate=True)
            if existing:  # metadata without vectors (e.g. index was reset) -> rebuild cleanly
                self.remove(existing.id)
            if len(self.list_documents()) >= self.settings.max_documents_per_session:
                raise DocumentError(
                    f"You can upload up to {self.settings.max_documents_per_session} documents per session."
                )

            extraction = extract_pdf(data, display_name, self.settings.max_pdf_pages)
            doc_id = new_id()
            chunks = self.chunker.chunk_pages(extraction.pages, doc_id, display_name)
            if not chunks:
                raise DocumentError(f"No usable text chunks were produced from '{display_name}'.")
            embeddings = self.embedder.embed_documents([c.text for c in chunks])

            self.upload_dir.mkdir(parents=True, exist_ok=True)
            stored_path = safe_child_path(self.upload_dir, f"{doc_id}.pdf")
            stored_path.write_bytes(data)
            try:
                self.vector_store.add(chunks, embeddings)
                record = DocumentRecord(
                    id=doc_id, session_id=self.session_id, filename=display_name, file_hash=file_hash,
                    stored_path=str(stored_path), size_bytes=len(data), page_count=extraction.page_count,
                    text_page_count=extraction.text_page_count, chunk_count=len(chunks),
                    warnings=extraction.warnings, created_at=utc_now_iso(),
                )
                self.db.add_document(record)
            except Exception:
                # Roll back partial state so retrieval never sees half-ingested documents.
                self.vector_store.remove_document(doc_id)
                stored_path.unlink(missing_ok=True)
                raise
            msg = (f"Processed '{display_name}': {extraction.text_page_count}/{extraction.page_count} "
                   f"pages with text, {len(chunks)} chunks.")
            return IngestResult(display_name, True, msg, record=record, warnings=extraction.warnings)
        except IntelliChatError as exc:
            logger.info("Document rejected: %s", exc.__class__.__name__)
            return IngestResult(display_name, False, exc.user_message)
        except Exception as exc:  # noqa: BLE001 - malformed input must never crash the app
            logger.exception("Unexpected error while processing a document")
            return IngestResult(display_name, False,
                                f"'{display_name}' could not be processed due to an unexpected error.")

    def remove(self, document_id: str) -> bool:
        """Remove a document's vectors, metadata and stored file."""
        record = self.db.get_document(self.session_id, document_id)
        removed_vectors = self.vector_store.remove_document(document_id)
        if record is None:
            return removed_vectors > 0
        self.db.delete_document(self.session_id, document_id)
        try:
            path = safe_child_path(self.upload_dir, Path(record.stored_path).name)
            path.unlink(missing_ok=True)
        except (OSError, ValueError):
            logger.warning("Stored file for a removed document could not be deleted")
        return True

    def remove_all(self) -> int:
        docs = self.list_documents()
        for d in docs:
            self.remove(d.id)
        return len(docs)

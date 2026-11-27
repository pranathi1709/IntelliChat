"""PDF validation, page-by-page text extraction and text cleaning (PyMuPDF)."""

from __future__ import annotations

import logging
import re
import unicodedata
from dataclasses import dataclass, field

import pymupdf

from utils.exceptions import (
    CorruptedPDFError,
    EmptyDocumentError,
    FileTooLargeError,
    OCRRequiredError,
    UnsupportedFileError,
)
from utils.helpers import format_bytes

logger = logging.getLogger(__name__)

# Keep MuPDF from printing warnings about malformed files to stderr.
try:  # pragma: no cover - depends on PyMuPDF version
    pymupdf.TOOLS.mupdf_display_errors(False)
    pymupdf.TOOLS.mupdf_display_warnings(False)
except Exception:  # noqa: BLE001
    pass

PDF_MAGIC = b"%PDF-"
MIN_TEXT_CHARS_PER_PAGE = 20


@dataclass
class PageText:
    page_number: int  # 1-based, as shown to users
    text: str


@dataclass
class PDFExtractionResult:
    pages: list[PageText]
    page_count: int
    ocr_required_pages: list[int] = field(default_factory=list)
    empty_pages: list[int] = field(default_factory=list)
    warnings: list[str] = field(default_factory=list)

    @property
    def text_page_count(self) -> int:
        return len(self.pages)


def validate_upload(filename: str, data: bytes, max_bytes: int) -> None:
    """Validate the name, size and file signature of an uploaded file."""
    if not filename or not filename.lower().endswith(".pdf"):
        raise UnsupportedFileError(f"'{filename}' is not a PDF. Only .pdf files are supported.")
    if not data:
        raise EmptyDocumentError(f"'{filename}' is empty (0 bytes).")
    if len(data) > max_bytes:
        raise FileTooLargeError(
            f"'{filename}' is {format_bytes(len(data))}; the limit is {format_bytes(max_bytes)}."
        )
    # The PDF header must appear near the start of the file.
    if PDF_MAGIC not in data[:1024]:
        raise UnsupportedFileError(f"'{filename}' does not look like a valid PDF file.")


_CONTROL_CHARS = re.compile(r"[\x00-\x08\x0b\x0c\x0e-\x1f\x7f]")
_HYPHEN_BREAK = re.compile(r"(\w)-\n(\w)")
_MULTI_SPACE = re.compile(r"[ \t ]+")
_MULTI_NEWLINE = re.compile(r"\n{3,}")


def clean_text(text: str) -> str:
    """Normalise whitespace and unicode while keeping paragraph structure."""
    if not text:
        return ""
    text = unicodedata.normalize("NFKC", text)
    text = text.replace("\r\n", "\n").replace("\r", "\n")
    text = _CONTROL_CHARS.sub("", text)
    text = _HYPHEN_BREAK.sub(r"\1\2", text)          # re-join words hyphenated across lines
    text = _MULTI_SPACE.sub(" ", text)
    text = "\n".join(line.strip() for line in text.split("\n"))
    text = _MULTI_NEWLINE.sub("\n\n", text)
    return text.strip()


def extract_pdf(data: bytes, filename: str = "document.pdf", max_pages: int = 500) -> PDFExtractionResult:
    """Extract cleaned text from each page of a PDF given as bytes.

    Raises ``CorruptedPDFError`` for unreadable/encrypted files,
    ``OCRRequiredError`` for image-only PDFs and ``EmptyDocumentError`` when no
    text can be found at all.
    """
    try:
        doc = pymupdf.open(stream=data, filetype="pdf")
    except Exception as exc:  # noqa: BLE001 - PyMuPDF raises several types
        raise CorruptedPDFError(f"'{filename}' is corrupted or is not a readable PDF.") from exc

    try:
        if doc.needs_pass or doc.is_encrypted:
            raise CorruptedPDFError(f"'{filename}' is password-protected. Please upload an unlocked PDF.")
        page_count = doc.page_count
        if page_count == 0:
            raise EmptyDocumentError(f"'{filename}' has no pages.")
        if page_count > max_pages:
            raise FileTooLargeError(f"'{filename}' has {page_count} pages; the limit is {max_pages}.")

        result = PDFExtractionResult(pages=[], page_count=page_count)
        for index in range(page_count):
            page_no = index + 1
            try:
                page = doc.load_page(index)
                raw = page.get_text("text") or ""
                has_images = bool(page.get_images(full=False))
            except Exception:  # noqa: BLE001 - damaged page objects
                result.warnings.append(f"Page {page_no} could not be read and was skipped.")
                continue
            text = clean_text(raw)
            if len(text) >= MIN_TEXT_CHARS_PER_PAGE:
                result.pages.append(PageText(page_number=page_no, text=text))
            elif has_images:
                result.ocr_required_pages.append(page_no)
            else:
                result.empty_pages.append(page_no)
    except (CorruptedPDFError, EmptyDocumentError, FileTooLargeError):
        raise
    except Exception as exc:  # noqa: BLE001
        raise CorruptedPDFError(f"'{filename}' could not be processed: the file appears damaged.") from exc
    finally:
        doc.close()

    if not result.pages:
        if result.ocr_required_pages:
            raise OCRRequiredError(
                f"'{filename}' appears to be a scanned/image-only PDF. OCR is required before it "
                "can be used for question answering."
            )
        raise EmptyDocumentError(f"'{filename}' does not contain any extractable text.")

    if result.ocr_required_pages:
        pages = _summarise_pages(result.ocr_required_pages)
        result.warnings.append(
            f"{len(result.ocr_required_pages)} page(s) look scanned and need OCR; their content "
            f"was not indexed (pages {pages})."
        )
    logger.info("Extracted %d/%d text pages from a PDF", result.text_page_count, page_count)
    return result


def _summarise_pages(pages: list[int], limit: int = 10) -> str:
    shown = ", ".join(str(p) for p in pages[:limit])
    return shown + (", …" if len(pages) > limit else "")

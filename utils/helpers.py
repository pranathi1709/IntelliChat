"""Small, dependency-free helper functions shared across modules."""

from __future__ import annotations

import hashlib
import logging
import re
import uuid
from datetime import datetime, timezone
from pathlib import Path

_SESSION_ID_RE = re.compile(r"^[0-9a-f]{32}$")
_SAFE_NAME_RE = re.compile(r"[^A-Za-z0-9._ -]+")


def utc_now_iso() -> str:
    return datetime.now(timezone.utc).isoformat(timespec="seconds")


def new_id() -> str:
    """Return a random 32-character hex identifier."""
    return uuid.uuid4().hex


def is_valid_session_id(value: str | None) -> bool:
    return bool(value) and bool(_SESSION_ID_RE.match(value))


def sha256_bytes(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def sanitize_filename(name: str, max_length: int = 120) -> str:
    """Return a display-safe file name (no directories, no control characters)."""
    base = Path(name or "document.pdf").name
    base = _SAFE_NAME_RE.sub("_", base).strip(" .") or "document.pdf"
    if len(base) > max_length:
        stem, dot, ext = base.rpartition(".")
        base = (stem[: max_length - len(ext) - 1] + dot + ext) if dot else base[:max_length]
    return base


def safe_child_path(root: Path, *parts: str) -> Path:
    """Join ``parts`` under ``root`` and refuse anything that escapes it."""
    root = Path(root).resolve()
    candidate = root.joinpath(*parts).resolve()
    if root != candidate and root not in candidate.parents:
        raise ValueError("Path escapes the storage directory")
    return candidate


def truncate(text: str, limit: int = 80) -> str:
    text = " ".join((text or "").split())
    return text if len(text) <= limit else text[: limit - 1] + "…"


def make_title(text: str, limit: int = 48) -> str:
    """Build a short conversation title from the first user message."""
    title = truncate(text, limit)
    return title or "New conversation"


def format_bytes(size: int) -> str:
    value = float(size)
    for unit in ("B", "KB", "MB", "GB"):
        if value < 1024 or unit == "GB":
            return f"{value:.0f} {unit}" if unit == "B" else f"{value:.1f} {unit}"
        value /= 1024
    return f"{value:.1f} GB"


class _RedactSecretsFilter(logging.Filter):
    """Masks anything that looks like an Anthropic key before it is logged."""

    _pattern = re.compile(r"sk-ant-[A-Za-z0-9_\-]+")

    def filter(self, record: logging.LogRecord) -> bool:
        if isinstance(record.msg, str):
            record.msg = self._pattern.sub("sk-ant-***", record.msg)
        if record.args:
            record.args = tuple(
                self._pattern.sub("sk-ant-***", a) if isinstance(a, str) else a for a in record.args
            )
        return True


def configure_logging(level: str = "INFO") -> None:
    root = logging.getLogger()
    if getattr(root, "_intellichat_configured", False):
        return
    handler = logging.StreamHandler()
    handler.setFormatter(logging.Formatter("%(asctime)s %(levelname)s %(name)s: %(message)s"))
    handler.addFilter(_RedactSecretsFilter())
    root.addHandler(handler)
    root.setLevel(level.upper() if isinstance(level, str) else level)
    # Third-party libraries are noisy and may log request details.
    for noisy in ("httpx", "httpcore", "anthropic", "urllib3", "sentence_transformers", "faiss"):
        logging.getLogger(noisy).setLevel(logging.WARNING)
    root._intellichat_configured = True  # type: ignore[attr-defined]

"""Shared pytest fixtures: fake Claude API, fake embeddings, PDF factory, temp settings."""

from __future__ import annotations

import hashlib
import re
import sys
from pathlib import Path
from types import SimpleNamespace
from typing import Callable

import numpy as np
import pymupdf
import pytest

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from config.settings import load_settings  # noqa: E402
from database.db_manager import DatabaseManager  # noqa: E402
from modules.embedding_manager import EmbeddingManager  # noqa: E402
from utils.helpers import new_id  # noqa: E402


# ---------------------------------------------------------------------------
# Fake Anthropic SDK client
# ---------------------------------------------------------------------------
def _message(text: str, stop_reason: str = "end_turn"):
    return SimpleNamespace(
        content=[SimpleNamespace(type="text", text=text)],
        stop_reason=stop_reason,
        model="fake-model",
        usage=SimpleNamespace(input_tokens=10, output_tokens=5),
    )


class _FakeStream:
    def __init__(self, text: str, stop_reason: str):
        self._text, self._stop = text, stop_reason

    def __enter__(self):
        return self

    def __exit__(self, *exc):
        return False

    @property
    def text_stream(self):
        for piece in re.findall(r"\S+\s*", self._text):
            yield piece

    def get_final_message(self):
        return _message(self._text, self._stop)


class FakeAnthropic:
    """Mimics ``anthropic.Anthropic().beta.messages`` (create + stream).

    ``responder(params) -> str | Exception`` decides each reply; every request is
    recorded in ``calls`` for assertions.
    """

    def __init__(self, responder: Callable[[dict], object] | str = "Hello from Claude!",
                 stop_reason: str = "end_turn"):
        self.responder = responder if callable(responder) else (lambda _p, r=responder: r)
        self.stop_reason = stop_reason
        self.calls: list[dict] = []
        self.beta = SimpleNamespace(messages=SimpleNamespace(create=self._create, stream=self._stream))

    def _reply(self, params: dict) -> str:
        self.calls.append(params)
        result = self.responder(params)
        if isinstance(result, Exception):
            raise result
        return str(result)

    def _create(self, **params):
        return _message(self._reply(params), self.stop_reason)

    def _stream(self, **params):
        return _FakeStream(self._reply(params), self.stop_reason)


@pytest.fixture
def fake_anthropic_cls():
    return FakeAnthropic


# ---------------------------------------------------------------------------
# Fake embeddings (deterministic bag-of-words hashing; no model download)
# ---------------------------------------------------------------------------
class HashingEmbeddings:
    dim = 256

    def _vec(self, text: str) -> list[float]:
        v = np.zeros(self.dim, dtype="float32")
        for tok in re.findall(r"[a-z0-9]+", text.lower()):
            h = int(hashlib.md5(tok.encode()).hexdigest(), 16)
            v[h % self.dim] += 1.0
        return v.tolist()

    def embed_documents(self, texts):
        return [self._vec(t) for t in texts]

    def embed_query(self, text):
        return self._vec(text)


@pytest.fixture
def embedder() -> EmbeddingManager:
    return EmbeddingManager("fake-hashing", embeddings=HashingEmbeddings())


# ---------------------------------------------------------------------------
# Settings / DB / ids
# ---------------------------------------------------------------------------
@pytest.fixture
def settings(tmp_path, monkeypatch):
    for var in ("ANTHROPIC_API_KEY", "CLAUDE_MODEL", "CLAUDE_EFFORT", "ENABLE_REFUSAL_FALLBACK",
                "LLM_PROVIDER", "OLLAMA_MODEL", "OLLAMA_BASE_URL", "OLLAMA_NUM_CTX"):
        monkeypatch.delenv(var, raising=False)
    s = load_settings(
        env_file=tmp_path / "missing.env",
        anthropic_api_key="sk-ant-test-key",
        claude_model="claude-sonnet-5-5",
        data_dir=tmp_path / "data",
        upload_dir=tmp_path / "data" / "uploads",
        vector_db_dir=tmp_path / "vector_db",
        database_path=tmp_path / "data" / "test.db",
        prompts_dir=ROOT / "prompts",
    )
    s.ensure_directories()
    return s


@pytest.fixture
def db(settings):
    manager = DatabaseManager(settings.database_path)
    yield manager
    manager.close()


@pytest.fixture
def session_id() -> str:
    return new_id()


# ---------------------------------------------------------------------------
# PDF factory
# ---------------------------------------------------------------------------
def make_pdf(pages: list[str]) -> bytes:
    doc = pymupdf.open()
    for text in pages:
        page = doc.new_page()
        if text:
            page.insert_textbox(pymupdf.Rect(50, 50, 550, 800), text, fontsize=10)
    data = doc.tobytes()
    doc.close()
    return data


def make_scanned_pdf(page_count: int = 2) -> bytes:
    doc = pymupdf.open()
    pix = pymupdf.Pixmap(pymupdf.csRGB, pymupdf.IRect(0, 0, 60, 60), 0)
    pix.clear_with(200)
    for _ in range(page_count):
        page = doc.new_page()
        page.insert_image(pymupdf.Rect(50, 50, 300, 300), pixmap=pix)
    data = doc.tobytes()
    doc.close()
    return data


@pytest.fixture
def pdf_factory():
    return make_pdf


@pytest.fixture
def scanned_pdf_factory():
    return make_scanned_pdf

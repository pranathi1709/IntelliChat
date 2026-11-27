"""Free, local chat model backend using Ollama (https://ollama.com).

``OllamaClient`` has the same interface as ``ClaudeClient`` (``complete`` and
``stream``), so the chat router, query rewriter, RAG pipeline and answer
verifier work unchanged with either backend.
"""

from __future__ import annotations

import logging
import re
from typing import Any, Iterator, Optional

from config.settings import Settings
from modules.claude_client import ClaudeResponse
from utils.exceptions import ClaudeError, ProviderUnavailableError

logger = logging.getLogger(__name__)

_THINK_BLOCK_RE = re.compile(r"<think>.*?</think>\s*", re.DOTALL)


def _get(obj: Any, key: str, default: Any = None) -> Any:
    """Read a field from an Ollama response object or a plain dict."""
    if isinstance(obj, dict):
        return obj.get(key, default)
    return getattr(obj, key, default)


def strip_thinking(text: str) -> str:
    """Remove <think>…</think> reasoning that some local models (e.g. Qwen, DeepSeek) print."""
    text = _THINK_BLOCK_RE.sub("", text or "")
    if "<think>" in text:  # unterminated block (output cut off while thinking)
        text = text.split("<think>", 1)[0]
    return text.strip()


class _ThinkFilter:
    """Streaming version of ``strip_thinking`` that hides text inside <think> tags."""

    def __init__(self) -> None:
        self.buffer = ""
        self.inside = False

    def feed(self, piece: str) -> str:
        self.buffer += piece
        out = []
        while self.buffer:
            if self.inside:
                end = self.buffer.find("</think>")
                if end == -1:
                    self.buffer = self.buffer[-len("</think>"):]  # keep a possible partial tag
                    return "".join(out)
                self.buffer = self.buffer[end + len("</think>"):].lstrip()
                self.inside = False
            else:
                start = self.buffer.find("<think>")
                if start == -1:
                    # Hold back a trailing "<" fragment that could start a tag.
                    cut = self.buffer.rfind("<")
                    if cut != -1 and "<think>".startswith(self.buffer[cut:]):
                        out.append(self.buffer[:cut])
                        self.buffer = self.buffer[cut:]
                    else:
                        out.append(self.buffer)
                        self.buffer = ""
                    return "".join(out)
                out.append(self.buffer[:start])
                self.buffer = self.buffer[start + len("<think>"):]
                self.inside = True
        return "".join(out)

    def flush(self) -> str:
        rest = "" if self.inside else self.buffer
        self.buffer = ""
        return rest


class OllamaClient:
    """Chat client for a locally running Ollama server."""

    provider = "ollama"

    def __init__(self, settings: Settings, client: Any = None):
        self.settings = settings
        self._client = client

    @property
    def model(self) -> str:
        return self.settings.ollama_model

    @property
    def is_configured(self) -> bool:
        return True  # nothing to configure; availability is checked with check_status()

    def _sdk(self) -> Any:
        if self._client is None:
            import ollama

            self._client = ollama.Client(host=self.settings.ollama_base_url,
                                         timeout=self.settings.ollama_timeout_seconds)
        return self._client

    # ------------------------------------------------------------------
    def _unavailable(self) -> ProviderUnavailableError:
        return ProviderUnavailableError(
            f"Ollama is not running at {self.settings.ollama_base_url}. Install it from "
            "https://ollama.com/download, start the Ollama app (or run `ollama serve`), then try again."
        )

    def _model_missing(self) -> ClaudeError:
        return ProviderUnavailableError(
            f"The Ollama model '{self.model}' is not downloaded yet. Open a terminal and run: "
            f"ollama pull {self.model}"
        )

    def _translate(self, exc: Exception) -> ClaudeError:
        if isinstance(exc, ClaudeError):
            return exc
        if isinstance(exc, ConnectionError):  # raised by the ollama package when the server is down
            return self._unavailable()
        name = exc.__class__.__name__
        if name == "ResponseError":
            status = getattr(exc, "status_code", -1)
            message = str(getattr(exc, "error", exc))
            if status == 404 or "not found" in message.lower():
                return self._model_missing()
            return ClaudeError(f"Ollama returned an error: {message}")
        if "Timeout" in name:
            return ClaudeError(
                "The local model took too long to respond. Try a smaller model or raise "
                "OLLAMA_TIMEOUT_SECONDS in .env."
            )
        if "Connect" in name:
            return self._unavailable()
        logger.error("Unexpected Ollama error: %s", name)
        return ClaudeError("The local model failed to respond.", detail=str(exc))

    def _request(self, system: str, messages: list[dict], max_tokens: Optional[int],
                 json_schema: Optional[dict], stream: bool) -> dict:
        params: dict[str, Any] = {
            "model": self.model,
            "messages": [{"role": "system", "content": system}] + list(messages),
            "stream": stream,
            "keep_alive": self.settings.ollama_keep_alive,
            "options": {
                "num_ctx": self.settings.ollama_num_ctx,
                "num_predict": max_tokens or self.settings.claude_max_tokens,
            },
        }
        if json_schema is not None:
            params["format"] = json_schema  # constrained JSON output (Ollama >= 0.5)
            params["options"]["temperature"] = 0
        return params

    # ------------------------------------------------------------------
    def complete(self, system: str, messages: list[dict], *, max_tokens: Optional[int] = None,
                 effort: Optional[str] = None, json_schema: Optional[dict] = None) -> ClaudeResponse:
        """Return a full response. ``effort`` is accepted for interface parity and ignored."""
        try:
            response = self._sdk().chat(**self._request(system, messages, max_tokens, json_schema, False))
        except Exception as exc:  # noqa: BLE001 - translated into a user-friendly error
            raise self._translate(exc) from exc
        message = _get(response, "message", {})
        text = _get(message, "content", "") or ""
        return ClaudeResponse(
            text=strip_thinking(text),
            stop_reason=_get(response, "done_reason"),
            model=_get(response, "model", self.model),
            input_tokens=_get(response, "prompt_eval_count", 0) or 0,
            output_tokens=_get(response, "eval_count", 0) or 0,
        )

    def stream(self, system: str, messages: list[dict], *, max_tokens: Optional[int] = None,
               effort: Optional[str] = None) -> Iterator[str]:
        """Yield response text as the local model generates it."""
        think = _ThinkFilter()
        done_reason = None
        try:
            for chunk in self._sdk().chat(**self._request(system, messages, max_tokens, None, True)):
                piece = _get(_get(chunk, "message", {}), "content", "") or ""
                visible = think.feed(piece)
                if visible:
                    yield visible
                if _get(chunk, "done"):
                    done_reason = _get(chunk, "done_reason")
        except Exception as exc:  # noqa: BLE001
            raise self._translate(exc) from exc
        tail = think.flush()
        if tail:
            yield tail
        if done_reason == "length":
            yield "\n\n_(Response truncated: maximum length reached.)_"

    def warm_up(self) -> bool:
        """Load the model into memory ahead of the first question (Ollama loads on an empty chat)."""
        try:
            # Same num_ctx as real requests, otherwise Ollama reloads the model on the first question.
            self._sdk().chat(model=self.model, messages=[], keep_alive=self.settings.ollama_keep_alive,
                             options={"num_ctx": self.settings.ollama_num_ctx})
            return True
        except Exception as exc:  # noqa: BLE001 - best effort only
            logger.info("Ollama warm-up skipped: %s", exc.__class__.__name__)
            return False

    def check_status(self) -> tuple[bool, str]:
        """Quick health check used by the UI: is Ollama running and is the model pulled?"""
        try:
            if self._client is not None:
                client = self._client
            else:
                import ollama

                client = ollama.Client(host=self.settings.ollama_base_url, timeout=3)
            listing = client.list()
        except Exception as exc:  # noqa: BLE001
            return False, self._translate(exc).user_message
        names = {(_get(m, "model") or _get(m, "name") or "") for m in (_get(listing, "models", []) or [])}
        wanted = self.model if ":" in self.model else f"{self.model}:latest"
        if wanted in names or self.model in names:
            return True, f"Ollama is running with model '{self.model}'."
        return False, self._model_missing().user_message

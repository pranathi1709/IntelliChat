"""Wrapper around the official Anthropic Python SDK.

Responsibilities:
* build Messages API requests from IntelliChat settings (model, effort, max tokens)
* stream or return complete responses
* request structured JSON output (used by answer verification)
* translate SDK exceptions into user-friendly ``ClaudeError`` subclasses
* opt into server-side refusal fallbacks, and degrade gracefully when the
  configured model does not support an optional parameter
"""

from __future__ import annotations

import logging
from dataclasses import dataclass
from typing import Any, Iterator, Optional

import anthropic

from config.settings import Settings
from utils.exceptions import (
    ClaudeError,
    InvalidAPIKeyError,
    MissingAPIKeyError,
    ModelRefusalError,
    NetworkError,
    RateLimitedError,
)

logger = logging.getLogger(__name__)

FALLBACK_BETA = "server-side-fallback-2026-07-01"


@dataclass
class ClaudeResponse:
    text: str
    stop_reason: Optional[str] = None
    model: Optional[str] = None
    input_tokens: int = 0
    output_tokens: int = 0


def _extract_text(message: Any) -> str:
    parts = []
    for block in getattr(message, "content", None) or []:
        if getattr(block, "type", None) == "text":
            parts.append(block.text)
    return "".join(parts).strip()


class ClaudeClient:
    """High-level Claude API client used by all IntelliChat modules."""

    provider = "claude"

    def __init__(self, settings: Settings, client: Any = None):
        self.settings = settings
        self._client = client
        # Optional features are switched off automatically if the model rejects them.
        self._use_fallback = settings.enable_refusal_fallback
        self._use_effort = True

    # ------------------------------------------------------------------
    @property
    def model(self) -> str:
        return self.settings.claude_model

    @property
    def is_configured(self) -> bool:
        return self._client is not None or self.settings.has_api_key

    def check_status(self) -> tuple[bool, str]:
        """Cheap local check used by the UI (does not call the API)."""
        if self.is_configured:
            return True, f"Claude API key configured (model '{self.model}')."
        return False, MissingAPIKeyError().user_message

    def _sdk(self) -> Any:
        if self._client is None:
            if not self.settings.has_api_key:
                raise MissingAPIKeyError()
            self._client = anthropic.Anthropic(
                api_key=self.settings.anthropic_api_key.get_secret_value(),
                timeout=self.settings.request_timeout_seconds,
                max_retries=self.settings.max_retries,
            )
        return self._client

    def _build_params(self, system: str, messages: list[dict], *, max_tokens: Optional[int],
                      effort: Optional[str], json_schema: Optional[dict]) -> dict:
        params: dict[str, Any] = {
            "model": self.settings.claude_model,
            "max_tokens": max_tokens or self.settings.claude_max_tokens,
            "system": system,
            "messages": messages,
        }
        output_config: dict[str, Any] = {}
        effort = self.settings.claude_effort if effort is None else effort
        if effort and self._use_effort:
            output_config["effort"] = effort
        if json_schema is not None:
            output_config["format"] = {"type": "json_schema", "schema": json_schema}
        if output_config:
            params["output_config"] = output_config
        if self._use_fallback:
            params["betas"] = [FALLBACK_BETA]
            params["extra_body"] = {"fallbacks": "default"}
        return params

    def _downgrade_for(self, exc: anthropic.BadRequestError) -> bool:
        """Turn off an optional feature the model rejected. Returns True if a retry makes sense."""
        message = str(getattr(exc, "message", exc)).lower()
        if self._use_fallback and "fallback" in message:
            logger.warning("Model does not accept refusal fallbacks; disabling them.")
            self._use_fallback = False
            return True
        if self._use_effort and "effort" in message:
            logger.warning("Model does not accept the effort parameter; disabling it.")
            self._use_effort = False
            return True
        return False

    @staticmethod
    def _translate(exc: Exception) -> ClaudeError:
        if isinstance(exc, ClaudeError):
            return exc
        if isinstance(exc, anthropic.AuthenticationError):
            return InvalidAPIKeyError()
        if isinstance(exc, anthropic.PermissionDeniedError):
            return InvalidAPIKeyError("The API key does not have permission to use this model.")
        if isinstance(exc, anthropic.NotFoundError):
            return ClaudeError(
                "The configured Claude model was not found. Check CLAUDE_MODEL in your .env file."
            )
        if isinstance(exc, anthropic.RateLimitError):
            return RateLimitedError()
        if isinstance(exc, anthropic.BadRequestError):
            return ClaudeError(f"The request was rejected by the AI service: {exc.message}")
        if isinstance(exc, anthropic.APIStatusError):
            if exc.status_code >= 500 or exc.status_code == 529:
                return ClaudeError("The AI service is temporarily unavailable. Please try again shortly.")
            return ClaudeError(f"The AI service returned an error ({exc.status_code}).")
        if isinstance(exc, (anthropic.APIConnectionError, anthropic.APITimeoutError)):
            return NetworkError()
        return ClaudeError(detail=str(exc))

    @staticmethod
    def _check_stop(message: Any) -> None:
        stop_reason = getattr(message, "stop_reason", None)
        if stop_reason == "refusal":
            raise ModelRefusalError()

    # ------------------------------------------------------------------
    def complete(self, system: str, messages: list[dict], *, max_tokens: Optional[int] = None,
                 effort: Optional[str] = None, json_schema: Optional[dict] = None) -> ClaudeResponse:
        """Send a request and return the full text response."""
        for _attempt in range(3):
            params = self._build_params(system, messages, max_tokens=max_tokens, effort=effort,
                                        json_schema=json_schema)
            try:
                message = self._sdk().beta.messages.create(**params)
            except anthropic.BadRequestError as exc:
                if self._downgrade_for(exc):
                    continue
                raise self._translate(exc) from exc
            except (anthropic.APIError, ClaudeError) as exc:
                raise self._translate(exc) from exc
            self._check_stop(message)
            usage = getattr(message, "usage", None)
            return ClaudeResponse(
                text=_extract_text(message),
                stop_reason=getattr(message, "stop_reason", None),
                model=getattr(message, "model", None),
                input_tokens=getattr(usage, "input_tokens", 0) or 0,
                output_tokens=getattr(usage, "output_tokens", 0) or 0,
            )
        raise ClaudeError("The AI service rejected the request configuration.")

    def stream(self, system: str, messages: list[dict], *, max_tokens: Optional[int] = None,
               effort: Optional[str] = None) -> Iterator[str]:
        """Yield response text incrementally."""
        for _attempt in range(3):
            params = self._build_params(system, messages, max_tokens=max_tokens, effort=effort,
                                        json_schema=None)
            yielded = False
            try:
                with self._sdk().beta.messages.stream(**params) as stream:
                    for text in stream.text_stream:
                        yielded = True
                        yield text
                    final = stream.get_final_message()
            except anthropic.BadRequestError as exc:
                if not yielded and self._downgrade_for(exc):
                    continue
                raise self._translate(exc) from exc
            except (anthropic.APIError, ClaudeError) as exc:
                raise self._translate(exc) from exc
            self._check_stop(final)
            if getattr(final, "stop_reason", None) == "max_tokens":
                yield "\n\n_(Response truncated: maximum length reached.)_"
            return
        raise ClaudeError("The AI service rejected the request configuration.")

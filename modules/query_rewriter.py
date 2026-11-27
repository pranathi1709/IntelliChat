"""Conversation-aware query rewriting for document retrieval."""

from __future__ import annotations

import logging

from modules.claude_client import ClaudeClient
from modules.conversation_memory import format_history_as_text
from utils.exceptions import ClaudeError

logger = logging.getLogger(__name__)

MAX_REWRITE_CHARS = 500


class QueryRewriter:
    """Turns follow-up questions into standalone search queries.

    Example: after "What is machine learning?", the follow-up "What are its
    types?" becomes "What are the different types of machine learning?".
    The original question is still what the user sees and what is answered.
    """

    def __init__(self, claude: ClaudeClient, prompt_template: str, effort: str = "low",
                 max_history_messages: int = 6):
        self.claude = claude
        self.prompt_template = prompt_template
        self.effort = effort
        self.max_history_messages = max_history_messages

    def rewrite(self, question: str, history: list[dict]) -> str:
        question = question.strip()
        if not history:
            return question
        prompt = self.prompt_template.format(
            history=format_history_as_text(history[-self.max_history_messages:]),
            question=question,
        )
        try:
            response = self.claude.complete(
                system="You rewrite search queries. Reply with the rewritten question only.",
                messages=[{"role": "user", "content": prompt}],
                max_tokens=2000,
                effort=self.effort,
            )
        except ClaudeError as exc:
            logger.warning("Query rewriting failed (%s); using the original question.", exc.__class__.__name__)
            return question
        rewritten = self._clean(response.text)
        if not self.is_plausible_rewrite(question, rewritten):
            logger.info("Discarded an implausible query rewrite; using the original question.")
            return question
        return rewritten

    @staticmethod
    def is_plausible_rewrite(original: str, rewritten: str) -> bool:
        """Small local models sometimes answer instead of rewriting. Reject those outputs."""
        if not rewritten:
            return False
        lowered = rewritten.lower()
        if len(rewritten) > max(200, 4 * len(original) + 120):
            return False
        if any(marker in rewritten for marker in ("```", "###", "**", "\n")):
            return False
        answer_openers = ("let's", "lets ", "here's", "here is", "sure", "certainly", "of course", "i ",
                          "i'm", "the answer", "this function", "to answer")
        if lowered.startswith(answer_openers):
            return False
        return not rewritten.rstrip().endswith(":")

    @staticmethod
    def _clean(text: str) -> str:
        lines = [ln.strip() for ln in (text or "").strip().splitlines() if ln.strip()]
        if not lines:
            return ""
        line = lines[0]
        for prefix in ("Rewritten question:", "Rewritten:", "Question:"):
            if line.lower().startswith(prefix.lower()):
                line = line[len(prefix):].strip()
        line = line.strip("\"'`“”")
        return line[:MAX_REWRITE_CHARS]

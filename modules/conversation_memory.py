"""Session-scoped conversation memory backed by SQLite."""

from __future__ import annotations

from typing import Optional

from database.db_manager import DatabaseManager
from database.models import ChatMode, Conversation, Message
from utils.exceptions import DatabaseError
from utils.helpers import make_title


class ConversationMemory:
    """Stores and retrieves chat history for one browser session."""

    def __init__(self, db: DatabaseManager, session_id: str, max_messages: int = 20):
        self.db = db
        self.session_id = session_id
        self.max_messages = max_messages

    # --- conversations -------------------------------------------------
    def new_conversation(self, mode: ChatMode = "general") -> Conversation:
        return self.db.create_conversation(self.session_id, mode=mode)

    def list_conversations(self) -> list[Conversation]:
        return self.db.list_conversations(self.session_id)

    def get_conversation(self, conversation_id: str) -> Optional[Conversation]:
        return self.db.get_conversation(self.session_id, conversation_id)

    def delete_conversation(self, conversation_id: str) -> bool:
        return self.db.delete_conversation(self.session_id, conversation_id)

    def clear(self, conversation_id: str) -> int:
        removed = self.db.clear_messages(self.session_id, conversation_id)
        self.db.update_conversation(self.session_id, conversation_id, title="New conversation")
        return removed

    def set_mode(self, conversation_id: str, mode: ChatMode) -> None:
        self.db.update_conversation(self.session_id, conversation_id, mode=mode)

    # --- messages ------------------------------------------------------
    def add_user_message(self, conversation_id: str, content: str,
                         metadata: Optional[dict] = None) -> Message:
        conv = self.get_conversation(conversation_id)
        if conv is None:
            raise DatabaseError("Conversation not found for this session.")
        is_first = not self.db.get_messages(self.session_id, conversation_id, limit=1)
        msg = self.db.add_message(self.session_id, conversation_id, "user", content, metadata)
        if is_first:
            self.db.update_conversation(self.session_id, conversation_id, title=make_title(content))
        return msg

    def add_assistant_message(self, conversation_id: str, content: str,
                              metadata: Optional[dict] = None) -> Message:
        return self.db.add_message(self.session_id, conversation_id, "assistant", content, metadata)

    def update_metadata(self, message_id: str, metadata: dict) -> bool:
        return self.db.update_message_metadata(self.session_id, message_id, metadata)

    def get_messages(self, conversation_id: str) -> list[Message]:
        return self.db.get_messages(self.session_id, conversation_id)

    def get_history_for_llm(self, conversation_id: str, exclude_last_user: bool = False,
                            documents_only: bool = False) -> list[dict]:
        """Return recent history in Messages API format.

        The list always starts with a ``user`` turn and alternates roles, which
        the Messages API requires. Consecutive messages with the same role (e.g.
        after a failed request) are merged.

        ``documents_only`` drops everything up to the last General Chat reply, so
        a document question is not confused by an unrelated earlier chat topic.
        """
        messages = self.get_messages(conversation_id)
        if exclude_last_user and messages and messages[-1].role == "user":
            messages = messages[:-1]
        if documents_only:
            last_general = max((i for i, m in enumerate(messages)
                                if m.role == "assistant" and m.metadata.get("type") == "general"), default=-1)
            messages = messages[last_general + 1:]
        messages = messages[-self.max_messages:]
        history: list[dict] = []
        for m in messages:
            if not m.content.strip():
                continue
            if history and history[-1]["role"] == m.role:
                history[-1]["content"] += "\n\n" + m.content
            else:
                history.append({"role": m.role, "content": m.content})
        while history and history[0]["role"] != "user":
            history.pop(0)
        return history


def format_history_as_text(history: list[dict], max_chars_per_message: int = 600) -> str:
    """Render history compactly for prompts such as query rewriting."""
    lines = []
    for m in history:
        content = " ".join(m["content"].split())
        if len(content) > max_chars_per_message:
            content = content[:max_chars_per_message] + "…"
        lines.append(f"{m['role'].capitalize()}: {content}")
    return "\n".join(lines)

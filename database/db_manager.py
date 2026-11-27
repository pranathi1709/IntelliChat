"""SQLite persistence for conversations, messages and document metadata.

Every query that reads or writes user data is scoped by ``session_id`` so one
browser session can never see another session's conversations or documents.
PDF bytes are *not* stored here — only metadata and the path of the file on disk.
"""

from __future__ import annotations

import json
import logging
import sqlite3
import threading
from contextlib import contextmanager
from pathlib import Path
from typing import Iterator, Optional

from database.models import ChatMode, Conversation, DocumentRecord, Message, Role, User
from utils.exceptions import DatabaseError
from utils.helpers import new_id, utc_now_iso

logger = logging.getLogger(__name__)

SCHEMA = """
CREATE TABLE IF NOT EXISTS conversations (
    id          TEXT PRIMARY KEY,
    session_id  TEXT NOT NULL,
    title       TEXT NOT NULL,
    mode        TEXT NOT NULL DEFAULT 'general',
    created_at  TEXT NOT NULL,
    updated_at  TEXT NOT NULL
);
CREATE INDEX IF NOT EXISTS idx_conversations_session
    ON conversations(session_id, updated_at);

CREATE TABLE IF NOT EXISTS messages (
    id               TEXT PRIMARY KEY,
    conversation_id  TEXT NOT NULL REFERENCES conversations(id) ON DELETE CASCADE,
    session_id       TEXT NOT NULL,
    role             TEXT NOT NULL CHECK (role IN ('user', 'assistant')),
    content          TEXT NOT NULL,
    metadata_json    TEXT NOT NULL DEFAULT '{}',
    created_at       TEXT NOT NULL,
    seq              INTEGER NOT NULL
);
CREATE INDEX IF NOT EXISTS idx_messages_conversation
    ON messages(conversation_id, seq);

CREATE TABLE IF NOT EXISTS documents (
    id               TEXT PRIMARY KEY,
    session_id       TEXT NOT NULL,
    filename         TEXT NOT NULL,
    file_hash        TEXT NOT NULL,
    stored_path      TEXT NOT NULL,
    size_bytes       INTEGER NOT NULL,
    page_count       INTEGER NOT NULL,
    text_page_count  INTEGER NOT NULL,
    chunk_count      INTEGER NOT NULL,
    status           TEXT NOT NULL DEFAULT 'ready',
    warnings_json    TEXT NOT NULL DEFAULT '[]',
    error            TEXT,
    created_at       TEXT NOT NULL,
    UNIQUE (session_id, file_hash)
);
CREATE INDEX IF NOT EXISTS idx_documents_session ON documents(session_id);

-- Local user accounts. The user id doubles as the data scope (session_id) for
-- that user's conversations, messages and documents.
CREATE TABLE IF NOT EXISTS users (
    id               TEXT PRIMARY KEY,
    username         TEXT NOT NULL UNIQUE COLLATE NOCASE,
    display_name     TEXT NOT NULL,
    password_hash    TEXT NOT NULL,
    failed_attempts  INTEGER NOT NULL DEFAULT 0,
    locked_until     REAL NOT NULL DEFAULT 0,
    created_at       TEXT NOT NULL,
    last_login_at    TEXT
);

-- Login sessions. Only a SHA-256 hash of each token is stored.
CREATE TABLE IF NOT EXISTS auth_sessions (
    token_hash  TEXT PRIMARY KEY,
    user_id     TEXT NOT NULL REFERENCES users(id) ON DELETE CASCADE,
    created_at  TEXT NOT NULL,
    expires_at  REAL NOT NULL
);
CREATE INDEX IF NOT EXISTS idx_auth_sessions_user ON auth_sessions(user_id);
"""


class DatabaseManager:
    """Thin, thread-safe wrapper around a SQLite database file."""

    def __init__(self, db_path: Path | str):
        self.db_path = str(db_path)
        self._lock = threading.RLock()
        if self.db_path != ":memory:":
            Path(self.db_path).parent.mkdir(parents=True, exist_ok=True)
        # A single shared connection keeps ":memory:" databases usable in tests.
        try:
            self._conn = sqlite3.connect(self.db_path, check_same_thread=False, timeout=10)
            self._conn.row_factory = sqlite3.Row
            self._conn.execute("PRAGMA foreign_keys = ON")
            if self.db_path != ":memory:":
                self._conn.execute("PRAGMA journal_mode = WAL")
            self._conn.executescript(SCHEMA)
            self._conn.commit()
        except sqlite3.Error as exc:
            logger.error("Database initialisation failed: %s", exc.__class__.__name__)
            raise DatabaseError(detail=str(exc)) from exc

    # ------------------------------------------------------------------
    @contextmanager
    def _tx(self) -> Iterator[sqlite3.Connection]:
        with self._lock:
            try:
                yield self._conn
                self._conn.commit()
            except sqlite3.Error as exc:
                self._conn.rollback()
                logger.error("Database operation failed: %s", exc.__class__.__name__)
                raise DatabaseError(detail=str(exc)) from exc

    def close(self) -> None:
        with self._lock:
            self._conn.close()

    # ------------------------------------------------------------------
    # Conversations
    # ------------------------------------------------------------------
    def create_conversation(self, session_id: str, title: str = "New conversation",
                            mode: ChatMode = "general") -> Conversation:
        now = utc_now_iso()
        conv = Conversation(id=new_id(), session_id=session_id, title=title, mode=mode,
                            created_at=now, updated_at=now)
        with self._tx() as conn:
            conn.execute(
                "INSERT INTO conversations (id, session_id, title, mode, created_at, updated_at) "
                "VALUES (?, ?, ?, ?, ?, ?)",
                (conv.id, conv.session_id, conv.title, conv.mode, conv.created_at, conv.updated_at),
            )
        return conv

    def get_conversation(self, session_id: str, conversation_id: str) -> Optional[Conversation]:
        with self._tx() as conn:
            row = conn.execute(
                "SELECT * FROM conversations WHERE id = ? AND session_id = ?",
                (conversation_id, session_id),
            ).fetchone()
        return Conversation(**dict(row)) if row else None

    def list_conversations(self, session_id: str, limit: int = 50) -> list[Conversation]:
        with self._tx() as conn:
            rows = conn.execute(
                "SELECT * FROM conversations WHERE session_id = ? "
                "ORDER BY updated_at DESC, created_at DESC LIMIT ?",
                (session_id, limit),
            ).fetchall()
        return [Conversation(**dict(r)) for r in rows]

    def update_conversation(self, session_id: str, conversation_id: str, *,
                            title: Optional[str] = None, mode: Optional[ChatMode] = None) -> None:
        fields, params = ["updated_at = ?"], [utc_now_iso()]
        if title is not None:
            fields.append("title = ?")
            params.append(title)
        if mode is not None:
            fields.append("mode = ?")
            params.append(mode)
        params += [conversation_id, session_id]
        with self._tx() as conn:
            conn.execute(
                f"UPDATE conversations SET {', '.join(fields)} WHERE id = ? AND session_id = ?",
                params,
            )

    def delete_conversation(self, session_id: str, conversation_id: str) -> bool:
        with self._tx() as conn:
            cur = conn.execute(
                "DELETE FROM conversations WHERE id = ? AND session_id = ?",
                (conversation_id, session_id),
            )
        return cur.rowcount > 0

    # ------------------------------------------------------------------
    # Messages
    # ------------------------------------------------------------------
    def add_message(self, session_id: str, conversation_id: str, role: Role, content: str,
                    metadata: Optional[dict] = None) -> Message:
        if self.get_conversation(session_id, conversation_id) is None:
            raise DatabaseError("Conversation not found for this session.")
        msg = Message(id=new_id(), conversation_id=conversation_id, role=role, content=content,
                      metadata=metadata or {}, created_at=utc_now_iso())
        with self._tx() as conn:
            seq = conn.execute(
                "SELECT COALESCE(MAX(seq), 0) + 1 FROM messages WHERE conversation_id = ?",
                (conversation_id,),
            ).fetchone()[0]
            conn.execute(
                "INSERT INTO messages (id, conversation_id, session_id, role, content, "
                "metadata_json, created_at, seq) VALUES (?, ?, ?, ?, ?, ?, ?, ?)",
                (msg.id, conversation_id, session_id, role, content,
                 json.dumps(msg.metadata, default=str), msg.created_at, seq),
            )
            conn.execute(
                "UPDATE conversations SET updated_at = ? WHERE id = ? AND session_id = ?",
                (msg.created_at, conversation_id, session_id),
            )
        return msg

    def get_messages(self, session_id: str, conversation_id: str,
                     limit: Optional[int] = None) -> list[Message]:
        with self._tx() as conn:
            rows = conn.execute(
                "SELECT * FROM messages WHERE conversation_id = ? AND session_id = ? ORDER BY seq",
                (conversation_id, session_id),
            ).fetchall()
        messages = [
            Message(id=r["id"], conversation_id=r["conversation_id"], role=r["role"],
                    content=r["content"], metadata=json.loads(r["metadata_json"] or "{}"),
                    created_at=r["created_at"])
            for r in rows
        ]
        return messages[-limit:] if limit else messages

    def update_message_metadata(self, session_id: str, message_id: str, metadata: dict) -> bool:
        with self._tx() as conn:
            cur = conn.execute(
                "UPDATE messages SET metadata_json = ? WHERE id = ? AND session_id = ?",
                (json.dumps(metadata, default=str), message_id, session_id),
            )
        return cur.rowcount > 0

    def clear_messages(self, session_id: str, conversation_id: str) -> int:
        with self._tx() as conn:
            cur = conn.execute(
                "DELETE FROM messages WHERE conversation_id = ? AND session_id = ?",
                (conversation_id, session_id),
            )
        return cur.rowcount

    # ------------------------------------------------------------------
    # Documents
    # ------------------------------------------------------------------
    def add_document(self, record: DocumentRecord) -> DocumentRecord:
        with self._tx() as conn:
            conn.execute(
                "INSERT INTO documents (id, session_id, filename, file_hash, stored_path, size_bytes, "
                "page_count, text_page_count, chunk_count, status, warnings_json, error, created_at) "
                "VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)",
                (record.id, record.session_id, record.filename, record.file_hash, record.stored_path,
                 record.size_bytes, record.page_count, record.text_page_count, record.chunk_count,
                 record.status, json.dumps(record.warnings), record.error, record.created_at),
            )
        return record

    @staticmethod
    def _row_to_document(row: sqlite3.Row) -> DocumentRecord:
        data = dict(row)
        data["warnings"] = json.loads(data.pop("warnings_json") or "[]")
        return DocumentRecord(**data)

    def list_documents(self, session_id: str) -> list[DocumentRecord]:
        with self._tx() as conn:
            rows = conn.execute(
                "SELECT * FROM documents WHERE session_id = ? ORDER BY created_at, filename",
                (session_id,),
            ).fetchall()
        return [self._row_to_document(r) for r in rows]

    def get_document(self, session_id: str, document_id: str) -> Optional[DocumentRecord]:
        with self._tx() as conn:
            row = conn.execute(
                "SELECT * FROM documents WHERE id = ? AND session_id = ?",
                (document_id, session_id),
            ).fetchone()
        return self._row_to_document(row) if row else None

    def find_document_by_hash(self, session_id: str, file_hash: str) -> Optional[DocumentRecord]:
        with self._tx() as conn:
            row = conn.execute(
                "SELECT * FROM documents WHERE session_id = ? AND file_hash = ?",
                (session_id, file_hash),
            ).fetchone()
        return self._row_to_document(row) if row else None

    def delete_document(self, session_id: str, document_id: str) -> bool:
        with self._tx() as conn:
            cur = conn.execute(
                "DELETE FROM documents WHERE id = ? AND session_id = ?",
                (document_id, session_id),
            )
        return cur.rowcount > 0

    # ------------------------------------------------------------------
    # Users and login sessions
    # ------------------------------------------------------------------
    @staticmethod
    def _row_to_user(row: sqlite3.Row) -> User:
        return User(**{k: row[k] for k in row.keys()})

    def create_user(self, user_id: str, username: str, display_name: str, password_hash: str) -> User:
        now = utc_now_iso()
        try:
            with self._tx() as conn:
                conn.execute(
                    "INSERT INTO users (id, username, display_name, password_hash, created_at) "
                    "VALUES (?, ?, ?, ?, ?)",
                    (user_id, username, display_name, password_hash, now),
                )
        except DatabaseError as exc:
            if "UNIQUE" in (exc.detail or ""):
                raise DatabaseError("That username is already taken.", detail=exc.detail) from exc
            raise
        return self.get_user_by_id(user_id)  # type: ignore[return-value]

    def get_user_by_username(self, username: str) -> Optional[User]:
        with self._tx() as conn:
            row = conn.execute("SELECT * FROM users WHERE username = ?", (username,)).fetchone()
        return self._row_to_user(row) if row else None

    def get_user_by_id(self, user_id: str) -> Optional[User]:
        with self._tx() as conn:
            row = conn.execute("SELECT * FROM users WHERE id = ?", (user_id,)).fetchone()
        return self._row_to_user(row) if row else None

    def record_login_failure(self, user_id: str, failed_attempts: int, locked_until: float) -> None:
        with self._tx() as conn:
            conn.execute("UPDATE users SET failed_attempts = ?, locked_until = ? WHERE id = ?",
                         (failed_attempts, locked_until, user_id))

    def record_login_success(self, user_id: str) -> None:
        with self._tx() as conn:
            conn.execute("UPDATE users SET failed_attempts = 0, locked_until = 0, last_login_at = ? "
                         "WHERE id = ?", (utc_now_iso(), user_id))

    def create_auth_session(self, token_hash: str, user_id: str, expires_at: float) -> None:
        with self._tx() as conn:
            conn.execute("INSERT INTO auth_sessions (token_hash, user_id, created_at, expires_at) "
                         "VALUES (?, ?, ?, ?)", (token_hash, user_id, utc_now_iso(), expires_at))

    def get_auth_session(self, token_hash: str) -> Optional[tuple[str, float]]:
        with self._tx() as conn:
            row = conn.execute("SELECT user_id, expires_at FROM auth_sessions WHERE token_hash = ?",
                               (token_hash,)).fetchone()
        return (row["user_id"], row["expires_at"]) if row else None

    def delete_auth_session(self, token_hash: str) -> None:
        with self._tx() as conn:
            conn.execute("DELETE FROM auth_sessions WHERE token_hash = ?", (token_hash,))

    def delete_expired_auth_sessions(self, now: float) -> int:
        with self._tx() as conn:
            cur = conn.execute("DELETE FROM auth_sessions WHERE expires_at < ?", (now,))
        return cur.rowcount

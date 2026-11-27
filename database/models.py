"""Pydantic models for rows stored in SQLite."""

from __future__ import annotations

from typing import Any, Literal, Optional

from pydantic import BaseModel, Field

Role = Literal["user", "assistant"]
ChatMode = Literal["general", "document"]


class Conversation(BaseModel):
    id: str
    session_id: str
    title: str
    mode: ChatMode = "general"
    created_at: str
    updated_at: str


class Message(BaseModel):
    id: str
    conversation_id: str
    role: Role
    content: str
    metadata: dict[str, Any] = Field(default_factory=dict)
    created_at: str


class DocumentRecord(BaseModel):
    id: str
    session_id: str
    filename: str
    file_hash: str
    stored_path: str
    size_bytes: int
    page_count: int
    text_page_count: int
    chunk_count: int
    status: Literal["ready", "failed"] = "ready"
    warnings: list[str] = Field(default_factory=list)
    created_at: str
    error: Optional[str] = None


class User(BaseModel):
    id: str
    username: str
    display_name: str
    password_hash: str
    failed_attempts: int = 0
    locked_until: float = 0.0
    created_at: str
    last_login_at: Optional[str] = None

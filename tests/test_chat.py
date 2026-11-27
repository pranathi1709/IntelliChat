"""General chat, Claude client, conversation memory, session isolation and database tests."""

from __future__ import annotations

import anthropic
import httpx2 as httpx  # anthropic SDK >= 1.0 is built on httpx2
import pytest

from database.models import DocumentRecord
from modules.chat_router import ChatRouter, validate_user_message
from modules.claude_client import FALLBACK_BETA, ClaudeClient
from modules.conversation_memory import ConversationMemory
from utils.exceptions import (
    ClaudeError,
    DatabaseError,
    EmptyMessageError,
    InvalidAPIKeyError,
    MissingAPIKeyError,
    ModelRefusalError,
    NetworkError,
    RateLimitedError,
)
from utils.helpers import new_id, utc_now_iso

SYSTEM = "You are a test assistant."


def _status_error(cls, status: int, message: str = "error"):
    request = httpx.Request("POST", "https://api.anthropic.com/v1/messages")
    response = httpx.Response(status, request=request, json={"error": {"message": message}})
    return cls(message, response=response, body={"error": {"message": message}})


def _router(settings, db, session_id, fake):
    claude = ClaudeClient(settings, client=fake)
    memory = ConversationMemory(db, session_id, max_messages=settings.history_max_messages)
    return ChatRouter(claude, memory, rag=None, general_system_prompt=SYSTEM), memory


# --- General chat with mocked API -------------------------------------------
def test_general_chat_streams_and_persists(settings, db, session_id, fake_anthropic_cls):
    fake = fake_anthropic_cls("Machine learning is a field of AI.")
    router, memory = _router(settings, db, session_id, fake)
    conv = memory.new_conversation()

    router.submit_user_message(conv.id, "What is machine learning?", "general")
    reply = router.general_reply(conv.id)

    assert reply.strip() == "Machine learning is a field of AI."
    call = fake.calls[0]
    assert call["model"] == "claude-sonnet-5-5"
    assert call["system"] == SYSTEM
    assert call["messages"] == [{"role": "user", "content": "What is machine learning?"}]
    assert call["betas"] == [FALLBACK_BETA]
    assert call["output_config"] == {"effort": "medium"}
    stored = memory.get_messages(conv.id)
    assert [m.role for m in stored] == ["user", "assistant"]
    assert memory.get_conversation(conv.id).title == "What is machine learning?"


def test_follow_up_includes_conversation_history(settings, db, session_id, fake_anthropic_cls):
    replies = iter(["ML is learning from data.", "Supervised, unsupervised and reinforcement."])
    fake = fake_anthropic_cls(lambda _p: next(replies))
    router, memory = _router(settings, db, session_id, fake)
    conv = memory.new_conversation()

    router.submit_user_message(conv.id, "What is machine learning?", "general")
    router.general_reply(conv.id)
    router.submit_user_message(conv.id, "What are its types?", "general")
    router.general_reply(conv.id)

    second = fake.calls[1]["messages"]
    assert [m["role"] for m in second] == ["user", "assistant", "user"]
    assert second[0]["content"] == "What is machine learning?"
    assert second[1]["content"] == "ML is learning from data."
    assert second[2]["content"] == "What are its types?"


def test_history_is_trimmed_and_starts_with_user(settings, db, session_id):
    memory = ConversationMemory(db, session_id, max_messages=3)
    conv = memory.new_conversation()
    for i in range(3):
        memory.add_user_message(conv.id, f"q{i}")
        memory.add_assistant_message(conv.id, f"a{i}")
    history = memory.get_history_for_llm(conv.id)
    assert history[0]["role"] == "user"
    assert len(history) <= 3
    assert history[-1] == {"role": "assistant", "content": "a2"}


def test_consecutive_user_messages_are_merged(settings, db, session_id):
    memory = ConversationMemory(db, session_id)
    conv = memory.new_conversation()
    memory.add_user_message(conv.id, "first (request failed)")
    memory.add_user_message(conv.id, "second")
    assert memory.get_history_for_llm(conv.id) == [
        {"role": "user", "content": "first (request failed)\n\nsecond"}
    ]


def test_new_conversations_do_not_share_history(settings, db, session_id, fake_anthropic_cls):
    fake = fake_anthropic_cls("ok")
    router, memory = _router(settings, db, session_id, fake)
    c1, c2 = memory.new_conversation(), memory.new_conversation()
    router.submit_user_message(c1.id, "secret topic A", "general")
    router.general_reply(c1.id)
    router.submit_user_message(c2.id, "hello", "general")
    router.general_reply(c2.id)
    assert fake.calls[1]["messages"] == [{"role": "user", "content": "hello"}]


def test_clear_conversation(settings, db, session_id):
    memory = ConversationMemory(db, session_id)
    conv = memory.new_conversation()
    memory.add_user_message(conv.id, "hi")
    memory.add_assistant_message(conv.id, "hello")
    assert memory.clear(conv.id) == 2
    assert memory.get_messages(conv.id) == []


def test_empty_message_rejected(settings, db, session_id, fake_anthropic_cls):
    router, memory = _router(settings, db, session_id, fake_anthropic_cls())
    conv = memory.new_conversation()
    with pytest.raises(EmptyMessageError):
        router.submit_user_message(conv.id, "   \n ", "general")
    with pytest.raises(EmptyMessageError):
        validate_user_message(None)
    assert memory.get_messages(conv.id) == []


# --- Session isolation --------------------------------------------------------
def test_sessions_cannot_see_each_other(settings, db):
    alice, bob = ConversationMemory(db, new_id()), ConversationMemory(db, new_id())
    conv = alice.new_conversation()
    alice.add_user_message(conv.id, "alice private")

    assert bob.list_conversations() == []
    assert bob.get_conversation(conv.id) is None
    assert bob.get_messages(conv.id) == []
    with pytest.raises(DatabaseError):
        bob.add_user_message(conv.id, "intrusion")
    assert bob.delete_conversation(conv.id) is False
    assert len(alice.get_messages(conv.id)) == 1


# --- Database operations --------------------------------------------------------
def test_database_conversation_and_message_crud(db, session_id):
    conv = db.create_conversation(session_id, title="T", mode="document")
    db.add_message(session_id, conv.id, "user", "q", {"x": 1})
    db.add_message(session_id, conv.id, "assistant", "a", {"sources": [{"label": "S1"}]})
    msgs = db.get_messages(session_id, conv.id)
    assert [m.content for m in msgs] == ["q", "a"]
    assert msgs[1].metadata == {"sources": [{"label": "S1"}]}
    db.update_conversation(session_id, conv.id, title="Renamed")
    assert db.get_conversation(session_id, conv.id).title == "Renamed"
    assert db.delete_conversation(session_id, conv.id)
    assert db.get_messages(session_id, conv.id) == []  # cascade


def test_database_document_metadata(db, session_id):
    record = DocumentRecord(id=new_id(), session_id=session_id, filename="a.pdf", file_hash="h1",
                            stored_path="/tmp/a.pdf", size_bytes=10, page_count=2, text_page_count=2,
                            chunk_count=3, warnings=["w"], created_at=utc_now_iso())
    db.add_document(record)
    assert db.find_document_by_hash(session_id, "h1").id == record.id
    assert db.list_documents(new_id()) == []
    assert db.list_documents(session_id)[0].warnings == ["w"]
    assert db.delete_document(session_id, record.id)
    assert db.get_document(session_id, record.id) is None


# --- Claude client error handling -------------------------------------------------
def test_missing_api_key(settings):
    settings.anthropic_api_key = None
    client = ClaudeClient(settings)
    assert not client.is_configured
    with pytest.raises(MissingAPIKeyError):
        client.complete(SYSTEM, [{"role": "user", "content": "hi"}])


@pytest.mark.parametrize(
    "exc,expected",
    [
        (lambda: _status_error(anthropic.AuthenticationError, 401), InvalidAPIKeyError),
        (lambda: _status_error(anthropic.RateLimitError, 429), RateLimitedError),
        (lambda: _status_error(anthropic.InternalServerError, 500), ClaudeError),
        (lambda: anthropic.APIConnectionError(request=httpx.Request("POST", "https://x")), NetworkError),
    ],
)
def test_api_errors_are_translated(settings, fake_anthropic_cls, exc, expected):
    fake = fake_anthropic_cls(lambda _p: exc())
    with pytest.raises(expected) as info:
        ClaudeClient(settings, client=fake).complete(SYSTEM, [{"role": "user", "content": "hi"}])
    assert "sk-ant" not in info.value.user_message


def test_unsupported_fallback_parameter_is_dropped(settings, fake_anthropic_cls):
    def responder(params):
        if "betas" in params:
            return _status_error(anthropic.BadRequestError, 400, "fallbacks is not supported for this model")
        return "works"

    fake = fake_anthropic_cls(responder)
    client = ClaudeClient(settings, client=fake)
    assert client.complete(SYSTEM, [{"role": "user", "content": "hi"}]).text == "works"
    assert len(fake.calls) == 2 and "betas" not in fake.calls[1]


def test_refusal_raises(settings, fake_anthropic_cls):
    fake = fake_anthropic_cls("", stop_reason="refusal")
    with pytest.raises(ModelRefusalError):
        ClaudeClient(settings, client=fake).complete(SYSTEM, [{"role": "user", "content": "x"}])


def test_effort_can_be_disabled_via_settings(settings, fake_anthropic_cls):
    settings.claude_effort = ""
    settings.enable_refusal_fallback = False
    fake = fake_anthropic_cls("ok")
    ClaudeClient(settings, client=fake).complete(SYSTEM, [{"role": "user", "content": "x"}])
    assert "output_config" not in fake.calls[0] and "betas" not in fake.calls[0]


def test_settings_placeholders_and_validation(tmp_path):
    from config.settings import load_settings

    s = load_settings(env_file=tmp_path / "none.env", anthropic_api_key="your_api_key_here",
                      claude_model="your_supported_claude_model_id")
    assert s.anthropic_api_key is None and s.claude_model == "claude-sonnet-5-5"
    assert "sk-" not in repr(load_settings(env_file=tmp_path / "none.env", anthropic_api_key="sk-ant-secret"))
    with pytest.raises(ValueError):
        load_settings(env_file=tmp_path / "none.env", chunk_size=200, chunk_overlap=300)


def test_streamlit_app_file_compiles():
    """The UI script isn't imported by other tests, so at least make sure it parses."""
    import py_compile
    from pathlib import Path

    py_compile.compile(str(Path(__file__).resolve().parent.parent / "app.py"), doraise=True)


def test_update_message_metadata_is_session_scoped(db):
    from utils.helpers import new_id as _new

    sid, other = _new(), _new()
    conv = db.create_conversation(sid)
    msg = db.add_message(sid, conv.id, "assistant", "a", {"x": 1})
    assert not db.update_message_metadata(other, msg.id, {"x": 2})
    assert db.update_message_metadata(sid, msg.id, {"x": 3})
    assert db.get_messages(sid, conv.id)[0].metadata == {"x": 3}

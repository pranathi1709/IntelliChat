"""Tests for local accounts: sign up, log in, lockout, login sessions and data isolation."""

from __future__ import annotations

import sqlite3

import pytest

from modules.auth import (
    INVALID_LOGIN,
    AuthService,
    hash_password,
    hash_token,
    verify_password,
)
from modules.conversation_memory import ConversationMemory
from utils.exceptions import AuthError


class FakeClock:
    def __init__(self, now: float = 1_000_000.0):
        self.now = now

    def __call__(self) -> float:
        return self.now


@pytest.fixture
def clock():
    return FakeClock()


@pytest.fixture
def auth(db, clock):
    return AuthService(db, session_days=7, max_attempts=3, lockout_minutes=5, clock=clock)


def test_password_hashing_roundtrip():
    stored = hash_password("correct horse 9")
    assert stored.startswith("scrypt$") and "correct horse" not in stored
    assert verify_password("correct horse 9", stored)
    assert not verify_password("Correct horse 9", stored)
    assert hash_password("same pass 1") != hash_password("same pass 1")  # random salt
    assert not verify_password("x", "garbage") and not verify_password("x", "md5$1$2$3$4$5")


def test_sign_up_and_log_in(auth):
    created = auth.sign_up("Priya_R", "secret123", "secret123", display_name="  Priya  ")
    assert created.user.display_name == "Priya" and created.token
    assert auth.user_for_token(created.token).id == created.user.id

    logged_in = auth.log_in("priya_r", "secret123")          # usernames are case-insensitive
    assert logged_in.user.id == created.user.id and logged_in.token != created.token


@pytest.mark.parametrize("username,password,confirm,message", [
    ("ab", "secret123", "secret123", "3–32"),
    ("bad name!", "secret123", "secret123", "3–32"),
    ("goodname", "short1", "short1", "at least 8"),
    ("goodname", "lettersonly", "lettersonly", "letter and one number"),
    ("goodname", "secret123", "secret124", "do not match"),
])
def test_sign_up_validation(auth, username, password, confirm, message):
    with pytest.raises(AuthError) as info:
        auth.sign_up(username, password, confirm)
    assert message in info.value.user_message


def test_duplicate_username_rejected(auth):
    auth.sign_up("sam", "secret123", "secret123")
    with pytest.raises(AuthError) as info:
        auth.sign_up("SAM", "another123", "another123")
    assert "taken" in info.value.user_message


def test_login_errors_do_not_reveal_which_part_was_wrong(auth):
    auth.sign_up("sam", "secret123", "secret123")
    with pytest.raises(AuthError) as wrong_password:
        auth.log_in("sam", "nope12345")
    with pytest.raises(AuthError) as unknown_user:
        auth.log_in("nobody", "secret123")
    assert wrong_password.value.user_message == unknown_user.value.user_message == INVALID_LOGIN


def test_lockout_after_repeated_failures(auth, clock):
    auth.sign_up("sam", "secret123", "secret123")
    for _ in range(2):
        with pytest.raises(AuthError):
            auth.log_in("sam", "wrong1234")
    with pytest.raises(AuthError) as info:
        auth.log_in("sam", "wrong1234")                       # third failure locks the account
    assert "locked" in info.value.user_message
    with pytest.raises(AuthError) as info:
        auth.log_in("sam", "secret123")                       # even the right password waits
    assert "Too many failed attempts" in info.value.user_message
    clock.now += 5 * 60 + 1
    assert auth.log_in("sam", "secret123").user.username == "sam"


def test_tokens_expire_and_log_out(auth, clock):
    token = auth.sign_up("sam", "secret123", "secret123").token
    auth.log_out(token)
    assert auth.user_for_token(token) is None

    token = auth.log_in("sam", "secret123").token
    clock.now += 7 * 86400 + 1
    assert auth.user_for_token(token) is None
    assert auth.user_for_token(None) is None and auth.user_for_token("made-up") is None


def test_only_token_hashes_are_stored(auth, db):
    token = auth.sign_up("sam", "secret123", "secret123").token
    conn = sqlite3.connect(db.db_path)
    stored = [r[0] for r in conn.execute("SELECT token_hash FROM auth_sessions")]
    conn.close()
    assert stored == [hash_token(token)] and token not in stored


def test_each_account_sees_only_its_own_chats(auth, db):
    alice = auth.sign_up("alice", "secret123", "secret123").user
    bob = auth.sign_up("bob", "secret123", "secret123").user
    alice_memory, bob_memory = ConversationMemory(db, alice.id), ConversationMemory(db, bob.id)
    conv = alice_memory.new_conversation()
    alice_memory.add_user_message(conv.id, "alice's private question")
    assert bob_memory.list_conversations() == []
    assert bob_memory.get_messages(conv.id) == []

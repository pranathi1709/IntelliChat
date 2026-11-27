"""Local user accounts: sign up, log in, log out.

Security choices:
* Passwords are hashed with scrypt (memory-hard, from Python's standard library)
  using a random 16-byte salt per user. Plain passwords are never stored or logged.
* Login sessions use random 256-bit tokens. Only the SHA-256 hash of a token is
  stored, so a copy of the database cannot be used to log in.
* Accounts are locked for a few minutes after repeated wrong passwords.
* Login errors never reveal whether a username exists.
* Each user's id is used as the data scope for their chats, documents and vector
  index, so accounts cannot see each other's data.
"""

from __future__ import annotations

import base64
import hashlib
import hmac
import logging
import re
import secrets
import time
from dataclasses import dataclass
from typing import Optional

from database.db_manager import DatabaseManager
from database.models import User
from utils.exceptions import AuthError, DatabaseError
from utils.helpers import new_id

logger = logging.getLogger(__name__)

USERNAME_RE = re.compile(r"^[A-Za-z0-9_.-]{3,32}$")
MIN_PASSWORD_LENGTH = 8
MAX_PASSWORD_LENGTH = 128
INVALID_LOGIN = "Incorrect username or password."

# scrypt parameters (~16 MB of memory per hash): strong, but fast enough for a login form.
_SCRYPT_N, _SCRYPT_R, _SCRYPT_P, _SCRYPT_DKLEN = 2 ** 14, 8, 1, 64


def _b64(data: bytes) -> str:
    return base64.b64encode(data).decode("ascii")


def hash_password(password: str) -> str:
    salt = secrets.token_bytes(16)
    digest = hashlib.scrypt(password.encode("utf-8"), salt=salt, n=_SCRYPT_N, r=_SCRYPT_R,
                            p=_SCRYPT_P, dklen=_SCRYPT_DKLEN)
    return f"scrypt${_SCRYPT_N}${_SCRYPT_R}${_SCRYPT_P}${_b64(salt)}${_b64(digest)}"


def verify_password(password: str, stored: str) -> bool:
    try:
        scheme, n, r, p, salt_b64, digest_b64 = stored.split("$")
        if scheme != "scrypt":
            return False
        expected = base64.b64decode(digest_b64)
        actual = hashlib.scrypt(password.encode("utf-8"), salt=base64.b64decode(salt_b64),
                                n=int(n), r=int(r), p=int(p), dklen=len(expected))
    except (ValueError, TypeError):
        return False
    return hmac.compare_digest(actual, expected)


def hash_token(token: str) -> str:
    return hashlib.sha256(token.encode("utf-8")).hexdigest()


# A real scrypt hash used to keep "unknown username" logins as slow as wrong-password ones.
_DUMMY_HASH = hash_password(secrets.token_hex(16))


def validate_username(username: str) -> str:
    username = (username or "").strip()
    if not USERNAME_RE.match(username):
        raise AuthError("Usernames must be 3–32 characters: letters, numbers, dots, dashes or underscores.")
    return username


def validate_password(password: str, confirm: Optional[str] = None) -> str:
    password = password or ""
    if len(password) < MIN_PASSWORD_LENGTH:
        raise AuthError(f"Passwords must be at least {MIN_PASSWORD_LENGTH} characters long.")
    if len(password) > MAX_PASSWORD_LENGTH:
        raise AuthError(f"Passwords can be at most {MAX_PASSWORD_LENGTH} characters long.")
    if not (re.search(r"[A-Za-z]", password) and re.search(r"\d", password)):
        raise AuthError("Passwords must contain at least one letter and one number.")
    if confirm is not None and confirm != password:
        raise AuthError("The two passwords do not match.")
    return password


@dataclass
class LoginResult:
    user: User
    token: str


class AuthService:
    def __init__(self, db: DatabaseManager, *, session_days: int = 7, max_attempts: int = 5,
                 lockout_minutes: int = 5, clock=time.time):
        self.db = db
        self.session_seconds = session_days * 86400
        self.max_attempts = max_attempts
        self.lockout_seconds = lockout_minutes * 60
        self.clock = clock

    # ------------------------------------------------------------------
    def sign_up(self, username: str, password: str, confirm: str, display_name: str = "") -> LoginResult:
        username = validate_username(username)
        validate_password(password, confirm)
        display_name = " ".join((display_name or "").split())[:40] or username
        if self.db.get_user_by_username(username):
            raise AuthError("That username is already taken.")
        try:
            user = self.db.create_user(new_id(), username, display_name, hash_password(password))
        except DatabaseError as exc:
            raise AuthError(exc.user_message) from exc
        logger.info("New account created")
        return LoginResult(user, self._start_session(user.id))

    def log_in(self, username: str, password: str) -> LoginResult:
        user = self.db.get_user_by_username((username or "").strip())
        if user is None:
            verify_password(password or "", _DUMMY_HASH)  # same timing as a wrong password
            raise AuthError(INVALID_LOGIN)
        now = self.clock()
        if user.locked_until > now:
            minutes = max(1, round((user.locked_until - now) / 60))
            raise AuthError(f"Too many failed attempts. Try again in about {minutes} minute(s).")
        if not verify_password(password or "", user.password_hash):
            attempts = user.failed_attempts + 1
            locked_until = now + self.lockout_seconds if attempts >= self.max_attempts else 0.0
            self.db.record_login_failure(user.id, 0 if locked_until else attempts, locked_until)
            if locked_until:
                raise AuthError(f"Too many failed attempts. The account is locked for "
                                f"{self.lockout_seconds // 60} minute(s).")
            raise AuthError(INVALID_LOGIN)
        self.db.record_login_success(user.id)
        return LoginResult(user, self._start_session(user.id))

    def _start_session(self, user_id: str) -> str:
        token = secrets.token_urlsafe(32)
        self.db.create_auth_session(hash_token(token), user_id, self.clock() + self.session_seconds)
        return token

    def user_for_token(self, token: Optional[str]) -> Optional[User]:
        """Return the logged-in user for a token, or None if it is missing, unknown or expired."""
        if not token or len(token) > 200:
            return None
        found = self.db.get_auth_session(hash_token(token))
        if found is None:
            return None
        user_id, expires_at = found
        if expires_at < self.clock():
            self.db.delete_auth_session(hash_token(token))
            return None
        return self.db.get_user_by_id(user_id)

    def log_out(self, token: Optional[str]) -> None:
        if token:
            self.db.delete_auth_session(hash_token(token))
        self.db.delete_expired_auth_sessions(self.clock())

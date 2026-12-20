import hashlib
import secrets
import time
from collections import defaultdict, deque

from argon2 import PasswordHasher
from argon2.exceptions import InvalidHashError, VerificationError

_ph = PasswordHasher()   # argon2id with library defaults
DUMMY_HASH = _ph.hash("not-a-real-password")   # verified when the email is unknown (no timing oracle)


def hash_password(pw: str) -> str:
    return _ph.hash(pw)


def verify_password(stored: str, pw: str) -> bool:
    try:
        return _ph.verify(stored, pw)
    except (VerificationError, InvalidHashError):
        return False


def needs_rehash(stored: str) -> bool:
    return _ph.check_needs_rehash(stored)


def new_token() -> str:
    return secrets.token_urlsafe(32)


def hash_token(tok: str) -> str:
    return hashlib.sha256(tok.encode()).hexdigest()


class LoginLimiter:
    """In-memory sliding window of FAILED logins. Single-process only: use Redis when you scale out."""

    def __init__(self, max_attempts: int, window: int):
        self.max, self.window, self.hits = max_attempts, window, defaultdict(deque)

    def _trim(self, key):
        q, now = self.hits[key], time.monotonic()
        while q and now - q[0] > self.window:
            q.popleft()
        return q

    def blocked(self, key) -> bool:
        return len(self._trim(key)) >= self.max

    def fail(self, key):
        self._trim(key).append(time.monotonic())

    def clear(self, key):
        self.hits.pop(key, None)

"""Passwords and access tokens.

- Passwords are hashed with Argon2 (pwdlib's recommended settings). Logging in with an unknown
  email still verifies against a dummy hash, so the response time doesn't reveal which emails
  have accounts.
- Access tokens are signed JWTs (HS256) holding only the user id (`sub`) and an expiry. Each
  request loads the user from the store, so a deleted account or a changed role applies at once.
"""

import secrets
from datetime import datetime, timedelta, timezone

import jwt
from pwdlib import PasswordHash

from app.core.users import User, UserStore

_hasher = PasswordHash.recommended()
_DUMMY_HASH = _hasher.hash(secrets.token_urlsafe(16))
ALGORITHM = "HS256"


class InvalidToken(Exception):
    pass


def hash_password(password: str) -> str:
    return _hasher.hash(password)


def verify_password(password: str, password_hash: str) -> bool:
    return _hasher.verify(password, password_hash)


async def authenticate(users: UserStore, email: str, password: str) -> User | None:
    """The user, if the email and password match; None otherwise (same cost either way)."""
    found = await users.find_by_email(email)
    if found is None:
        verify_password(password, _DUMMY_HASH)
        return None
    user, password_hash = found
    return user if verify_password(password, password_hash) else None


class TokenIssuer:
    def __init__(self, secret: str, minutes: int):
        self._secret = secret
        self._lifetime = timedelta(minutes=minutes)

    @property
    def lifetime_seconds(self) -> int:
        return int(self._lifetime.total_seconds())

    def issue(self, user: User) -> str:
        now = datetime.now(timezone.utc)
        return jwt.encode({"sub": user.id, "iat": now, "exp": now + self._lifetime}, self._secret, ALGORITHM)

    def user_id(self, token: str) -> str:
        """The user id in a valid, unexpired token; InvalidToken otherwise."""
        try:
            claims = jwt.decode(token, self._secret, algorithms=[ALGORITHM], options={"require": ["sub", "exp"]})
        except jwt.PyJWTError as e:
            raise InvalidToken(str(e)) from None
        return claims["sub"]

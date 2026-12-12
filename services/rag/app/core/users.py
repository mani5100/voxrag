"""User accounts: email, password hash and role, in Postgres (or in memory for tests and memory mode).

Roles: "user" (their own documents and conversations) and "admin" (can also add shared documents
that everyone's questions search). Emails are stored normalised (trimmed, lower case) and are
unique. Only the password hash is kept, never the password.
"""

import asyncio
import uuid
from dataclasses import dataclass
from datetime import datetime, timezone
from typing import Literal, Protocol

from psycopg.errors import UniqueViolation
from psycopg_pool import AsyncConnectionPool

Role = Literal["user", "admin"]
ROLES: tuple[Role, ...] = ("user", "admin")


class EmailTaken(Exception):
    """An account with this email already exists."""


@dataclass(frozen=True)
class User:
    id: str
    email: str
    role: Role
    created_at: datetime

    @property
    def is_admin(self) -> bool:
        return self.role == "admin"

    def public(self) -> dict:
        return {"id": self.id, "email": self.email, "role": self.role, "created_at": self.created_at.isoformat()}


def normalise_email(email: str) -> str:
    return email.strip().lower()


class UserStore(Protocol):
    async def setup(self) -> None: ...
    async def create(self, email: str, password_hash: str, role: Role = "user") -> User: ...
    async def get(self, user_id: str) -> User | None: ...
    async def find_by_email(self, email: str) -> tuple[User, str] | None: ...  # user, password hash
    async def set_password(self, user_id: str, password_hash: str) -> None: ...
    async def set_role(self, user_id: str, role: Role) -> None: ...
    async def delete(self, user_id: str) -> bool: ...


_SCHEMA = """
CREATE TABLE IF NOT EXISTS voxrag_users (
    id            uuid PRIMARY KEY,
    email         text NOT NULL UNIQUE,
    password_hash text NOT NULL,
    role          text NOT NULL DEFAULT 'user' CHECK (role IN ('user', 'admin')),
    created_at    timestamptz NOT NULL DEFAULT now()
)
"""


def _user(row: dict) -> User:
    return User(id=str(row["id"]), email=row["email"], role=row["role"], created_at=row["created_at"])


class PostgresUserStore:
    """Users in the `voxrag_users` table; the pool must use dict rows (see app.main)."""

    def __init__(self, pool: AsyncConnectionPool):
        self._pool = pool

    async def setup(self) -> None:
        async with self._pool.connection() as conn:
            await conn.execute(_SCHEMA)

    async def create(self, email: str, password_hash: str, role: Role = "user") -> User:
        try:
            async with self._pool.connection() as conn:
                cur = await conn.execute(
                    "INSERT INTO voxrag_users (id, email, password_hash, role) VALUES (%s, %s, %s, %s) "
                    "RETURNING id, email, role, created_at",
                    (uuid.uuid4(), normalise_email(email), password_hash, role),
                )
                return _user(await cur.fetchone())
        except UniqueViolation:
            raise EmailTaken(email) from None

    async def get(self, user_id: str) -> User | None:
        try:
            uid = uuid.UUID(user_id)
        except ValueError:
            return None
        async with self._pool.connection() as conn:
            cur = await conn.execute("SELECT id, email, role, created_at FROM voxrag_users WHERE id = %s", (uid,))
            row = await cur.fetchone()
        return _user(row) if row else None

    async def find_by_email(self, email: str) -> tuple[User, str] | None:
        async with self._pool.connection() as conn:
            cur = await conn.execute(
                "SELECT id, email, role, created_at, password_hash FROM voxrag_users WHERE email = %s",
                (normalise_email(email),),
            )
            row = await cur.fetchone()
        return (_user(row), row["password_hash"]) if row else None

    async def set_password(self, user_id: str, password_hash: str) -> None:
        async with self._pool.connection() as conn:
            await conn.execute("UPDATE voxrag_users SET password_hash = %s WHERE id = %s",
                               (password_hash, uuid.UUID(user_id)))

    async def set_role(self, user_id: str, role: Role) -> None:
        async with self._pool.connection() as conn:
            await conn.execute("UPDATE voxrag_users SET role = %s WHERE id = %s", (role, uuid.UUID(user_id)))

    async def delete(self, user_id: str) -> bool:
        async with self._pool.connection() as conn:
            cur = await conn.execute("DELETE FROM voxrag_users WHERE id = %s", (uuid.UUID(user_id),))
            return cur.rowcount > 0


class InMemoryUserStore:
    """Same behaviour, kept in process memory (tests, CHECKPOINT_DB_URL=memory)."""

    def __init__(self):
        self._users: dict[str, tuple[User, str]] = {}
        self._lock = asyncio.Lock()

    async def setup(self) -> None:
        pass

    async def create(self, email: str, password_hash: str, role: Role = "user") -> User:
        email = normalise_email(email)
        async with self._lock:
            if any(u.email == email for u, _ in self._users.values()):
                raise EmailTaken(email)
            user = User(id=str(uuid.uuid4()), email=email, role=role, created_at=datetime.now(timezone.utc))
            self._users[user.id] = (user, password_hash)
            return user

    async def get(self, user_id: str) -> User | None:
        entry = self._users.get(user_id)
        return entry[0] if entry else None

    async def find_by_email(self, email: str) -> tuple[User, str] | None:
        email = normalise_email(email)
        return next(((u, h) for u, h in self._users.values() if u.email == email), None)

    async def set_password(self, user_id: str, password_hash: str) -> None:
        user, _ = self._users[user_id]
        self._users[user_id] = (user, password_hash)

    async def set_role(self, user_id: str, role: Role) -> None:
        user, password_hash = self._users[user_id]
        self._users[user_id] = (User(user.id, user.email, role, user.created_at), password_hash)

    async def delete(self, user_id: str) -> bool:
        return self._users.pop(user_id, None) is not None

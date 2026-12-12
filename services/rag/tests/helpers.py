"""Shared test helpers."""

from datetime import datetime, timezone

from fastapi import FastAPI

from app.api.auth import current_user
from app.core.users import User

TEST_USER = User(id="00000000-0000-4000-8000-000000000001", email="tester@example.com", role="user",
                 created_at=datetime(2026, 1, 1, tzinfo=timezone.utc))


def sign_in(app: FastAPI, user: User = TEST_USER) -> User:
    """Make every request to `app` come from `user` (skips tokens; tests/test_auth.py covers them)."""
    app.dependency_overrides[current_user] = lambda: user
    return user

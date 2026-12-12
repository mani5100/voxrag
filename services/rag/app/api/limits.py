"""Rate-limit checks for the endpoints (limits from settings; see app/core/rate_limit.py)."""

import math
from fastapi import HTTPException, Request, status

from app.config import Settings
from app.core.rate_limit import RateLimiter


def make_limiters(settings: Settings) -> dict[str, RateLimiter]:
    return {
        "questions": RateLimiter(settings.rate_questions_per_minute, 60),
        "uploads": RateLimiter(settings.rate_uploads_per_hour, 3600),
        "logins": RateLimiter(settings.rate_logins_per_15_minutes, 900),
        "registrations": RateLimiter(settings.rate_registrations_per_hour, 3600),
    }


_MESSAGES = {
    "questions": "You're asking questions faster than allowed",
    "uploads": "You've uploaded more files than allowed in an hour",
    "logins": "Too many sign-in attempts for this account",
    "registrations": "Too many new accounts from this address",
}


def check_limit(request: Request, name: str, key: str, cost: int = 1, record: bool = True) -> None:
    """Raise 429 (with Retry-After) when `key` is over the `name` limit; otherwise count the
    action (unless record=False: then only check, and count later with `record_attempt`)."""
    limiters = getattr(request.app.state, "limits", None)
    if not limiters:
        return
    wait = limiters[name].hit(key, cost) if record else limiters[name].wait(key)
    if wait is not None:
        seconds = max(1, math.ceil(wait))
        raise HTTPException(status.HTTP_429_TOO_MANY_REQUESTS,
                            detail=f"{_MESSAGES[name]}. Try again in {_duration(seconds)}",
                            headers={"Retry-After": str(seconds)})


def record_attempt(request: Request, name: str, key: str) -> None:
    """Count one action for `key` without checking (after check_limit(record=False))."""
    limiters = getattr(request.app.state, "limits", None)
    if limiters:
        limiters[name].hit(key)


def client_address(request: Request) -> str:
    """The caller's address. Behind a trusted reverse proxy (TRUST_FORWARDED_FOR=true) it's the
    first X-Forwarded-For entry; otherwise the connection's own address (a client can't fake it)."""
    if request.app.state.settings.trust_forwarded_for:
        forwarded = request.headers.get("x-forwarded-for", "").split(",")[0].strip()
        if forwarded:
            return forwarded
    return request.client.host if request.client else "unknown"


def _duration(seconds: int) -> str:
    if seconds < 90:
        return f"{seconds} seconds"
    return f"{math.ceil(seconds / 60)} minutes"

"""Accounts: register, log in, who am I; and the dependencies that protect every other route.

Clients send `Authorization: Bearer <access_token>`. `current_user` rejects a missing, invalid or
expired token, or one whose account no longer exists, with 401. `admin_user` also requires the
admin role (403 otherwise).
"""

from typing import Annotated

from fastapi import APIRouter, Depends, HTTPException, Request, status
from fastapi.security import HTTPAuthorizationCredentials, HTTPBearer
from pydantic import BaseModel, Field, field_validator

from app.api.limits import check_limit, client_address, record_attempt
from app.core.accounts import delete_account
from app.core.auth import InvalidToken, authenticate, hash_password
from app.core.users import EmailTaken, User, normalise_email

router = APIRouter(prefix="/auth", tags=["auth"])
_bearer = HTTPBearer(auto_error=False)

PASSWORD_MIN, PASSWORD_MAX = 8, 256


class Credentials(BaseModel):
    email: str = Field(min_length=3, max_length=254)
    password: str = Field(min_length=1, max_length=PASSWORD_MAX)

    @field_validator("email")
    @classmethod
    def plausible_email(cls, value: str) -> str:
        value = normalise_email(value)
        local, _, domain = value.partition("@")
        if not local or "." not in domain or " " in value:
            raise ValueError("Enter a valid email address")
        return value


class Registration(Credentials):
    password: str = Field(min_length=PASSWORD_MIN, max_length=PASSWORD_MAX)


def _unauthorised(detail: str) -> HTTPException:
    return HTTPException(status.HTTP_401_UNAUTHORIZED, detail=detail, headers={"WWW-Authenticate": "Bearer"})


async def current_user(request: Request,
                       credentials: Annotated[HTTPAuthorizationCredentials | None, Depends(_bearer)]) -> User:
    if credentials is None:
        raise _unauthorised("Sign in to continue")
    try:
        user_id = request.app.state.tokens.user_id(credentials.credentials)
    except InvalidToken:
        raise _unauthorised("Your session has expired. Sign in again") from None
    user = await request.app.state.users.get(user_id)
    if user is None:
        raise _unauthorised("This account no longer exists")
    return user


async def admin_user(user: Annotated[User, Depends(current_user)]) -> User:
    if not user.is_admin:
        raise HTTPException(status.HTTP_403_FORBIDDEN, detail="Only an admin can do this")
    return user


CurrentUser = Annotated[User, Depends(current_user)]
AdminUser = Annotated[User, Depends(admin_user)]


def _session(request: Request, user: User) -> dict:
    tokens = request.app.state.tokens
    return {"access_token": tokens.issue(user), "token_type": "bearer",
            "expires_in": tokens.lifetime_seconds, "user": user.public()}


@router.post("/register", status_code=status.HTTP_201_CREATED)
async def register(request: Request, body: Registration):
    """Create an account (role "user") and sign in. Off when ALLOW_REGISTRATION=false."""
    if not request.app.state.settings.allow_registration:
        raise HTTPException(status.HTTP_403_FORBIDDEN, detail="New accounts can't be created here. Ask an admin")
    check_limit(request, "registrations", client_address(request))
    try:
        user = await request.app.state.users.create(body.email, hash_password(body.password))
    except EmailTaken:
        raise HTTPException(status.HTTP_409_CONFLICT, detail="An account with this email already exists") from None
    return _session(request, user)


@router.post("/login")
async def login(request: Request, body: Credentials):
    # Failed attempts per account are limited, which slows down password guessing. (The flip side:
    # someone guessing can lock the account's owner out until the window passes.)
    check_limit(request, "logins", body.email, record=False)
    user = await authenticate(request.app.state.users, body.email, body.password)
    if user is None:
        record_attempt(request, "logins", body.email)
        raise _unauthorised("Email or password is incorrect")
    return _session(request, user)


@router.get("/me")
async def me(user: CurrentUser):
    return user.public()


class PasswordConfirmation(BaseModel):
    password: str = Field(min_length=1, max_length=PASSWORD_MAX)


@router.delete("/me")
async def delete_me(request: Request, user: CurrentUser, body: PasswordConfirmation):
    """Delete your account and everything it owns: your documents, conversations and uploads.
    Shared documents stay. Needs your password again. Can't be undone."""
    check_limit(request, "logins", user.email, record=False)
    if await authenticate(request.app.state.users, user.email, body.password) is None:
        record_attempt(request, "logins", user.email)
        raise HTTPException(status.HTTP_403_FORBIDDEN, detail="The password is incorrect")
    state = request.app.state
    deleted = await delete_account(user, users=state.users, store=state.store, jobs=state.jobs,
                                   checkpointer=state.checkpointer, conversations=state.conversations)
    return {"status": "deleted", "deleted": deleted.public()}

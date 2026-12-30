"""Hardened authentication, refresh-token rotation, logout revocation, lockout, and password management (/api/v2/auth)."""

from __future__ import annotations

from datetime import datetime, timedelta, timezone

from fastapi import APIRouter, Depends, HTTPException, status
from fastapi.security import HTTPAuthorizationCredentials, HTTPBearer
from pydantic import BaseModel, Field
from sqlalchemy import select
from sqlalchemy.orm import Session

from app.config import get_settings
from app.db.models import User
from app.db.session import get_db
from app.security.auth import (
    create_token_pair,
    decode_token,
    get_current_user,
    hash_password,
    needs_password_rehash,
    record_audit_event,
    revoke_token,
    validate_password_strength,
    verify_password,
)

router = APIRouter(prefix="/api/v2/auth", tags=["Auth"])
_bearer = HTTPBearer(auto_error=False)


class LoginRequest(BaseModel):
    username: str
    password: str


class RegisterRequest(BaseModel):
    username: str = Field(min_length=3, max_length=64)
    full_name: str = Field(min_length=2, max_length=120)
    email: str | None = None
    password: str = Field(min_length=10, max_length=128)
    role: str = "chw"
    jurisdiction: str = "GLOBAL"
    preferred_language: str = "en"


class RefreshRequest(BaseModel):
    refresh_token: str


class LogoutRequest(BaseModel):
    refresh_token: str | None = None


class ChangePasswordRequest(BaseModel):
    current_password: str
    new_password: str = Field(min_length=10, max_length=128)


def _user_dto(u: User) -> dict:
    return {
        "id": u.id,
        "username": u.username,
        "full_name": u.full_name,
        "email": u.email,
        "role": u.role,
        "jurisdiction": u.jurisdiction,
        "preferred_language": u.preferred_language,
        "password_changed_at": u.password_changed_at.isoformat() if u.password_changed_at else None,
    }


def _as_utc(dt: datetime | None) -> datetime | None:
    if dt is None:
        return None
    return dt if dt.tzinfo is not None else dt.replace(tzinfo=timezone.utc)


@router.get("/demo-personas")
def demo_personas():
    settings = get_settings()
    if not settings.demo_enabled:
        return {"demo_enabled": False, "personas": []}
    return {
        "demo_enabled": True,
        "personas": [
            {"username": "chw_demo", "title": "Frontline CHW", "subtitle": "India · Offline visits & CAT"},
            {"username": "parent_demo", "title": "Parent / Caregiver", "subtitle": "Kenya · Passport & Co-Pilot"},
            {"username": "clinician_demo", "title": "Pediatric Clinician", "subtitle": "Global · Outcomes & FHIR"},
            {"username": "supervisor_demo", "title": "Programme Supervisor", "subtitle": "Global · Equity & Benchmarks"},
        ],
    }


@router.post("/login")
def login(body: LoginRequest, db: Session = Depends(get_db)):
    settings = get_settings()
    now = datetime.now(timezone.utc)
    username = body.username.strip()
    user = db.execute(select(User).where(User.username == username)).scalar_one_or_none()

    if user is None:
        record_audit_event(db, None, "auth.login_failed", "user", None, {"username": username, "reason": "unknown_user"})
        db.commit()
        raise HTTPException(status_code=status.HTTP_401_UNAUTHORIZED, detail="Invalid username or password")

    locked_until = _as_utc(user.locked_until)
    if locked_until is not None and locked_until > now:
        remaining = max(1, int((locked_until - now).total_seconds()))
        record_audit_event(db, user, "auth.login_blocked_lockout", "user", user.id, {"remaining_seconds": remaining})
        db.commit()
        raise HTTPException(
            status_code=status.HTTP_429_TOO_MANY_REQUESTS,
            detail=f"Account temporarily locked after repeated failed attempts. Retry in {remaining}s.",
        )

    if not verify_password(body.password, user.password_hash):
        user.failed_login_attempts = int(user.failed_login_attempts or 0) + 1
        if user.failed_login_attempts >= settings.max_failed_logins:
            user.locked_until = now + timedelta(minutes=settings.lockout_minutes)
            record_audit_event(
                db, user, "auth.login_lockout", "user", user.id,
                {"attempts": user.failed_login_attempts, "lockout_minutes": settings.lockout_minutes},
            )
            db.commit()
            raise HTTPException(
                status_code=status.HTTP_429_TOO_MANY_REQUESTS,
                detail=f"Too many failed attempts. Account locked for {settings.lockout_minutes} minutes.",
            )
        record_audit_event(db, user, "auth.login_failed", "user", user.id, {"attempts": user.failed_login_attempts})
        db.commit()
        raise HTTPException(status_code=status.HTTP_401_UNAUTHORIZED, detail="Invalid username or password")

    # Successful login: reset lockout counters & transparently rehash if Argon2id params upgraded
    user.failed_login_attempts = 0
    user.locked_until = None
    if needs_password_rehash(user.password_hash):
        user.password_hash = hash_password(body.password)

    tokens = create_token_pair(user)
    record_audit_event(db, user, "auth.login", "user", user.id, {"role": user.role})
    db.commit()
    return {**tokens, "user": _user_dto(user)}


@router.post("/refresh")
def refresh_tokens(body: RefreshRequest, db: Session = Depends(get_db)):
    payload = decode_token(body.refresh_token, expected_type="refresh", db=db)
    user = db.get(User, payload.get("sub"))
    if user is None:
        raise HTTPException(status_code=status.HTTP_401_UNAUTHORIZED, detail="User not found")
    # One-time rotation: revoke the presented refresh token immediately
    revoke_token(db, body.refresh_token, expected_type="refresh", reason="rotated")
    tokens = create_token_pair(user)
    record_audit_event(db, user, "auth.token_refreshed", "user", user.id, {})
    db.commit()
    return {**tokens, "user": _user_dto(user)}


@router.post("/logout")
def logout(
    body: LogoutRequest | None = None,
    credentials: HTTPAuthorizationCredentials | None = Depends(_bearer),
    db: Session = Depends(get_db),
    user: User = Depends(get_current_user),
):
    if credentials is not None:
        revoke_token(db, credentials.credentials, expected_type="access", reason="logout")
    if body and body.refresh_token:
        revoke_token(db, body.refresh_token, expected_type="refresh", reason="logout")
    record_audit_event(db, user, "auth.logout", "user", user.id, {})
    db.commit()
    return {"logged_out": True}


@router.post("/change-password")
def change_password(
    body: ChangePasswordRequest,
    db: Session = Depends(get_db),
    user: User = Depends(get_current_user),
):
    if not verify_password(body.current_password, user.password_hash):
        record_audit_event(db, user, "auth.password_change_failed", "user", user.id, {"reason": "bad_current"})
        db.commit()
        raise HTTPException(status_code=status.HTTP_401_UNAUTHORIZED, detail="Current password is incorrect")
    validate_password_strength(body.new_password, user.username)
    user.password_hash = hash_password(body.new_password)
    user.password_changed_at = datetime.now(timezone.utc)
    record_audit_event(db, user, "auth.password_changed", "user", user.id, {})
    db.commit()
    return {"changed": True, "password_changed_at": user.password_changed_at.isoformat()}


@router.post("/register", status_code=status.HTTP_201_CREATED)
def register(body: RegisterRequest, db: Session = Depends(get_db)):
    allowed_self = {"chw", "parent", "clinician", "supervisor"}
    role = body.role.strip().lower()
    if role not in allowed_self:
        raise HTTPException(status_code=status.HTTP_400_BAD_REQUEST, detail=f"Role must be one of {sorted(allowed_self)}")
    validate_password_strength(body.password, body.username)
    exists = db.execute(select(User).where(User.username == body.username.strip())).scalar_one_or_none()
    if exists:
        raise HTTPException(status_code=status.HTTP_409_CONFLICT, detail="Username already exists")

    user = User(
        username=body.username.strip(),
        full_name=body.full_name.strip(),
        email=body.email,
        password_hash=hash_password(body.password),
        role=role,
        jurisdiction=body.jurisdiction.upper(),
        preferred_language=body.preferred_language,
        password_changed_at=datetime.now(timezone.utc),
    )
    db.add(user)
    db.flush()
    tokens = create_token_pair(user)
    record_audit_event(db, user, "auth.register", "user", user.id, {"role": user.role})
    db.commit()
    return {**tokens, "user": _user_dto(user)}


@router.get("/me")
def me(user: User = Depends(get_current_user)):
    return _user_dto(user)

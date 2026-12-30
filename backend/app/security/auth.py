"""Argon2id password hashing, password strength policy, PyJWT access/refresh rotation, revocation, RBAC, and SHA-256 audit chain."""

from __future__ import annotations

import hashlib
import json
import re
import uuid
from datetime import datetime, timedelta, timezone

import jwt
from argon2 import PasswordHasher
from argon2.exceptions import InvalidHashError, VerifyMismatchError
from fastapi import Depends, HTTPException, status
from fastapi.security import HTTPAuthorizationCredentials, HTTPBearer
from sqlalchemy import select
from sqlalchemy.orm import Session

from app.config import get_settings
from app.db.models import AuditEvent, Consent, RevokedToken, User
from app.db.session import get_db

# OWASP-aligned Argon2id parameters
_ph = PasswordHasher(time_cost=3, memory_cost=65536, parallelism=4)
_bearer = HTTPBearer(auto_error=False)
GENESIS_HASH = "0" * 64
JWT_ISSUER = "smile-api"


def hash_password(password: str) -> str:
    return _ph.hash(password)


def verify_password(password: str, hashed: str) -> bool:
    try:
        return _ph.verify(hashed, password)
    except (VerifyMismatchError, InvalidHashError, ValueError):
        return False


def needs_password_rehash(hashed: str) -> bool:
    try:
        return _ph.check_needs_rehash(hashed)
    except Exception:
        return False


def validate_password_strength(password: str, username: str = "") -> None:
    """Enforce strong password policy (>=10 chars, upper, lower, digit, special, no username)."""
    errors: list[str] = []
    if len(password) < 10:
        errors.append("at least 10 characters")
    if not re.search(r"[A-Z]", password):
        errors.append("one uppercase letter")
    if not re.search(r"[a-z]", password):
        errors.append("one lowercase letter")
    if not re.search(r"\d", password):
        errors.append("one digit")
    if not re.search(r"[^A-Za-z0-9]", password):
        errors.append("one special character")
    if username and username.strip().lower() in password.lower():
        errors.append("must not contain the username")
    if errors:
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail=f"Password does not meet security policy: {', '.join(errors)}.",
        )


def _encode_jwt(user: User, token_type: str, expires_delta: timedelta) -> tuple[str, str, datetime]:
    settings = get_settings()
    now = datetime.now(timezone.utc)
    exp = now + expires_delta
    jti = uuid.uuid4().hex
    pw_dt = None
    if user.password_changed_at is not None:
        pw_dt = user.password_changed_at if user.password_changed_at.tzinfo else user.password_changed_at.replace(tzinfo=timezone.utc)
    payload = {
        "iss": JWT_ISSUER,
        "jti": jti,
        "typ": token_type,
        "sub": user.id,
        "username": user.username,
        "role": user.role,
        "jurisdiction": user.jurisdiction,
        "pwd_ts": round(pw_dt.timestamp(), 6) if pw_dt else 0.0,
        "iat": int(now.timestamp()),
        "exp": int(exp.timestamp()),
    }
    encoded = jwt.encode(payload, settings.effective_secret_key, algorithm="HS256")
    return encoded, jti, exp


def assert_token_fresh_for_user(payload: dict, user: User) -> None:
    if user.password_changed_at is None:
        return
    pw_dt = user.password_changed_at if user.password_changed_at.tzinfo else user.password_changed_at.replace(tzinfo=timezone.utc)
    token_pw_ts = float(payload.get("pwd_ts") or 0.0)
    if token_pw_ts < round(pw_dt.timestamp(), 6) - 1e-6:
        raise HTTPException(
            status_code=status.HTTP_401_UNAUTHORIZED,
            detail="Session invalidated by password change. Please sign in again.",
        )


def create_token_pair(user: User) -> dict:
    settings = get_settings()
    access_token, _, _ = _encode_jwt(user, "access", timedelta(minutes=settings.access_token_expire_minutes))
    refresh_token, _, _ = _encode_jwt(user, "refresh", timedelta(days=settings.refresh_token_expire_days))
    return {
        "access_token": access_token,
        "refresh_token": refresh_token,
        "token_type": "bearer",
        "expires_in": settings.access_token_expire_minutes * 60,
    }


def create_access_token(user: User) -> str:
    return create_token_pair(user)["access_token"]


def decode_token(token: str, expected_type: str = "access", db: Session | None = None) -> dict:
    settings = get_settings()
    try:
        payload = jwt.decode(token, settings.effective_secret_key, algorithms=["HS256"], issuer=JWT_ISSUER)
    except jwt.PyJWTError as exc:
        raise HTTPException(
            status_code=status.HTTP_401_UNAUTHORIZED,
            detail=f"Invalid or expired token: {exc}",
        ) from exc

    typ = payload.get("typ")
    if typ != expected_type:
        raise HTTPException(
            status_code=status.HTTP_401_UNAUTHORIZED,
            detail=f"Invalid token type '{typ}'; expected '{expected_type}'",
        )
    jti = payload.get("jti")
    if db is not None and jti:
        revoked = db.get(RevokedToken, jti)
        if revoked is not None:
            raise HTTPException(
                status_code=status.HTTP_401_UNAUTHORIZED,
                detail="Token has been revoked. Please sign in again.",
            )
    return payload


def decode_token_ignore_exp(token: str) -> dict | None:
    settings = get_settings()
    try:
        return jwt.decode(
            token,
            settings.effective_secret_key,
            algorithms=["HS256"],
            issuer=JWT_ISSUER,
            options={"verify_exp": False},
        )
    except jwt.PyJWTError:
        return None


def revoke_token(db: Session, token: str, expected_type: str | None = None, reason: str = "logout") -> bool:
    payload = decode_token_ignore_exp(token)
    if payload is None:
        return False
    if expected_type and payload.get("typ") != expected_type:
        return False
    jti = payload.get("jti")
    if not jti or db.get(RevokedToken, jti) is not None:
        return False
    exp_ts = payload.get("exp")
    exp_dt = datetime.fromtimestamp(int(exp_ts), tz=timezone.utc) if exp_ts else None
    db.add(
        RevokedToken(
            jti=jti,
            token_type=str(payload.get("typ") or "access"),
            user_id=payload.get("sub"),
            expires_at=exp_dt,
            reason=reason,
        )
    )
    db.flush()
    return True


def get_current_user(
    credentials: HTTPAuthorizationCredentials | None = Depends(_bearer),
    db: Session = Depends(get_db),
) -> User:
    if credentials is None or credentials.scheme.lower() != "bearer":
        raise HTTPException(status_code=status.HTTP_401_UNAUTHORIZED, detail="Authentication required")
    payload = decode_token(credentials.credentials, expected_type="access", db=db)
    user = db.get(User, payload.get("sub"))
    if user is None:
        raise HTTPException(status_code=status.HTTP_401_UNAUTHORIZED, detail="User not found")
    assert_token_fresh_for_user(payload, user)
    return user


def require_roles(*allowed_roles: str):
    allowed = set(allowed_roles)

    def _checker(user: User = Depends(get_current_user)) -> User:
        if user.role not in allowed and user.role != "admin":
            raise HTTPException(
                status_code=status.HTTP_403_FORBIDDEN,
                detail=f"Role '{user.role}' is not permitted; required one of {sorted(allowed)}",
            )
        return user

    return _checker


def ensure_child_access(user: User, child) -> None:
    """Restrict parent accounts strictly to their own linked child records."""
    if user.role == "parent" and child.registered_by != user.id:
        raise HTTPException(
            status_code=status.HTTP_403_FORBIDDEN,
            detail="Parents may only access their own linked child records.",
        )


def require_child_consent(db: Session, child_id: str, scope_field: str) -> Consent:
    consent = db.execute(select(Consent).where(Consent.child_id == child_id)).scalar_one_or_none()
    if consent is None or consent.revoked_at is not None:
        raise HTTPException(
            status_code=status.HTTP_403_FORBIDDEN,
            detail="Active parental consent is required for this child before processing.",
        )
    if not bool(getattr(consent, scope_field, False)):
        raise HTTPException(
            status_code=status.HTTP_403_FORBIDDEN,
            detail=f"Parental consent scope '{scope_field}' is not granted for this child.",
        )
    return consent


def compute_event_hash(
    prev_hash: str,
    event_uuid: str,
    actor_id: str | None,
    actor_role: str,
    action: str,
    entity_type: str,
    entity_id: str | None,
    payload_json: str,
) -> str:
    canonical = "|".join(
        [
            prev_hash,
            event_uuid,
            actor_id or "",
            actor_role,
            action,
            entity_type,
            entity_id or "",
            payload_json,
        ]
    )
    return hashlib.sha256(canonical.encode("utf-8")).hexdigest()


def record_audit_event(
    db: Session,
    actor: User | None,
    action: str,
    entity_type: str,
    entity_id: str | None = None,
    payload: dict | None = None,
) -> AuditEvent:
    last = db.execute(select(AuditEvent).order_by(AuditEvent.id.desc()).limit(1)).scalar_one_or_none()
    prev_hash = last.event_hash if last else GENESIS_HASH
    payload_json = json.dumps(payload or {}, sort_keys=True, separators=(",", ":"))
    event = AuditEvent(
        event_uuid=str(uuid.uuid4()),
        actor_id=actor.id if actor else None,
        actor_role=actor.role if actor else "system",
        action=action,
        entity_type=entity_type,
        entity_id=entity_id,
        payload_json=payload_json,
        prev_hash=prev_hash,
        event_hash="",
    )
    event.event_hash = compute_event_hash(
        prev_hash=prev_hash,
        event_uuid=event.event_uuid,
        actor_id=event.actor_id,
        actor_role=event.actor_role,
        action=event.action,
        entity_type=event.entity_type,
        entity_id=event.entity_id,
        payload_json=event.payload_json,
    )
    db.add(event)
    db.flush()
    return event


def verify_audit_chain(db: Session) -> dict:
    events = db.execute(select(AuditEvent).order_by(AuditEvent.id.asc())).scalars().all()
    prev_hash = GENESIS_HASH
    for ev in events:
        if ev.prev_hash != prev_hash:
            return {
                "valid": False,
                "checked_events": len(events),
                "broken_at_id": ev.id,
                "reason": "prev_hash chain link mismatch",
            }
        expected = compute_event_hash(
            prev_hash=ev.prev_hash,
            event_uuid=ev.event_uuid,
            actor_id=ev.actor_id,
            actor_role=ev.actor_role,
            action=ev.action,
            entity_type=ev.entity_type,
            entity_id=ev.entity_id,
            payload_json=ev.payload_json,
        )
        if ev.event_hash != expected:
            return {
                "valid": False,
                "checked_events": len(events),
                "broken_at_id": ev.id,
                "reason": "event_hash SHA-256 mismatch (payload tampering detected)",
            }
        prev_hash = ev.event_hash
    return {
        "valid": True,
        "checked_events": len(events),
        "head_hash": prev_hash,
    }

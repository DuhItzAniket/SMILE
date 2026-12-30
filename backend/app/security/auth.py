"""Argon2 password hashing, PyJWT authentication, RBAC, and tamper-evident audit logging."""

from __future__ import annotations

import hashlib
import json
from datetime import datetime, timedelta, timezone

import jwt
from argon2 import PasswordHasher
from argon2.exceptions import InvalidHashError, VerifyMismatchError
from fastapi import Depends, HTTPException, status
from fastapi.security import HTTPAuthorizationCredentials, HTTPBearer
from sqlalchemy import select
from sqlalchemy.orm import Session

from app.config import get_settings
from app.db.models import AuditEvent, Consent, User
from app.db.session import get_db

_ph = PasswordHasher()
_bearer = HTTPBearer(auto_error=False)
GENESIS_HASH = "0" * 64


def hash_password(password: str) -> str:
    return _ph.hash(password)


def verify_password(password: str, hashed: str) -> bool:
    try:
        return _ph.verify(hashed, password)
    except (VerifyMismatchError, InvalidHashError, ValueError):
        return False


def create_access_token(user: User) -> str:
    settings = get_settings()
    now = datetime.now(timezone.utc)
    payload = {
        "sub": user.id,
        "username": user.username,
        "role": user.role,
        "jurisdiction": user.jurisdiction,
        "iat": int(now.timestamp()),
        "exp": int((now + timedelta(minutes=settings.access_token_expire_minutes)).timestamp()),
    }
    return jwt.encode(payload, settings.secret_key, algorithm="HS256")


def decode_token(token: str) -> dict:
    settings = get_settings()
    try:
        return jwt.decode(token, settings.secret_key, algorithms=["HS256"])
    except jwt.PyJWTError as exc:
        raise HTTPException(
            status_code=status.HTTP_401_UNAUTHORIZED,
            detail=f"Invalid or expired token: {exc}",
        ) from exc


def get_current_user(
    credentials: HTTPAuthorizationCredentials | None = Depends(_bearer),
    db: Session = Depends(get_db),
) -> User:
    if credentials is None or credentials.scheme.lower() != "bearer":
        raise HTTPException(status_code=status.HTTP_401_UNAUTHORIZED, detail="Authentication required")
    payload = decode_token(credentials.credentials)
    user = db.get(User, payload.get("sub"))
    if user is None:
        raise HTTPException(status_code=status.HTTP_401_UNAUTHORIZED, detail="User not found")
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
        actor_id=actor.id if actor else None,
        actor_role=actor.role if actor else "system",
        action=action,
        entity_type=entity_type,
        entity_id=entity_id,
        payload_json=payload_json,
        prev_hash=prev_hash,
        event_hash="",
    )
    import uuid

    event.event_uuid = str(uuid.uuid4())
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

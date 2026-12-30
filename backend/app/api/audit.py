"""Tamper-evident SHA-256 hash-chained audit ledger endpoints (/api/audit)."""

from __future__ import annotations

import json

from fastapi import APIRouter, Depends, Query
from sqlalchemy import select
from sqlalchemy.orm import Session

from app.db.models import AuditEvent, User
from app.db.session import get_db
from app.security.auth import get_current_user, require_roles, verify_audit_chain

router = APIRouter(prefix="/api/audit", tags=["Audit"])


@router.get("/events")
def list_audit_events(
    limit: int = Query(default=50, ge=1, le=500),
    db: Session = Depends(get_db),
    _user: User = Depends(require_roles("clinician", "supervisor")),
):
    rows = db.execute(select(AuditEvent).order_by(AuditEvent.id.desc()).limit(limit)).scalars().all()
    return {
        "items": [
            {
                "id": r.id,
                "event_uuid": r.event_uuid,
                "created_at": r.created_at.isoformat() if r.created_at else None,
                "actor_id": r.actor_id,
                "actor_role": r.actor_role,
                "action": r.action,
                "entity_type": r.entity_type,
                "entity_id": r.entity_id,
                "payload": json.loads(r.payload_json or "{}"),
                "prev_hash": r.prev_hash[:12] + "...",
                "event_hash": r.event_hash[:12] + "...",
            }
            for r in rows
        ],
        "total_returned": len(rows),
    }


@router.get("/verify")
def verify_audit(db: Session = Depends(get_db), _user: User = Depends(get_current_user)):
    return verify_audit_chain(db)

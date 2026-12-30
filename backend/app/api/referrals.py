"""Closed-loop referral management with 45-day evaluation and 90-day support SLA timers."""

from __future__ import annotations

from datetime import datetime, timezone

from fastapi import APIRouter, Depends, HTTPException, Query, status
from pydantic import BaseModel
from sqlalchemy import select
from sqlalchemy.orm import Session

from app.db.models import Child, Referral, User
from app.db.session import get_db
from app.security.auth import ensure_child_access, get_current_user, record_audit_event, require_child_consent, require_roles

router = APIRouter(prefix="/api/referrals", tags=["Referrals"])

VALID_STATUSES = {"created", "scheduled", "attended", "evaluated", "support_started", "closed", "lost_to_followup"}


class ReferralCreateRequest(BaseModel):
    child_id: str
    assessment_id: str | None = None
    urgency: str = "priority_30d"
    reason: str
    target_service: str = "Developmental Pediatrics / Early Intervention"


class ReferralStatusUpdateRequest(BaseModel):
    status: str
    scheduled_for: datetime | None = None
    clinician_reference_outcome: str | None = None
    clinician_notes: str | None = None


def _referral_dto(r: Referral, child: Child | None = None) -> dict:
    now = datetime.now(timezone.utc)
    created = r.created_at if r.created_at.tzinfo else r.created_at.replace(tzinfo=timezone.utc)
    days_open = max(0, int((now - created).total_seconds() // 86400))

    eval_days = None
    if r.evaluation_completed_at:
        ev = r.evaluation_completed_at if r.evaluation_completed_at.tzinfo else r.evaluation_completed_at.replace(tzinfo=timezone.utc)
        eval_days = max(0, int((ev - created).total_seconds() // 86400))

    support_days = None
    if r.support_started_at:
        sp = r.support_started_at if r.support_started_at.tzinfo else r.support_started_at.replace(tzinfo=timezone.utc)
        support_days = max(0, int((sp - created).total_seconds() // 86400))

    if eval_days is not None:
        sla_eval = "met" if eval_days <= 45 else "breached"
    else:
        sla_eval = "overdue" if days_open > 45 else ("at_risk" if days_open >= 30 else "on_track")

    if support_days is not None:
        sla_support = "met" if support_days <= 90 else "breached"
    else:
        sla_support = "overdue" if days_open > 90 else ("at_risk" if days_open >= 60 else "on_track")

    return {
        "id": r.id,
        "child_id": r.child_id,
        "child_name": child.display_name if child else None,
        "child_code": child.external_code if child else None,
        "country_code": child.country_code if child else None,
        "assessment_id": r.assessment_id,
        "urgency": r.urgency,
        "reason": r.reason,
        "target_service": r.target_service,
        "status": r.status,
        "created_at": created.isoformat(),
        "scheduled_for": r.scheduled_for.isoformat() if r.scheduled_for else None,
        "evaluation_completed_at": r.evaluation_completed_at.isoformat() if r.evaluation_completed_at else None,
        "support_started_at": r.support_started_at.isoformat() if r.support_started_at else None,
        "days_open": days_open,
        "days_to_evaluation": eval_days,
        "days_to_support": support_days,
        "sla_45d_evaluation": sla_eval,
        "sla_90d_support": sla_support,
        "clinician_reference_outcome": r.clinician_reference_outcome,
        "clinician_notes": r.clinician_notes,
    }


@router.get("")
def list_referrals(
    status_filter: str | None = Query(default=None, alias="status"),
    db: Session = Depends(get_db),
    user: User = Depends(get_current_user),
):
    stmt = select(Referral).order_by(Referral.created_at.desc())
    if status_filter:
        stmt = stmt.where(Referral.status == status_filter)
    rows = db.execute(stmt).scalars().all()
    children = {c.id: c for c in db.execute(select(Child)).scalars().all()}
    if user.role == "parent":
        rows = [r for r in rows if children.get(r.child_id) and children[r.child_id].registered_by == user.id]
    items = [_referral_dto(r, children.get(r.child_id)) for r in rows]
    return {"items": items, "total": len(items)}


@router.post("", status_code=status.HTTP_201_CREATED)
def create_referral(
    body: ReferralCreateRequest,
    db: Session = Depends(get_db),
    user: User = Depends(require_roles("chw", "clinician", "supervisor")),
):
    child = db.get(Child, body.child_id)
    if child is None:
        raise HTTPException(status_code=404, detail="Child not found")
    ensure_child_access(user, child)
    require_child_consent(db, child.id, "scope_service")
    if body.assessment_id is not None:
        from app.db.models import Assessment
        linked = db.get(Assessment, body.assessment_id)
        if linked is None or linked.child_id != child.id:
            raise HTTPException(status_code=400, detail="assessment_id does not belong to specified child")
    ref = Referral(
        child_id=child.id,
        assessment_id=body.assessment_id,
        urgency=body.urgency,
        reason=body.reason,
        target_service=body.target_service,
        status="created",
    )
    db.add(ref)
    db.flush()
    record_audit_event(db, user, "referral.created", "referral", ref.id, {"child_id": child.id, "urgency": ref.urgency})
    db.commit()
    db.refresh(ref)
    return _referral_dto(ref, child)


@router.patch("/{referral_id}/status")
def update_referral_status(
    referral_id: str,
    body: ReferralStatusUpdateRequest,
    db: Session = Depends(get_db),
    user: User = Depends(require_roles("chw", "clinician", "supervisor")),
):
    ref = db.get(Referral, referral_id)
    if ref is None:
        raise HTTPException(status_code=404, detail="Referral not found")
    new_status = body.status.strip().lower()
    if new_status not in VALID_STATUSES:
        raise HTTPException(status_code=400, detail=f"Invalid status; expected one of {sorted(VALID_STATUSES)}")

    # Only clinician / supervisor / admin may record or clear diagnostic reference outcomes
    if body.clinician_reference_outcome is not None and user.role not in ("clinician", "supervisor", "admin"):
        raise HTTPException(status_code=403, detail="Only clinician, supervisor, or admin may record reference outcomes")

    now = datetime.now(timezone.utc)
    ref.status = new_status
    if body.scheduled_for is not None:
        ref.scheduled_for = body.scheduled_for
    if new_status in ("evaluated", "support_started", "closed") and ref.evaluation_completed_at is None:
        ref.evaluation_completed_at = now
    if new_status in ("support_started", "closed") and ref.support_started_at is None:
        ref.support_started_at = now
    if body.clinician_reference_outcome is not None:
        ref.clinician_reference_outcome = body.clinician_reference_outcome
    if body.clinician_notes is not None:
        ref.clinician_notes = body.clinician_notes

    db.flush()
    record_audit_event(
        db,
        user,
        "referral.status_updated",
        "referral",
        ref.id,
        {"status": new_status, "clinician_reference_outcome": ref.clinician_reference_outcome},
    )
    db.commit()
    db.refresh(ref)
    child = db.get(Child, ref.child_id)
    return _referral_dto(ref, child)

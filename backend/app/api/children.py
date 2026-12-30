"""Child registry, trajectories, and tiered revocable parental consent endpoints."""

from __future__ import annotations

import json
import uuid
from datetime import date, datetime, timezone
from pathlib import Path

from fastapi import APIRouter, Depends, HTTPException, Query, status
from pydantic import BaseModel, Field
from sqlalchemy import or_, select
from sqlalchemy.orm import Session

from app.db.models import Assessment, Child, Consent, Referral, User
from app.db.session import get_db
from app.security.auth import ensure_child_access, get_current_user, record_audit_event, require_roles
from smile_core import compute_ages

router = APIRouter(prefix="/api/children", tags=["Children"])

CENTILES_PATH = Path(__file__).resolve().parents[3] / "packages" / "smile-core" / "smile_core" / "data" / "dscore_centiles.json"


class ChildCreateRequest(BaseModel):
    external_code: str | None = None
    display_name: str = Field(min_length=1, max_length=120)
    caregiver_name: str | None = None
    birth_date: date
    sex: str
    gestational_age_weeks: float = Field(default=40.0, ge=20.0, le=45.0)
    country_code: str = "IND"
    region_label: str | None = None
    preferred_language: str = "en"
    consent_service: bool = True
    consent_ai_triage: bool = True
    consent_video_keypoints: bool = False
    consent_research_export: bool = False
    consent_data_sharing: bool = False


class ConsentUpdateRequest(BaseModel):
    guardian_name: str | None = None
    relationship_to_child: str | None = None
    scope_service: bool | None = None
    scope_ai_triage: bool | None = None
    scope_video_keypoints: bool | None = None
    scope_research_export: bool | None = None
    scope_data_sharing: bool | None = None
    revoke_all: bool = False


def _consent_dto(c: Consent | None) -> dict | None:
    if c is None:
        return None
    return {
        "guardian_name": c.guardian_name,
        "relationship_to_child": c.relationship_to_child,
        "jurisdiction": c.jurisdiction,
        "scope_service": c.scope_service,
        "scope_ai_triage": c.scope_ai_triage,
        "scope_video_keypoints": c.scope_video_keypoints,
        "scope_research_export": c.scope_research_export,
        "scope_data_sharing": c.scope_data_sharing,
        "revoked_at": c.revoked_at.isoformat() if c.revoked_at else None,
        "updated_at": c.updated_at.isoformat() if c.updated_at else None,
    }


def _child_dto(c: Child, latest_assessment: Assessment | None = None) -> dict:
    age = compute_ages(c.birth_date, date.today(), c.gestational_age_weeks)
    return {
        "id": c.id,
        "external_code": c.external_code,
        "display_name": c.display_name,
        "caregiver_name": c.caregiver_name,
        "birth_date": c.birth_date.isoformat(),
        "sex": c.sex,
        "gestational_age_weeks": c.gestational_age_weeks,
        "country_code": c.country_code,
        "region_label": c.region_label,
        "preferred_language": c.preferred_language,
        "age": age.to_dict(),
        "consent": _consent_dto(c.consent),
        "latest_triage": latest_assessment.final_triage if latest_assessment else None,
        "latest_d_score": latest_assessment.d_score if latest_assessment else None,
        "latest_daz": latest_assessment.daz_corrected if latest_assessment else None,
        "latest_assessed_at": latest_assessment.assessed_at.isoformat() if latest_assessment else None,
        "created_at": c.created_at.isoformat() if c.created_at else None,
    }


@router.get("")
def list_children(
    q: str | None = Query(default=None),
    country: str | None = Query(default=None),
    db: Session = Depends(get_db),
    user: User = Depends(get_current_user),
):
    stmt = select(Child).order_by(Child.created_at.desc())
    if user.role == "parent":
        stmt = stmt.where(Child.registered_by == user.id)
    if q:
        like = f"%{q.strip()}%"
        stmt = stmt.where(or_(Child.display_name.ilike(like), Child.external_code.ilike(like), Child.caregiver_name.ilike(like)))
    if country:
        stmt = stmt.where(Child.country_code == country.upper())
    children = db.execute(stmt).scalars().all()
    results = []
    for c in children:
        latest = db.execute(
            select(Assessment).where(Assessment.child_id == c.id).order_by(Assessment.assessed_at.desc()).limit(1)
        ).scalar_one_or_none()
        results.append(_child_dto(c, latest))
    return {"items": results, "total": len(results)}


@router.post("", status_code=status.HTTP_201_CREATED)
def create_child(
    body: ChildCreateRequest,
    db: Session = Depends(get_db),
    user: User = Depends(require_roles("chw", "parent", "clinician", "supervisor")),
):
    today = date.today()
    if body.birth_date > today:
        raise HTTPException(status_code=status.HTTP_400_BAD_REQUEST, detail="birth_date cannot be in the future")
    if (today - body.birth_date).days > 2225:
        raise HTTPException(status_code=status.HTTP_400_BAD_REQUEST, detail="SMILE supports children aged 0–72 months")

    sex_norm = "male" if body.sex.strip().lower().startswith("m") else "female"
    cc = body.country_code.strip().upper()[:8]
    code = (body.external_code or f"SMILE-{cc}-{uuid.uuid4().hex[:6].upper()}").strip()
    if db.execute(select(Child).where(Child.external_code == code)).scalar_one_or_none():
        raise HTTPException(status_code=status.HTTP_409_CONFLICT, detail=f"external_code '{code}' already exists")

    child = Child(
        external_code=code,
        display_name=body.display_name.strip(),
        caregiver_name=(body.caregiver_name or "Guardian").strip(),
        birth_date=body.birth_date,
        sex=sex_norm,
        gestational_age_weeks=body.gestational_age_weeks,
        country_code=cc,
        region_label=body.region_label,
        preferred_language=body.preferred_language,
        registered_by=user.id,
    )
    db.add(child)
    db.flush()

    consent = Consent(
        child_id=child.id,
        guardian_name=child.caregiver_name or "Guardian",
        relationship_to_child="parent",
        jurisdiction=cc,
        scope_service=body.consent_service,
        scope_ai_triage=body.consent_ai_triage,
        scope_video_keypoints=body.consent_video_keypoints,
        scope_research_export=body.consent_research_export,
        scope_data_sharing=body.consent_data_sharing,
        updated_by=user.id,
    )
    db.add(consent)
    db.flush()
    record_audit_event(db, user, "child.created", "child", child.id, {"external_code": code, "country_code": cc})
    db.commit()
    db.refresh(child)
    return _child_dto(child)


@router.get("/{child_id}")
def get_child(
    child_id: str,
    db: Session = Depends(get_db),
    user: User = Depends(get_current_user),
):
    child = db.get(Child, child_id)
    if child is None:
        raise HTTPException(status_code=404, detail="Child not found")
    ensure_child_access(user, child)
    assessments = db.execute(
        select(Assessment).where(Assessment.child_id == child.id).order_by(Assessment.assessed_at.desc())
    ).scalars().all()
    referrals = db.execute(
        select(Referral).where(Referral.child_id == child.id).order_by(Referral.created_at.desc())
    ).scalars().all()
    dto = _child_dto(child, assessments[0] if assessments else None)
    dto["assessment_count"] = len(assessments)
    dto["open_referral_count"] = sum(1 for r in referrals if r.status not in ("closed", "support_started", "evaluated"))
    return dto


@router.get("/{child_id}/trajectory")
def get_child_trajectory(
    child_id: str,
    db: Session = Depends(get_db),
    user: User = Depends(get_current_user),
):
    child = db.get(Child, child_id)
    if child is None:
        raise HTTPException(status_code=404, detail="Child not found")
    ensure_child_access(user, child)
    assessments = db.execute(
        select(Assessment).where(Assessment.child_id == child.id).order_by(Assessment.assessed_at.asc())
    ).scalars().all()
    centiles_data = json.loads(CENTILES_PATH.read_text(encoding="utf-8")) if CENTILES_PATH.exists() else {"centiles": []}
    points = [
        {
            "assessment_id": a.id,
            "assessed_at": a.assessed_at.isoformat(),
            "chronological_months": a.chronological_months,
            "corrected_months": a.corrected_months,
            "used_corrected_age": a.used_corrected_age,
            "d_score": a.d_score,
            "d_sem": a.d_sem,
            "daz": a.daz,
            "daz_corrected": a.daz_corrected,
            "haz": a.haz,
            "waz": a.waz,
            "whz": a.whz,
            "hcz": a.hcz,
            "final_triage": a.final_triage,
            "ml_probability": a.ml_probability,
            "ml_severe_probability": a.ml_severe_probability,
            "predicted_next_daz": a.predicted_next_daz,
            "predicted_next_daz_ci90": a.predicted_next_daz_ci90 or [],
        }
        for a in assessments
    ]
    return {
        "child_id": child.id,
        "external_code": child.external_code,
        "display_name": child.display_name,
        "is_preterm": child.gestational_age_weeks < 37.0,
        "gestational_age_weeks": child.gestational_age_weeks,
        "centiles": centiles_data.get("centiles", []),
        "visits": points,
    }


@router.put("/{child_id}/consent")
def update_consent(
    child_id: str,
    body: ConsentUpdateRequest,
    db: Session = Depends(get_db),
    user: User = Depends(require_roles("chw", "parent", "clinician", "supervisor")),
):
    child = db.get(Child, child_id)
    if child is None:
        raise HTTPException(status_code=404, detail="Child not found")
    ensure_child_access(user, child)
    consent = db.execute(select(Consent).where(Consent.child_id == child.id)).scalar_one_or_none()
    if consent is None:
        consent = Consent(child_id=child.id, guardian_name=body.guardian_name or child.caregiver_name or "Guardian", jurisdiction=child.country_code)
        db.add(consent)

    if body.revoke_all:
        consent.scope_service = False
        consent.scope_ai_triage = False
        consent.scope_video_keypoints = False
        consent.scope_research_export = False
        consent.scope_data_sharing = False
        consent.revoked_at = datetime.now(timezone.utc)
    else:
        for field in (
            "guardian_name",
            "relationship_to_child",
            "scope_service",
            "scope_ai_triage",
            "scope_video_keypoints",
            "scope_research_export",
            "scope_data_sharing",
        ):
            val = getattr(body, field)
            if val is not None:
                setattr(consent, field, val)
        if consent.scope_service:
            consent.revoked_at = None

    consent.updated_by = user.id
    db.flush()
    record_audit_event(
        db,
        user,
        "consent.updated" if not body.revoke_all else "consent.revoked",
        "consent",
        consent.id,
        {"child_id": child.id, "scope_service": consent.scope_service, "scope_video_keypoints": consent.scope_video_keypoints, "scope_ai_triage": consent.scope_ai_triage},
    )
    db.commit()
    db.refresh(consent)
    return _consent_dto(consent)

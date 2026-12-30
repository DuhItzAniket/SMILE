"""Offline-first outbox batch synchronization with strict client_uuid idempotency."""

from __future__ import annotations

import uuid
from datetime import date

from fastapi import APIRouter, Depends, HTTPException
from pydantic import BaseModel, Field, ValidationError
from sqlalchemy import select
from sqlalchemy.orm import Session

from app.api.assessments import AssessmentRequest, _assessment_dto, persist_assessment_and_referral
from app.db.models import Assessment, Child, Consent, User
from app.db.session import get_db
from app.security.auth import ensure_child_access, record_audit_event, require_roles
from app.services.assessment_engine import run_assessment_pipeline

router = APIRouter(prefix="/api/sync", tags=["Offline Sync"])


class OfflineChildPayload(BaseModel):
    external_code: str
    display_name: str = Field(min_length=1, max_length=120)
    caregiver_name: str | None = "Guardian"
    birth_date: date
    sex: str = "female"
    gestational_age_weeks: float = Field(default=40.0, ge=20.0, le=45.0)
    country_code: str = "IND"
    region_label: str | None = None
    preferred_language: str = "en"
    consent_service: bool = True
    consent_ai_triage: bool = True
    consent_video_keypoints: bool = False
    consent_research_export: bool = False
    consent_data_sharing: bool = False


class SyncBatchRequest(BaseModel):
    children: list[dict] = Field(default_factory=list)
    assessments: list[dict] = Field(default_factory=list)


@router.post("/batch")
def sync_batch(
    body: SyncBatchRequest,
    db: Session = Depends(get_db),
    user: User = Depends(require_roles("chw", "parent", "clinician", "supervisor")),
):
    children_created = 0
    children_deduplicated = 0
    child_code_map: dict[str, Child] = {}
    errors: list[dict] = []
    today = date.today()

    for raw_cp in body.children:
        try:
            cp = OfflineChildPayload.model_validate(raw_cp)
            if cp.birth_date > today or (today - cp.birth_date).days > 2225:
                raise ValueError("birth_date must be within 0–72 months and not in the future")
        except (ValidationError, ValueError) as exc:
            errors.append({"external_code": (raw_cp or {}).get("external_code"), "error": str(exc)})
            continue

        existing_c = db.execute(select(Child).where(Child.external_code == cp.external_code)).scalar_one_or_none()
        if existing_c is not None:
            children_deduplicated += 1
            child_code_map[cp.external_code] = existing_c
            continue
        cc = cp.country_code.strip().upper()[:8]
        c = Child(
            external_code=cp.external_code,
            display_name=cp.display_name.strip(),
            caregiver_name=(cp.caregiver_name or "Guardian").strip(),
            birth_date=cp.birth_date,
            sex="male" if cp.sex.lower().startswith("m") else "female",
            gestational_age_weeks=cp.gestational_age_weeks,
            country_code=cc,
            region_label=cp.region_label,
            preferred_language=cp.preferred_language,
            registered_by=user.id,
        )
        db.add(c)
        db.flush()
        db.add(Consent(
            child_id=c.id,
            guardian_name=c.caregiver_name or "Guardian",
            jurisdiction=cc,
            scope_service=cp.consent_service,
            scope_ai_triage=cp.consent_ai_triage,
            scope_video_keypoints=cp.consent_video_keypoints,
            scope_research_export=cp.consent_research_export,
            scope_data_sharing=cp.consent_data_sharing,
            updated_by=user.id,
        ))
        db.flush()
        children_created += 1
        child_code_map[cp.external_code] = c

    assessments_created = 0
    assessments_deduplicated = 0
    referrals_created = 0
    synced_items: list[dict] = []

    for raw_ap in body.assessments:
        raw_cid = (raw_ap or {}).get("client_uuid") or str(uuid.uuid4())
        try:
            ap = AssessmentRequest.model_validate(raw_ap)
        except ValidationError as exc:
            errors.append({"client_uuid": raw_cid, "error": f"Invalid offline visit payload: {exc.errors()[0]['msg'] if exc.errors() else str(exc)}"})
            continue

        cid = ap.client_uuid or raw_cid
        existing_a = db.execute(select(Assessment).where(Assessment.client_uuid == cid)).scalar_one_or_none()
        if existing_a is not None:
            assessments_deduplicated += 1
            synced_items.append({"client_uuid": cid, "status": "deduplicated", "assessment_id": existing_a.id})
            continue

        child = db.get(Child, ap.child_id) or child_code_map.get(ap.child_id)
        if child is None:
            errors.append({"client_uuid": cid, "error": f"Child not found: {ap.child_id}"})
            continue
        try:
            ensure_child_access(user, child)
        except HTTPException as exc:
            errors.append({"client_uuid": cid, "error": exc.detail})
            continue

        consent = db.execute(select(Consent).where(Consent.child_id == child.id)).scalar_one_or_none()
        if consent is None or consent.revoked_at is not None or not consent.scope_service:
            errors.append({"client_uuid": cid, "error": "Active scope_service consent required"})
            continue

        payload = ap.model_dump()
        payload["channel"] = "offline_sync"
        try:
            res = run_assessment_pipeline(child, payload, db=db, allow_ml=bool(consent.scope_ai_triage))
        except HTTPException as exc:
            errors.append({"client_uuid": cid, "error": exc.detail})
            continue

        row, created_ref = persist_assessment_and_referral(db, child, user, ap, res, cid, "offline_sync")
        if created_ref is not None:
            referrals_created += 1
        assessments_created += 1
        synced_items.append({
            "client_uuid": cid,
            "status": "created",
            "assessment_id": row.id,
            "referral_created": created_ref,
            "assessment": _assessment_dto(row),
        })

    record_audit_event(
        db,
        user,
        "sync.batch",
        "sync",
        None,
        {
            "children_created": children_created,
            "children_deduplicated": children_deduplicated,
            "assessments_created": assessments_created,
            "assessments_deduplicated": assessments_deduplicated,
            "referrals_created": referrals_created,
            "errors": len(errors),
        },
    )
    db.commit()
    return {
        "children_created": children_created,
        "children_deduplicated": children_deduplicated,
        "assessments_created": assessments_created,
        "assessments_deduplicated": assessments_deduplicated,
        "referrals_created": referrals_created,
        "errors": errors,
        "items": synced_items,
    }

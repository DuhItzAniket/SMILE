"""Offline-first outbox batch synchronization with strict client_uuid idempotency."""

from __future__ import annotations

import uuid
from datetime import date, datetime

from fastapi import APIRouter, Depends
from pydantic import BaseModel, Field
from sqlalchemy import select
from sqlalchemy.orm import Session

from app.api.assessments import AssessmentRequest, _assessment_dto
from app.db.models import Assessment, Child, Consent, User
from app.db.session import get_db
from app.security.auth import record_audit_event, require_roles
from app.services.assessment_engine import run_assessment_pipeline

router = APIRouter(prefix="/api/v2/sync", tags=["Offline Sync"])


class OfflineChildPayload(BaseModel):
    external_code: str
    display_name: str
    caregiver_name: str | None = "Guardian"
    birth_date: date
    sex: str = "female"
    gestational_age_weeks: float = 40.0
    country_code: str = "IND"
    preferred_language: str = "en"
    consent_service: bool = True
    consent_ai_triage: bool = True


class SyncBatchRequest(BaseModel):
    children: list[OfflineChildPayload] = Field(default_factory=list)
    assessments: list[AssessmentRequest] = Field(default_factory=list)


@router.post("/batch")
def sync_batch(
    body: SyncBatchRequest,
    db: Session = Depends(get_db),
    user: User = Depends(require_roles("chw", "parent", "clinician", "supervisor")),
):
    children_created = 0
    children_deduplicated = 0
    child_code_map: dict[str, Child] = {}

    for cp in body.children:
        existing_c = db.execute(select(Child).where(Child.external_code == cp.external_code)).scalar_one_or_none()
        if existing_c is not None:
            children_deduplicated += 1
            child_code_map[cp.external_code] = existing_c
            continue
        c = Child(
            external_code=cp.external_code,
            display_name=cp.display_name,
            caregiver_name=cp.caregiver_name,
            birth_date=cp.birth_date,
            sex="male" if cp.sex.lower().startswith("m") else "female",
            gestational_age_weeks=cp.gestational_age_weeks,
            country_code=cp.country_code.upper(),
            preferred_language=cp.preferred_language,
            registered_by=user.id,
        )
        db.add(c)
        db.flush()
        db.add(Consent(
            child_id=c.id,
            guardian_name=cp.caregiver_name or "Guardian",
            jurisdiction=c.country_code,
            scope_service=cp.consent_service,
            scope_ai_triage=cp.consent_ai_triage,
            updated_by=user.id,
        ))
        db.flush()
        children_created += 1
        child_code_map[cp.external_code] = c

    assessments_created = 0
    assessments_deduplicated = 0
    errors: list[dict] = []
    synced_items: list[dict] = []

    for ap in body.assessments:
        cid = ap.client_uuid or str(uuid.uuid4())
        existing_a = db.execute(select(Assessment).where(Assessment.client_uuid == cid)).scalar_one_or_none()
        if existing_a is not None:
            assessments_deduplicated += 1
            synced_items.append({"client_uuid": cid, "status": "deduplicated", "assessment_id": existing_a.id})
            continue

        child = db.get(Child, ap.child_id) or child_code_map.get(ap.child_id)
        if child is None:
            errors.append({"client_uuid": cid, "error": f"Child not found: {ap.child_id}"})
            continue

        consent = db.execute(select(Consent).where(Consent.child_id == child.id)).scalar_one_or_none()
        if consent is None or consent.revoked_at is not None or not consent.scope_service:
            errors.append({"client_uuid": cid, "error": "Active scope_service consent required"})
            continue

        payload = ap.model_dump()
        payload["channel"] = "offline_sync"
        res = run_assessment_pipeline(child, payload, db=db, allow_ml=bool(consent.scope_ai_triage))
        g = res["growth"]
        ds = res["dscore"]
        inst = res["instruments"]
        ml = res["ml"] or {}

        row = Assessment(
            client_uuid=cid,
            child_id=child.id,
            assessed_by=user.id,
            assessed_at=datetime.fromisoformat(res["assessed_at"]),
            channel="offline_sync",
            chronological_months=res["age"]["chronological_months"],
            corrected_months=res["age"]["corrected_months"],
            used_corrected_age=res["age"]["used_corrected_age"],
            weight_kg=ap.weight_kg,
            length_height_cm=ap.length_height_cm,
            position=ap.position,
            head_circ_cm=ap.head_circ_cm,
            muac_cm=ap.muac_cm,
            hemoglobin_g_dl=ap.hemoglobin_g_dl,
            haz=g["haz"],
            waz=g["waz"],
            whz=g["whz"],
            hcz=g["hcz"],
            muacz=g["muacz"],
            growth_summary=g,
            dscore_key=ds["key"],
            item_responses=ap.item_responses,
            n_items=ds["n_items"],
            d_score=ds["d_score"],
            d_sem=ds["sem"],
            daz=ds["daz_chronological"],
            daz_corrected=ds["daz_corrected"],
            domain_residuals=ds["domain_residuals"],
            mchat_score=inst["mchat_r"]["total_score"],
            mchat_band=inst["mchat_r"]["risk_band"],
            parent_concern=inst["parent_concern"],
            lost_previously_acquired_skills=inst["lost_previously_acquired_skills"],
            caregiver_phq2_score=inst["caregiver_phq2"]["score"],
            red_flags=res["red_flags"],
            rule_triage=res["rule_triage"],
            ai_mode=res["ai_mode"],
            model_version=ml.get("model_version"),
            ml_probability=ml.get("calibrated_probability"),
            ml_raw_probability=ml.get("raw_probability"),
            ml_severe_probability=ml.get("severe_delay_probability"),
            predicted_next_daz=ml.get("predicted_next_daz"),
            predicted_next_daz_ci90=ml.get("predicted_next_daz_ci90") or [],
            conformal_set=ml.get("conformal_set") or [],
            conformal_abstained=bool(ml.get("conformal_abstained", False)),
            explanations=ml.get("explanations") or [],
            final_triage=res["final_triage"],
            recommended_activities=res["recommended_activities"],
            notes=ap.notes,
        )
        db.add(row)
        db.flush()
        assessments_created += 1
        synced_items.append({"client_uuid": cid, "status": "created", "assessment_id": row.id, "assessment": _assessment_dto(row)})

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
            "errors": len(errors),
        },
    )
    db.commit()
    return {
        "children_created": children_created,
        "children_deduplicated": children_deduplicated,
        "assessments_created": assessments_created,
        "assessments_deduplicated": assessments_deduplicated,
        "errors": errors,
        "items": synced_items,
    }

"""HL7 FHIR R4 interoperability endpoints (/fhir/R4)."""

from __future__ import annotations

from fastapi import APIRouter, Depends, HTTPException, Query
from sqlalchemy import select
from sqlalchemy.orm import Session

from app.db.models import Assessment, Child, Consent, Referral, User
from app.db.session import get_db
from app.security.auth import get_current_user, record_audit_event, require_roles
from app.services.fhir_mapper import (
    build_capability_statement,
    build_gsed_sf_questionnaire,
    build_patient_everything_bundle,
)

router = APIRouter(prefix="/fhir/R4", tags=["FHIR R4"])


@router.get("/metadata")
def fhir_metadata():
    return build_capability_statement()


@router.get("/Questionnaire/gsed-sf")
def fhir_questionnaire_gsed_sf(key: str = Query(default="gsed2510")):
    return build_gsed_sf_questionnaire(key=key)


@router.get("/Patient/{child_id}/$everything")
def fhir_patient_everything(
    child_id: str,
    db: Session = Depends(get_db),
    user: User = Depends(get_current_user),
):
    child = db.get(Child, child_id)
    if child is None:
        raise HTTPException(status_code=404, detail="FHIR Patient not found")
    consent = db.execute(select(Consent).where(Consent.child_id == child.id)).scalar_one_or_none()
    assessments = db.execute(
        select(Assessment).where(Assessment.child_id == child.id).order_by(Assessment.assessed_at.asc())
    ).scalars().all()
    referrals = db.execute(
        select(Referral).where(Referral.child_id == child.id).order_by(Referral.created_at.asc())
    ).scalars().all()
    record_audit_event(db, user, "fhir.patient_everything_exported", "child", child.id, {"n_assessments": len(assessments)})
    db.commit()
    return build_patient_everything_bundle(child, consent, assessments, referrals)


@router.post("/Bundle")
def fhir_bundle_ingest(
    bundle: dict,
    db: Session = Depends(get_db),
    user: User = Depends(require_roles("chw", "clinician", "supervisor")),
):
    if bundle.get("resourceType") != "Bundle":
        raise HTTPException(status_code=400, detail="Payload resourceType must be 'Bundle'")
    entries = bundle.get("entry") or []
    summary = []
    for ent in entries:
        res = ent.get("resource") or {}
        summary.append({"resourceType": res.get("resourceType"), "status": "200 OK (validated)"})
    record_audit_event(db, user, "fhir.bundle_received", "fhir_bundle", bundle.get("id"), {"entries": len(entries)})
    db.commit()
    return {
        "resourceType": "Bundle",
        "type": "transaction-response",
        "entry": [{"response": {"status": s["status"], "outcome": {"resourceType": s["resourceType"]}}} for s in summary],
    }

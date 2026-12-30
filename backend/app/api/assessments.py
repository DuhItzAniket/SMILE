"""Assessment, catalog, adaptive CAT, and consented pose-keypoint endpoints."""

from __future__ import annotations

import json
import uuid
from datetime import datetime
from pathlib import Path

from fastapi import APIRouter, Depends, HTTPException, status
from pydantic import BaseModel, Field
from sqlalchemy import select
from sqlalchemy.orm import Session

from app.db.models import Assessment, Child, Referral, User
from app.db.session import get_db
from app.security.auth import ensure_child_access, get_current_user, record_audit_event, require_child_consent, require_roles
from app.services.assessment_engine import run_assessment_pipeline
from app.services.video_qc import evaluate_video_keypoints
from smile_core import MCHAT_R_ITEMS, WHO_MOTOR_MILESTONES, get_instrument_items, select_next_item

router = APIRouter(prefix="/api/assessments", tags=["Assessments"])

CENTILES_PATH = Path(__file__).resolve().parents[3] / "packages" / "smile-core" / "smile_core" / "data" / "dscore_centiles.json"


class AssessmentRequest(BaseModel):
    client_uuid: str | None = None
    child_id: str
    assessed_at: str | None = None
    channel: str = "chw_app"
    weight_kg: float | None = Field(default=None, gt=0, lt=50)
    length_height_cm: float | None = Field(default=None, gt=20, lt=140)
    position: str | None = None  # L | H
    head_circ_cm: float | None = Field(default=None, gt=20, lt=70)
    muac_cm: float | None = Field(default=None, gt=5, lt=30)
    hemoglobin_g_dl: float | None = Field(default=None, gt=2, lt=22)
    dscore_key: str = "auto"
    item_responses: dict[str, int | None] = Field(default_factory=dict)
    mchat_responses: dict[str, bool | int | str | None] | None = None
    who_motor_milestones: dict[str, bool | int | None] | None = None
    parent_concern: str = "none"
    lost_previously_acquired_skills: bool = False
    phq2_q1: int | None = Field(default=None, ge=0, le=3)
    phq2_q2: int | None = Field(default=None, ge=0, le=3)
    horizon_months: float | None = Field(default=6.0, gt=0.0, le=60.0)
    apply_country_recal: bool = False
    auto_create_referral: bool = True
    video_qc_summary: dict | None = None
    notes: str | None = None


class CatNextRequest(BaseModel):
    age_months: float = Field(ge=0.0, le=75.0)
    responses_so_far: dict[str, int | None] = Field(default_factory=dict)
    instrument: str = "gs1"
    key: str = "gsed2510"
    target_sem: float = Field(default=1.6, gt=0.0, le=10.0)
    min_items: int = 5
    max_items: int = 12


class VideoKeypointsRequest(BaseModel):
    child_id: str
    task: str  # independent_sitting | standing_stability | independent_walking
    frames: list[dict]


def _assessment_dto(a: Assessment) -> dict:
    return {
        "id": a.id,
        "client_uuid": a.client_uuid,
        "child_id": a.child_id,
        "assessed_at": a.assessed_at.isoformat() if a.assessed_at else None,
        "channel": a.channel,
        "chronological_months": a.chronological_months,
        "corrected_months": a.corrected_months,
        "used_corrected_age": a.used_corrected_age,
        "weight_kg": a.weight_kg,
        "length_height_cm": a.length_height_cm,
        "head_circ_cm": a.head_circ_cm,
        "muac_cm": a.muac_cm,
        "hemoglobin_g_dl": a.hemoglobin_g_dl,
        "haz": a.haz,
        "waz": a.waz,
        "whz": a.whz,
        "hcz": a.hcz,
        "muacz": a.muacz,
        "growth_summary": a.growth_summary,
        "dscore_key": a.dscore_key,
        "n_items": a.n_items,
        "d_score": a.d_score,
        "d_sem": a.d_sem,
        "daz": a.daz,
        "daz_corrected": a.daz_corrected,
        "domain_residuals": a.domain_residuals,
        "mchat_score": a.mchat_score,
        "mchat_band": a.mchat_band,
        "parent_concern": a.parent_concern,
        "lost_previously_acquired_skills": a.lost_previously_acquired_skills,
        "caregiver_phq2_score": a.caregiver_phq2_score,
        "red_flags": a.red_flags,
        "rule_triage": a.rule_triage,
        "ai_mode": a.ai_mode,
        "model_version": a.model_version,
        "ml_probability": a.ml_probability,
        "ml_raw_probability": a.ml_raw_probability,
        "ml_severe_probability": a.ml_severe_probability,
        "predicted_next_daz": a.predicted_next_daz,
        "predicted_next_daz_ci90": a.predicted_next_daz_ci90 or [],
        "conformal_set": a.conformal_set,
        "conformal_abstained": a.conformal_abstained,
        "explanations": a.explanations,
        "final_triage": a.final_triage,
        "recommended_activities": a.recommended_activities,
        "video_qc_summary": a.video_qc_summary,
        "notes": a.notes,
    }


def persist_assessment_and_referral(
    db: Session,
    child: Child,
    user: User,
    body: AssessmentRequest,
    res: dict,
    cid: str,
    channel: str,
) -> tuple[Assessment, dict | None]:
    g = res["growth"]
    ds = res["dscore"]
    inst = res["instruments"]
    ml = res["ml"] or {}

    row = Assessment(
        client_uuid=cid,
        child_id=child.id,
        assessed_by=user.id,
        assessed_at=datetime.fromisoformat(res["assessed_at"]),
        channel=channel,
        chronological_months=res["age"]["chronological_months"],
        corrected_months=res["age"]["corrected_months"],
        used_corrected_age=res["age"]["used_corrected_age"],
        weight_kg=body.weight_kg,
        length_height_cm=body.length_height_cm,
        position=body.position,
        head_circ_cm=body.head_circ_cm,
        muac_cm=body.muac_cm,
        hemoglobin_g_dl=body.hemoglobin_g_dl,
        haz=g["haz"],
        waz=g["waz"],
        whz=g["whz"],
        hcz=g["hcz"],
        muacz=g["muacz"],
        growth_summary=g,
        dscore_key=ds["key"],
        item_responses=body.item_responses,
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
        video_qc_summary=body.video_qc_summary,
        notes=body.notes,
    )
    db.add(row)
    db.flush()

    created_ref = None
    if body.auto_create_referral and row.final_triage in ("refer", "needs_specialist_review"):
        urgency = res["recommended_urgency"] or "priority_30d"
        reason = res["fusion_reason"]
        ref = Referral(
            child_id=child.id,
            assessment_id=row.id,
            urgency=urgency,
            reason=reason,
            target_service="Developmental Pediatrics / Early Intervention",
            status="created",
        )
        db.add(ref)
        db.flush()
        created_ref = {"id": ref.id, "urgency": ref.urgency, "status": ref.status, "reason": ref.reason}
        record_audit_event(db, user, "referral.auto_created", "referral", ref.id, {"assessment_id": row.id, "urgency": urgency, "channel": channel})

    record_audit_event(
        db,
        user,
        "assessment.created",
        "assessment",
        row.id,
        {"child_id": child.id, "final_triage": row.final_triage, "red_flags": len(row.red_flags), "abstained": row.conformal_abstained, "channel": channel},
    )
    return row, created_ref


@router.get("/catalog")
def get_assessment_catalog(_user: User = Depends(get_current_user)):
    centiles = json.loads(CENTILES_PATH.read_text(encoding="utf-8")) if CENTILES_PATH.exists() else {"centiles": []}
    return {
        "dscore_key": "gsed2510",
        "gsed_sf_items": get_instrument_items("gs1", key="gsed2510"),
        "mchat_r_items": MCHAT_R_ITEMS,
        "who_motor_milestones": WHO_MOTOR_MILESTONES,
        "dscore_centiles": centiles.get("centiles", []),
    }


@router.post("/preview")
def preview_assessment(
    body: AssessmentRequest,
    db: Session = Depends(get_db),
    user: User = Depends(get_current_user),
):
    child = db.get(Child, body.child_id)
    if child is None:
        raise HTTPException(status_code=404, detail="Child not found")
    ensure_child_access(user, child)
    consent = require_child_consent(db, child.id, "scope_service")
    return run_assessment_pipeline(child, body.model_dump(), db=db, allow_ml=bool(consent.scope_ai_triage))


@router.post("", status_code=status.HTTP_201_CREATED)
def create_assessment(
    body: AssessmentRequest,
    db: Session = Depends(get_db),
    user: User = Depends(require_roles("chw", "parent", "clinician", "supervisor")),
):
    child = db.get(Child, body.child_id)
    if child is None:
        raise HTTPException(status_code=404, detail="Child not found")
    ensure_child_access(user, child)
    consent = require_child_consent(db, child.id, "scope_service")

    cid = body.client_uuid or str(uuid.uuid4())
    existing = db.execute(select(Assessment).where(Assessment.client_uuid == cid)).scalar_one_or_none()
    if existing is not None:
        return {"deduplicated": True, "assessment": _assessment_dto(existing), "referral_created": None}

    res = run_assessment_pipeline(child, body.model_dump(), db=db, allow_ml=bool(consent.scope_ai_triage))
    row, created_ref = persist_assessment_and_referral(db, child, user, body, res, cid, body.channel)
    db.commit()
    db.refresh(row)
    return {
        "deduplicated": False,
        "assessment": _assessment_dto(row),
        "pipeline": res,
        "referral_created": created_ref,
    }


@router.get("/child/{child_id}")
def list_child_assessments(
    child_id: str,
    db: Session = Depends(get_db),
    user: User = Depends(get_current_user),
):
    child = db.get(Child, child_id)
    if child is None:
        raise HTTPException(status_code=404, detail="Child not found")
    ensure_child_access(user, child)
    rows = db.execute(
        select(Assessment).where(Assessment.child_id == child_id).order_by(Assessment.assessed_at.desc())
    ).scalars().all()
    return {"items": [_assessment_dto(r) for r in rows], "total": len(rows)}


@router.post("/cat/next")
def cat_next(body: CatNextRequest, _user: User = Depends(get_current_user)):
    return select_next_item(
        age_months=body.age_months,
        responses_so_far=body.responses_so_far,
        instrument=body.instrument,
        key=body.key,
        target_sem=body.target_sem,
        min_items=body.min_items,
        max_items=body.max_items,
    )


@router.post("/video-keypoints/evaluate")
def video_keypoints_evaluate(
    body: VideoKeypointsRequest,
    db: Session = Depends(get_db),
    user: User = Depends(require_roles("chw", "parent", "clinician", "supervisor")),
):
    child = db.get(Child, body.child_id)
    if child is None:
        raise HTTPException(status_code=404, detail="Child not found")
    ensure_child_access(user, child)
    # Strict DPDP Act §9 / GDPR consent gate: returns HTTP 403 if video_keypoints consent not granted
    require_child_consent(db, child.id, "scope_video_keypoints")
    result = evaluate_video_keypoints(body.task, body.frames)
    record_audit_event(
        db,
        user,
        "video_keypoints.evaluated",
        "child",
        child.id,
        {"task": body.task, "status": result.get("status"), "qc_passed": result.get("qc_passed"), "raw_video_uploaded": False},
    )
    db.commit()
    return result

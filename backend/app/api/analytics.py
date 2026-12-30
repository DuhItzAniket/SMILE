"""Programme analytics, live research benchmark artifacts, and DHIS2 k-anonymous export."""

from __future__ import annotations

import json
from pathlib import Path

from fastapi import APIRouter, Depends, Query
from sqlalchemy import select
from sqlalchemy.orm import Session

from app.config import get_settings
from app.db.models import Assessment, Child, Referral, User
from app.db.session import get_db
from app.security.auth import get_current_user, require_roles, verify_audit_chain
from app.services.fhir_mapper import build_dhis2_aggregate_export

router = APIRouter(prefix="/api/analytics", tags=["Analytics"])


def _load_json_artifact(name: str) -> dict | None:
    settings = get_settings()
    path = Path(settings.artifacts_dir) / name
    if not path.exists():
        return None
    return json.loads(path.read_text(encoding="utf-8"))


@router.get("/summary")
def analytics_summary(
    db: Session = Depends(get_db),
    _user: User = Depends(get_current_user),
):
    children = db.execute(select(Child)).scalars().all()
    assessments = db.execute(select(Assessment).order_by(Assessment.assessed_at.asc())).scalars().all()
    referrals = db.execute(select(Referral)).scalars().all()

    latest_by_child: dict[str, Assessment] = {}
    for a in assessments:
        latest_by_child[a.child_id] = a

    triage_counts = {"typical": 0, "monitor": 0, "needs_specialist_review": 0, "refer": 0}
    ml_scored = 0
    abstained = 0
    for a in latest_by_child.values():
        triage_counts[a.final_triage] = triage_counts.get(a.final_triage, 0) + 1
        if a.ml_probability is not None:
            ml_scored += 1
            if a.conformal_abstained:
                abstained += 1

    n_screened = len(latest_by_child)
    on_track_pct = round((triage_counts["typical"] / n_screened) * 100.0, 1) if n_screened else 0.0
    abstention_pct = round((abstained / ml_scored) * 100.0, 1) if ml_scored else 0.0

    # North-Star 45d evaluation & 90d support loop closure
    eval_within_45 = 0
    support_within_90 = 0
    overdue_45 = 0
    funnel = {"created": 0, "scheduled": 0, "attended": 0, "evaluated": 0, "support_started": 0, "closed": 0, "lost_to_followup": 0}
    from datetime import datetime, timezone

    def _to_utc(dt):
        return dt.astimezone(timezone.utc) if dt.tzinfo is not None else dt.replace(tzinfo=timezone.utc)

    now_utc = datetime.now(timezone.utc)
    for r in referrals:
        funnel[r.status] = funnel.get(r.status, 0) + 1
        created_utc = _to_utc(r.created_at)
        if r.evaluation_completed_at:
            days = (_to_utc(r.evaluation_completed_at) - created_utc).days
            if days <= 45:
                eval_within_45 += 1
        else:
            if (now_utc - created_utc).days > 45:
                overdue_45 += 1
        if r.support_started_at:
            days_s = (_to_utc(r.support_started_at) - created_utc).days
            if days_s <= 90:
                support_within_90 += 1

    n_refs = len(referrals)
    pct_eval_45 = round((eval_within_45 / n_refs) * 100.0, 1) if n_refs else 0.0
    pct_support_90 = round((support_within_90 / n_refs) * 100.0, 1) if n_refs else 0.0

    # Equity breakdown by country & sex
    child_map = {c.id: c for c in children}
    by_country: dict[str, dict] = {}
    by_sex: dict[str, dict] = {}
    for cid, a in latest_by_child.items():
        c = child_map.get(cid)
        if c is None:
            continue
        for bucket, key in ((by_country, c.country_code), (by_sex, c.sex)):
            rec = bucket.setdefault(key, {"group": key, "screened": 0, "on_track": 0, "referred_or_review": 0})
            rec["screened"] += 1
            if a.final_triage == "typical":
                rec["on_track"] += 1
            if a.final_triage in ("refer", "needs_specialist_review"):
                rec["referred_or_review"] += 1

    audit_health = verify_audit_chain(db)

    return {
        "total_children": len(children),
        "total_assessments": len(assessments),
        "children_screened": n_screened,
        "sdg421_on_track_pct": on_track_pct,
        "triage_distribution": triage_counts,
        "ml_scored_latest": ml_scored,
        "conformal_abstention_rate_pct": abstention_pct,
        "referrals": {
            "total": n_refs,
            "eval_within_45d_pct": pct_eval_45,
            "support_within_90d_pct": pct_support_90,
            "overdue_45d_count": overdue_45,
            "funnel": funnel,
        },
        "equity_by_country": list(by_country.values()),
        "equity_by_sex": list(by_sex.values()),
        "audit_chain": audit_health,
    }


@router.get("/research-benchmarks")
def research_benchmarks(_user: User = Depends(get_current_user)):
    return {
        "study1_leakage_audit": _load_json_artifact("leakage_audit_report.json"),
        "study2_global_model": _load_json_artifact("model_ladder_results.json"),
        "study2_cohort_summary": _load_json_artifact("cohort_summary.json"),
        "study3_cat_simulation": _load_json_artifact("cat_simulation_results.json"),
        "model_bundle_meta": _load_json_artifact("model_bundle.json"),
        "foundation_corpus_summary": _load_json_artifact("foundation_corpus_summary.json"),
        "foundation_model_spec": _load_json_artifact("foundation_model_spec.json"),
        "foundation_l4_results": _load_json_artifact("foundation_l4_results.json"),
        "model_diagnostics_report": _load_json_artifact("model_diagnostics_report.json"),
    }


@router.get("/dhis2-export")
def dhis2_export(
    k_min: int = Query(default=5, ge=5, le=50),
    db: Session = Depends(get_db),
    _user: User = Depends(require_roles("chw", "clinician", "supervisor")),
):
    children = db.execute(select(Child)).scalars().all()
    assessments = db.execute(select(Assessment)).scalars().all()
    referrals = db.execute(select(Referral)).scalars().all()
    return build_dhis2_aggregate_export(children, assessments, referrals, k_min=k_min)

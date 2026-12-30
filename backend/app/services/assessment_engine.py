"""End-to-end SMILE clinical assessment engine combining smile-core rules, D-score/DAZ, ONNX ML, and late fusion."""

from __future__ import annotations

import math
from datetime import date, datetime, timezone

from fastapi import HTTPException
from sqlalchemy import select
from sqlalchemy.orm import Session

from app.config import get_settings
from app.db.models import Assessment, Child
from app.services.foundation_predictor import predict_clinical_visit_with_foundation
from app.services.onnx_predictor import get_predictor
from smile_core import (
    compute_ages,
    compute_domain_residuals,
    compute_dscore,
    evaluate_growth,
    evaluate_red_flags,
    evaluate_who_motor_windows,
    max_red_flag_urgency,
    recommend_activities,
    score_caregiver_phq2,
    score_mchat_r,
)


def _compute_history_stats(prior_assessments: list[Assessment], current_dt: datetime, current_daz: float | None) -> dict:
    valid_priors = [a for a in prior_assessments if a.daz_corrected is not None]
    if not valid_priors:
        return {
            "has_prior_visit": 0.0,
            "daz_slope_per_year": None,
            "min_historical_daz": current_daz,
        }

    valid_priors.sort(key=lambda a: a.assessed_at if a.assessed_at.tzinfo else a.assessed_at.replace(tzinfo=timezone.utc))
    last = valid_priors[-1]
    last_dt = last.assessed_at if last.assessed_at.tzinfo else last.assessed_at.replace(tzinfo=timezone.utc)
    cur_dt = current_dt if current_dt.tzinfo else current_dt.replace(tzinfo=timezone.utc)
    dt_years = (cur_dt - last_dt).total_seconds() / (365.25 * 86400.0)
    slope = None
    if current_daz is not None and dt_years >= (30.0 / 365.25):
        slope = (current_daz - float(last.daz_corrected)) / dt_years

    hist_vals = [float(a.daz_corrected) for a in valid_priors]
    if current_daz is not None:
        hist_vals.append(current_daz)
    return {
        "has_prior_visit": 1.0,
        "daz_slope_per_year": round(slope, 4) if (slope is not None and math.isfinite(slope)) else None,
        "min_historical_daz": round(min(hist_vals), 3) if hist_vals else None,
    }


def run_assessment_pipeline(
    child: Child,
    payload: dict,
    db: Session | None = None,
    ai_mode_override: str | None = None,
    allow_ml: bool = True,
) -> dict:
    """Execute L1 Measurement -> L2 Rules -> L3 Prognostic ML -> L6 Late Fusion -> L7 Activities."""
    settings = get_settings()
    ai_mode = (ai_mode_override or settings.ai_mode or "active").lower()

    try:
        assessed_at_raw = payload.get("assessed_at")
        if isinstance(assessed_at_raw, str):
            assessed_at = datetime.fromisoformat(assessed_at_raw.replace("Z", "+00:00"))
        elif isinstance(assessed_at_raw, datetime):
            assessed_at = assessed_at_raw
        else:
            assessed_at = datetime.now(timezone.utc)
        if assessed_at.tzinfo is None:
            assessed_at = assessed_at.replace(tzinfo=timezone.utc)

        # 1. Preterm-corrected age
        age_res = compute_ages(
            birth_date=child.birth_date,
            assessment_date=assessed_at.date(),
            gestational_age_weeks=child.gestational_age_weeks,
        )

        # 2. WHO Child Growth Standards z-scores (uses corrected age when <24 mo preterm)
        growth_res = evaluate_growth(
            sex=child.sex,
            age_days=age_res.corrected_days if age_res.used_corrected_age else age_res.chronological_days,
            weight_kg=payload.get("weight_kg"),
            length_height_cm=payload.get("length_height_cm"),
            position=payload.get("position"),
            head_circ_cm=payload.get("head_circ_cm"),
            muac_cm=payload.get("muac_cm"),
            hemoglobin_g_dl=payload.get("hemoglobin_g_dl"),
        )
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc

    # 3. WHO GSED D-score / DAZ + domain residuals
    item_responses = payload.get("item_responses") or {}
    dscore_key = payload.get("dscore_key") or "auto"
    ds_chron = compute_dscore(
        responses=item_responses,
        age=age_res.chronological_days,
        xunit="days",
        key=dscore_key,
    )
    ds_corr = compute_dscore(
        responses=item_responses,
        age=age_res.corrected_days,
        xunit="days",
        key=dscore_key,
    )
    domain_res = compute_domain_residuals(
        responses=item_responses,
        age_years=ds_corr.age_years,
        key=ds_corr.key,
    )

    # 4. Standardized instruments
    mchat_res = score_mchat_r(payload.get("mchat_responses"), age_res.corrected_months)
    who_motor = evaluate_who_motor_windows(payload.get("who_motor_milestones"), age_res.corrected_months)
    phq2_res = score_caregiver_phq2(payload.get("phq2_q1"), payload.get("phq2_q2"))
    parent_concern = str(payload.get("parent_concern") or "none").lower()
    lost_skills = bool(payload.get("lost_previously_acquired_skills", False))

    # 5. Non-overridable red flags
    red_flags = evaluate_red_flags(
        growth=growth_res,
        daz_corrected=ds_corr.daz,
        n_dscore_items=ds_corr.n_items,
        mchat=mchat_res,
        who_motor=who_motor,
        lost_previously_acquired_skills=lost_skills,
    )
    red_flag_dicts = [rf.to_dict() for rf in red_flags]
    rf_urgency = max_red_flag_urgency(red_flags)

    # Rule-based triage (deterministic, non-device core)
    if red_flags:
        rule_triage = "refer"
    elif (
        (ds_corr.daz is not None and ds_corr.n_items >= 4 and ds_corr.daz < -1.0)
        or mchat_res.risk_band == "medium"
        or growth_res.mam
        or growth_res.stunting in ("moderate", "severe")
        or growth_res.head_circ_alert == "monitor"
        or growth_res.anemia == "mild_moderate"
        or parent_concern == "high"
    ):
        rule_triage = "monitor"
    else:
        rule_triage = "typical"

    # 6. Historical trajectory features & ONNX ML prognostic model
    prior_assessments: list[Assessment] = []
    if db is not None:
        prior_assessments = list(
            db.execute(
                select(Assessment)
                .where(Assessment.child_id == child.id)
                .order_by(Assessment.assessed_at.asc())
            )
            .scalars()
            .all()
        )
    hist = _compute_history_stats(prior_assessments, assessed_at, ds_corr.daz)

    predictor = get_predictor() if allow_ml else None
    ml_output = None
    if predictor is not None and ds_corr.d_score is not None and ds_corr.daz is not None and ds_corr.n_items >= 4:
        ga_days = float(child.gestational_age_weeks) * 7.0 if child.gestational_age_weeks is not None else None
        features = {
            "age_months": age_res.chronological_months,
            "horizon_months": float(payload.get("horizon_months") or 6.0),
            "sex_male": 1.0 if child.sex.lower().startswith("m") else 0.0,
            "gagebrth_days_imputed": ga_days if ga_days is not None else 280.0,
            "gagebrth_missing": 0.0 if ga_days is not None else 1.0,
            "is_preterm": 1.0 if age_res.is_preterm else 0.0,
            "current_d": ds_chron.d_score,
            "current_sem": ds_corr.sem,
            "current_daz": ds_chron.daz,
            "current_daz_corrected": ds_corr.daz,
            "n_items": float(ds_corr.n_items),
            "pass_proportion": ds_corr.pass_proportion,
            "res_language": domain_res.get("language"),
            "res_fine_motor": domain_res.get("fine_motor"),
            "res_gross_motor": domain_res.get("gross_motor"),
            "res_social_cognitive": domain_res.get("social_cognitive"),
            "has_prior_visit": hist["has_prior_visit"],
            "daz_slope_per_year": hist["daz_slope_per_year"],
            "min_historical_daz": hist["min_historical_daz"],
        }
        ml_output = predictor.predict(
            features=features,
            country_code=child.country_code,
            apply_country_recal=bool(payload.get("apply_country_recal", False)),
        )
        fm_teacher = predict_clinical_visit_with_foundation(features)
        if fm_teacher is not None:
            ml_output["foundation_teacher"] = fm_teacher

    # 7. Late Fusion & Safety Invariant (monotone 4-tier: typical < monitor < needs_specialist_review < refer)
    final_triage = rule_triage
    fusion_reason = "Deterministic clinical rule baseline."
    if red_flags:
        final_triage = "refer"
        fusion_reason = f"Non-overridable clinical red flag triggered ({', '.join(f.code for f in red_flags)})."
    elif ml_output is not None and ai_mode == "active":
        p_cal = ml_output["calibrated_probability"]
        c_set = ml_output["conformal_set"]
        abstained = ml_output["conformal_abstained"]
        thr_mon = ml_output["threshold_monitor"]
        thr_ref = ml_output["threshold_refer"]
        if c_set == ["high"] or p_cal >= thr_ref:
            final_triage = "refer"
            fusion_reason = f"Prognostic model elevated risk ({p_cal*100:.1f}% calibrated; threshold {thr_ref*100:.0f}%)."
        elif p_cal >= thr_mon:
            if abstained:
                final_triage = "needs_specialist_review"
                fusion_reason = f"Moderate risk ({p_cal*100:.1f}%) within {int((1-ml_output['conformal_alpha'])*100)}% conformal abstention zone ({c_set}) — specialist review advised."
            else:
                final_triage = "monitor"
                fusion_reason = f"Prognostic model moderate risk ({p_cal*100:.1f}% calibrated); recommend closer monitoring."
        elif abstained and rule_triage == "typical":
            final_triage = "monitor"
            fusion_reason = f"Borderline conformal interval ({p_cal*100:.1f}% calibrated, set {c_set}); closer developmental monitoring recommended."
        elif rule_triage != "typical":
            fusion_reason = f"Deterministic clinical rule ({rule_triage}) preserved over low prognostic score ({p_cal*100:.1f}%)."
        else:
            fusion_reason = "Rule triage and calibrated prognostic model concordant."
    elif ml_output is not None and ai_mode == "shadow":
        fusion_reason = "AI running in shadow mode (logged for evaluation only; rule triage governs)."

    # 8. Evidence-graded Nurturing Care activity plan (always provided!)
    nutrition_flag = bool(
        growth_res.sam
        or growth_res.mam
        or growth_res.stunting in ("moderate", "severe")
        or growth_res.underweight in ("moderate", "severe")
        or growth_res.anemia in ("mild_moderate", "severe")
    )
    activities = recommend_activities(
        age_months=age_res.corrected_months,
        domain_residuals=domain_res,
        triage=final_triage,
        nutrition_flag=nutrition_flag,
        caregiver_distress=bool(phq2_res.get("flag")),
        limit=4,
    )

    return {
        "assessed_at": assessed_at.isoformat(),
        "age": age_res.to_dict(),
        "growth": growth_res.to_dict(),
        "dscore": {
            "key": ds_corr.key,
            "population": ds_corr.population,
            "n_items": ds_corr.n_items,
            "pass_proportion": ds_corr.pass_proportion,
            "d_score": ds_corr.d_score,
            "sem": ds_corr.sem,
            "daz_chronological": ds_chron.daz,
            "daz_corrected": ds_corr.daz,
            "domain_residuals": domain_res,
            "history": hist,
        },
        "instruments": {
            "mchat_r": mchat_res.to_dict(),
            "who_motor_windows": who_motor,
            "caregiver_phq2": phq2_res,
            "parent_concern": parent_concern,
            "lost_previously_acquired_skills": lost_skills,
        },
        "red_flags": red_flag_dicts,
        "recommended_urgency": rf_urgency or ("priority_30d" if final_triage in ("refer", "needs_specialist_review") else None),
        "rule_triage": rule_triage,
        "ai_mode": ai_mode,
        "ml": ml_output,
        "final_triage": final_triage,
        "fusion_reason": fusion_reason,
        "recommended_activities": activities,
    }

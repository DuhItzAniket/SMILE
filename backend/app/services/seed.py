"""Idempotent demo data seeder executing the REAL smile-core + ONNX + SHA-256 audit pipeline."""

from __future__ import annotations

from datetime import date, datetime, timedelta, timezone

from sqlalchemy import select
from sqlalchemy.orm import Session

from app.db.models import Assessment, Child, Consent, Referral, User
from app.security.auth import hash_password, record_audit_event
from app.services.assessment_engine import run_assessment_pipeline
from smile_core.dscore import get_instrument_items


def _save_assessment(
    db: Session,
    child: Child,
    actor: User,
    client_uuid: str,
    payload: dict,
) -> Assessment:
    res = run_assessment_pipeline(child, payload, db=db, allow_ml=True)
    assessed_at = datetime.fromisoformat(res["assessed_at"])
    g = res["growth"]
    ds = res["dscore"]
    inst = res["instruments"]
    ml = res["ml"] or {}

    row = Assessment(
        client_uuid=client_uuid,
        child_id=child.id,
        assessed_by=actor.id,
        assessed_at=assessed_at,
        channel=payload.get("channel", "chw_app"),
        chronological_months=res["age"]["chronological_months"],
        corrected_months=res["age"]["corrected_months"],
        used_corrected_age=res["age"]["used_corrected_age"],
        weight_kg=payload.get("weight_kg"),
        length_height_cm=payload.get("length_height_cm"),
        position=payload.get("position"),
        head_circ_cm=payload.get("head_circ_cm"),
        muac_cm=payload.get("muac_cm"),
        hemoglobin_g_dl=payload.get("hemoglobin_g_dl"),
        haz=g["haz"],
        waz=g["waz"],
        whz=g["whz"],
        hcz=g["hcz"],
        muacz=g["muacz"],
        growth_summary=g,
        dscore_key=ds["key"],
        item_responses=payload.get("item_responses") or {},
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
        notes=payload.get("notes"),
    )
    db.add(row)
    db.flush()
    record_audit_event(
        db,
        actor,
        action="assessment.created",
        entity_type="assessment",
        entity_id=row.id,
        payload={"child_id": child.id, "final_triage": row.final_triage, "model_version": row.model_version},
    )
    return row


def _gs1_responses_around_tau(target_tau: float, pass_below: bool = True, pass_window: int = 0) -> dict[str, int]:
    items = get_instrument_items("gs1", key="gsed2510")
    out: dict[str, int] = {}
    # Pick 10 items straddling target_tau for realistic administration
    sorted_by_dist = sorted(items, key=lambda x: abs(x["tau"] - target_tau))[:10]
    for idx, it in enumerate(sorted(sorted_by_dist, key=lambda x: x["tau"])):
        if pass_below:
            out[it["item"]] = 1 if (it["tau"] < target_tau + pass_window) else 0
        else:
            out[it["item"]] = 1 if idx < 2 else 0
    return out


def seed_demo_data(db: Session) -> None:
    if db.execute(select(User).limit(1)).scalar_one_or_none() is not None:
        return

    demo_pw = hash_password("SmileDemo!2026")
    users = [
        User(username="chw_demo", full_name="Priya Nair (Frontline CHW)", email="chw@smile-ecd.org", password_hash=demo_pw, role="chw", jurisdiction="IND", preferred_language="en"),
        User(username="parent_demo", full_name="Amina Ochieng (Caregiver)", email="parent@smile-ecd.org", password_hash=demo_pw, role="parent", jurisdiction="KEN", preferred_language="sw"),
        User(username="clinician_demo", full_name="Dr. Mateo Silva (Developmental Pediatrics)", email="clinician@smile-ecd.org", password_hash=demo_pw, role="clinician", jurisdiction="GLOBAL", preferred_language="es"),
        User(username="supervisor_demo", full_name="Dr. Ananya Rao (Programme Supervisor)", email="supervisor@smile-ecd.org", password_hash=demo_pw, role="supervisor", jurisdiction="GLOBAL", preferred_language="en"),
        User(username="admin", full_name="SMILE Administrator", email="admin@smile-ecd.org", password_hash=demo_pw, role="admin", jurisdiction="GLOBAL", preferred_language="en"),
    ]
    db.add_all(users)
    db.flush()

    chw, parent, clinician, supervisor, admin = users
    record_audit_event(db, admin, "system.seed_initialized", "system", "smile", {"users_created": len(users)})

    today = date.today()
    now = datetime.now(timezone.utc)

    # 8 multi-country demo children (5 in IND so IND passes k>=5 DHIS2, <5 in BRA/KEN/COL so suppression is shown!)
    specs = [
        ("SMILE-IND-001", "Aarav K.", "Kavitha K.", today - timedelta(days=550), "male", 40.0, "IND", "Telangana", "te", True, False),
        ("SMILE-IND-002", "Meera S.", "Sunita S.", today - timedelta(days=340), "female", 33.0, "IND", "Karnataka", "hi", True, False),  # 33w preterm!
        ("SMILE-IND-003", "Rohan V.", "Lakshmi V.", today - timedelta(days=680), "male", 39.0, "IND", "Andhra Pradesh", "te", True, False),  # M-CHAT-R high risk
        ("SMILE-IND-004", "Diya M.", "Rekha M.", today - timedelta(days=480), "female", 40.0, "IND", "Tamil Nadu", "en", True, True),  # video consent granted
        ("SMILE-IND-005", "Kabir P.", "Pooja P.", today - timedelta(days=760), "male", 38.0, "IND", "Kerala", "en", True, False),
        ("SMILE-KEN-001", "Zuri O.", "Amina O.", today - timedelta(days=420), "female", 39.0, "KEN", "Kisumu", "sw", True, False),  # longitudinal declining DAZ
        ("SMILE-COL-001", "Sofia G.", "Camila G.", today - timedelta(days=610), "female", 40.0, "COL", "Antioquia", "es", True, False),  # borderline / abstention candidate
        ("SMILE-BRA-001", "Lucas R.", "Mariana R.", today - timedelta(days=300), "male", 36.0, "BRA", "Bahia", "en", True, False),  # preterm thriving
    ]

    children_map: dict[str, Child] = {}
    for code, name, cg, dob, sex, ga, cc, reg, lang, ai_ok, vid_ok in specs:
        c = Child(
            external_code=code,
            display_name=name,
            caregiver_name=cg,
            birth_date=dob,
            sex=sex,
            gestational_age_weeks=ga,
            country_code=cc,
            region_label=reg,
            preferred_language=lang,
            registered_by=parent.id if code == "SMILE-KEN-001" else chw.id,
        )
        db.add(c)
        db.flush()
        consent = Consent(
            child_id=c.id,
            guardian_name=cg,
            relationship_to_child="parent",
            jurisdiction=cc,
            scope_service=True,
            scope_ai_triage=ai_ok,
            scope_video_keypoints=vid_ok,
            scope_research_export=False,
            scope_data_sharing=False,
            updated_by=chw.id,
        )
        db.add(consent)
        db.flush()
        record_audit_event(db, chw, "child.registered", "child", c.id, {"external_code": code, "country_code": cc})
        children_map[code] = c

    # 1. Thriving Indian toddler (SMILE-IND-001, ~18 mo)
    _save_assessment(db, children_map["SMILE-IND-001"], chw, "seed-ind001-v1", {
        "assessed_at": (now - timedelta(days=180)).isoformat(),
        "weight_kg": 9.6, "length_height_cm": 76.2, "position": "L", "head_circ_cm": 46.1, "muac_cm": 14.5, "hemoglobin_g_dl": 11.8,
        "item_responses": _gs1_responses_around_tau(53.0, pass_below=True, pass_window=4),
        "parent_concern": "none",
        "notes": "Baseline thriving visit.",
    })
    _save_assessment(db, children_map["SMILE-IND-001"], chw, "seed-ind001-v2", {
        "assessed_at": (now - timedelta(days=5)).isoformat(),
        "weight_kg": 11.0, "length_height_cm": 82.5, "position": "L", "head_circ_cm": 47.4, "muac_cm": 15.0, "hemoglobin_g_dl": 12.1,
        "item_responses": _gs1_responses_around_tau(60.0, pass_below=True, pass_window=4),
        "mchat_responses": {i: (False if i in (2, 5, 12) else True) for i in range(1, 21)},
        "parent_concern": "none",
        "notes": "Consistent progress across all domains.",
    })

    # 2. Preterm 33-week infant (SMILE-IND-002, ~11 mo chronological / ~9.5 mo corrected)
    _save_assessment(db, children_map["SMILE-IND-002"], chw, "seed-ind002-v1", {
        "assessed_at": (now - timedelta(days=3)).isoformat(),
        "weight_kg": 7.8, "length_height_cm": 69.5, "position": "L", "head_circ_cm": 43.2, "muac_cm": 13.8, "hemoglobin_g_dl": 10.6,
        "item_responses": _gs1_responses_around_tau(43.0, pass_below=True, pass_window=2),
        "parent_concern": "some_concern",
        "who_motor_milestones": {"sitting_without_support": True, "standing_with_assistance": False},
        "notes": "Demonstrates 24-month AAP/WHO corrected-age calculation for 33w preterm birth.",
    })

    # 3. M-CHAT-R High-Risk toddler (SMILE-IND-003, ~22 mo)
    mchat_high = {i: (True if i in (2, 5, 12) else False) if i <= 10 else (False if i in (2, 5, 12) else True) for i in range(1, 21)}
    a_ind3 = _save_assessment(db, children_map["SMILE-IND-003"], chw, "seed-ind003-v1", {
        "assessed_at": (now - timedelta(days=20)).isoformat(),
        "weight_kg": 11.4, "length_height_cm": 85.0, "position": "L", "head_circ_cm": 47.8, "muac_cm": 14.8,
        "item_responses": _gs1_responses_around_tau(62.0, pass_below=False),
        "mchat_responses": mchat_high,
        "parent_concern": "high",
        "notes": "Caregiver noted reduced response to name and limited pointing.",
    })
    ref_ind3 = Referral(
        child_id=children_map["SMILE-IND-003"].id,
        assessment_id=a_ind3.id,
        urgency="priority_30d",
        reason="M-CHAT-R score >= 8 (high-risk red flag) and low social-communication milestones.",
        target_service="DEIC / Developmental Pediatrics",
        status="scheduled",
        created_at=now - timedelta(days=20),
        scheduled_for=now + timedelta(days=5),
    )
    db.add(ref_ind3)
    db.flush()
    record_audit_event(db, chw, "referral.created", "referral", ref_ind3.id, {"urgency": ref_ind3.urgency})

    # 4. Thriving child with video keypoint consent (SMILE-IND-004, ~16 mo)
    _save_assessment(db, children_map["SMILE-IND-004"], chw, "seed-ind004-v1", {
        "assessed_at": (now - timedelta(days=10)).isoformat(),
        "weight_kg": 9.8, "length_height_cm": 79.0, "position": "L", "muac_cm": 14.6,
        "item_responses": _gs1_responses_around_tau(58.0, pass_below=True, pass_window=3),
        "parent_concern": "none",
    })

    # 5. Completed closed-loop case (SMILE-IND-005, ~25 mo)
    a_ind5 = _save_assessment(db, children_map["SMILE-IND-005"], chw, "seed-ind005-v1", {
        "assessed_at": (now - timedelta(days=60)).isoformat(),
        "weight_kg": 10.6, "length_height_cm": 81.2, "position": "H", "muac_cm": 12.1, "hemoglobin_g_dl": 10.1,
        "item_responses": _gs1_responses_around_tau(60.0, pass_below=False),
        "parent_concern": "high",
        "notes": "Mild-moderate stunting and MAM with delayed expressive words.",
    })
    ref_ind5 = Referral(
        child_id=children_map["SMILE-IND-005"].id,
        assessment_id=a_ind5.id,
        urgency="priority_30d",
        reason="Low DAZ and MAM requiring nutrition & speech-language evaluation.",
        target_service="District Early Intervention Centre (DEIC)",
        status="support_started",
        created_at=now - timedelta(days=60),
        scheduled_for=now - timedelta(days=45),
        evaluation_completed_at=now - timedelta(days=34),  # 26 days -> within 45d SLA!
        support_started_at=now - timedelta(days=18),  # 42 days -> within 90d SLA!
        clinician_reference_outcome="confirmed_speech_delay_with_mam",
        clinician_notes="Started parent-mediated responsive talk coaching + supplementary nutrition.",
    )
    db.add(ref_ind5)
    db.flush()
    record_audit_event(db, clinician, "referral.outcome_confirmed", "referral", ref_ind5.id, {"outcome": ref_ind5.clinician_reference_outcome})

    # 6. Kenya longitudinal declining trajectory (SMILE-KEN-001, ~14 mo)
    _save_assessment(db, children_map["SMILE-KEN-001"], chw, "seed-ken001-v1", {
        "assessed_at": (now - timedelta(days=200)).isoformat(),
        "weight_kg": 7.6, "length_height_cm": 66.5, "position": "L", "muac_cm": 13.6,
        "item_responses": _gs1_responses_around_tau(38.0, pass_below=True, pass_window=4),
        "parent_concern": "none",
    })
    a_ken2 = _save_assessment(db, children_map["SMILE-KEN-001"], chw, "seed-ken001-v2", {
        "assessed_at": (now - timedelta(days=12)).isoformat(),
        "weight_kg": 8.2, "length_height_cm": 73.0, "position": "L", "muac_cm": 12.2, "hemoglobin_g_dl": 9.8,
        "item_responses": _gs1_responses_around_tau(48.0, pass_below=False),
        "phq2_q1": 2, "phq2_q2": 1,
        "parent_concern": "some_concern",
        "notes": "Declining DAZ trajectory + maternal stress PHQ-2=3.",
    })
    ref_ken = Referral(
        child_id=children_map["SMILE-KEN-001"].id,
        assessment_id=a_ken2.id,
        urgency="priority_30d",
        reason="Longitudinal developmental faltering, MAM, and caregiver stress support.",
        target_service="Sub-County Pediatric Clinic & Nutrition Support",
        status="created",
        created_at=now - timedelta(days=12),
    )
    db.add(ref_ken)
    db.flush()

    # 7. Colombia borderline child (SMILE-COL-001, ~20 mo)
    _save_assessment(db, children_map["SMILE-COL-001"], chw, "seed-col001-v1", {
        "assessed_at": (now - timedelta(days=7)).isoformat(),
        "weight_kg": 10.5, "length_height_cm": 82.0, "position": "L", "muac_cm": 14.2,
        "item_responses": _gs1_responses_around_tau(56.0, pass_below=True, pass_window=-3),
        "parent_concern": "some_concern",
    })

    # 8. Brazil thriving late-preterm infant (SMILE-BRA-001, ~10 mo)
    _save_assessment(db, children_map["SMILE-BRA-001"], chw, "seed-bra001-v1", {
        "assessed_at": (now - timedelta(days=4)).isoformat(),
        "weight_kg": 8.9, "length_height_cm": 72.5, "position": "L", "muac_cm": 14.6,
        "item_responses": _gs1_responses_around_tau(46.0, pass_below=True, pass_window=4),
        "parent_concern": "none",
    })

    record_audit_event(db, supervisor, "system.seed_completed", "system", "smile", {"children": len(children_map)})
    db.commit()

"""Unit tests for corrected age, CAT adaptive item selection, M-CHAT-R, red flags, and activities."""

from __future__ import annotations

from datetime import date

from smile_core import (
    compute_ages,
    evaluate_growth,
    evaluate_red_flags,
    evaluate_who_motor_windows,
    recommend_activities,
    score_caregiver_phq2,
    score_mchat_r,
    select_next_item,
)


def test_preterm_corrected_age_cutoff():
    # Born 32 weeks (8 weeks = 56 days early), assessed at 365 days -> corrected 309 days
    a1 = compute_ages(date(2025, 1, 1), date(2026, 1, 1), gestational_age_weeks=32.0)
    assert a1.is_preterm is True
    assert a1.used_corrected_age is True
    assert a1.prematurity_offset_days == 56
    assert a1.corrected_days == 365 - 56

    # At 800 days (> 731 days / 24 mo), no correction applied
    a2 = compute_ages(date(2024, 1, 1), date(2026, 3, 11), gestational_age_weeks=32.0)
    assert a2.is_preterm is True
    assert a2.used_corrected_age is False
    assert a2.corrected_days == a2.chronological_days


def test_mchat_r_scoring_and_reverse_items():
    # Outside 16-30 mo -> not applicable
    assert score_mchat_r({1: True}, age_months=10.0).risk_band == "not_applicable"

    # Typical low risk: YES on regular items, NO on reverse items (2, 5, 12)
    low_ans = {i: (False if i in (2, 5, 12) else True) for i in range(1, 21)}
    r_low = score_mchat_r(low_ans, age_months=20.0)
    assert r_low.total_score == 0
    assert r_low.risk_band == "low"

    # Medium risk: 4 risk items
    med_ans = dict(low_ans)
    for k in (1, 3, 5, 10):  # 5 is reverse so flip to True
        med_ans[k] = True if k == 5 else False
    r_med = score_mchat_r(med_ans, age_months=24.0)
    assert r_med.total_score == 4
    assert r_med.risk_band == "medium"
    assert r_med.needs_followup_interview is True

    # High risk: 9 risk items
    hi_ans = {i: (True if i in (2, 5, 12) else False) if i <= 9 else low_ans[i] for i in range(1, 21)}
    r_hi = score_mchat_r(hi_ans, age_months=18.0)
    assert r_hi.total_score == 9
    assert r_hi.risk_band == "high"


def test_who_motor_windows_and_red_flags():
    who = evaluate_who_motor_windows({"sitting_without_support": False, "walking_alone": False}, corrected_age_months=18.5)
    overdue_ids = {m["id"] for m in who["overdue"]}
    assert "sitting_without_support" in overdue_ids
    assert "walking_alone" in overdue_ids

    growth_sam = evaluate_growth("M", 400, weight_kg=5.0, length_height_cm=75.0, muac_cm=11.0, hemoglobin_g_dl=6.2)
    flags = evaluate_red_flags(
        growth=growth_sam,
        daz_corrected=-2.4,
        n_dscore_items=6,
        who_motor=who,
        lost_previously_acquired_skills=True,
    )
    codes = {f.code for f in flags}
    assert "SKILL_REGRESSION" in codes
    assert "SEVERE_ACUTE_MALNUTRITION" in codes
    assert "SEVERE_ANEMIA" in codes
    assert "WHO_MOTOR_WINDOW_OVERDUE" in codes
    assert "SEVERE_DAZ_DELAY" in codes


def test_cat_selection_balances_domains_and_stops():
    responses: dict[str, int] = {}
    domains_seen = []
    step = None
    for _ in range(15):
        step = select_next_item(age_months=18.0, responses_so_far=responses, min_items=5, max_items=12, target_sem=1.8)
        if step["done"]:
            break
        item = step["next_item"]
        domains_seen.append(item["domain"])
        # Alternating pass/fail near current difficulty produces tight posterior
        responses[item["item"]] = 1 if len(responses) % 2 == 0 else 0

    assert step is not None and step["done"] is True
    assert 5 <= step["n_answered"] <= 12
    assert len(set(domains_seen[:4])) >= 3


def test_phq2_and_recommendations():
    phq = score_caregiver_phq2(2, 2)
    assert phq["flag"] is True
    recs = recommend_activities(age_months=18.0, domain_residuals={"language": -0.4, "gross_motor": 0.2}, triage="refer", caregiver_distress=True)
    assert len(recs) == 4
    assert any(r["domain"] == "language" for r in recs)
    assert any(r["id"] == "nc_all_rc_support" for r in recs)
    assert all(r["plan_context"] == "Activities while waiting for evaluation" for r in recs)

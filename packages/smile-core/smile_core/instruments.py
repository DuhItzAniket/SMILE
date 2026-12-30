"""Standardized screening instruments and rules (WHO motor windows, M-CHAT-R, parental concern, PHQ-2)."""

from __future__ import annotations

from dataclasses import asdict, dataclass, field
from typing import Mapping


# WHO Multicentre Growth Reference Study (MGRS) 6 Gross Motor Milestone windows
# Published 1st / 50th / 99th percentile ages in months (WHO 2006 Acta Paediatr Suppl 450)
WHO_MOTOR_MILESTONES: list[dict] = [
    {
        "id": "sitting_without_support",
        "label": "Sitting without support",
        "p1_months": 3.8,
        "p50_months": 5.9,
        "p99_months": 9.2,
    },
    {
        "id": "standing_with_assistance",
        "label": "Standing with assistance",
        "p1_months": 4.8,
        "p50_months": 7.4,
        "p99_months": 11.4,
    },
    {
        "id": "hands_and_knees_crawling",
        "label": "Hands-and-knees crawling",
        "p1_months": 5.2,
        "p50_months": 8.3,
        "p99_months": 13.5,
    },
    {
        "id": "walking_with_assistance",
        "label": "Walking with assistance",
        "p1_months": 5.9,
        "p50_months": 9.0,
        "p99_months": 13.7,
    },
    {
        "id": "standing_alone",
        "label": "Standing alone",
        "p1_months": 6.9,
        "p50_months": 10.8,
        "p99_months": 16.9,
    },
    {
        "id": "walking_alone",
        "label": "Walking alone",
        "p1_months": 8.2,
        "p50_months": 12.0,
        "p99_months": 17.6,
    },
]

# M-CHAT-R (16-30 months): 20 yes/no items.
# Reverse-scored items (where "NO" = risk point? NO: in M-CHAT-R, items 2, 5, 12 are reverse-scored,
# meaning "YES" indicates autism risk, while for all other 17 items "NO" indicates risk).
MCHAT_R_REVERSE_ITEMS = {2, 5, 12}

MCHAT_R_ITEMS: list[dict] = [
    {"num": 1, "text": "If you point at something across the room, does your child look at it?", "reverse": False},
    {"num": 2, "text": "Have you ever wondered if your child might be deaf?", "reverse": True},
    {"num": 3, "text": "Does your child play pretend or make-believe?", "reverse": False},
    {"num": 4, "text": "Does your child like climbing on things?", "reverse": False},
    {"num": 5, "text": "Does your child make unusual finger movements near his or her eyes?", "reverse": True},
    {"num": 6, "text": "Does your child point with one finger to ask for something or to get help?", "reverse": False},
    {"num": 7, "text": "Does your child point with one finger to show you something interesting?", "reverse": False},
    {"num": 8, "text": "Is your child interested in other children?", "reverse": False},
    {"num": 9, "text": "Does your child show you things by bringing them to you or holding them up?", "reverse": False},
    {"num": 10, "text": "Does your child respond when you call his or her name?", "reverse": False},
    {"num": 11, "text": "When you smile at your child, does he or she smile back at you?", "reverse": False},
    {"num": 12, "text": "Does your child get upset by everyday noises?", "reverse": True},
    {"num": 13, "text": "Does your child walk?", "reverse": False},
    {"num": 14, "text": "Does your child look you in the eye when talking, playing, or dressing?", "reverse": False},
    {"num": 15, "text": "Does your child try to copy what you do?", "reverse": False},
    {"num": 16, "text": "If you turn your head to look at something, does your child look around to see what you are looking at?", "reverse": False},
    {"num": 17, "text": "Does your child try to get you to watch him or her?", "reverse": False},
    {"num": 18, "text": "Does your child understand when you tell him or her to do something?", "reverse": False},
    {"num": 19, "text": "If something new happens, does your child look at your face to see how you feel about it?", "reverse": False},
    {"num": 20, "text": "Does your child like movement activities?", "reverse": False},
]


@dataclass
class MChatResult:
    applicable: bool
    answered_count: int
    total_score: int | None
    risk_band: str  # low | medium | high | not_applicable | incomplete
    needs_followup_interview: bool
    flagged_items: list[int] = field(default_factory=list)

    def to_dict(self) -> dict:
        return asdict(self)


def score_mchat_r(
    responses: Mapping[str | int, bool | int | str | None] | None,
    age_months: float,
) -> MChatResult:
    """Score M-CHAT-R (16-30 months; standard cutoffs: 0-2 low, 3-7 medium, 8-20 high)."""
    if age_months < 16.0 or age_months > 30.5:
        return MChatResult(
            applicable=False,
            answered_count=0,
            total_score=None,
            risk_band="not_applicable",
            needs_followup_interview=False,
        )
    if not responses:
        return MChatResult(
            applicable=True,
            answered_count=0,
            total_score=None,
            risk_band="incomplete",
            needs_followup_interview=False,
        )

    flagged: list[int] = []
    answered = 0
    for item_num in range(1, 21):
        raw = responses.get(item_num)
        if raw is None:
            raw = responses.get(str(item_num))
        if raw is None:
            raw = responses.get(f"q{item_num}")
        if raw is None:
            continue

        if isinstance(raw, bool):
            is_yes = raw
        elif isinstance(raw, (int, float)):
            is_yes = bool(int(raw))
        else:
            s = str(raw).strip().lower()
            if s in ("yes", "y", "true", "1"):
                is_yes = True
            elif s in ("no", "n", "false", "0"):
                is_yes = False
            else:
                continue

        answered += 1
        is_risk = is_yes if item_num in MCHAT_R_REVERSE_ITEMS else (not is_yes)
        if is_risk:
            flagged.append(item_num)

    if answered == 0:
        return MChatResult(
            applicable=True,
            answered_count=0,
            total_score=None,
            risk_band="incomplete",
            needs_followup_interview=False,
        )

    score = len(flagged)
    if answered < 15:
        band = "incomplete"
        followup = False
    elif score >= 8:
        band = "high"
        followup = False
    elif score >= 3:
        band = "medium"
        followup = True
    else:
        band = "low"
        followup = False

    return MChatResult(
        applicable=True,
        answered_count=answered,
        total_score=score,
        risk_band=band,
        needs_followup_interview=followup,
        flagged_items=flagged,
    )


def evaluate_who_motor_windows(
    milestone_status: Mapping[str, bool | int | None] | None,
    corrected_age_months: float,
) -> dict:
    """Flag gross motor milestones not yet achieved past the WHO MGRS 99th percentile age."""
    overdue: list[dict] = []
    monitoring: list[dict] = []
    achieved: list[str] = []

    if not milestone_status:
        return {"overdue": overdue, "monitoring": monitoring, "achieved": achieved}

    for ms in WHO_MOTOR_MILESTONES:
        mid = ms["id"]
        val = milestone_status.get(mid)
        if val is None:
            continue
        is_done = bool(int(val)) if isinstance(val, (int, float)) else bool(val)
        if is_done:
            achieved.append(mid)
        elif corrected_age_months > ms["p99_months"]:
            overdue.append(
                {
                    **ms,
                    "age_months": round(corrected_age_months, 1),
                    "months_past_p99": round(corrected_age_months - ms["p99_months"], 1),
                }
            )
        elif corrected_age_months > ms["p50_months"]:
            monitoring.append(ms)

    return {"overdue": overdue, "monitoring": monitoring, "achieved": achieved}


def score_caregiver_phq2(q1_interest: int | None, q2_mood: int | None) -> dict:
    """Score PHQ-2 brief caregiver depression/distress screen (0-6; >=3 suggests follow-up)."""
    if q1_interest is None or q2_mood is None:
        return {"score": None, "flag": False, "interpretation": "not_assessed"}
    s1 = max(0, min(3, int(q1_interest)))
    s2 = max(0, min(3, int(q2_mood)))
    total = s1 + s2
    flag = total >= 3
    return {
        "score": total,
        "flag": flag,
        "interpretation": "positive_screen_refer_support" if flag else "low_distress",
    }

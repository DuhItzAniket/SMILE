"""Non-overridable clinical red-flag rules for SMILE 2.0.

Safety invariant: Any triggered red flag forces rule_triage == 'refer' and
final_triage == 'refer', regardless of any ML model probability or conformal set.
"""

from __future__ import annotations

from dataclasses import asdict, dataclass

from .growth import GrowthResult
from .instruments import MChatResult


@dataclass(frozen=True)
class RedFlag:
    code: str
    severity: str  # urgent_48h | priority_30d
    title: str
    detail: str
    source: str

    def to_dict(self) -> dict:
        return asdict(self)


def evaluate_red_flags(
    growth: GrowthResult | None = None,
    daz_corrected: float | None = None,
    n_dscore_items: int = 0,
    mchat: MChatResult | None = None,
    who_motor: dict | None = None,
    lost_previously_acquired_skills: bool = False,
) -> list[RedFlag]:
    """Evaluate mandatory clinical red flags that require referral."""
    flags: list[RedFlag] = []

    if lost_previously_acquired_skills:
        flags.append(
            RedFlag(
                code="SKILL_REGRESSION",
                severity="urgent_48h",
                title="Loss of previously acquired skills",
                detail="Caregiver reports developmental regression. Immediate pediatric / neurological evaluation is required.",
                source="AAP 2020 Developmental Surveillance & CDC Act Early",
            )
        )

    if growth is not None:
        if growth.sam:
            flags.append(
                RedFlag(
                    code="SEVERE_ACUTE_MALNUTRITION",
                    severity="urgent_48h",
                    title="Severe Acute Malnutrition (SAM)",
                    detail=f"WHZ={growth.whz}, MUAC-z={growth.muacz}. Refer urgently for therapeutic nutrition care.",
                    source="WHO 2006 Growth Standards / CMAM",
                )
            )
        if growth.anemia == "severe":
            flags.append(
                RedFlag(
                    code="SEVERE_ANEMIA",
                    severity="urgent_48h",
                    title="Severe anemia (Hb < 7.0 g/dL)",
                    detail="Urgent medical evaluation required to rule out severe iron deficiency or systemic illness.",
                    source="WHO Hemoglobin Cutoffs (6-59 mo)",
                )
            )
        if growth.head_circ_alert == "severe":
            flags.append(
                RedFlag(
                    code="EXTREME_HEAD_CIRCUMFERENCE",
                    severity="priority_30d",
                    title="Extreme head circumference (|HCZ| > 3.0)",
                    detail=f"Head circumference-for-age Z-score is {growth.hcz}. Refer for pediatric measurement confirmation and evaluation.",
                    source="WHO 2006 Head Circumference Standards",
                )
            )

    if who_motor and who_motor.get("overdue"):
        names = ", ".join(item["label"] for item in who_motor["overdue"])
        flags.append(
            RedFlag(
                code="WHO_MOTOR_WINDOW_OVERDUE",
                severity="priority_30d",
                title="Gross motor milestone past WHO 99th percentile",
                detail=f"Not yet achieved past 99th percentile age: {names}.",
                source="WHO MGRS Motor Development Study (2006)",
            )
        )

    if mchat is not None and mchat.risk_band == "high":
        flags.append(
            RedFlag(
                code="MCHAT_HIGH_RISK",
                severity="priority_30d",
                title="High-risk autism screening score (M-CHAT-R >= 8)",
                detail=f"M-CHAT-R score is {mchat.total_score}/20. Skip follow-up interview and refer for diagnostic evaluation and early intervention.",
                source="Robins et al. (2014) M-CHAT-R/F",
            )
        )

    if daz_corrected is not None and n_dscore_items >= 4 and daz_corrected < -2.0:
        flags.append(
            RedFlag(
                code="SEVERE_DAZ_DELAY",
                severity="priority_30d",
                title="Developmental score >2 SD below age reference",
                detail=f"Corrected DAZ is {daz_corrected:.2f} (from {n_dscore_items} calibrated items). Needs comprehensive developmental evaluation.",
                source="WHO GSED D-score / DAZ Reference",
            )
        )

    return flags


def max_red_flag_urgency(flags: list[RedFlag]) -> str | None:
    if any(f.severity == "urgent_48h" for f in flags):
        return "urgent_48h"
    if any(f.severity == "priority_30d" for f in flags):
        return "priority_30d"
    return None

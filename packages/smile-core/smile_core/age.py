"""Preterm-corrected age calculations for children aged 0-72 months."""

from __future__ import annotations

from dataclasses import asdict, dataclass
from datetime import date, datetime


AVG_DAYS_PER_MONTH = 30.4375
AVG_DAYS_PER_YEAR = 365.25
PRETERM_THRESHOLD_WEEKS = 37.0
FULL_TERM_WEEKS = 40.0
CORRECTION_CUTOFF_DAYS = 731  # Under 24 months (WHO / AAP standard)


@dataclass(frozen=True)
class AgeResult:
    chronological_days: int
    chronological_months: float
    corrected_days: int
    corrected_months: float
    gestational_age_weeks: float
    prematurity_offset_days: int
    is_preterm: bool
    used_corrected_age: bool

    def to_dict(self) -> dict:
        return asdict(self)


def _to_date(value: date | datetime | str) -> date:
    if isinstance(value, datetime):
        return value.date()
    if isinstance(value, date):
        return value
    return date.fromisoformat(str(value)[:10])


def compute_ages(
    birth_date: date | datetime | str,
    assessment_date: date | datetime | str | None = None,
    gestational_age_weeks: float | None = 40.0,
) -> AgeResult:
    """Compute chronological and preterm-corrected age.

    Clinical rule:
      - Preterm defined as gestational_age_weeks < 37.0.
      - Offset = round((40.0 - gestational_age_weeks) * 7.0) days.
      - Apply correction when preterm AND chronological_days < 731 (24 months).
    """
    dob = _to_date(birth_date)
    ref = date.today() if assessment_date is None else _to_date(assessment_date)
    chron_days = (ref - dob).days
    if chron_days < 0:
        raise ValueError(f"assessment_date ({ref}) precedes birth_date ({dob})")

    ga = FULL_TERM_WEEKS if gestational_age_weeks is None else float(gestational_age_weeks)
    if ga < 20.0 or ga > 45.0:
        raise ValueError(f"gestational_age_weeks out of plausible range [20, 45]: {ga}")

    is_preterm = ga < PRETERM_THRESHOLD_WEEKS
    offset_days = max(0, int(round((FULL_TERM_WEEKS - ga) * 7.0))) if is_preterm else 0

    if is_preterm and chron_days < CORRECTION_CUTOFF_DAYS:
        corr_days = max(0, chron_days - offset_days)
        used_corrected = True
    else:
        corr_days = chron_days
        used_corrected = False

    return AgeResult(
        chronological_days=chron_days,
        chronological_months=round(chron_days / AVG_DAYS_PER_MONTH, 2),
        corrected_days=corr_days,
        corrected_months=round(corr_days / AVG_DAYS_PER_MONTH, 2),
        gestational_age_weeks=round(ga, 1),
        prematurity_offset_days=offset_days,
        is_preterm=is_preterm,
        used_corrected_age=used_corrected,
    )

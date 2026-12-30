"""WHO Child Growth Standards (0-60 months) exact LMS z-score engine.

Follows WHO Multicentre Growth Reference Study (2006) & WorldHealthOrganization/anthro:
  - Half-up rounding of age in days (0..1856; MUAC 91..1856).
  - Recumbent length vs standing height +/-0.7 cm conversion at day 731 (24 mo).
  - Box-Cox z-score transformation with WHO adjusted tails (|z| > 3) for weight-for-age,
    weight-for-length/height, BMI-for-age, and MUAC-for-age.
  - Biologically Implausible Values (BIV) flagging.
"""

from __future__ import annotations

import math
from dataclasses import asdict, dataclass, field
from functools import lru_cache
from pathlib import Path

import numpy as np
import pandas as pd

DATA_DIR = Path(__file__).resolve().parent / "data" / "who_growth"
MAX_AGE_DAYS = 1856
MIN_MUAC_DAYS = 91
HEIGHT_CUTOFF_DAYS = 731
LEN_HEI_OFFSET_CM = 0.7


@dataclass
class GrowthResult:
    sex: int  # 1=male, 2=female
    age_days: int
    age_months: float
    adjusted_length_height_cm: float | None
    used_table_lenhei: str | None
    haz: float | None  # length/height-for-age z
    waz: float | None  # weight-for-age z
    whz: float | None  # weight-for-length/height z
    bmiz: float | None  # BMI-for-age z
    hcz: float | None  # head circumference-for-age z
    muacz: float | None  # MUAC-for-age z
    biv_flags: list[str] = field(default_factory=list)
    stunting: str = "unknown"  # none | moderate | severe | unknown
    underweight: str = "unknown"
    wasting: str = "unknown"  # none | mam | sam | overweight | obese | unknown
    sam: bool = False
    mam: bool = False
    head_circ_alert: str = "none"  # none | monitor | severe
    anemia: str = "unknown"  # none | mild_moderate | severe | unknown

    def to_dict(self) -> dict:
        return asdict(self)


def normalize_sex(sex: str | int) -> int:
    if isinstance(sex, (int, np.integer)):
        if int(sex) in (1, 2):
            return int(sex)
    s = str(sex).strip().lower()
    if s in ("m", "male", "boy", "1"):
        return 1
    if s in ("f", "female", "girl", "2"):
        return 2
    raise ValueError(f"Unrecognized sex value: {sex!r}")


def _round_half_up(x: float) -> int:
    return int(math.floor(x + 0.5))


def _box_cox_z(y: float, l_val: float, m_val: float, s_val: float) -> float:
    if abs(l_val) < 1e-7:
        return float(math.log(y / m_val) / s_val)
    return float(((y / m_val) ** l_val - 1.0) / (s_val * l_val))


def _who_adjusted_z(y: float, l_val: float, m_val: float, s_val: float) -> float:
    z = _box_cox_z(y, l_val, m_val, s_val)
    if abs(l_val) < 1e-7:
        def sd_val(k: float) -> float:
            return m_val * math.exp(s_val * k)
    else:
        def sd_val(k: float) -> float:
            return m_val * ((1.0 + l_val * s_val * k) ** (1.0 / l_val))

    if z > 3.0:
        sd3 = sd_val(3.0)
        sd2 = sd_val(2.0)
        return float(3.0 + (y - sd3) / (sd3 - sd2))
    if z < -3.0:
        sd3n = sd_val(-3.0)
        sd2n = sd_val(-2.0)
        return float(-3.0 + (y - sd3n) / (sd2n - sd3n))
    return z


@lru_cache(maxsize=8)
def _load_table(filename: str) -> pd.DataFrame:
    path = DATA_DIR / filename
    if not path.exists():
        raise FileNotFoundError(
            f"WHO growth table missing: {path}. Run research/global_model/download_data.py first."
        )
    df = pd.read_csv(path)
    df.columns = [c.strip().lower() for c in df.columns]
    return df


@lru_cache(maxsize=8)
def _age_lookup(filename: str) -> dict[tuple[int, int], tuple[float, float, float]]:
    df = _load_table(filename)
    return {
        (int(row.sex), int(row.age)): (float(row.l), float(row.m), float(row.s))
        for row in df.itertuples(index=False)
    }


@lru_cache(maxsize=4)
def _lenhei_grid(filename: str, measure_col: str) -> dict[int, tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]]:
    df = _load_table(filename)
    out: dict[int, tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]] = {}
    for sex_code, grp in df.groupby("sex"):
        g = grp.sort_values(measure_col)
        out[int(sex_code)] = (
            g[measure_col].to_numpy(dtype=np.float64),
            g["l"].to_numpy(dtype=np.float64),
            g["m"].to_numpy(dtype=np.float64),
            g["s"].to_numpy(dtype=np.float64),
        )
    return out


def _interp_lms(
    grid: dict[int, tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]],
    sex: int,
    measure_cm: float,
) -> tuple[float, float, float] | None:
    xs, ls, ms, ss = grid[sex]
    if measure_cm < xs[0] or measure_cm > xs[-1]:
        return None
    l_val = float(np.interp(measure_cm, xs, ls))
    m_val = float(np.interp(measure_cm, xs, ms))
    s_val = float(np.interp(measure_cm, xs, ss))
    return l_val, m_val, s_val


def _valid_pos(v: float | None) -> bool:
    return v is not None and math.isfinite(float(v)) and float(v) > 0.0


def evaluate_growth(
    sex: str | int,
    age_days: float,
    weight_kg: float | None = None,
    length_height_cm: float | None = None,
    position: str | None = None,  # "L" (recumbent) or "H" (standing)
    head_circ_cm: float | None = None,
    muac_cm: float | None = None,
    hemoglobin_g_dl: float | None = None,
) -> GrowthResult:
    """Evaluate WHO 0-60 mo anthropometric z-scores and nutrition classifications."""
    if age_days is None or not math.isfinite(float(age_days)) or float(age_days) < 0.0:
        raise ValueError("age_days must be finite and non-negative")
    sex_code = normalize_sex(sex)
    age_d = _round_half_up(float(age_days))
    age_m = round(float(age_days) / 30.4375, 2)

    biv: list[str] = []
    haz = waz = whz = bmiz = hcz = muacz = None
    adj_lh: float | None = None
    used_tbl: str | None = None

    pos_norm = position.strip().upper() if position else None
    has_weight = _valid_pos(weight_kg)
    has_lh = _valid_pos(length_height_cm)
    has_hc = _valid_pos(head_circ_cm)
    has_muac = _valid_pos(muac_cm)
    has_hb = _valid_pos(hemoglobin_g_dl)

    if has_lh:
        adj_lh = float(length_height_cm)
        if age_d < HEIGHT_CUTOFF_DAYS and pos_norm == "H":
            adj_lh += LEN_HEI_OFFSET_CM
        elif age_d >= HEIGHT_CUTOFF_DAYS and pos_norm == "L":
            adj_lh -= LEN_HEI_OFFSET_CM

    in_age = 0 <= age_d <= MAX_AGE_DAYS

    # Length / Height-for-age (unadjusted Box-Cox per WHO standards)
    if in_age and adj_lh is not None and adj_lh > 0:
        lms = _age_lookup("lenanthro.csv").get((sex_code, age_d))
        if lms is not None:
            haz = round(_box_cox_z(adj_lh, *lms), 3)
            if abs(haz) > 6.0:
                biv.append("HAZ")

    # Weight-for-age (WHO adjusted tails)
    if in_age and has_weight:
        lms = _age_lookup("weianthro.csv").get((sex_code, age_d))
        if lms is not None:
            waz = round(_who_adjusted_z(float(weight_kg), *lms), 3)
            if waz < -6.0 or waz > 5.0:
                biv.append("WAZ")

    # Weight-for-length (<731d) or weight-for-height (>=731d) (WHO adjusted tails)
    if in_age and has_weight and adj_lh is not None and adj_lh > 0:
        if age_d < HEIGHT_CUTOFF_DAYS:
            used_tbl = "wfl"
            lms = _interp_lms(_lenhei_grid("wflanthro.csv", "length"), sex_code, adj_lh)
        else:
            used_tbl = "wfh"
            lms = _interp_lms(_lenhei_grid("wfhanthro.csv", "height"), sex_code, adj_lh)
        if lms is not None:
            whz = round(_who_adjusted_z(float(weight_kg), *lms), 3)
            if abs(whz) > 5.0:
                biv.append("WHZ")

    # BMI-for-age (WHO adjusted tails)
    if in_age and has_weight and adj_lh is not None and adj_lh > 0:
        bmi = float(weight_kg) / ((adj_lh / 100.0) ** 2)
        lms = _age_lookup("bmianthro.csv").get((sex_code, age_d))
        if lms is not None:
            bmiz = round(_who_adjusted_z(bmi, *lms), 3)
            if abs(bmiz) > 5.0:
                biv.append("BMIZ")

    # Head circumference-for-age (unadjusted Box-Cox per WHO standards)
    if in_age and has_hc:
        lms = _age_lookup("hcanthro.csv").get((sex_code, age_d))
        if lms is not None:
            hcz = round(_box_cox_z(float(head_circ_cm), *lms), 3)
            if abs(hcz) > 5.0:
                biv.append("HCZ")

    # MUAC-for-age (WHO adjusted tails, valid 91..1856 days)
    if MIN_MUAC_DAYS <= age_d <= MAX_AGE_DAYS and has_muac:
        lms = _age_lookup("acanthro.csv").get((sex_code, age_d))
        if lms is not None:
            muacz = round(_who_adjusted_z(float(muac_cm), *lms), 3)
            if abs(muacz) > 5.0:
                biv.append("MUACZ")

    # Classifications (skip BIV values for clinical flags)
    stunting = "unknown"
    if haz is not None and "HAZ" not in biv:
        if haz < -3.0:
            stunting = "severe"
        elif haz < -2.0:
            stunting = "moderate"
        else:
            stunting = "none"

    underweight = "unknown"
    if waz is not None and "WAZ" not in biv:
        if waz < -3.0:
            underweight = "severe"
        elif waz < -2.0:
            underweight = "moderate"
        else:
            underweight = "none"

    sam = False
    mam = False
    wasting = "unknown"
    valid_whz = whz is not None and "WHZ" not in biv
    valid_muac = age_m >= 6.0 and has_muac and "MUACZ" not in biv
    if valid_whz or valid_muac:
        if (valid_whz and whz < -3.0) or (valid_muac and float(muac_cm) < 11.5):
            sam = True
            wasting = "sam"
        elif (valid_whz and whz < -2.0) or (valid_muac and float(muac_cm) < 12.5):
            mam = True
            wasting = "mam"
        elif valid_whz and whz > 3.0:
            wasting = "obese"
        elif valid_whz and whz > 2.0:
            wasting = "overweight"
        else:
            wasting = "none"

    head_circ_alert = "none"
    if hcz is not None and "HCZ" not in biv:
        if abs(hcz) > 3.0:
            head_circ_alert = "severe"
        elif abs(hcz) > 2.0:
            head_circ_alert = "monitor"

    anemia = "unknown"
    if age_m >= 6.0 and has_hb:
        if float(hemoglobin_g_dl) < 7.0:
            anemia = "severe"
        elif float(hemoglobin_g_dl) < 11.0:
            anemia = "mild_moderate"
        else:
            anemia = "none"

    return GrowthResult(
        sex=sex_code,
        age_days=age_d,
        age_months=age_m,
        adjusted_length_height_cm=round(adj_lh, 2) if adj_lh is not None else None,
        used_table_lenhei=used_tbl,
        haz=haz,
        waz=waz,
        whz=whz,
        bmiz=bmiz,
        hcz=hcz,
        muacz=muacz,
        biv_flags=biv,
        stunting=stunting,
        underweight=underweight,
        wasting=wasting,
        sam=sam,
        mam=mam,
        head_circ_alert=head_circ_alert,
        anemia=anemia,
    )

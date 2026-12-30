"""Exact Python port of D-score / WHO GSED v2.1.0 Rasch EAP & DAZ scoring.

Reference implementation: https://github.com/D-score/dscore (Apache-2.0)
Method: Bock & Mislevy (1982) EAP quadrature over item difficulties calibrated with
a binary Rasch model, plus LMS / Box-Cox-t (BCT) Development-for-Age Z-scores (DAZ).
"""

from __future__ import annotations

import json
import math
from dataclasses import asdict, dataclass
from functools import lru_cache
from pathlib import Path
from typing import Mapping

import numpy as np
import pandas as pd
from scipy.stats import norm, t as student_t

DATA_DIR = Path(__file__).resolve().parent / "data"

DOMAIN_CODE_MAP = {
    "cm": "language",
    "lg": "language",
    "fm": "fine_motor",
    "gm": "gross_motor",
    "mo": "motor",
    "se": "social_cognitive",
    "cg": "social_cognitive",
    "ps": "social_cognitive",
    "ad": "social_cognitive",
}

_GSED_COHORT_COEFFS: dict[str, tuple[tuple[float, float, float], tuple[float, float, float], tuple[float, float]]] = {
    "GSED-BGD": ((14.95290, 37.34142, 2.18259), (16.08788, -11.93868, 69.25431), (62.67865, 4.17726)),
    "GSED-BRA": ((15.98706, 37.36234, 2.18264), (17.12181, -11.91854, 69.25584), (63.71388, 4.19767)),
    "GSED-CHN": ((14.05482, 38.51957, 2.18547), (15.17708, -10.80448, 69.34067), (61.84104, 5.32655)),
    "GSED-CIV": ((16.82624, 36.50936, 2.18055), (17.97021, -12.73971, 69.19332), (64.50928, 3.36559)),
    "GSED-NLD": ((13.08811, 38.41060, 2.18521), (14.21154, -10.90939, 69.33268), (60.86873, 5.22024)),
    "GSED-PAK": ((13.24491, 36.97521, 2.18169), (14.38384, -12.29124, 69.22747), (60.95185, 3.82002)),
    "GSED-TZA": ((14.75173, 36.79099, 2.18124), (15.89265, -12.46858, 69.21396), (62.44922, 3.64032)),
}


@dataclass(frozen=True)
class DScoreResult:
    key: str
    population: str
    algorithm: str
    age_years: float | None
    n_items: int
    pass_proportion: float | None
    d_score: float | None
    sem: float | None
    daz: float | None

    def to_dict(self) -> dict:
        return asdict(self)


@lru_cache(maxsize=1)
def load_keys() -> dict[str, dict]:
    path = DATA_DIR / "dscore_keys.json"
    if not path.exists():
        raise FileNotFoundError(f"Missing {path}. Run research/global_model/download_data.py first.")
    records = json.loads(path.read_text(encoding="utf-8"))
    out: dict[str, dict] = {}
    for rec in records:
        out[str(rec["key"])] = rec
    return out


@lru_cache(maxsize=1)
def load_itembank_df() -> pd.DataFrame:
    path = DATA_DIR / "dscore_itembank.csv"
    if not path.exists():
        raise FileNotFoundError(f"Missing {path}. Run research/global_model/download_data.py first.")
    df = pd.read_csv(path)
    df["key"] = df["key"].astype(str)
    df["item"] = df["item"].astype(str)
    df["tau"] = pd.to_numeric(df["tau"], errors="coerce")
    return df


@lru_cache(maxsize=16)
def get_item_tau_map(key: str) -> dict[str, float]:
    df = load_itembank_df()
    sub = df[(df["key"] == key) & df["tau"].notna()]
    return dict(zip(sub["item"].tolist(), sub["tau"].astype(float).tolist()))


@lru_cache(maxsize=1)
def load_itemtable_df() -> pd.DataFrame:
    path = DATA_DIR / "dscore_itemtable.csv"
    if not path.exists():
        raise FileNotFoundError(f"Missing {path}. Run research/global_model/download_data.py first.")
    df = pd.read_csv(path)
    for col in ("item", "instrument", "domain", "mode", "label"):
        if col in df.columns:
            df[col] = df[col].fillna("").astype(str)
    return df


@lru_cache(maxsize=1)
def load_references_df() -> pd.DataFrame:
    path = DATA_DIR / "dscore_references.csv"
    if not path.exists():
        raise FileNotFoundError(f"Missing {path}. Run research/global_model/download_data.py first.")
    df = pd.read_csv(path)
    df["population"] = df["population"].astype(str)
    df["key"] = df["key"].astype(str)
    df["distribution"] = df["distribution"].astype(str)
    return df


def resolve_key(key: str | None, items: list[str] | None = None) -> str:
    if key is None or key == "gsed":
        return "gsed2510"
    if key == "auto":
        if not items:
            return "gsed2510"
        gsed2510_items = get_item_tau_map("gsed2510")
        if all(it in gsed2510_items for it in items):
            return "gsed2510"
        return "gsed2406"
    return key


def get_key_meta(key: str) -> dict:
    keys = load_keys()
    if key in keys:
        return keys[key]
    return {
        "key": key,
        "base_population": "preliminary_standards",
        "intercept": 55.724132,
        "slope": 3.603965,
        "from": -10.0,
        "to": 125.0,
        "by": 1.0,
    }


def get_quadrature_points(key: str) -> np.ndarray:
    meta = get_key_meta(key)
    start = float(meta.get("from", -10.0))
    stop = float(meta.get("to", 125.0))
    step = float(meta.get("by", 1.0))
    n_steps = int(round((stop - start) / step))
    return np.linspace(start, stop, n_steps + 1, dtype=np.float64)


def convert_age_to_years(age: float | None, xunit: str = "decimal") -> float | None:
    if age is None or (isinstance(age, float) and not math.isfinite(age)):
        return None
    val = float(age)
    if xunit == "decimal":
        return round(val, 4)
    if xunit == "months":
        return round(val / 12.0, 4)
    if xunit == "days":
        return round(val / 365.25, 4)
    raise ValueError(f"Unsupported xunit: {xunit!r}")


def get_mu(age_years: float | np.ndarray, key: str = "gsed2510", population: str | None = None) -> float | np.ndarray:
    """Exact age-interpolated prior mean D-score matching dscore::get_mu()."""
    scalar = np.ndim(age_years) == 0
    t = np.atleast_1d(np.asarray(age_years, dtype=np.float64))
    meta = get_key_meta(resolve_key(key))
    pop = population or str(meta.get("base_population", "preliminary_standards"))

    out = np.full_like(t, np.nan, dtype=np.float64)
    valid = np.isfinite(t)

    if pop == "dutch":
        m = valid & (t + 0.25 > 0)
        out[m] = 44.35 - 1.8 * t[m] + 28.47 * np.log(t[m] + 0.25)
    elif pop == "gcdg":
        m = valid & (t + 0.19 > 0)
        out[m] = 47.65 - 3.05 * t[m] + 26.70 * np.log(t[m] + 0.19)
    elif pop == "phase1":
        m1 = valid & (t <= 0.75) & (t + 0.2 > 0)
        m2 = valid & (t > 0.75) & (t <= 3.5) & (t + 0.92 > 0)
        m3 = valid & (t > 3.5)
        out[m1] = 20.5883 + 27.3376 * t[m1] + 6.4254 * np.log(t[m1] + 0.2)
        out[m2] = 14.63748 - 12.11774 * t[m2] + 69.05463 * np.log(t[m2] + 0.92)
        out[m3] = 61.37967 + 3.83513 * t[m3]
    elif pop in ("preliminary_standards", "descriptive"):
        m1 = valid & (t >= -1.0 / 12.0) & (t <= 0.75) & (t + 0.2 > 0)
        m2 = valid & (t > 0.75) & (t <= 3.5) & (t + 0.92 > 0)
        m3 = valid & (t > 3.5)
        out[m1] = 24.522 + 23.886 * t[m1] + 9.190 * np.log(t[m1] + 0.2)
        out[m2] = 18.434 - 9.206 * t[m2] + 61.255 * np.log(t[m2] + 0.92)
        out[m3] = 62.6268 + 4.0 * t[m3]
    elif pop in _GSED_COHORT_COEFFS:
        (a0, a1, a2), (b0, b1, b2), (c0, c1) = _GSED_COHORT_COEFFS[pop]
        m1 = valid & (t <= 0.75) & (t + 0.2 > 0)
        m2 = valid & (t > 0.75) & (t <= 3.2) & (t + 0.92 > 0)
        m3 = valid & (t > 3.2)
        out[m1] = a0 + a1 * t[m1] + a2 * np.log(t[m1] + 0.2)
        out[m2] = b0 + b1 * t[m2] + b2 * np.log(t[m2] + 0.92)
        out[m3] = c0 + c1 * t[m3]

    return float(out[0]) if scalar else out


def _sigmoid(x: np.ndarray) -> np.ndarray:
    x_clip = np.clip(x, -60.0, 60.0)
    return 1.0 / (1.0 + np.exp(-x_clip))


def compute_posterior(
    responses: Mapping[str, int | float | None],
    age_years: float | None,
    key: str = "gsed2510",
    population: str | None = None,
    algorithm: str = "current",
    prior_sd: float = 5.0,
) -> tuple[np.ndarray, np.ndarray, int, float | None]:
    """Compute full EAP posterior over quadrature points for a single assessment."""
    resolved = resolve_key(key, list(responses.keys()))
    meta = get_key_meta(resolved)
    qp = get_quadrature_points(resolved)
    tau_map = get_item_tau_map(resolved)
    scale = float(meta["slope"]) if algorithm == "current" else 1.0

    # Collect valid (item, score) pairs sorted alphabetically to match dscore::calc_dscore
    valid_pairs: list[tuple[str, int, float]] = []
    for item_name, raw_score in responses.items():
        if raw_score is None:
            continue
        if isinstance(raw_score, float) and not math.isfinite(raw_score):
            continue
        if item_name not in tau_map:
            continue
        score_int = int(raw_score)
        if score_int not in (0, 1):
            continue
        valid_pairs.append((str(item_name), score_int, float(tau_map[item_name])))
    valid_pairs.sort(key=lambda x: x[0])

    n_items = len(valid_pairs)
    pass_prop = round(sum(s for _, s, _ in valid_pairs) / n_items, 4) if n_items > 0 else None

    if age_years is None or not math.isfinite(age_years):
        return qp, np.full_like(qp, np.nan), n_items, pass_prop

    mu = float(get_mu(age_years, key=resolved, population=population))
    if not math.isfinite(mu):
        return qp, np.full_like(qp, np.nan), n_items, pass_prop

    post = norm.pdf(qp, loc=mu, scale=prior_sd)
    s_post = post.sum()
    if s_post <= 0:
        return qp, np.full_like(qp, np.nan), n_items, pass_prop
    post = post / s_post

    for _, score_int, tau_j in valid_pairs:
        p = _sigmoid((qp - tau_j) / scale)
        cpc = p if score_int == 1 else (1.0 - p)
        cpc_sum = cpc.sum()
        if cpc_sum <= 0:
            continue
        cpc = cpc / cpc_sum
        updated = cpc * post
        u_sum = updated.sum()
        if u_sum > 0:
            post = updated / u_sum

    return qp, post, n_items, pass_prop


@lru_cache(maxsize=32)
def _get_reference_table(key: str, population: str) -> pd.DataFrame:
    df = load_references_df()
    sub = df[(df["key"] == key) & (df["population"] == population)].sort_values("age")
    return sub.reset_index(drop=True)


def _interp_ref_params(rt: pd.DataFrame, age_years: float) -> dict[str, float] | None:
    if rt.empty or not math.isfinite(age_years):
        return None
    ages = rt["age"].to_numpy(dtype=np.float64)
    if age_years < ages[0] or age_years > ages[-1]:
        return None
    out = {"distribution": str(rt["distribution"].iloc[0])}
    for col in ("mu", "sigma", "nu", "tau"):
        if col in rt.columns:
            vals = rt[col].to_numpy(dtype=np.float64)
            out[col] = float(np.interp(age_years, ages, vals))
    return out


def _resolve_ref_params(
    resolved: str,
    pop: str,
    age_years: float,
    allow_extended: bool = False,
) -> dict[str, float] | None:
    rt = _get_reference_table(resolved, pop)
    params = _interp_ref_params(rt, age_years)
    if params is not None:
        return params
    if not allow_extended or not math.isfinite(age_years):
        return None
    if age_years <= 3.5647 or age_years > 6.25:
        return None
    if pop not in ("preliminary_standards", "descriptive", "phase1"):
        return None

    ext_pop = (
        "descriptive"
        if resolved == "gsed2510"
        else ("phase1" if resolved in ("gsed2406", "gsed2212") else pop)
    )
    ext_rt = _get_reference_table(resolved, ext_pop)
    if ext_rt.empty:
        return None
    max_age = float(ext_rt["age"].iloc[-1])
    if age_years <= max_age:
        return _interp_ref_params(ext_rt, age_years)

    tail = _interp_ref_params(ext_rt, max_age)
    if tail is None:
        return None
    # Smooth C0 extrapolation past 60m matching get_mu slope (+4.0 D/yr for t > 3.5)
    tail["mu"] = float(tail["mu"]) + 4.0 * (age_years - max_age)
    return tail


def compute_daz(
    d_score: float | None,
    age_years: float | None,
    key: str = "gsed2510",
    population: str | None = None,
    dec: int = 3,
) -> float | None:
    """Convert D-score and decimal age (years) into Development-for-Age Z-score (DAZ)."""
    if d_score is None or age_years is None:
        return None
    if not (math.isfinite(d_score) and math.isfinite(age_years)):
        return None

    resolved = resolve_key(key)
    meta = get_key_meta(resolved)
    pop = population or str(meta.get("base_population", "preliminary_standards"))
    params = _resolve_ref_params(resolved, pop, age_years, allow_extended=(population is None))
    if params is None:
        return None

    dist = params["distribution"]
    mu = params["mu"]
    sigma = params["sigma"]
    nu = params["nu"]
    q = max(float(d_score), 1.0)

    if dist == "LMS":
        if abs(nu) > 0.01:
            z = (((q / mu) ** nu) - 1.0) / (nu * sigma)
        else:
            z = math.log(q / mu) / sigma
    elif dist == "BCT":
        tau = params["tau"]
        if not (mu > 0 and sigma > 0 and tau > 0 and math.isfinite(nu)):
            return None
        z_t = (((q / mu) ** nu) - 1.0) / (nu * sigma) if nu != 0.0 else math.log(q / mu) / sigma
        f1 = float(student_t.cdf(z_t, df=tau))
        f2 = float(student_t.cdf(-1.0 / (sigma * abs(nu)), df=tau)) if nu > 0 else 0.0
        f3 = float(student_t.cdf(1.0 / (sigma * abs(nu)), df=tau))
        if f3 <= 0:
            return None
        prob = min(max((f1 - f2) / f3, 1e-12), 1.0 - 1e-12)
        z = float(norm.ppf(prob))
    else:
        raise ValueError(f"Unknown reference distribution: {dist!r}")

    if not math.isfinite(z):
        return None
    return round(z, dec)


def compute_zad(
    z_score: float,
    age_years: float,
    key: str = "gsed2510",
    population: str | None = None,
    dec: int = 2,
) -> float | None:
    """Inverse of compute_daz(): given target Z-score and decimal age, return D-score."""
    if not (math.isfinite(z_score) and math.isfinite(age_years)):
        return None

    resolved = resolve_key(key)
    meta = get_key_meta(resolved)
    pop = population or str(meta.get("base_population", "preliminary_standards"))
    params = _resolve_ref_params(resolved, pop, age_years, allow_extended=(population is None))
    if params is None:
        return None

    dist = params["distribution"]
    mu = params["mu"]
    sigma = params["sigma"]
    nu = params["nu"]

    if dist == "LMS":
        if abs(nu) > 0.01:
            inner = nu * sigma * z_score + 1.0
            if inner <= 0:
                return 1.0
            d = mu * (inner ** (1.0 / nu))
        else:
            d = mu * math.exp(sigma * z_score)
    elif dist == "BCT":
        tau = params["tau"]
        p = float(norm.cdf(z_score))
        p = min(max(p, 1e-12), 1.0 - 1e-12)
        c = float(student_t.cdf(1.0 / (sigma * abs(nu)), df=tau))
        if nu <= 0:
            z_t = float(student_t.ppf(p * c, df=tau))
        else:
            z_t = float(student_t.ppf(1.0 - (1.0 - p) * c, df=tau))
        if nu != 0.0:
            inner = nu * sigma * z_t + 1.0
            d = mu * (inner ** (1.0 / nu)) if inner > 0 else 1.0
        else:
            d = mu * math.exp(sigma * z_t)
    else:
        raise ValueError(f"Unknown reference distribution: {dist!r}")

    return round(max(float(d), 1.0), dec)


def compute_dscore(
    responses: Mapping[str, int | float | None],
    age: float | None,
    xunit: str = "months",
    key: str = "auto",
    population: str | None = None,
    algorithm: str = "current",
    dec: tuple[int, int] = (2, 3),
) -> DScoreResult:
    """Compute D-score, SEM, and DAZ from a dictionary of milestone item responses."""
    resolved = resolve_key(key, list(responses.keys()))
    meta = get_key_meta(resolved)
    pop = population or str(meta.get("base_population", "preliminary_standards"))
    age_y = convert_age_to_years(age, xunit=xunit)

    qp, post, n_items, pass_prop = compute_posterior(
        responses=responses,
        age_years=age_y,
        key=resolved,
        population=pop,
        algorithm=algorithm,
    )

    if n_items == 0 or not np.all(np.isfinite(post)):
        return DScoreResult(
            key=resolved,
            population=pop,
            algorithm=algorithm,
            age_years=age_y,
            n_items=n_items,
            pass_proportion=pass_prop,
            d_score=None,
            sem=None,
            daz=None,
        )

    d_raw = float(np.sum(qp * post))
    var = float(np.sum(post * (qp - d_raw) ** 2))
    sem = math.sqrt(max(var, 0.0))
    d_rounded = round(d_raw, dec[0])
    daz = compute_daz(d_rounded, age_y, key=resolved, population=population, dec=dec[1])

    return DScoreResult(
        key=resolved,
        population=pop,
        algorithm=algorithm,
        age_years=age_y,
        n_items=n_items,
        pass_proportion=pass_prop,
        d_score=d_rounded,
        sem=round(sem, 3),
        daz=daz,
    )


def get_item_domain(item_code: str) -> str:
    """Map a 9-character GSED/GCDG item code (positions 3:5) to a canonical domain."""
    if len(item_code) >= 5:
        code = item_code[3:5].lower()
        if code in DOMAIN_CODE_MAP:
            return DOMAIN_CODE_MAP[code]
    return "social_cognitive"


def compute_domain_residuals(
    responses: Mapping[str, int | float | None],
    age_years: float | None,
    key: str = "auto",
    population: str | None = None,
) -> dict[str, float | None]:
    """Compute difficulty-adjusted mean residuals per domain relative to age prior."""
    out: dict[str, float | None] = {
        "language": None,
        "fine_motor": None,
        "gross_motor": None,
        "social_cognitive": None,
    }
    if age_years is None or not math.isfinite(age_years):
        return out

    resolved = resolve_key(key, list(responses.keys()))
    meta = get_key_meta(resolved)
    slope = float(meta["slope"])
    tau_map = get_item_tau_map(resolved)
    mu = float(get_mu(age_years, key=resolved, population=population))
    if not math.isfinite(mu):
        return out

    buckets: dict[str, list[float]] = {k: [] for k in out}
    for item_code, raw_score in responses.items():
        if raw_score is None or item_code not in tau_map:
            continue
        if isinstance(raw_score, float) and not math.isfinite(raw_score):
            continue
        score = int(raw_score)
        if score not in (0, 1):
            continue
        expected = float(_sigmoid(np.array([(mu - float(tau_map[item_code])) / slope]))[0])
        residual = score - expected
        domain = get_item_domain(item_code)
        if domain == "motor":
            buckets["gross_motor"].append(residual)
            buckets["fine_motor"].append(residual)
        else:
            buckets[domain].append(residual)

    for dom, vals in buckets.items():
        if vals:
            out[dom] = round(float(np.mean(vals)), 4)
    return out


def get_reference_band(
    age_months_grid: list[float] | np.ndarray,
    key: str = "gsed2510",
    population: str | None = None,
    percentiles: tuple[int, ...] = (3, 10, 25, 50, 75, 90, 97),
) -> list[dict]:
    """Generate age-conditional D-score centile curves for developmental growth charts."""
    rows: list[dict] = []
    for age_m in age_months_grid:
        age_y = round(float(age_m) / 12.0, 4)
        rec: dict[str, float | None] = {"age_months": round(float(age_m), 1)}
        for p in percentiles:
            z = float(norm.ppf(p / 100.0))
            rec[f"p{p}"] = compute_zad(z, age_y, key=key, population=population, dec=2)
        rows.append(rec)
    return rows


def get_instrument_items(instrument: str = "gs1", key: str = "gsed2510") -> list[dict]:
    """Return all calibrated items for a given instrument sorted by Rasch difficulty tau."""
    tau_map = get_item_tau_map(key)
    it = load_itemtable_df()
    if "instrument" in it.columns:
        sub = it[it["instrument"].str.lower() == instrument.lower()]
    else:
        sub = it[it["item"].str.startswith(instrument.lower())]

    items: list[dict] = []
    for row in sub.itertuples(index=False):
        code = str(row.item)
        if code not in tau_map:
            continue
        label = str(getattr(row, "label", "") or code)
        items.append(
            {
                "item": code,
                "tau": round(float(tau_map[code]), 3),
                "domain": get_item_domain(code),
                "raw_domain": str(getattr(row, "domain", "")),
                "label": label,
            }
        )
    items.sort(key=lambda x: (x["tau"], x["item"]))
    return items

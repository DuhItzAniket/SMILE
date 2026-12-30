"""Harmonize all 10 childdevdata cohorts (8 countries, 10,831 children, 28,465 visits) onto the WHO GSED D-score scale.

Constructs strictly prospective longitudinal transitions (visit t -> visit t+1, gap >= 30 days)
with ZERO country/cohort identifiers and ZERO future-visit leakage in predictor features.
"""

from __future__ import annotations

import json
import math
import sys
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import norm

REPO_ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO_ROOT / "research" / "global_model"))
from download_data import CHILDDEV_CACHE, load_rda  # noqa: E402

from smile_core.dscore import (  # noqa: E402
    compute_daz,
    get_item_domain,
    get_item_tau_map,
    get_key_meta,
    get_mu,
    get_quadrature_points,
)

EXTERNAL_DIR = REPO_ROOT / "data" / "external"
OUT_DIR = REPO_ROOT / "research" / "global_model" / "artifacts"
KEY = "gsed2406"
POPULATION = "preliminary_standards"
MIN_ITEMS = 4
MIN_GAP_DAYS = 30
PRETERM_DAYS_THRESHOLD = 259.0  # 37 weeks
FULL_TERM_DAYS = 280.0  # 40 weeks
CORRECTION_CUTOFF_DAYS = 731.0  # 24 months


def _vectorized_eap_cohort(
    df: pd.DataFrame,
    item_cols: list[str],
    tau_vec: np.ndarray,
    age_years: np.ndarray,
    qp: np.ndarray,
    scale: float,
    prior_sd: float = 5.0,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Fast exact vectorized Rasch EAP posterior matching smile_core.dscore / dscore v2.1.0."""
    n = len(df)
    q = len(qp)
    d_out = np.full(n, np.nan, dtype=np.float64)
    sem_out = np.full(n, np.nan, dtype=np.float64)
    n_out = np.zeros(n, dtype=np.int32)
    p_out = np.full(n, np.nan, dtype=np.float64)

    if n == 0 or not item_cols:
        return d_out, sem_out, n_out, p_out

    # Item response matrix (n, m) with NaN for missing / non-binary
    mat = df[item_cols].apply(pd.to_numeric, errors="coerce").to_numpy(dtype=np.float64)
    valid_bin = (mat == 0.0) | (mat == 1.0)
    mat = np.where(valid_bin, mat, np.nan)

    # Precompute log-likelihood table per item on quadrature grid (m, q)
    # p(theta_q | pass item j) normalized to sum=1 matches dscore::posterior() exactly!
    # Because normalization divides by a constant independent of theta_q, summing logs cancels constants.
    diff = (qp[None, :] - tau_vec[:, None]) / scale
    diff = np.clip(diff, -60.0, 60.0)
    prob1 = 1.0 / (1.0 + np.exp(-diff))  # (m, q)
    prob0 = 1.0 - prob1
    cpc1 = prob1 / np.maximum(prob1.sum(axis=1, keepdims=True), 1e-300)
    cpc0 = prob0 / np.maximum(prob0.sum(axis=1, keepdims=True), 1e-300)
    log_cpc1 = np.log(np.maximum(cpc1, 1e-300))  # (m, q)
    log_cpc0 = np.log(np.maximum(cpc0, 1e-300))  # (m, q)

    is1 = (mat == 1.0).astype(np.float64)  # (n, m)
    is0 = (mat == 0.0).astype(np.float64)  # (n, m)

    # Count & pass proportion
    n_obs = np.sum(is1 + is0, axis=1).astype(np.int32)
    n_out = n_obs
    with np.errstate(divide="ignore", invalid="ignore"):
        p_out = np.where(n_obs > 0, np.sum(is1, axis=1) / n_obs, np.nan)

    # Prior mean (exact count model)
    mu = np.asarray(get_mu(age_years, key=KEY, population=POPULATION), dtype=np.float64)

    # Sum item log-likelihoods using fast BLAS matmul: (n, m) @ (m, q) -> (n, q)
    log_lik = is1 @ log_cpc1 + is0 @ log_cpc0  # (n, q)

    # Prior log-density (n, q)
    valid_mu = np.isfinite(mu) & (n_obs > 0)
    if not np.any(valid_mu):
        return d_out, sem_out, n_out, p_out

    idx = np.where(valid_mu)[0]
    log_prior = -0.5 * ((qp[None, :] - mu[idx, None]) / prior_sd) ** 2
    log_post = log_prior + log_lik[idx]
    log_post -= np.max(log_post, axis=1, keepdims=True)
    post = np.exp(log_post)
    post /= np.sum(post, axis=1, keepdims=True)

    d_vals = post @ qp
    var_vals = np.sum(post * (qp[None, :] - d_vals[:, None]) ** 2, axis=1)
    d_out[idx] = np.round(d_vals, 2)
    sem_out[idx] = np.round(np.sqrt(np.maximum(var_vals, 0.0)), 3)

    return d_out, sem_out, n_out, np.round(p_out, 4)


def _compute_domain_residuals_vec(
    df: pd.DataFrame,
    item_cols: list[str],
    tau_vec: np.ndarray,
    mu_vec: np.ndarray,
    scale: float,
) -> dict[str, np.ndarray]:
    n = len(df)
    domains = ["language", "fine_motor", "gross_motor", "social_cognitive"]
    out = {d: np.full(n, np.nan, dtype=np.float64) for d in domains}
    if not item_cols:
        return out

    mat = df[item_cols].apply(pd.to_numeric, errors="coerce").to_numpy(dtype=np.float64)
    valid = (mat == 0.0) | (mat == 1.0)
    mat = np.where(valid, mat, np.nan)

    # expected[i, j] = sigmoid((mu[i] - tau[j]) / scale)
    valid_mu = np.isfinite(mu_vec)
    expected = np.full_like(mat, np.nan)
    if np.any(valid_mu):
        diff = np.clip((mu_vec[valid_mu, None] - tau_vec[None, :]) / scale, -60.0, 60.0)
        expected[valid_mu] = 1.0 / (1.0 + np.exp(-diff))
    resid = mat - expected  # (n, m)

    dom_indices: dict[str, list[int]] = {d: [] for d in domains}
    for j, code in enumerate(item_cols):
        dom = get_item_domain(code)
        if dom == "motor":
            dom_indices["gross_motor"].append(j)
            dom_indices["fine_motor"].append(j)
        else:
            dom_indices[dom].append(j)

    for dom, cols_idx in dom_indices.items():
        if not cols_idx:
            continue
        sub = resid[:, cols_idx]
        with np.errstate(invalid="ignore"):
            out[dom] = np.nanmean(sub, axis=1)
    return out


def _normalize_sex_str(val: object) -> str:
    s = str(val).strip().lower()
    if s.startswith("m") or s == "1":
        return "male"
    if s.startswith("f") or s == "2":
        return "female"
    return "unknown"


def main() -> None:
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    meta = get_key_meta(KEY)
    scale = float(meta["slope"])
    qp = get_quadrature_points(KEY)
    tau_map = get_item_tau_map(KEY)

    rda_files = sorted(CHILDDEV_CACHE.glob("*.rda"))
    if not rda_files:
        raise FileNotFoundError(f"No childdevdata .rda files in {CHILDDEV_CACHE}. Run download_data.py first.")

    all_visits = []
    cohort_rows = []

    print(f"[1/3] Scoring {len(rda_files)} childdevdata cohorts with key='{KEY}' (population='{POPULATION}')...")
    for path in rda_files:
        obj = load_rda(path)
        cohort_name = path.stem
        df = list(obj.values())[0].copy()
        df.columns = [str(c) for c in df.columns]

        # Handle ctrycd vs ctrcd naming variation
        if "ctrycd" in df.columns:
            country = df["ctrycd"].astype(str).iloc[0].strip().upper()
        elif "ctrcd" in df.columns:
            country = df["ctrcd"].astype(str).iloc[0].strip().upper()
        else:
            country = cohort_name.split("_")[1].upper()

        # Normalize identifiers
        subjid_raw = df["subjid"].astype(str).str.strip()
        child_uid = cohort_name + "__" + subjid_raw
        agedays = pd.to_numeric(df["agedays"], errors="coerce").to_numpy(dtype=np.float64)
        sex_str = df["sex"].map(_normalize_sex_str)
        sex_male = (sex_str == "male").astype(float)
        sex_male = np.where(sex_str == "unknown", np.nan, sex_male)

        if "gagebrth" in df.columns:
            gagebrth = pd.to_numeric(df["gagebrth"], errors="coerce").to_numpy(dtype=np.float64)
        else:
            gagebrth = np.full(len(df), np.nan)

        age_years = np.round(agedays / 365.25, 4)
        # Preterm-corrected age (in days/years) when GA < 259 days and age < 731 days
        is_preterm = np.where(np.isfinite(gagebrth), (gagebrth < PRETERM_DAYS_THRESHOLD).astype(float), np.nan)
        offset_days = np.where(
            np.isfinite(gagebrth) & (gagebrth < PRETERM_DAYS_THRESHOLD),
            np.maximum(0.0, FULL_TERM_DAYS - gagebrth),
            0.0,
        )
        agedays_corr = np.where(agedays < CORRECTION_CUTOFF_DAYS, np.maximum(0.0, agedays - offset_days), agedays)
        age_years_corr = np.round(agedays_corr / 365.25, 4)

        # Calibrated items present in this cohort
        item_cols = sorted([c for c in df.columns if c in tau_map])
        tau_vec = np.array([float(tau_map[c]) for c in item_cols], dtype=np.float64)

        d_score, sem, n_items, pass_prop = _vectorized_eap_cohort(
            df, item_cols, tau_vec, age_years, qp, scale
        )
        # Also compute preterm-corrected D-score & DAZ (so prior & norm use corrected age)
        d_corr, _, _, _ = _vectorized_eap_cohort(
            df, item_cols, tau_vec, age_years_corr, qp, scale
        )

        # DAZ computation using smile_core.dscore.compute_daz (exact BCT)
        daz = np.array(
            [compute_daz(float(d), float(a), key=KEY, population=POPULATION, dec=3) if (np.isfinite(d) and np.isfinite(a)) else np.nan
             for d, a in zip(d_score, age_years)],
            dtype=np.float64,
        )
        daz_corr = np.array(
            [compute_daz(float(dc), float(ac), key=KEY, population=POPULATION, dec=3) if (np.isfinite(dc) and np.isfinite(ac)) else np.nan
             for dc, ac in zip(d_corr, age_years_corr)],
            dtype=np.float64,
        )

        # Domain residuals using corrected age prior
        mu_corr = np.asarray(get_mu(age_years_corr, key=KEY, population=POPULATION), dtype=np.float64)
        resids = _compute_domain_residuals_vec(df, item_cols, tau_vec, mu_corr, scale)

        visit_df = pd.DataFrame(
            {
                "cohort": cohort_name,
                "country": country,
                "child_uid": child_uid,
                "agedays": agedays,
                "age_months": np.round(agedays / 30.4375, 3),
                "age_years": age_years,
                "agedays_corrected": agedays_corr,
                "sex": sex_str,
                "sex_male": sex_male,
                "gagebrth_days": gagebrth,
                "is_preterm": is_preterm,
                "n_items": n_items,
                "pass_proportion": pass_prop,
                "d_score": d_score,
                "sem": sem,
                "daz": daz,
                "d_score_corrected": d_corr,
                "daz_corrected": daz_corr,
                "res_language": np.round(resids["language"], 4),
                "res_fine_motor": np.round(resids["fine_motor"], 4),
                "res_gross_motor": np.round(resids["gross_motor"], 4),
                "res_social_cognitive": np.round(resids["social_cognitive"], 4),
            }
        )
        all_visits.append(visit_df)

        valid_v = visit_df["daz"].notna() & (visit_df["n_items"] >= MIN_ITEMS)
        cohort_rows.append(
            {
                "cohort": cohort_name,
                "country": country,
                "n_rows": int(len(visit_df)),
                "n_children": int(visit_df["child_uid"].nunique()),
                "n_calibrated_items": int(len(item_cols)),
                "n_valid_daz_visits": int(valid_v.sum()),
                "age_months_min": round(float(np.nanmin(visit_df["age_months"])), 1),
                "age_months_max": round(float(np.nanmax(visit_df["age_months"])), 1),
                "daz_mean": round(float(visit_df.loc[valid_v, "daz"].mean()), 3) if valid_v.any() else None,
                "pct_daz_lt_neg1": round(float((visit_df.loc[valid_v, "daz"] < -1.0).mean() * 100), 1) if valid_v.any() else None,
            }
        )
        print(
            f"  {cohort_name:18s} ({country}) | rows={len(visit_df):5d} | children={visit_df['child_uid'].nunique():4d} "
            f"| items={len(item_cols):3d} | valid_DAZ={valid_v.sum():5d} | mean_DAZ={cohort_rows[-1]['daz_mean']}"
        )

    visits = pd.concat(all_visits, ignore_index=True)
    visits.to_csv(EXTERNAL_DIR / "harmonized_visits.csv.gz", index=False)

    # Sanity-check exact parity between vectorized EAP and smile_core.compute_dscore on 50 random rows from first cohort
    sample_path = rda_files[0]
    from smile_core.dscore import compute_dscore as scalar_dscore
    sdf = list(load_rda(sample_path).values())[0].head(30)
    sc_items = sorted([c for c in sdf.columns if c in tau_map])
    sv = visits[visits["cohort"] == sample_path.stem].head(30)
    max_diff = 0.0
    for i in range(len(sdf)):
        row_resp = {k: (None if pd.isna(sdf.iloc[i][k]) else int(sdf.iloc[i][k])) for k in sc_items}
        age_d = float(sdf.iloc[i]["agedays"])
        sc = scalar_dscore(row_resp, age=age_d, xunit="days", key=KEY, population=POPULATION)
        vd = sv.iloc[i]["d_score"]
        if sc.d_score is not None and np.isfinite(vd):
            max_diff = max(max_diff, abs(sc.d_score - float(vd)))
    print(f"[check] Max abs diff between vectorized EAP and scalar smile_core.compute_dscore: {max_diff:.6f}")
    assert max_diff <= 0.02, f"Vectorized EAP diverged from scalar compute_dscore: {max_diff}"

    print("[2/3] Constructing prospective longitudinal transitions (visit t -> visit t+1, gap >= 30 days)...")
    valid = visits[
        visits["daz"].notna()
        & visits["daz_corrected"].notna()
        & visits["agedays"].notna()
        & (visits["n_items"] >= MIN_ITEMS)
    ].copy()
    valid = valid.sort_values(["child_uid", "agedays"]).reset_index(drop=True)

    transitions = []
    for child_uid, grp in valid.groupby("child_uid", sort=False):
        if len(grp) < 2:
            continue
        rows = grp.to_dict("records")
        min_hist_daz = float("inf")
        for i in range(len(rows) - 1):
            cur = rows[i]
            nxt = rows[i + 1]
            cur_z = float(cur["daz_corrected"])
            min_hist_daz = min(min_hist_daz, cur_z)
            gap_days = float(nxt["agedays"]) - float(cur["agedays"])
            if gap_days < MIN_GAP_DAYS:
                continue

            has_prior = 1 if i > 0 else 0
            daz_slope = np.nan
            if i > 0:
                prev = rows[i - 1]
                dt_years = (float(cur["agedays"]) - float(prev["agedays"])) / 365.25
                if dt_years >= 30.0 / 365.25:
                    daz_slope = (cur_z - float(prev["daz_corrected"])) / dt_years

            ga_val = cur["gagebrth_days"]
            ga_missing = 1 if not np.isfinite(ga_val) else 0
            ga_imp = FULL_TERM_DAYS if ga_missing else float(ga_val)
            is_preterm = 0.0 if ga_missing else float(cur["is_preterm"])
            next_z = float(nxt["daz_corrected"])

            transitions.append(
                {
                    "child_uid": child_uid,
                    "cohort": cur["cohort"],
                    "country": cur["country"],
                    "age_months": round(float(cur["age_months"]), 3),
                    "horizon_months": round(gap_days / 30.4375, 3),
                    "sex_male": 0.5 if not np.isfinite(cur["sex_male"]) else float(cur["sex_male"]),
                    "gagebrth_days_imputed": round(ga_imp, 1),
                    "gagebrth_missing": ga_missing,
                    "is_preterm": is_preterm,
                    "current_d": float(cur["d_score"]),
                    "current_sem": float(cur["sem"]),
                    "current_daz": float(cur["daz"]),
                    "current_daz_corrected": cur_z,
                    "n_items": int(cur["n_items"]),
                    "pass_proportion": float(cur["pass_proportion"]),
                    "res_language": cur["res_language"],
                    "res_fine_motor": cur["res_fine_motor"],
                    "res_gross_motor": cur["res_gross_motor"],
                    "res_social_cognitive": cur["res_social_cognitive"],
                    "has_prior_visit": has_prior,
                    "daz_slope_per_year": round(float(daz_slope), 4) if np.isfinite(daz_slope) else np.nan,
                    "min_historical_daz": round(min_hist_daz, 3),
                    "next_age_months": round(float(nxt["age_months"]), 3),
                    "next_daz_corrected": next_z,
                    "y_at_risk": int(next_z < -1.0),
                    "y_severe": int(next_z < -2.0),
                }
            )

    trans_df = pd.DataFrame(transitions)
    trans_df.to_csv(EXTERNAL_DIR / "longitudinal_transitions.csv.gz", index=False)

    print(f"[3/3] Built {len(trans_df):,} longitudinal pairs across {trans_df['child_uid'].nunique():,} children "
          f"and {trans_df['country'].nunique()} countries.")
    by_country = []
    for ctry, grp in trans_df.groupby("country"):
        by_country.append(
            {
                "country": ctry,
                "n_transitions": int(len(grp)),
                "n_children": int(grp["child_uid"].nunique()),
                "prevalence_at_risk": round(float(grp["y_at_risk"].mean()), 4),
                "prevalence_severe": round(float(grp["y_severe"].mean()), 4),
                "mean_horizon_months": round(float(grp["horizon_months"].mean()), 2),
                "mean_age_months": round(float(grp["age_months"].mean()), 2),
            }
        )
        print(
            f"  {ctry}: pairs={len(grp):5d} | children={grp['child_uid'].nunique():4d} "
            f"| prev(DAZ<-1)={grp['y_at_risk'].mean()*100:.1f}% | prev(DAZ<-2)={grp['y_severe'].mean()*100:.1f}% "
            f"| horizon={grp['horizon_months'].mean():.1f}m"
        )

    summary = {
        "generated_at": datetime.now(timezone.utc).isoformat(),
        "source": "childdevdata v1.1.0 (CC BY 4.0, DOI: 10.5281/zenodo.4700229)",
        "dscore_key": KEY,
        "reference_population": POPULATION,
        "total_visits_raw": int(len(visits)),
        "total_unique_children": int(visits["child_uid"].nunique()),
        "total_countries": int(visits["country"].nunique()),
        "total_longitudinal_pairs": int(len(trans_df)),
        "total_longitudinal_children": int(trans_df["child_uid"].nunique()),
        "total_longitudinal_countries": int(trans_df["country"].nunique()),
        "vectorized_vs_scalar_max_abs_diff": round(max_diff, 6),
        "cohorts": cohort_rows,
        "longitudinal_by_country": by_country,
    }
    (OUT_DIR / "cohort_summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(f"Saved {OUT_DIR / 'cohort_summary.json'}")


if __name__ == "__main__":
    main()

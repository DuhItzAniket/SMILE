"""Study 3 (Paper C): Computerized Adaptive Testing (CAT) Simulation on GSED Short Form (gs1).

Uses real child D-score distributions sampled from the harmonized multi-country childdevdata cohorts
(0-36 months) to simulate Rasch item responses across all 136 calibrated GSED gs1 items, comparing:
  - Full fixed administration (all age-window items / 136-item reference)
  - 8-item adaptive Rasch Fisher-information CAT (domain-balanced)
  - 12-item adaptive Rasch Fisher-information CAT
  - 8-item random item baseline
"""

from __future__ import annotations

import json
import math
import shutil
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import pearsonr

from smile_core.cat import select_next_item
from smile_core.dscore import compute_dscore, get_instrument_items, get_key_meta

REPO_ROOT = Path(__file__).resolve().parents[2]
EXTERNAL_DIR = REPO_ROOT / "data" / "external"
OUT_DIR = REPO_ROOT / "research" / "global_model" / "artifacts"
BACKEND_ART = REPO_ROOT / "backend" / "app" / "artifacts"

KEY = "gsed2510"
INSTRUMENT = "gs1"


def _sim_response(theta: float, tau: float, scale: float, rng: np.random.Generator) -> int:
    logit_val = np.clip((theta - tau) / scale, -40.0, 40.0)
    p = 1.0 / (1.0 + math.exp(-float(logit_val)))
    return int(rng.random() < p)


def main() -> None:
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    BACKEND_ART.mkdir(parents=True, exist_ok=True)

    visits = pd.read_csv(EXTERNAL_DIR / "harmonized_visits.csv.gz")
    eligible = visits[
        visits["d_score"].notna()
        & visits["age_months"].between(1.0, 35.5)
        & (visits["n_items"] >= 6)
    ].copy()

    n_sim = min(400, len(eligible))
    sample = eligible.sample(n=n_sim, random_state=42).reset_index(drop=True)
    rng = np.random.default_rng(42)

    catalog = get_instrument_items(INSTRUMENT, key=KEY)
    meta = get_key_meta(KEY)
    scale = float(meta["slope"])
    tau_map = {it["item"]: float(it["tau"]) for it in catalog}
    all_codes = [it["item"] for it in catalog]

    true_d = []
    full_d = []
    cat8_d, cat8_sem, cat8_n = [], [], []
    cat12_d, cat12_sem, cat12_n = [], [], []
    rand8_d = []

    print(f"Running CAT simulation on {n_sim} sampled multi-country children ({len(catalog)} gs1 items)...")
    for row in sample.itertuples(index=False):
        theta = float(row.d_score)
        age_m = float(row.age_months)
        full_resp = {code: _sim_response(theta, tau_map[code], scale, rng) for code in all_codes}

        r_full = compute_dscore(full_resp, age=age_m, xunit="months", key=KEY)
        if r_full.d_score is None:
            continue

        # Adaptive CAT (max 8, min 5, target SEM 1.2 so fixed budget comparison is clear)
        resp_8: dict[str, int] = {}
        for _ in range(8):
            step = select_next_item(age_m, resp_8, instrument=INSTRUMENT, key=KEY, target_sem=1.2, min_items=5, max_items=8)
            if step["done"] or not step["next_item"]:
                break
            code = step["next_item"]["item"]
            resp_8[code] = full_resp[code]
        r_cat8 = compute_dscore(resp_8, age=age_m, xunit="months", key=KEY)

        # Continue to adaptive CAT (max 12, target SEM 1.5)
        resp_12 = dict(resp_8)
        for _ in range(4):
            step = select_next_item(age_m, resp_12, instrument=INSTRUMENT, key=KEY, target_sem=1.5, min_items=5, max_items=12)
            if step["done"] or not step["next_item"]:
                break
            code = step["next_item"]["item"]
            resp_12[code] = full_resp[code]
        r_cat12 = compute_dscore(resp_12, age=age_m, xunit="months", key=KEY)

        # Random 8-item baseline
        rand_codes = rng.choice(all_codes, size=8, replace=False)
        resp_rand = {str(c): full_resp[str(c)] for c in rand_codes}
        r_rand = compute_dscore(resp_rand, age=age_m, xunit="months", key=KEY)

        if r_cat8.d_score is None or r_cat12.d_score is None or r_rand.d_score is None:
            continue

        true_d.append(theta)
        full_d.append(float(r_full.d_score))
        cat8_d.append(float(r_cat8.d_score))
        cat8_sem.append(float(r_cat8.sem or 0.0))
        cat8_n.append(int(r_cat8.n_items))
        cat12_d.append(float(r_cat12.d_score))
        cat12_sem.append(float(r_cat12.sem or 0.0))
        cat12_n.append(int(r_cat12.n_items))
        rand8_d.append(float(r_rand.d_score))

    def _stats(est: list[float], ref: list[float], n_items_list: list[int] | None = None) -> dict:
        a = np.asarray(est, dtype=np.float64)
        b = np.asarray(ref, dtype=np.float64)
        r_val = float(pearsonr(a, b)[0])
        rmse = float(np.sqrt(np.mean((a - b) ** 2)))
        mae = float(np.mean(np.abs(a - b)))
        mean_n = float(np.mean(n_items_list)) if n_items_list is not None else float(len(catalog))
        return {
            "mean_items": round(mean_n, 2),
            "pct_items_saved_vs_full_sf": round((1.0 - mean_n / len(catalog)) * 100.0, 1),
            "pearson_r_vs_full": round(r_val, 4),
            "rmse_vs_full_dscore": round(rmse, 3),
            "mae_vs_full_dscore": round(mae, 3),
        }

    # Standard fixed age-window size (~30 items in manual short form)
    results = {
        "study": "Study 3 (Paper C): Computerized Adaptive Testing on WHO GSED Short Form (gs1)",
        "generated_at": datetime.now(timezone.utc).isoformat(),
        "key": KEY,
        "instrument": INSTRUMENT,
        "n_item_bank": len(catalog),
        "n_simulated_children": len(true_d),
        "countries_represented": sorted(sample["country"].unique().tolist()),
        "strategies": {
            "full_gs1_136": _stats(full_d, full_d, [len(catalog)] * len(full_d)),
            "adaptive_cat_12_sem15": {
                **_stats(cat12_d, full_d, cat12_n),
                "mean_sem": round(float(np.mean(cat12_sem)), 3),
                "pearson_r_vs_true_theta": round(float(pearsonr(cat12_d, true_d)[0]), 4),
            },
            "adaptive_cat_8": {
                **_stats(cat8_d, full_d, cat8_n),
                "mean_sem": round(float(np.mean(cat8_sem)), 3),
                "pearson_r_vs_true_theta": round(float(pearsonr(cat8_d, true_d)[0]), 4),
            },
            "random_8_baseline": {
                **_stats(rand8_d, full_d, [8] * len(rand8_d)),
                "pearson_r_vs_true_theta": round(float(pearsonr(rand8_d, true_d)[0]), 4),
            },
        },
        "note": (
            "Responses simulated under the calibrated gsed2510 Rasch model using empirical child "
            "D-scores and ages drawn from childdevdata (0-35.5 months). Prospective field validation "
            "with human administration is required prior to clinical replacement of fixed forms."
        ),
    }

    out_path = OUT_DIR / "cat_simulation_results.json"
    out_path.write_text(json.dumps(results, indent=2), encoding="utf-8")
    shutil.copyfile(out_path, BACKEND_ART / "cat_simulation_results.json")
    print(json.dumps(results["strategies"], indent=2))


if __name__ == "__main__":
    main()

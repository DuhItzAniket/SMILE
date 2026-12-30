"""Computerized Adaptive Testing (CAT) on the WHO GSED Short Form (gs1) item bank.

Uses maximum posterior-weighted Rasch Fisher information with domain balancing across
the first 4 items so short visits (5-12 items) maintain cross-domain clinical visibility.
"""

from __future__ import annotations

import math
from typing import Mapping

import numpy as np

from .dscore import (
    compute_daz,
    compute_posterior,
    get_instrument_items,
    get_key_meta,
)

CORE_DOMAINS = ("language", "fine_motor", "gross_motor", "social_cognitive")


def _sigmoid(x: np.ndarray) -> np.ndarray:
    return 1.0 / (1.0 + np.exp(-np.clip(x, -60.0, 60.0)))


def select_next_item(
    age_months: float,
    responses_so_far: Mapping[str, int | float | None],
    instrument: str = "gs1",
    key: str = "gsed2510",
    target_sem: float = 1.6,
    min_items: int = 5,
    max_items: int = 12,
) -> dict:
    """Select the next most informative GSED item or signal adaptive stopping."""
    age_clamped = max(0.0, min(72.0, float(age_months)))
    age_years = round(age_clamped / 12.0, 4)
    meta = get_key_meta(key)
    scale = float(meta["slope"])
    population = str(meta.get("base_population", "preliminary_standards"))

    qp, post, n_items, pass_prop = compute_posterior(
        responses=responses_so_far,
        age_years=age_years,
        key=key,
        population=population,
        algorithm="current",
    )

    if np.all(np.isfinite(post)):
        d_raw = float(np.sum(qp * post))
        sem = math.sqrt(max(float(np.sum(post * (qp - d_raw) ** 2)), 0.0))
        d_est = round(d_raw, 2)
        daz_est = compute_daz(d_est, age_years, key=key, population=None, dec=3)
    else:
        d_est = None
        sem = 5.0
        daz_est = None

    done = (n_items >= min_items and sem <= target_sem) or (n_items >= max_items)
    stop_reason = None
    if n_items >= max_items:
        stop_reason = "max_items_reached"
    elif n_items >= min_items and sem <= target_sem:
        stop_reason = "target_precision_reached"

    catalog = get_instrument_items(instrument=instrument, key=key)
    answered = {str(k) for k, v in responses_so_far.items() if v is not None}
    candidates = [it for it in catalog if it["item"] not in answered]

    if not candidates:
        done = True
        stop_reason = stop_reason or "item_bank_exhausted"

    if done:
        return {
            "done": True,
            "stop_reason": stop_reason,
            "next_item": None,
            "n_answered": n_items,
            "pass_proportion": pass_prop,
            "d_score_estimate": d_est,
            "sem": round(sem, 3),
            "daz_estimate": daz_est,
            "target_sem": target_sem,
            "min_items": min_items,
            "max_items": max_items,
            "key": key,
        }

    # Track domain counts to encourage balanced sampling in the first 4 items
    domain_counts = {d: 0 for d in CORE_DOMAINS}
    item_domains = {it["item"]: it["domain"] for it in catalog}
    for code in answered:
        dom = item_domains.get(code)
        if dom in domain_counts:
            domain_counts[dom] += 1
        elif dom == "motor":
            domain_counts["gross_motor"] += 1

    prefer_uncovered = n_items < len(CORE_DOMAINS)
    uncovered = {d for d, c in domain_counts.items() if c == 0}

    def score_candidate(it: dict) -> float:
        tau_j = float(it["tau"])
        p = _sigmoid((qp - tau_j) / scale)
        fisher = float(np.sum((p * (1.0 - p)) * post)) if np.all(np.isfinite(post)) else -abs(tau_j - (d_est or 40.0))
        return fisher

    pool = candidates
    if prefer_uncovered and uncovered:
        balanced = [
            it for it in candidates
            if it["domain"] in uncovered or (it["domain"] == "motor" and "gross_motor" in uncovered)
        ]
        if balanced:
            pool = balanced

    best_item = max(pool, key=score_candidate)
    best_info = round(score_candidate(best_item), 4)

    return {
        "done": False,
        "stop_reason": None,
        "next_item": {
            **best_item,
            "expected_information": best_info,
        },
        "n_answered": n_items,
        "pass_proportion": pass_prop,
        "d_score_estimate": d_est,
        "sem": round(sem, 3),
        "daz_estimate": daz_est,
        "target_sem": target_sem,
        "min_items": min_items,
        "max_items": max_items,
        "key": key,
    }

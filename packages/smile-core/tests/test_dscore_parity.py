"""Golden parity tests against official D-score/dscore v2.1.0 test vectors."""

from __future__ import annotations

import math

import pytest

from smile_core.dscore import (
    compute_daz,
    compute_domain_residuals,
    compute_dscore,
    compute_zad,
    get_instrument_items,
)


GOLDEN_AGE_DAYS = 21.0
GOLDEN_ROWS = [
    {"ddifmd001": None, "ddicmm029": None, "ddigmd053": None},
    {"ddifmd001": None, "ddicmm029": None, "ddigmd053": 0},
    {"ddifmd001": 0, "ddicmm029": None, "ddigmd053": 0},
    {"ddifmd001": 0, "ddicmm029": 0, "ddigmd053": 1},
    {"ddifmd001": 0, "ddicmm029": 1, "ddigmd053": 0},
    {"ddifmd001": 1, "ddicmm029": 0, "ddigmd053": 0},
    {"ddifmd001": 0, "ddicmm029": 1, "ddigmd053": 1},
    {"ddifmd001": 1, "ddicmm029": 0, "ddigmd053": 1},
    {"ddifmd001": 1, "ddicmm029": 1, "ddigmd053": 0},
    {"ddifmd001": 1, "ddicmm029": 1, "ddigmd053": 1},
]


def test_dscore_parity_gsed2212_algorithm_187():
    # Official expected values from D-score/dscore/tests/testthat/test-dscore.R
    expected_d = [None, None, 6.61, 5.60, 9.09, 9.09, 9.09, 9.09, 15.30, 15.30]
    expected_daz = [None, None, -2.019, -2.235, -1.447, -1.447, -1.447, -1.447, 0.277, 0.277]

    for idx, row in enumerate(GOLDEN_ROWS):
        res = compute_dscore(row, age=GOLDEN_AGE_DAYS, xunit="days", key="gsed2212", algorithm="1.8.7")
        exp_d = expected_d[idx]
        exp_z = expected_daz[idx]
        if exp_d is None:
            assert res.d_score is None, f"Row {idx} expected None, got {res.d_score}"
            assert res.daz is None
        else:
            assert res.d_score is not None
            assert math.isclose(res.d_score, exp_d, abs_tol=0.02), f"Row {idx} d={res.d_score} vs {exp_d}"
            assert res.daz is not None
            assert math.isclose(res.daz, exp_z, abs_tol=0.005), f"Row {idx} daz={res.daz} vs {exp_z}"


def test_dscore_parity_dutch_algorithm_187():
    expected_d = [None, -1.87, -1.94, 1.26, 1.26, 1.26, 4.63, 4.63, 4.63, 12.06]
    for idx, row in enumerate(GOLDEN_ROWS):
        res = compute_dscore(row, age=GOLDEN_AGE_DAYS, xunit="days", key="dutch", algorithm="1.8.7")
        exp_d = expected_d[idx]
        if exp_d is None:
            assert res.d_score is None
        else:
            assert res.d_score is not None
            assert math.isclose(res.d_score, exp_d, abs_tol=0.02), f"Row {idx} d={res.d_score} vs {exp_d}"


def test_dscore_parity_gcdg_algorithm_187():
    expected_d = [None, None, 3.47, 0.96, 4.83, 4.83, 4.83, 4.83, 11.81, 11.81]
    for idx, row in enumerate(GOLDEN_ROWS):
        res = compute_dscore(row, age=GOLDEN_AGE_DAYS, xunit="days", key="gcdg", algorithm="1.8.7")
        exp_d = expected_d[idx]
        if exp_d is None:
            assert res.d_score is None
        else:
            assert res.d_score is not None
            assert math.isclose(res.d_score, exp_d, abs_tol=0.02), f"Row {idx} d={res.d_score} vs {exp_d}"


def test_gsed2510_sf_range_and_roundtrip_daz_zad():
    items = get_instrument_items("gs1", key="gsed2510")
    assert len(items) == 136

    all_pass = {it["item"]: 1 for it in items}
    all_fail = {it["item"]: 0 for it in items}
    res_hi = compute_dscore(all_pass, age=24.0, xunit="months", key="gsed2510")
    res_lo = compute_dscore(all_fail, age=24.0, xunit="months", key="gsed2510")
    assert res_hi.d_score is not None and res_lo.d_score is not None
    assert res_hi.d_score > res_lo.d_score + 30.0
    assert res_hi.daz is not None and res_hi.daz > 2.0
    assert res_lo.daz is not None and res_lo.daz < -2.0

    # DAZ <-> ZAD inverse consistency on BCT preliminary standards
    for age_y in (0.5, 1.0, 2.0, 3.0):
        for target_z in (-2.0, -1.0, 0.0, 1.0, 2.0):
            d_val = compute_zad(target_z, age_y, key="gsed2510", population="preliminary_standards", dec=2)
            assert d_val is not None
            z_back = compute_daz(d_val, age_y, key="gsed2510", population="preliminary_standards", dec=3)
            assert z_back is not None
            assert math.isclose(z_back, target_z, abs_tol=0.02), f"age={age_y}, z={target_z}, back={z_back}"


def test_domain_residuals_sign():
    items = get_instrument_items("gs1", key="gsed2510")
    # Pass all language items, fail all gross_motor items at 12 months
    responses = {}
    for it in items:
        if it["domain"] == "language":
            responses[it["item"]] = 1
        elif it["domain"] in ("gross_motor", "motor"):
            responses[it["item"]] = 0
    resid = compute_domain_residuals(responses, age_years=1.0, key="gsed2510")
    assert resid["language"] is not None and resid["language"] > 0.0
    assert resid["gross_motor"] is not None and resid["gross_motor"] < 0.0

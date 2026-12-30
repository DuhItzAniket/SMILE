"""Unit tests for WHO Child Growth Standards (0-60 mo) z-score engine."""

from __future__ import annotations

import math

import pytest

from smile_core.growth import evaluate_growth


def test_who_median_newborn_boy():
    # From WHO tables: sex=1, age=0 -> length M=49.8842, weight M=3.3464, HC M=34.4618
    g = evaluate_growth(sex="M", age_days=0, weight_kg=3.3464, length_height_cm=49.8842, head_circ_cm=34.4618)
    assert g.haz is not None and math.isclose(g.haz, 0.0, abs_tol=0.01)
    assert g.waz is not None and math.isclose(g.waz, 0.0, abs_tol=0.01)
    assert g.hcz is not None and math.isclose(g.hcz, 0.0, abs_tol=0.01)
    assert g.stunting == "none"
    assert g.underweight == "none"
    assert g.biv_flags == []


def test_length_height_conversion_rule():
    # Standing height measured under 24 mo adds +0.7 cm
    g_under = evaluate_growth(sex="M", age_days=500, length_height_cm=80.0, position="H")
    assert g_under.adjusted_length_height_cm == 80.7
    assert g_under.used_table_lenhei is None  # no weight

    # Recumbent length measured at >= 731 days subtracts -0.7 cm
    g_over = evaluate_growth(sex="F", age_days=800, weight_kg=11.0, length_height_cm=86.0, position="L")
    assert g_over.adjusted_length_height_cm == 85.3
    assert g_over.used_table_lenhei == "wfh"


def test_sam_mam_and_anemia_flags():
    g_sam = evaluate_growth(sex="F", age_days=400, weight_kg=5.5, length_height_cm=75.0, muac_cm=11.0, hemoglobin_g_dl=6.5)
    assert g_sam.sam is True
    assert g_sam.wasting == "sam"
    assert g_sam.anemia == "severe"

    g_mam = evaluate_growth(sex="M", age_days=400, weight_kg=8.0, length_height_cm=75.0, muac_cm=12.0, hemoglobin_g_dl=10.2)
    assert g_mam.sam is False
    assert g_mam.mam is True
    assert g_mam.wasting == "mam"
    assert g_mam.anemia == "mild_moderate"


def test_who_adjusted_tail_and_biv():
    # Extreme weight triggers WHO adjusted tail formula (not raw Box-Cox) and BIV flag
    g_hi = evaluate_growth(sex="M", age_days=365, weight_kg=25.0, length_height_cm=75.0)
    assert g_hi.waz is not None and g_hi.waz > 5.0
    assert "WAZ" in g_hi.biv_flags

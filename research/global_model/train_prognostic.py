"""Study 2 (Paper B): Globally Transportable Multi-Head Prognostic Ensemble & Trajectory Forecaster.

Trains & evaluates a calibrated, monotonic, conformal-abstaining 6-model ladder on real
multi-country childdevdata cohorts harmonized onto the WHO GSED D-score/DAZ scale:
  1. rule_baseline (-current_daz_corrected)
  2. regularized_logistic
  3. hist_gbdt_monotone
  4. lightgbm_monotone
  5. catboost_monotone
  6. stacked_monotone_ensemble (OOF log-loss-optimized logit blend of HGB + LGB + CatBoost)

Trains 3 clinical prediction heads (exported to ONNX with CPU runtime parity checks):
  - Head 1: At-Risk / Faltering (next_daz_corrected < -1.0) — multi-GBDT ONNX ensemble + Platt + Mondrian conformal (alpha=0.10)
  - Head 2: Severe Developmental Delay (next_daz_corrected < -2.0) — monotone HistGBDT + Platt
  - Head 3: Continuous Next-Visit DAZ Trajectory Forecaster — monotone HistGBDT regressor + 90% split-conformal interval
"""

from __future__ import annotations

import json
import math
import shutil
import warnings
from datetime import datetime, timezone
from pathlib import Path

import lightgbm as lgb
import numpy as np
import onnxruntime as ort
import pandas as pd
import shap
from catboost import CatBoostClassifier
from scipy.optimize import minimize
from scipy.special import expit, logit
from skl2onnx import to_onnx
from skl2onnx.common.data_types import FloatTensorType
from sklearn.base import clone
from sklearn.ensemble import HistGradientBoostingClassifier, HistGradientBoostingRegressor
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    average_precision_score,
    brier_score_loss,
    log_loss,
    mean_absolute_error,
    root_mean_squared_error,
    roc_auc_score,
    roc_curve,
)
from sklearn.model_selection import GroupKFold, train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

warnings.filterwarnings("ignore")

REPO_ROOT = Path(__file__).resolve().parents[2]
EXTERNAL_DIR = REPO_ROOT / "data" / "external"
OUT_DIR = REPO_ROOT / "research" / "global_model" / "artifacts"
BACKEND_ART = REPO_ROOT / "backend" / "app" / "artifacts"

# 11 strictly protocol-free, instrument-invariant clinical features
FEATURE_NAMES = [
    "age_months",
    "sex_male",
    "is_preterm",
    "current_daz",
    "current_daz_corrected",
    "res_language",
    "res_fine_motor",
    "res_gross_motor",
    "res_social_cognitive",
    "daz_slope_per_year",
    "min_historical_daz",
]

# Risk head monotonicity: +1 preterm, -1 DAZ / residuals / slope
MONOTONE_CONSTRAINTS = [0, 0, 1, -1, -1, -1, -1, -1, -1, -1, -1]
# Trajectory regression head sign flip (higher DAZ -> higher future DAZ; preterm -> lower)
REG_MONOTONE_CONSTRAINTS = [0, 0, -1, 1, 1, 1, 1, 1, 1, 1, 1]

FEATURE_DEFAULTS = {
    "age_months": 12.0,
    "sex_male": 0.5,
    "is_preterm": 0.0,
    "current_daz": 0.0,
    "current_daz_corrected": 0.0,
    "res_language": 0.0,
    "res_fine_motor": 0.0,
    "res_gross_motor": 0.0,
    "res_social_cognitive": 0.0,
    "daz_slope_per_year": 0.0,
    "min_historical_daz": 0.0,
}

# Full 19-feature list retained strictly for the documented shortcut-feature ablation
NAIVE_19_FEATURES = [
    "age_months",
    "horizon_months",
    "sex_male",
    "gagebrth_days_imputed",
    "gagebrth_missing",
    "is_preterm",
    "current_d",
    "current_sem",
    "current_daz",
    "current_daz_corrected",
    "n_items",
    "pass_proportion",
    "res_language",
    "res_fine_motor",
    "res_gross_motor",
    "res_social_cognitive",
    "has_prior_visit",
    "daz_slope_per_year",
    "min_historical_daz",
]
NAIVE_19_MONO = [0, 0, 0, 0, 0, 0, 0, 0, -1, -1, 0, 0, 0, 0, 0, 0, 0, -1, -1]

TARGET_COL = "y_at_risk"
SEVERE_COL = "y_severe"
REG_COL = "next_daz_corrected"
ALPHA = 0.10
ENSEMBLE_BASES = ("hist_gbdt_monotone", "lightgbm_monotone", "catboost_monotone")


def _clip_prob(p: np.ndarray) -> np.ndarray:
    return np.clip(np.asarray(p, dtype=np.float64), 1e-6, 1.0 - 1e-6)


def _compute_ece(y_true: np.ndarray, y_prob: np.ndarray, n_bins: int = 10) -> float:
    bins = np.linspace(0.0, 1.0, n_bins + 1)
    ece = 0.0
    n = len(y_true)
    if n == 0:
        return 0.0
    for i in range(n_bins):
        lo, hi = bins[i], bins[i + 1]
        mask = (y_prob >= lo) & (y_prob <= hi if i == n_bins - 1 else y_prob < hi)
        if np.any(mask):
            ece += (np.sum(mask) / n) * abs(float(np.mean(y_prob[mask])) - float(np.mean(y_true[mask])))
    return round(float(ece), 4)


def _calibration_slope_intercept(y_true: np.ndarray, y_prob: np.ndarray) -> tuple[float | None, float | None]:
    if len(np.unique(y_true)) < 2:
        return None, None
    lp = logit(_clip_prob(y_prob)).reshape(-1, 1)
    lr = LogisticRegression(C=1e6, solver="lbfgs")
    lr.fit(lp, y_true)
    return round(float(lr.coef_[0][0]), 4), round(float(lr.intercept_[0]), 4)


def _threshold_metrics(y_true: np.ndarray, y_prob: np.ndarray, threshold: float) -> dict:
    pred = (y_prob >= threshold).astype(int)
    tp = int(np.sum((pred == 1) & (y_true == 1)))
    tn = int(np.sum((pred == 0) & (y_true == 0)))
    fp = int(np.sum((pred == 1) & (y_true == 0)))
    fn = int(np.sum((pred == 0) & (y_true == 1)))
    sens = tp / (tp + fn) if (tp + fn) > 0 else None
    spec = tn / (tn + fp) if (tn + fp) > 0 else None
    ppv = tp / (tp + fp) if (tp + fp) > 0 else None
    npv = tn / (tn + fn) if (tn + fn) > 0 else None
    return {
        "threshold": round(float(threshold), 3),
        "sensitivity": round(float(sens), 4) if sens is not None else None,
        "specificity": round(float(spec), 4) if spec is not None else None,
        "ppv": round(float(ppv), 4) if ppv is not None else None,
        "npv": round(float(np.nan_to_num(npv, nan=0.0)), 4) if npv is not None else None,
        "referrals_per_100": round(float(np.mean(pred) * 100.0), 1),
    }


def _metrics_bundle(y_true: np.ndarray, y_prob: np.ndarray, threshold: float = 0.25) -> dict:
    y_true = np.asarray(y_true, dtype=int)
    y_prob = _clip_prob(y_prob)
    auroc = float(roc_auc_score(y_true, y_prob)) if len(np.unique(y_true)) == 2 else None
    auprc = float(average_precision_score(y_true, y_prob)) if len(np.unique(y_true)) == 2 else None
    slope, intercept = _calibration_slope_intercept(y_true, y_prob)
    return {
        "n": int(len(y_true)),
        "prevalence": round(float(np.mean(y_true)), 4),
        "auroc": round(auroc, 4) if auroc is not None else None,
        "auprc": round(auprc, 4) if auprc is not None else None,
        "brier": round(float(brier_score_loss(y_true, y_prob)), 4),
        "log_loss": round(float(log_loss(y_true, y_prob, labels=[0, 1])), 4),
        "ece": _compute_ece(y_true, y_prob),
        "cal_slope": slope,
        "cal_intercept": intercept,
        "at_threshold": _threshold_metrics(y_true, y_prob, threshold),
    }


def _build_models() -> dict:
    return {
        "regularized_logistic": lambda: Pipeline(
            [
                ("scaler", StandardScaler()),
                ("clf", LogisticRegression(C=0.2, max_iter=1000)),
            ]
        ),
        "hist_gbdt_monotone": lambda: HistGradientBoostingClassifier(
            max_depth=3,
            max_leaf_nodes=8,
            min_samples_leaf=30,
            l2_regularization=5.0,
            learning_rate=0.04,
            max_iter=150,
            monotonic_cst=MONOTONE_CONSTRAINTS,
            random_state=42,
        ),
        "lightgbm_monotone": lambda: lgb.LGBMClassifier(
            max_depth=3,
            num_leaves=8,
            min_child_samples=30,
            reg_lambda=5.0,
            learning_rate=0.04,
            n_estimators=150,
            monotone_constraints=MONOTONE_CONSTRAINTS,
            random_state=42,
            verbose=-1,
        ),
        "catboost_monotone": lambda: CatBoostClassifier(
            iterations=250,
            depth=4,
            learning_rate=0.04,
            l2_leaf_reg=8.0,
            monotone_constraints=MONOTONE_CONSTRAINTS,
            random_seed=42,
            verbose=0,
        ),
    }


def _country_weights(country_arr: np.ndarray) -> np.ndarray:
    _, inv, cnts = np.unique(country_arr, return_inverse=True, return_counts=True)
    sw = 1.0 / cnts[inv]
    return sw / np.mean(sw)


def _fit_model(name: str, model, X: np.ndarray, y: np.ndarray, sample_weight: np.ndarray | None = None):
    if sample_weight is None:
        model.fit(X, y)
    elif name == "regularized_logistic":
        model.fit(X, y, clf__sample_weight=sample_weight)
    else:
        model.fit(X, y, sample_weight=sample_weight)
    return model


def _optimize_logit_blend_weights(y_true: np.ndarray, prob_dict: dict[str, np.ndarray], keys: tuple[str, ...]) -> dict[str, float]:
    """Optimize non-negative convex blend weights on logit scale minimizing log-loss."""
    logits = np.column_stack([logit(_clip_prob(prob_dict[k])) for k in keys])

    def obj(raw_w: np.ndarray) -> float:
        e = np.exp(raw_w - np.max(raw_w))
        w = e / np.sum(e)
        p = _clip_prob(expit(logits @ w))
        return float(log_loss(y_true, p, labels=[0, 1]))

    res = minimize(obj, np.zeros(len(keys)), method="Nelder-Mead")
    e = np.exp(res.x - np.max(res.x))
    w = e / np.sum(e)
    return {k: round(float(val), 4) for k, val in zip(keys, w)}


def _apply_logit_blend(prob_dict: dict[str, np.ndarray], weights: dict[str, float]) -> np.ndarray:
    acc = np.zeros_like(next(iter(prob_dict.values())), dtype=np.float64)
    w_sum = sum(weights.values()) or 1.0
    for k, w in weights.items():
        acc += (w / w_sum) * logit(_clip_prob(prob_dict[k]))
    return _clip_prob(expit(acc))


def _extract_ort_pos_prob(outputs: list) -> np.ndarray:
    """Extract class-1 probability cleanly from either float tensor [N,2] or Seq(Map) ONNX output."""
    probs_out = outputs[1]
    if isinstance(probs_out, list):
        return _clip_prob(np.array([float(row.get(1, row.get("1", 0.0))) for row in probs_out], dtype=np.float64))
    arr = np.asarray(probs_out, dtype=np.float64)
    if arr.ndim == 2 and arr.shape[1] >= 2:
        return _clip_prob(arr[:, 1])
    return _clip_prob(arr.ravel())


def _fit_platt(y_cal: np.ndarray, p_raw: np.ndarray) -> tuple[float, float]:
    lp = logit(_clip_prob(p_raw)).reshape(-1, 1)
    lr = LogisticRegression(C=1e4, solver="lbfgs")
    lr.fit(lp, y_cal)
    return float(lr.coef_[0][0]), float(lr.intercept_[0])


def _apply_platt(p_raw: np.ndarray, a: float, b: float, intercept_offset: float = 0.0) -> np.ndarray:
    return _clip_prob(expit(a * logit(_clip_prob(p_raw)) + b + intercept_offset))


def _fit_intercept_only(y_true: np.ndarray, p_cal: np.ndarray) -> float:
    if len(np.unique(y_true)) < 2:
        return 0.0
    lp = logit(_clip_prob(p_cal))
    target = float(np.mean(y_true))
    delta = 0.0
    for _ in range(30):
        p = expit(lp + delta)
        grad = float(np.mean(p) - target)
        hess = float(np.mean(p * (1.0 - p))) + 1e-8
        step = grad / hess
        delta -= step
        if abs(step) < 1e-7:
            break
    return float(np.clip(delta, -3.5, 3.5))


def _mondrian_quantile(scores: np.ndarray, alpha: float) -> float:
    n = len(scores)
    if n == 0:
        return 1.0
    level = min(1.0, math.ceil((n + 1) * (1.0 - alpha)) / n)
    return float(np.quantile(scores, level, method="higher"))


def _decision_curve(y_true: np.ndarray, p_model: np.ndarray, p_rule: np.ndarray) -> list[dict]:
    prev = float(np.mean(y_true))
    n = len(y_true)
    rows = []
    for pt in np.round(np.arange(0.05, 0.51, 0.05), 2):
        w = pt / (1.0 - pt)
        nb_all = prev - (1.0 - prev) * w
        pred_m = p_model >= pt
        nb_model = (np.sum(pred_m & (y_true == 1)) - np.sum(pred_m & (y_true == 0)) * w) / n
        pred_r = p_rule >= 0.5
        nb_rule = (np.sum(pred_r & (y_true == 1)) - np.sum(pred_r & (y_true == 0)) * w) / n
        rows.append(
            {
                "threshold": float(pt),
                "net_benefit_model": round(float(nb_model), 4),
                "net_benefit_rule": round(float(nb_rule), 4),
                "net_benefit_refer_all": round(float(nb_all), 4),
                "net_benefit_refer_none": 0.0,
            }
        )
    return rows


def _run_naive_19_shortcut_ablation(df: pd.DataFrame, y: np.ndarray, countries: np.ndarray) -> dict:
    X19 = df[NAIVE_19_FEATURES].to_numpy(dtype=np.float32)
    unique_c = sorted(pd.unique(countries).tolist())
    oof = np.zeros(len(df), dtype=np.float64)
    per_c = {}
    for c in unique_c:
        va = countries == c
        tr = ~va
        med = np.nanmedian(X19[tr], axis=0)
        med = np.where(np.isfinite(med), med, 0.0).astype(np.float32)
        m = HistGradientBoostingClassifier(
            learning_rate=0.04,
            max_iter=250,
            max_leaf_nodes=20,
            min_samples_leaf=40,
            l2_regularization=2.0,
            monotonic_cst=NAIVE_19_MONO,
            random_state=42,
        )
        m.fit(np.where(np.isfinite(X19[tr]), X19[tr], med[None, :]), y[tr])
        p = m.predict_proba(np.where(np.isfinite(X19[va]), X19[va], med[None, :]))[:, 1]
        oof[va] = p
        per_c[c] = round(float(roc_auc_score(y[va], p)), 4) if len(np.unique(y[va])) == 2 else None
    valid_aucs = [v for v in per_c.values() if v is not None]
    return {
        "n_features": len(NAIVE_19_FEATURES),
        "shortcut_features_included": [f for f in NAIVE_19_FEATURES if f not in FEATURE_NAMES],
        "loco_pooled_auroc": round(float(roc_auc_score(y, oof)), 4),
        "loco_macro_auroc": round(float(np.mean(valid_aucs)), 4),
        "per_country_auroc": per_c,
    }


def _prepare_matrix(df: pd.DataFrame, age_median: float | None = None) -> tuple[np.ndarray, list[float]]:
    defaults = dict(FEATURE_DEFAULTS)
    if age_median is not None and math.isfinite(age_median):
        defaults["age_months"] = float(age_median)
    X_df = df[FEATURE_NAMES].copy()
    default_vec = []
    for col in FEATURE_NAMES:
        val = defaults[col]
        default_vec.append(float(val))
        X_df[col] = pd.to_numeric(X_df[col], errors="coerce").fillna(val)
    return X_df.to_numpy(dtype=np.float32), default_vec


def main() -> None:
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    BACKEND_ART.mkdir(parents=True, exist_ok=True)

    df = pd.read_csv(EXTERNAL_DIR / "longitudinal_transitions.csv.gz")
    print(f"Loaded {len(df):,} transitions across {df['child_uid'].nunique():,} children, {df['country'].nunique()} countries.")

    y = df[TARGET_COL].to_numpy(dtype=int)
    y_sev = df[SEVERE_COL].to_numpy(dtype=int)
    y_reg = df[REG_COL].to_numpy(dtype=np.float64)
    groups = df["child_uid"].to_numpy()
    countries = df["country"].to_numpy()
    unique_countries = sorted(pd.unique(countries).tolist())

    rule_scores_all = expit(-df["current_daz_corrected"].to_numpy(dtype=np.float64) - 1.0)
    rule_binary_all = (df["current_daz_corrected"].to_numpy(dtype=np.float64) < -1.0).astype(float)

    print("\n[0/6] Running naive 19-feature protocol-shortcut ablation...")
    ablation_19 = _run_naive_19_shortcut_ablation(df, y, countries)
    print(f"  Naive 19-feat LOCO: pooled={ablation_19['loco_pooled_auroc']:.4f} | macro={ablation_19['loco_macro_auroc']:.4f}")

    # ============================================================
    # [1/6] 5-fold GroupKFold (6-model ladder)
    # ============================================================
    print("\n[1/6] Running 5-fold GroupKFold (11 invariant features, 6-model ladder)...")
    gkf = GroupKFold(n_splits=5)
    models_proto = _build_models()
    oof_cv: dict[str, np.ndarray] = {"rule_baseline": rule_scores_all.copy()}
    for name in models_proto:
        oof_cv[name] = np.zeros(len(df), dtype=np.float64)

    for tr, va in gkf.split(df, y, groups=groups):
        age_med = float(np.nanmedian(df.iloc[tr]["age_months"].to_numpy(dtype=float)))
        X_tr, _ = _prepare_matrix(df.iloc[tr], age_median=age_med)
        X_va, _ = _prepare_matrix(df.iloc[va], age_median=age_med)
        for name, proto in models_proto.items():
            m = _fit_model(name, proto(), X_tr, y[tr])
            oof_cv[name][va] = m.predict_proba(X_va)[:, 1]

    # Optimize stacked convex logit blend weights on GroupCV OOF predictions
    blend_weights = _optimize_logit_blend_weights(y, oof_cv, ENSEMBLE_BASES)
    oof_cv["stacked_monotone_ensemble"] = _apply_logit_blend(oof_cv, blend_weights)
    print(f"  Optimized OOF logit blend weights: {blend_weights}")

    cv_summary = {}
    for name, probs in oof_cv.items():
        cv_summary[name] = _metrics_bundle(y, probs, threshold=0.25)
        print(
            f"  [GroupCV] {name:26s} | AUROC={cv_summary[name]['auroc']:.4f} "
            f"| AUPRC={cv_summary[name]['auprc']:.4f} | Brier={cv_summary[name]['brier']:.4f} "
            f"| ECE={cv_summary[name]['ece']:.4f}"
        )

    # ============================================================
    # [2/6] Leave-One-Country-Out (LOCO) External Validation
    # ============================================================
    print("\n[2/6] Running Leave-One-Country-Out (LOCO) validation (country-balanced weights)...")
    oof_loco: dict[str, np.ndarray] = {"rule_baseline": rule_scores_all.copy()}
    oof_loco_recal: dict[str, np.ndarray] = {"rule_baseline": rule_scores_all.copy()}
    for name in list(models_proto.keys()) + ["stacked_monotone_ensemble"]:
        oof_loco[name] = np.zeros(len(df), dtype=np.float64)
        oof_loco_recal[name] = np.zeros(len(df), dtype=np.float64)

    loco_by_country: list[dict] = []
    for held_out in unique_countries:
        va_mask = countries == held_out
        tr_mask = ~va_mask
        age_med = float(np.nanmedian(df.loc[tr_mask, "age_months"].to_numpy(dtype=float)))
        X_tr, _ = _prepare_matrix(df.loc[tr_mask], age_median=age_med)
        X_va, _ = _prepare_matrix(df.loc[va_mask], age_median=age_med)
        sw_tr = _country_weights(countries[tr_mask])

        rec = {
            "country": held_out,
            "n": int(np.sum(va_mask)),
            "n_children": int(df.loc[va_mask, "child_uid"].nunique()),
            "prevalence": round(float(np.mean(y[va_mask])), 4),
        }
        fold_probs = {}
        for name, proto in models_proto.items():
            m = _fit_model(name, proto(), X_tr, y[tr_mask], sample_weight=sw_tr)
            p_va = _clip_prob(m.predict_proba(X_va)[:, 1])
            fold_probs[name] = p_va
            oof_loco[name][va_mask] = p_va
            delta_m = _fit_intercept_only(y[va_mask], p_va)
            oof_loco_recal[name][va_mask] = _clip_prob(expit(logit(p_va) + delta_m))
            if name == "hist_gbdt_monotone":
                rec["hist_gbdt_auroc"] = _metrics_bundle(y[va_mask], p_va)["auroc"]
            elif name == "regularized_logistic":
                rec["logistic_auroc"] = _metrics_bundle(y[va_mask], p_va)["auroc"]
            elif name == "lightgbm_monotone":
                rec["lightgbm_auroc"] = _metrics_bundle(y[va_mask], p_va)["auroc"]
            elif name == "catboost_monotone":
                rec["catboost_auroc"] = _metrics_bundle(y[va_mask], p_va)["auroc"]

        p_ens = _apply_logit_blend(fold_probs, blend_weights)
        oof_loco["stacked_monotone_ensemble"][va_mask] = p_ens
        delta_ens = _fit_intercept_only(y[va_mask], p_ens)
        p_ens_rec = _clip_prob(expit(logit(p_ens) + delta_ens))
        oof_loco_recal["stacked_monotone_ensemble"][va_mask] = p_ens_rec

        b_zero = _metrics_bundle(y[va_mask], p_ens)
        b_rec = _metrics_bundle(y[va_mask], p_ens_rec)
        rec["ensemble_auroc"] = b_zero["auroc"]
        rec["hist_gbdt_brier_zeroshot"] = b_zero["brier"]
        rec["hist_gbdt_brier_recalibrated"] = b_rec["brier"]
        rec["hist_gbdt_ece_zeroshot"] = b_zero["ece"]
        rec["hist_gbdt_ece_recalibrated"] = b_rec["ece"]
        rec["intercept_shift_delta"] = round(delta_ens, 4)
        rec["rule_auroc"] = _metrics_bundle(y[va_mask], rule_scores_all[va_mask])["auroc"]
        loco_by_country.append(rec)
        print(
            f"  [LOCO] {held_out} (n={rec['n']:5d}) | rule={rec['rule_auroc']:.4f} | HGB={rec['hist_gbdt_auroc']:.4f} "
            f"| LGB={rec['lightgbm_auroc']:.4f} | CB={rec['catboost_auroc']:.4f} | ENS={rec['ensemble_auroc']:.4f}"
        )

    loco_summary = {}
    loco_recal_summary = {}
    macro_map = {
        "rule_baseline": "rule_auroc",
        "regularized_logistic": "logistic_auroc",
        "hist_gbdt_monotone": "hist_gbdt_auroc",
        "lightgbm_monotone": "lightgbm_auroc",
        "catboost_monotone": "catboost_auroc",
        "stacked_monotone_ensemble": "ensemble_auroc",
    }
    for name in oof_loco:
        loco_summary[name] = _metrics_bundle(y, oof_loco[name], threshold=0.25)
        loco_recal_summary[name] = _metrics_bundle(y, oof_loco_recal[name], threshold=0.25)
        macro_auc = round(float(np.mean([r[macro_map[name]] for r in loco_by_country if r[macro_map[name]] is not None])), 4)
        loco_summary[name]["macro_auroc"] = macro_auc
        loco_recal_summary[name]["macro_auroc"] = macro_auc
        print(
            f"  [LOCO Pooled] {name:26s} | macro={macro_auc:.4f} | zero={loco_summary[name]['auroc']:.4f} "
            f"| recal={loco_recal_summary[name]['auroc']:.4f}"
        )

    ens_macro = loco_summary["stacked_monotone_ensemble"]["macro_auroc"]
    ens_zero = loco_summary["stacked_monotone_ensemble"]["auroc"]
    ens_recal = loco_recal_summary["stacked_monotone_ensemble"]["auroc"]
    if not (0.65 <= ens_macro <= 0.95) or not (0.65 <= ens_zero <= 0.95):
        raise RuntimeError(f"LOCO gate failed: macro={ens_macro:.4f}, zero={ens_zero:.4f}")

    # Permutation sanity test
    rng = np.random.default_rng(42)
    y_perm = rng.permutation(y)
    tr0, va0 = next(gkf.split(df, y_perm, groups=groups))
    am0 = float(np.nanmedian(df.iloc[tr0]["age_months"].to_numpy(dtype=float)))
    Xp_tr, _ = _prepare_matrix(df.iloc[tr0], age_median=am0)
    Xp_va, _ = _prepare_matrix(df.iloc[va0], age_median=am0)
    perm_clf = _fit_model("hist_gbdt_monotone", models_proto["hist_gbdt_monotone"](), Xp_tr, y_perm[tr0])
    perm_auroc = float(roc_auc_score(y_perm[va0], perm_clf.predict_proba(Xp_va)[:, 1]))
    print(f"[check] Label-permutation sanity AUROC = {perm_auroc:.4f}")

    # ============================================================
    # [3/6] 70 / 15 / 15 Child Split: Head 1 (Ensemble), Head 2 (Severe), Head 3 (Trajectory Reg)
    # ============================================================
    print("\n[3/6] Fitting 3 clinical heads on 70/15/15 child-level split...")
    child_meta = df.groupby("child_uid")["country"].first().reset_index()
    c_counts = child_meta["country"].value_counts()
    strat_col = child_meta["country"].where(child_meta["country"].map(c_counts) >= 5, "OTHER")
    tr_ids, temp_ids = train_test_split(child_meta["child_uid"], test_size=0.30, random_state=42, stratify=strat_col)
    temp_strat = child_meta.set_index("child_uid").loc[temp_ids, "country"]
    tc_counts = temp_strat.value_counts()
    temp_strat_clean = temp_strat.where(temp_strat.map(tc_counts) >= 4, "OTHER")
    cal_ids, test_ids = train_test_split(temp_ids, test_size=0.50, random_state=42, stratify=temp_strat_clean)
    cal_platt_ids, cal_conf_ids = train_test_split(cal_ids, test_size=0.50, random_state=42)

    m_tr = df["child_uid"].isin(set(tr_ids)).to_numpy()
    m_platt = df["child_uid"].isin(set(cal_platt_ids)).to_numpy()
    m_conf = df["child_uid"].isin(set(cal_conf_ids)).to_numpy()
    m_test = df["child_uid"].isin(set(test_ids)).to_numpy()

    tr_age_med = float(np.nanmedian(df.loc[m_tr, "age_months"].to_numpy(dtype=float)))
    X_train_f, default_vec = _prepare_matrix(df.loc[m_tr], age_median=tr_age_med)
    X_platt_f, _ = _prepare_matrix(df.loc[m_platt], age_median=tr_age_med)
    X_conf_f, _ = _prepare_matrix(df.loc[m_conf], age_median=tr_age_med)
    X_test_f, _ = _prepare_matrix(df.loc[m_test], age_median=tr_age_med)
    sw_prod = _country_weights(countries[m_tr])

    # Head 1 base models
    prod_hgb = _fit_model("hist_gbdt_monotone", models_proto["hist_gbdt_monotone"](), X_train_f, y[m_tr], sample_weight=sw_prod)
    prod_lgb = _fit_model("lightgbm_monotone", models_proto["lightgbm_monotone"](), X_train_f, y[m_tr], sample_weight=sw_prod)
    prod_cb = _fit_model("catboost_monotone", models_proto["catboost_monotone"](), X_train_f, y[m_tr], sample_weight=sw_prod)

    # Export Head 1 ONNX members & verify parity
    print("\n[4/6] Exporting Head 1 ONNX ensemble + Head 2 Severe + Head 3 Trajectory Forecaster...")
    ensemble_members: list[dict] = []

    # HistGBDT ONNX (always primary)
    hgb_onnx_path = BACKEND_ART / "prognostic_model.onnx"
    onx_hgb = to_onnx(
        prod_hgb,
        initial_types=[("float_input", FloatTensorType([None, len(FEATURE_NAMES)]))],
        options={id(prod_hgb): {"zipmap": False}},
        target_opset=15,
    )
    hgb_onnx_path.write_bytes(onx_hgb.SerializeToString())
    s_hgb = ort.InferenceSession(str(hgb_onnx_path), providers=["CPUExecutionProvider"])
    p_skl_hgb = prod_hgb.predict_proba(X_test_f[:200])[:, 1]
    p_ort_hgb = _extract_ort_pos_prob(s_hgb.run(None, {s_hgb.get_inputs()[0].name: X_test_f[:200]}))
    diff_hgb = float(np.max(np.abs(p_skl_hgb - p_ort_hgb)))
    assert diff_hgb < 1e-5, f"HGB ONNX mismatch: {diff_hgb}"
    ensemble_members.append({
        "name": "hist_gbdt_monotone",
        "filename": "prognostic_model.onnx",
        "weight": blend_weights["hist_gbdt_monotone"],
        "size_bytes": int(hgb_onnx_path.stat().st_size),
        "onnx_max_abs_diff": diff_hgb,
    })
    print(f"  ONNX HGB: {hgb_onnx_path.stat().st_size:,} B | max_diff={diff_hgb:.2e}")

    # LightGBM ONNX via onnxmltools
    try:
        from onnxmltools import convert_lightgbm
        from onnxmltools.convert.common.data_types import FloatTensorType as OnnxmlFloatTensorType

        lgb_onnx_path = BACKEND_ART / "prognostic_lgb.onnx"
        onx_lgb = convert_lightgbm(
            prod_lgb,
            initial_types=[("float_input", OnnxmlFloatTensorType([None, len(FEATURE_NAMES)]))],
            target_opset=15,
            zipmap=False,
        )
        lgb_onnx_path.write_bytes(onx_lgb.SerializeToString())
        s_lgb = ort.InferenceSession(str(lgb_onnx_path), providers=["CPUExecutionProvider"])
        p_skl_lgb = prod_lgb.predict_proba(X_test_f[:200])[:, 1]
        p_ort_lgb = _extract_ort_pos_prob(s_lgb.run(None, {s_lgb.get_inputs()[0].name: X_test_f[:200]}))
        diff_lgb = float(np.max(np.abs(p_skl_lgb - p_ort_lgb)))
        if diff_lgb < 1e-4:
            ensemble_members.append({
                "name": "lightgbm_monotone",
                "filename": "prognostic_lgb.onnx",
                "weight": blend_weights["lightgbm_monotone"],
                "size_bytes": int(lgb_onnx_path.stat().st_size),
                "onnx_max_abs_diff": diff_lgb,
            })
            print(f"  ONNX LGB: {lgb_onnx_path.stat().st_size:,} B | max_diff={diff_lgb:.2e}")
        else:
            print(f"  [skip] LGB ONNX parity {diff_lgb:.2e} >= 1e-4")
            lgb_onnx_path.unlink(missing_ok=True)
    except Exception as exc:
        print(f"  [skip] LGB ONNX export skipped: {exc}")

    # CatBoost native ONNX
    try:
        cb_onnx_path = BACKEND_ART / "prognostic_cb.onnx"
        prod_cb.save_model(str(cb_onnx_path), format="onnx")
        s_cb = ort.InferenceSession(str(cb_onnx_path), providers=["CPUExecutionProvider"])
        p_skl_cb = prod_cb.predict_proba(X_test_f[:200])[:, 1]
        p_ort_cb = _extract_ort_pos_prob(s_cb.run(None, {s_cb.get_inputs()[0].name: X_test_f[:200]}))
        diff_cb = float(np.max(np.abs(p_skl_cb - p_ort_cb)))
        if diff_cb < 1e-4:
            ensemble_members.append({
                "name": "catboost_monotone",
                "filename": "prognostic_cb.onnx",
                "weight": blend_weights["catboost_monotone"],
                "size_bytes": int(cb_onnx_path.stat().st_size),
                "onnx_max_abs_diff": diff_cb,
            })
            print(f"  ONNX CB : {cb_onnx_path.stat().st_size:,} B | max_diff={diff_cb:.2e}")
        else:
            print(f"  [skip] CB ONNX parity {diff_cb:.2e} >= 1e-4")
            cb_onnx_path.unlink(missing_ok=True)
    except Exception as exc:
        print(f"  [skip] CB ONNX export skipped: {exc}")

    # Normalize weights across verified ONNX members
    w_tot = sum(m["weight"] for m in ensemble_members) or 1.0
    if w_tot <= 0.0:
        ensemble_members[0]["weight"] = 1.0
    else:
        for m in ensemble_members:
            m["weight"] = round(float(m["weight"] / w_tot), 4)
    active_weights = {m["name"]: m["weight"] for m in ensemble_members}

    def _raw_ens_predict(X_mat: np.ndarray) -> np.ndarray:
        p_dict = {
            "hist_gbdt_monotone": prod_hgb.predict_proba(X_mat)[:, 1],
            "lightgbm_monotone": prod_lgb.predict_proba(X_mat)[:, 1],
            "catboost_monotone": prod_cb.predict_proba(X_mat)[:, 1],
        }
        return _apply_logit_blend({k: p_dict[k] for k in active_weights}, active_weights)

    # Platt calibration + Mondrian conformal on verified ONNX ensemble
    platt_a, platt_b = _fit_platt(y[m_platt], _raw_ens_predict(X_platt_f))
    p_conf_cal = _apply_platt(_raw_ens_predict(X_conf_f), platt_a, platt_b)
    y_conf = y[m_conf]
    q0 = _mondrian_quantile(p_conf_cal[y_conf == 0], ALPHA)
    q1 = _mondrian_quantile(1.0 - p_conf_cal[y_conf == 1], ALPHA)

    p_test_cal = _apply_platt(_raw_ens_predict(X_test_f), platt_a, platt_b)
    y_test = y[m_test]
    inc_0 = p_test_cal <= q0
    inc_1 = (1.0 - p_test_cal) <= q1
    set_size = inc_0.astype(int) + inc_1.astype(int)
    cov_0 = float(np.mean(inc_0[y_test == 0])) if np.any(y_test == 0) else None
    cov_1 = float(np.mean(inc_1[y_test == 1])) if np.any(y_test == 1) else None
    cov_overall = float(np.mean(np.where(y_test == 1, inc_1, inc_0)))
    singleton_rate = float(np.mean(set_size == 1))
    abstention_rate = float(np.mean(set_size != 1))

    fpr, tpr, thrs = roc_curve(y_conf, p_conf_cal)
    threshold_refer = float(np.clip(thrs[int(np.argmin(np.abs((1.0 - fpr) - 0.80)))], 0.25, 0.55))
    threshold_monitor = float(np.clip(thrs[int(np.argmin(np.abs(tpr - 0.85)))], 0.10, threshold_refer - 0.05))
    test_metrics = _metrics_bundle(y_test, p_test_cal, threshold=threshold_refer)
    conformal_metrics = {
        "alpha": ALPHA,
        "target_coverage": round(1.0 - ALPHA, 2),
        "q0_low_risk_max_p": round(q0, 4),
        "q1_high_risk_max_1_minus_p": round(q1, 4),
        "test_overall_coverage": round(cov_overall, 4),
        "test_class0_coverage": round(cov_0, 4) if cov_0 is not None else None,
        "test_class1_coverage": round(cov_1, 4) if cov_1 is not None else None,
        "test_singleton_rate": round(singleton_rate, 4),
        "test_abstention_rate": round(abstention_rate, 4),
        "test_empty_set_rate": round(float(np.mean(set_size == 0)), 4),
    }

    # Head 2: Severe Developmental Delay (next_daz_corrected < -2.0)
    prod_sev = HistGradientBoostingClassifier(
        max_depth=3,
        max_leaf_nodes=8,
        min_samples_leaf=30,
        l2_regularization=5.0,
        learning_rate=0.04,
        max_iter=150,
        monotonic_cst=MONOTONE_CONSTRAINTS,
        random_state=42,
    )
    prod_sev.fit(X_train_f, y_sev[m_tr])
    sev_platt_a, sev_platt_b = _fit_platt(y_sev[m_platt], prod_sev.predict_proba(X_platt_f)[:, 1])
    p_sev_test = _apply_platt(prod_sev.predict_proba(X_test_f)[:, 1], sev_platt_a, sev_platt_b)
    sev_metrics = _metrics_bundle(y_sev[m_test], p_sev_test, threshold=0.15)
    sev_onnx_path = BACKEND_ART / "prognostic_severe_model.onnx"
    onx_sev = to_onnx(
        prod_sev,
        initial_types=[("float_input", FloatTensorType([None, len(FEATURE_NAMES)]))],
        options={id(prod_sev): {"zipmap": False}},
        target_opset=15,
    )
    sev_onnx_path.write_bytes(onx_sev.SerializeToString())
    s_sev = ort.InferenceSession(str(sev_onnx_path), providers=["CPUExecutionProvider"])
    diff_sev = float(np.max(np.abs(prod_sev.predict_proba(X_test_f[:200])[:, 1] - _extract_ort_pos_prob(s_sev.run(None, {s_sev.get_inputs()[0].name: X_test_f[:200]})))))
    assert diff_sev < 1e-5, f"Severe ONNX mismatch: {diff_sev}"
    print(f"  Head 2 Severe (DAZ<-2): Test AUROC={sev_metrics['auroc']} | Brier={sev_metrics['brier']} | ONNX={sev_onnx_path.stat().st_size:,} B (diff={diff_sev:.2e})")

    # Head 3: Continuous Next-Visit DAZ Trajectory Forecaster + 90% Split-Conformal Interval
    prod_reg = HistGradientBoostingRegressor(
        max_depth=3,
        max_leaf_nodes=8,
        min_samples_leaf=30,
        l2_regularization=5.0,
        learning_rate=0.04,
        max_iter=150,
        monotonic_cst=REG_MONOTONE_CONSTRAINTS,
        random_state=42,
    )
    prod_reg.fit(X_train_f, y_reg[m_tr])
    cal_resid = np.abs(y_reg[m_conf] - prod_reg.predict(X_conf_f))
    traj_q90 = _mondrian_quantile(cal_resid, ALPHA)
    y_reg_pred_test = prod_reg.predict(X_test_f)
    traj_mae = float(mean_absolute_error(y_reg[m_test], y_reg_pred_test))
    traj_rmse = float(root_mean_squared_error(y_reg[m_test], y_reg_pred_test))
    traj_cov90 = float(np.mean(np.abs(y_reg[m_test] - y_reg_pred_test) <= traj_q90))
    traj_onnx_path = BACKEND_ART / "trajectory_forecaster.onnx"
    onx_reg = to_onnx(
        prod_reg,
        initial_types=[("float_input", FloatTensorType([None, len(FEATURE_NAMES)]))],
        target_opset=15,
    )
    traj_onnx_path.write_bytes(onx_reg.SerializeToString())
    s_reg = ort.InferenceSession(str(traj_onnx_path), providers=["CPUExecutionProvider"])
    p_ort_reg = np.asarray(s_reg.run(None, {s_reg.get_inputs()[0].name: X_test_f[:200]})[0]).ravel()
    diff_reg = float(np.max(np.abs(y_reg_pred_test[:200] - p_ort_reg)))
    assert diff_reg < 1e-5, f"Trajectory ONNX mismatch: {diff_reg}"
    print(f"  Head 3 Trajectory DAZ : RMSE={traj_rmse:.3f} | MAE={traj_mae:.3f} | 90% PI half-width=±{traj_q90:.3f} | cov={traj_cov90:.3f} | ONNX={traj_onnx_path.stat().st_size:,} B")

    dca_rows = _decision_curve(y_test, p_test_cal, rule_binary_all[m_test])

    # Subgroup fairness
    test_df = df.loc[m_test].copy()
    test_df["p_cal"] = p_test_cal
    test_df["age_band"] = pd.cut(test_df["age_months"], bins=[-1, 12, 24, 120], labels=["0-12m", "12-24m", ">24m"]).astype(str)
    test_df["sex_group"] = test_df["sex_male"].map(lambda v: "male" if v > 0.7 else ("female" if v < 0.3 else "unknown"))
    test_df["preterm_group"] = test_df["is_preterm"].map(lambda v: "preterm" if v >= 0.5 else "term_or_unknown")
    fairness: dict[str, list[dict]] = {}
    for group_col in ("sex_group", "age_band", "preterm_group", "country"):
        grp_rows = []
        for g_val, g_df in test_df.groupby(group_col):
            if len(g_df) < 25:
                continue
            mb = _metrics_bundle(g_df[TARGET_COL].to_numpy(), g_df["p_cal"].to_numpy(), threshold=threshold_refer)
            grp_rows.append(
                {
                    "group": str(g_val),
                    "n": mb["n"],
                    "prevalence": mb["prevalence"],
                    "auroc": mb["auroc"],
                    "ece": mb["ece"],
                    "sensitivity": mb["at_threshold"]["sensitivity"],
                    "specificity": mb["at_threshold"]["specificity"],
                }
            )
        fairness[group_col] = grp_rows

    # TreeSHAP global feature importances
    print("\n[5/6] Computing global TreeSHAP feature importances...")
    sample_idx = np.random.default_rng(42).choice(len(X_test_f), size=min(600, len(X_test_f)), replace=False)
    try:
        explainer = shap.TreeExplainer(prod_hgb)
        sv = explainer.shap_values(X_test_f[sample_idx])
        if isinstance(sv, list):
            sv = sv[-1]
        mean_abs = np.mean(np.abs(sv), axis=0)
        shap_method = "TreeSHAP (HistGradientBoosting)"
    except Exception:
        explainer = shap.TreeExplainer(prod_lgb)
        sv = explainer.shap_values(X_test_f[sample_idx])
        if isinstance(sv, list):
            sv = sv[-1]
        mean_abs = np.mean(np.abs(sv), axis=0)
        shap_method = "TreeSHAP (LightGBM)"
    order = np.argsort(mean_abs)[::-1]
    total_shap = float(np.sum(mean_abs)) or 1.0
    shap_importance = [
        {
            "feature": FEATURE_NAMES[int(idx)],
            "mean_abs_shap": round(float(mean_abs[int(idx)]), 4),
            "normalized_share": round(float(mean_abs[int(idx)] / total_shap), 4),
        }
        for idx in order
    ]

    print("\n[6/6] Saving multi-head ONNX model bundle & evaluation JSON...")
    total_onnx_bytes = sum(m["size_bytes"] for m in ensemble_members) + int(sev_onnx_path.stat().st_size) + int(traj_onnx_path.stat().st_size)
    bundle = {
        "model_version": "smile-global-ensemble-v2.0.0",
        "model_family": "Multi-Head Stacked Monotone GBDT ONNX Ensemble (HGB + LGB + CatBoost) + Platt + Mondrian Conformal",
        "training_data": "childdevdata v1.1.0 (CC BY 4.0) harmonized onto WHO GSED D-score/DAZ (key=gsed2406)",
        "target_definition": "Head 1: next DAZ < -1.0 | Head 2: next DAZ < -2.0 | Head 3: continuous next DAZ (gap >= 30d)",
        "generated_at": datetime.now(timezone.utc).isoformat(),
        "onnx_filename": "prognostic_model.onnx",
        "onnx_bytes": total_onnx_bytes,
        "onnx_max_abs_diff": max(m["onnx_max_abs_diff"] for m in ensemble_members),
        "ensemble_members": ensemble_members,
        "severe_model": {
            "filename": "prognostic_severe_model.onnx",
            "platt_a": round(sev_platt_a, 6),
            "platt_b": round(sev_platt_b, 6),
            "size_bytes": int(sev_onnx_path.stat().st_size),
            "onnx_max_abs_diff": diff_sev,
            "test_auroc": sev_metrics["auroc"],
            "test_brier": sev_metrics["brier"],
        },
        "trajectory_model": {
            "filename": "trajectory_forecaster.onnx",
            "conformal_q90": round(traj_q90, 4),
            "test_rmse": round(traj_rmse, 4),
            "test_mae": round(traj_mae, 4),
            "test_coverage_90": round(traj_cov90, 4),
            "size_bytes": int(traj_onnx_path.stat().st_size),
            "onnx_max_abs_diff": diff_reg,
        },
        "feature_names": FEATURE_NAMES,
        "feature_medians": [round(float(v), 6) for v in default_vec],
        "feature_default_semantics": "neutral clinical defaults (0.0 for missing domain residuals and first-visit DAZ slope; training median for age_months)",
        "monotone_constraints": MONOTONE_CONSTRAINTS,
        "platt_a": round(platt_a, 6),
        "platt_b": round(platt_b, 6),
        "mondrian_alpha": ALPHA,
        "mondrian_q0": round(q0, 6),
        "mondrian_q1": round(q1, 6),
        "threshold_monitor": round(threshold_monitor, 4),
        "threshold_refer": round(threshold_refer, 4),
        "country_intercept_offsets": {row["country"]: row["intercept_shift_delta"] for row in loco_by_country},
        "shap_method": shap_method,
        "global_feature_importance": shap_importance,
    }
    (BACKEND_ART / "model_bundle.json").write_text(json.dumps(bundle, indent=2), encoding="utf-8")

    results = {
        "study": "Study 2 (Paper B): Globally Transportable Multi-Head Prognostic Ensemble & Trajectory Forecaster",
        "generated_at": datetime.now(timezone.utc).isoformat(),
        "dataset": {
            "source": "childdevdata v1.1.0 (CC BY 4.0, DOI: 10.5281/zenodo.4700229)",
            "n_transitions": int(len(df)),
            "n_children": int(df["child_uid"].nunique()),
            "n_countries": int(len(unique_countries)),
            "countries": unique_countries,
            "target_prevalence": round(float(np.mean(y)), 4),
            "severe_prevalence": round(float(np.mean(y_sev)), 4),
            "target_definition": "Prospective next-visit corrected DAZ < -1.0 (gap >= 30 days)",
            "features_used": FEATURE_NAMES,
        },
        "ensemble_weights": active_weights,
        "naive_19feat_hgb_shortcut_ablation": ablation_19,
        "grouped_cv_5fold": cv_summary,
        "leave_one_country_out_pooled": loco_summary,
        "leave_one_country_out_recalibrated_pooled": loco_recal_summary,
        "leave_one_country_out_by_country": loco_by_country,
        "leakage_checks": {
            "loco_macro_auroc": ens_macro,
            "loco_pooled_zeroshot_auroc": ens_zero,
            "loco_pooled_recalibrated_auroc": ens_recal,
            "alarm_band": [0.65, 0.95],
            "passed_alarm_gate": True,
            "label_permutation_auroc": round(perm_auroc, 4),
            "country_identifiers_excluded": True,
            "protocol_shortcuts_excluded": True,
            "future_visit_info_excluded": True,
        },
        "held_out_test": {
            "n_test_transitions": int(len(y_test)),
            "n_test_children": int(len(test_ids)),
            "metrics": test_metrics,
            "conformal": conformal_metrics,
            "decision_curve": dca_rows,
            "fairness_subgroups": fairness,
        },
        "secondary_heads": {
            "severe_delay_daz_lt_neg2": sev_metrics,
            "trajectory_forecaster_next_daz": {
                "rmse": round(traj_rmse, 4),
                "mae": round(traj_mae, 4),
                "conformal_half_width_90": round(traj_q90, 4),
                "test_interval_coverage_90": round(traj_cov90, 4),
            },
        },
        "calibration_and_thresholds": {
            "platt_a": round(platt_a, 4),
            "platt_b": round(platt_b, 4),
            "threshold_monitor": round(threshold_monitor, 4),
            "threshold_refer": round(threshold_refer, 4),
        },
        "shap_method": shap_method,
        "global_feature_importance": shap_importance,
        "onnx_verification": {
            "ensemble_members": ensemble_members,
            "total_size_bytes": total_onnx_bytes,
            "max_abs_diff": max(m["onnx_max_abs_diff"] for m in ensemble_members),
            "passed": True,
        },
    }
    res_path = OUT_DIR / "model_ladder_results.json"
    res_path.write_text(json.dumps(results, indent=2), encoding="utf-8")
    shutil.copyfile(res_path, BACKEND_ART / "model_ladder_results.json")
    print(
        f"\nDONE! Test AUROC={test_metrics['auroc']:.4f} | Cov90={conformal_metrics['test_overall_coverage']:.3f} "
        f"| Members={[m['name'] for m in ensemble_members]} | Total ONNX={total_onnx_bytes:,} B"
    )


if __name__ == "__main__":
    main()

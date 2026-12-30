"""ONNX Runtime predictor with Platt calibration, Mondrian conformal abstention, and feature explanations."""

from __future__ import annotations

import json
import math
from functools import lru_cache
from pathlib import Path

import numpy as np
import onnxruntime as ort
from scipy.special import expit, logit

from app.config import get_settings

FEATURE_HUMAN_LABELS = {
    "age_months": "Child age",
    "horizon_months": "Expected follow-up interval",
    "sex_male": "Sex covariate",
    "gagebrth_days_imputed": "Gestational age at birth",
    "gagebrth_missing": "Missing birth gestational age",
    "is_preterm": "Preterm birth (<37 weeks)",
    "current_d": "Current D-score",
    "current_sem": "Measurement uncertainty (SEM)",
    "current_daz": "Current chronological DAZ",
    "current_daz_corrected": "Current preterm-corrected DAZ",
    "n_items": "Number of calibrated items answered",
    "pass_proportion": "Proportion of milestones passed",
    "res_language": "Language domain residual vs age norm",
    "res_fine_motor": "Fine motor residual vs age norm",
    "res_gross_motor": "Gross motor residual vs age norm",
    "res_social_cognitive": "Social-cognitive residual vs age norm",
    "has_prior_visit": "Prior longitudinal visit available",
    "daz_slope_per_year": "Developmental trajectory slope (DAZ/yr)",
    "min_historical_daz": "Lowest prior DAZ recorded",
}


class OnnxPrognosticPredictor:
    def __init__(self, artifacts_dir: Path):
        bundle_path = artifacts_dir / "model_bundle.json"
        if not bundle_path.exists():
            raise FileNotFoundError(f"Model bundle not found: {bundle_path}")
        self.bundle: dict = json.loads(bundle_path.read_text(encoding="utf-8"))
        onnx_path = artifacts_dir / str(self.bundle["onnx_filename"])
        self.session = ort.InferenceSession(str(onnx_path), providers=["CPUExecutionProvider"])
        self.input_name = self.session.get_inputs()[0].name
        self.feature_names: list[str] = list(self.bundle["feature_names"])
        self.medians = np.asarray(self.bundle["feature_medians"], dtype=np.float32)
        self.platt_a = float(self.bundle["platt_a"])
        self.platt_b = float(self.bundle["platt_b"])
        self.q0 = float(self.bundle["mondrian_q0"])
        self.q1 = float(self.bundle["mondrian_q1"])
        self.alpha = float(self.bundle.get("mondrian_alpha", 0.10))
        self.threshold_monitor = float(self.bundle["threshold_monitor"])
        self.threshold_refer = float(self.bundle["threshold_refer"])
        self.model_version = str(self.bundle["model_version"])
        self.country_offsets: dict[str, float] = {
            str(k): float(v) for k, v in (self.bundle.get("country_intercept_offsets") or {}).items()
        }

    def _raw_predict(self, x_mat: np.ndarray) -> np.ndarray:
        outputs = self.session.run(None, {self.input_name: x_mat.astype(np.float32)})
        probs = np.asarray(outputs[1], dtype=np.float64)
        return np.clip(probs[:, 1], 1e-6, 1.0 - 1e-6)

    def _calibrate(self, p_raw: np.ndarray, country_code: str | None = None, apply_country_recal: bool = False) -> np.ndarray:
        offset = self.country_offsets.get(str(country_code).upper(), 0.0) if (apply_country_recal and country_code) else 0.0
        return np.clip(expit(self.platt_a * logit(p_raw) + self.platt_b + offset), 1e-6, 1.0 - 1e-6)

    def predict(
        self,
        features: dict[str, float | None],
        country_code: str | None = None,
        apply_country_recal: bool = False,
        top_k: int = 5,
    ) -> dict:
        row = self.medians.copy()
        present_mask = np.zeros(len(self.feature_names), dtype=bool)
        for i, name in enumerate(self.feature_names):
            val = features.get(name)
            if val is not None and math.isfinite(float(val)):
                row[i] = float(val)
                present_mask[i] = True

        x = row.reshape(1, -1)
        p_raw = float(self._raw_predict(x)[0])
        p_cal = float(self._calibrate(np.array([p_raw]), country_code, apply_country_recal)[0])

        # Mondrian class-conditional conformal set at significance alpha
        include_low = p_cal <= self.q0
        include_high = (1.0 - p_cal) <= self.q1
        conformal_set: list[str] = []
        if include_low:
            conformal_set.append("low")
        if include_high:
            conformal_set.append("high")
        abstained = len(conformal_set) != 1

        # Interventional median-baseline explanations (finite differences in calibrated probability)
        perturbed = np.repeat(x, len(self.feature_names), axis=0)
        for i in range(len(self.feature_names)):
            perturbed[i, i] = self.medians[i]
        p_pert_raw = self._raw_predict(perturbed)
        p_pert_cal = self._calibrate(p_pert_raw, country_code, apply_country_recal)

        contribs = []
        for i, name in enumerate(self.feature_names):
            if not present_mask[i]:
                continue
            delta = p_cal - float(p_pert_cal[i])
            if abs(delta) < 1e-4:
                continue
            direction = "increases_risk" if delta > 0 else "decreases_risk"
            contribs.append(
                {
                    "feature": name,
                    "label": FEATURE_HUMAN_LABELS.get(name, name),
                    "value": round(float(row[i]), 3),
                    "baseline_median": round(float(self.medians[i]), 3),
                    "delta_probability": round(float(delta), 4),
                    "direction": direction,
                }
            )
        contribs.sort(key=lambda c: abs(c["delta_probability"]), reverse=True)

        return {
            "model_version": self.model_version,
            "raw_probability": round(p_raw, 4),
            "calibrated_probability": round(p_cal, 4),
            "conformal_alpha": self.alpha,
            "conformal_set": conformal_set,
            "conformal_abstained": abstained,
            "threshold_monitor": self.threshold_monitor,
            "threshold_refer": self.threshold_refer,
            "country_recalibrated": bool(apply_country_recal and country_code and str(country_code).upper() in self.country_offsets),
            "explanations": contribs[:top_k],
        }


@lru_cache(maxsize=1)
def get_predictor() -> OnnxPrognosticPredictor | None:
    settings = get_settings()
    art_dir = Path(settings.artifacts_dir)
    if not (art_dir / "model_bundle.json").exists() or not (art_dir / "prognostic_model.onnx").exists():
        return None
    return OnnxPrognosticPredictor(art_dir)

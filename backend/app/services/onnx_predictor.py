"""Multi-Head ONNX Runtime Predictor (Stacked Monotone GBDT Ensemble + Severe Delay + Trajectory Forecast).

Zero runtime dependency on CatBoost or LightGBM — runs all verified ensemble members purely via onnxruntime CPU.
"""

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
    "sex_male": "Sex covariate",
    "is_preterm": "Preterm birth (<37 weeks)",
    "current_daz": "Current chronological DAZ",
    "current_daz_corrected": "Current preterm-corrected DAZ",
    "res_language": "Language domain residual vs age norm",
    "res_fine_motor": "Fine motor residual vs age norm",
    "res_gross_motor": "Gross motor residual vs age norm",
    "res_social_cognitive": "Social-cognitive residual vs age norm",
    "daz_slope_per_year": "Developmental trajectory slope (DAZ/yr)",
    "min_historical_daz": "Lowest prior DAZ recorded",
}


def _extract_pos_probs(outputs: list) -> np.ndarray:
    probs_out = outputs[1] if len(outputs) >= 2 else outputs[0]
    if isinstance(probs_out, list):
        return np.clip(
            np.array([float(row.get(1, row.get("1", 0.0))) for row in probs_out], dtype=np.float64),
            1e-6,
            1.0 - 1e-6,
        )
    arr = np.asarray(probs_out, dtype=np.float64)
    if arr.ndim == 2 and arr.shape[1] >= 2:
        return np.clip(arr[:, 1], 1e-6, 1.0 - 1e-6)
    return np.clip(arr.ravel(), 1e-6, 1.0 - 1e-6)


class OnnxPrognosticPredictor:
    def __init__(self, artifacts_dir: Path):
        bundle_path = artifacts_dir / "model_bundle.json"
        if not bundle_path.exists():
            raise FileNotFoundError(f"Model bundle not found: {bundle_path}")
        self.bundle: dict = json.loads(bundle_path.read_text(encoding="utf-8"))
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

        # Load verified ensemble members for Head 1 (at-risk / faltering)
        self.members: list[tuple[str, float, ort.InferenceSession, str, str]] = []
        raw_members = self.bundle.get("ensemble_members") or [
            {"name": "primary", "filename": str(self.bundle["onnx_filename"]), "weight": 1.0}
        ]
        for m in raw_members:
            w = float(m.get("weight", 0.0))
            if w <= 0.0:
                continue
            path = artifacts_dir / str(m["filename"])
            if not path.exists():
                continue
            sess = ort.InferenceSession(str(path), providers=["CPUExecutionProvider"])
            outs = sess.get_outputs()
            prob_out = outs[1].name if len(outs) >= 2 else outs[0].name
            self.members.append((str(m["name"]), w, sess, sess.get_inputs()[0].name, prob_out))
        if not self.members:
            path = artifacts_dir / str(self.bundle["onnx_filename"])
            sess = ort.InferenceSession(str(path), providers=["CPUExecutionProvider"])
            outs = sess.get_outputs()
            prob_out = outs[1].name if len(outs) >= 2 else outs[0].name
            self.members.append(("primary", 1.0, sess, sess.get_inputs()[0].name, prob_out))
        w_sum = sum(w for _, w, _, _, _ in self.members) or 1.0
        self.members = [(n, w / w_sum, s, inp, pout) for n, w, s, inp, pout in self.members]

        # Head 2: Severe Delay (next_daz_corrected < -2.0)
        self.severe_sess: ort.InferenceSession | None = None
        self.severe_input = ""
        self.severe_prob_out = ""
        self.severe_a = 1.0
        self.severe_b = 0.0
        sev_cfg = self.bundle.get("severe_model")
        if sev_cfg and (artifacts_dir / str(sev_cfg["filename"])).exists():
            self.severe_sess = ort.InferenceSession(str(artifacts_dir / str(sev_cfg["filename"])), providers=["CPUExecutionProvider"])
            self.severe_input = self.severe_sess.get_inputs()[0].name
            s_outs = self.severe_sess.get_outputs()
            self.severe_prob_out = s_outs[1].name if len(s_outs) >= 2 else s_outs[0].name
            self.severe_a = float(sev_cfg.get("platt_a", 1.0))
            self.severe_b = float(sev_cfg.get("platt_b", 0.0))

        # Head 3: Continuous Next-Visit DAZ Trajectory Forecaster
        self.traj_sess: ort.InferenceSession | None = None
        self.traj_input = ""
        self.traj_q90 = 1.5
        traj_cfg = self.bundle.get("trajectory_model")
        if traj_cfg and (artifacts_dir / str(traj_cfg["filename"])).exists():
            self.traj_sess = ort.InferenceSession(str(artifacts_dir / str(traj_cfg["filename"])), providers=["CPUExecutionProvider"])
            self.traj_input = self.traj_sess.get_inputs()[0].name
            self.traj_q90 = float(traj_cfg.get("conformal_q90", 1.5))

    def _raw_predict_ensemble(self, x_mat: np.ndarray) -> np.ndarray:
        x32 = x_mat.astype(np.float32)
        blended_logit = np.zeros(x32.shape[0], dtype=np.float64)
        for _name, weight, sess, inp_name, prob_out in self.members:
            p_m = _extract_pos_probs(sess.run([prob_out], {inp_name: x32}))
            blended_logit += weight * logit(p_m)
        return np.clip(expit(blended_logit), 1e-6, 1.0 - 1e-6)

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
        p_raw = float(self._raw_predict_ensemble(x)[0])
        p_cal = float(self._calibrate(np.array([p_raw]), country_code, apply_country_recal)[0])

        # Head 2: Severe delay probability
        p_severe = None
        if self.severe_sess is not None:
            p_sev_raw = _extract_pos_probs(self.severe_sess.run([self.severe_prob_out], {self.severe_input: x}))
            p_severe = round(float(np.clip(expit(self.severe_a * logit(p_sev_raw[0]) + self.severe_b), 1e-6, 1.0 - 1e-6)), 4)

        # Head 3: Continuous next-visit DAZ forecast + 90% conformal interval
        pred_next_daz = None
        pred_next_ci90: list[float] = []
        if self.traj_sess is not None:
            val = float(np.asarray(self.traj_sess.run(None, {self.traj_input: x})[0]).ravel()[0])
            pred_next_daz = round(val, 3)
            pred_next_ci90 = [round(val - self.traj_q90, 3), round(val + self.traj_q90, 3)]

        # Mondrian class-conditional conformal prediction set
        conformal_set: list[str] = []
        if p_cal <= self.q0:
            conformal_set.append("low")
        if (1.0 - p_cal) <= self.q1:
            conformal_set.append("high")
        abstained = len(conformal_set) != 1

        # Interventional median-baseline explanations (finite differences)
        perturbed = np.repeat(x, len(self.feature_names), axis=0)
        for i in range(len(self.feature_names)):
            perturbed[i, i] = self.medians[i]
        p_pert_cal = self._calibrate(self._raw_predict_ensemble(perturbed), country_code, apply_country_recal)

        contribs = []
        for i, name in enumerate(self.feature_names):
            if not present_mask[i]:
                continue
            delta = p_cal - float(p_pert_cal[i])
            if abs(delta) < 1e-4:
                continue
            contribs.append(
                {
                    "feature": name,
                    "label": FEATURE_HUMAN_LABELS.get(name, name),
                    "value": round(float(row[i]), 3),
                    "baseline_median": round(float(self.medians[i]), 3),
                    "delta_probability": round(float(delta), 4),
                    "direction": "increases_risk" if delta > 0 else "decreases_risk",
                }
            )
        contribs.sort(key=lambda c: abs(c["delta_probability"]), reverse=True)

        return {
            "model_version": self.model_version,
            "ensemble_members": [n for n, _, _, _, _ in self.members],
            "raw_probability": round(p_raw, 4),
            "calibrated_probability": round(p_cal, 4),
            "severe_delay_probability": p_severe,
            "predicted_next_daz": pred_next_daz,
            "predicted_next_daz_ci90": pred_next_ci90,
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

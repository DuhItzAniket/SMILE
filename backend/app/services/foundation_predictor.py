"""Pure ONNX Runtime loader for SMILE-FM-65M (INT8 Foundation Teacher).

Zero dependency on PyTorch inside the API container — when `smile_fm_65m_int8.onnx`
is present in `artifacts_dir` (downloaded after Colab L4 GPU pretraining), this
service runs quantized CPU inference with Platt calibration and Mondrian 90%
conformal abstention alongside the 627 KB edge student ensemble.
When absent, it returns None cleanly so the API serves via the shipped edge bundle.
"""

from __future__ import annotations

import json
from functools import lru_cache
from pathlib import Path

import numpy as np
import onnxruntime as ort
from scipy.special import expit

from app.config import get_settings

FOUNDATION_ONNX_NAME = "smile_fm_65m_int8.onnx"
FOUNDATION_SPEC_NAME = "foundation_model_spec.json"
FOUNDATION_RESULTS_NAME = "foundation_l4_results.json"


class FoundationOnnxPredictor:
    def __init__(self, artifacts_dir: Path):
        onnx_path = artifacts_dir / FOUNDATION_ONNX_NAME
        if not onnx_path.exists():
            raise FileNotFoundError(f"Foundation ONNX model not found: {onnx_path}")
        self.onnx_path = onnx_path
        self.onnx_bytes = onnx_path.stat().st_size

        spec_path = artifacts_dir / FOUNDATION_SPEC_NAME
        self.spec: dict = (
            json.loads(spec_path.read_text(encoding="utf-8"))
            if spec_path.exists()
            else {}
        )
        results_path = artifacts_dir / FOUNDATION_RESULTS_NAME
        self.results: dict = (
            json.loads(results_path.read_text(encoding="utf-8"))
            if results_path.exists()
            else {}
        )
        cal = self.results.get("calibration") or {}
        self.platt_a = float(cal.get("platt_a", 1.0))
        self.platt_b = float(cal.get("platt_b", 0.0))
        self.mondrian_q0 = float(cal.get("mondrian_q0", 0.5))
        self.mondrian_q1 = float(cal.get("mondrian_q1", 0.5))

        self.model_version = str(self.spec.get("model_version", "smile-fm-65m"))
        self.total_parameters = int(self.spec.get("total_parameters", 65_012_060))
        self.max_seq_len = int((self.spec.get("config") or {}).get("max_seq_len", 32))
        self.session = ort.InferenceSession(str(onnx_path), providers=["CPUExecutionProvider"])

    def predict_batch(
        self,
        token_ids: np.ndarray,
        values: np.ndarray,
        modalities: np.ndarray,
        mask: np.ndarray,
        mono_feats: np.ndarray,
    ) -> dict[str, np.ndarray]:
        outputs = self.session.run(
            None,
            {
                "token_ids": np.asarray(token_ids, dtype=np.int64),
                "values": np.asarray(values, dtype=np.float32),
                "modalities": np.asarray(modalities, dtype=np.int64),
                "mask": np.asarray(mask, dtype=bool),
                "mono_feats": np.asarray(mono_feats, dtype=np.float32),
            },
        )
        at_risk_logit, severe_logit, traj_pred, malnut_logits = outputs
        at_risk_logit_f = np.asarray(at_risk_logit, dtype=np.float64)
        prob_cal = expit(self.platt_a * at_risk_logit_f + self.platt_b)
        include_0 = prob_cal <= self.mondrian_q0
        include_1 = (1.0 - prob_cal) <= self.mondrian_q1
        conformal_abstain = include_0 == include_1
        return {
            "at_risk_prob": expit(at_risk_logit_f),
            "at_risk_prob_calibrated": prob_cal,
            "conformal_abstain": conformal_abstain,
            "severe_prob": expit(np.asarray(severe_logit, dtype=np.float64)),
            "trajectory_pred": np.asarray(traj_pred, dtype=np.float64),
            "malnutrition_probs": expit(np.asarray(malnut_logits, dtype=np.float64)),
        }


# Exact token ID & modality ID mapping matching research/foundation_model/schema.py
# Kept inline so Docker runtime has zero dependency on research/.
_CLINICAL_TOKEN_MAP: dict[str, tuple[int, int]] = {
    "age_months": (1, 1),
    "sex_male": (3, 1),
    "is_preterm": (4, 1),
    "current_daz": (57, 4),
    "current_daz_corrected": (58, 4),
    "res_language": (59, 4),
    "res_fine_motor": (60, 4),
    "res_gross_motor": (61, 4),
    "res_social_cognitive": (62, 4),
    "daz_slope_per_year": (63, 4),
    "min_historical_daz": (64, 4),
}


def predict_clinical_visit_with_foundation(features: dict) -> dict | None:
    """Run de-biased (no country/epi context tokens) SMILE-FM-65M inference for a single clinical visit."""
    pred = get_foundation_predictor()
    if pred is None:
        return None
    try:
        seq_len = pred.max_seq_len
        tids = np.zeros((1, seq_len), dtype=np.int64)
        vals = np.zeros((1, seq_len), dtype=np.float32)
        mods = np.zeros((1, seq_len), dtype=np.int64)
        msk = np.zeros((1, seq_len), dtype=bool)

        def _num(k: str) -> float | None:
            v = features.get(k)
            if v is None:
                return None
            try:
                f = float(v)
                return f if np.isfinite(f) else None
            except (TypeError, ValueError):
                return None

        j = 0
        for key, (tid, mid) in _CLINICAL_TOKEN_MAP.items():
            v = _num(key)
            if v is None or j >= seq_len:
                continue
            tids[0, j] = tid
            vals[0, j] = v
            mods[0, j] = mid
            msk[0, j] = True
            j += 1

        if j == 0:
            return None

        daz_c = _num("current_daz_corrected") or 0.0
        min_d = _num("min_historical_daz")
        min_d = daz_c if min_d is None else min_d
        mono = np.array(
            [[
                -daz_c,
                -min_d,
                _num("is_preterm") or 0.0,
                -(_num("res_language") or 0.0),
                -(_num("res_gross_motor") or 0.0),
                -(_num("res_fine_motor") or 0.0),
                -(_num("res_social_cognitive") or 0.0),
                -(_num("daz_slope_per_year") or 0.0),
            ]],
            dtype=np.float32,
        )
        out = pred.predict_batch(tids, vals, mods, msk, mono)
        return {
            "model_version": pred.model_version,
            "at_risk_prob_calibrated": round(float(out["at_risk_prob_calibrated"][0]), 4),
            "severe_prob": round(float(out["severe_prob"][0]), 4),
            "predicted_next_daz": round(float(out["trajectory_pred"][0, 0]), 3),
            "conformal_abstained": bool(out["conformal_abstain"][0]),
            "debiased_no_epi": True,
        }
    except Exception:
        return None


@lru_cache(maxsize=1)
def get_foundation_predictor() -> FoundationOnnxPredictor | None:
    settings = get_settings()
    artifacts_dir = Path(settings.artifacts_dir)
    if not (artifacts_dir / FOUNDATION_ONNX_NAME).exists():
        return None
    try:
        return FoundationOnnxPredictor(artifacts_dir)
    except Exception:
        return None


def get_foundation_status() -> dict:
    """Return lightweight status metadata for /health without requiring the binary checkpoint."""
    settings = get_settings()
    artifacts_dir = Path(settings.artifacts_dir)
    spec_path = artifacts_dir / FOUNDATION_SPEC_NAME
    onnx_exists = (artifacts_dir / FOUNDATION_ONNX_NAME).exists()
    spec = json.loads(spec_path.read_text(encoding="utf-8")) if spec_path.exists() else None
    return {
        "foundation_model_loaded": onnx_exists and get_foundation_predictor() is not None,
        "foundation_model_version": (spec or {}).get("model_version"),
        "foundation_parameters": (spec or {}).get("total_parameters"),
        "foundation_training_status": (spec or {}).get("training_status"),
    }

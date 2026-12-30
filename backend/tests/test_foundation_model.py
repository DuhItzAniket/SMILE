"""Verification tests for SMILE-FM-65M foundation model architecture, active gradient flow, and INT8 ONNX export."""

from __future__ import annotations

import sys
import tempfile
from pathlib import Path

import numpy as np
import pytest

torch = pytest.importorskip("torch")
pytest.importorskip("onnx")
pytest.importorskip("onnxruntime")

REPO_ROOT = Path(__file__).resolve().parents[2]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from research.foundation_model.model_50m import (  # noqa: E402
    SmileFoundationConfig,
    SmileFoundationModel,
    count_parameters,
    export_foundation_int8_onnx,
)
from research.foundation_model.schema import MONO_FEATURE_NAMES, VOCAB_SIZE  # noqa: E402


def test_foundation_model_exceeds_50m_all_active_gradients():
    model = SmileFoundationModel()
    info = count_parameters(model)
    assert info["total_parameters"] >= 50_000_000, f"Expected >=50M params, got {info['total_parameters']}"
    assert info["trainable_parameters"] == info["total_parameters"]

    # Deterministic small batch covering all 5 heads
    torch.manual_seed(42)
    b, l = 2, model.cfg.max_seq_len
    token_ids = torch.randint(1, VOCAB_SIZE, (b, l), dtype=torch.long)
    values = torch.randn(b, l, dtype=torch.float32)
    modalities = torch.randint(1, model.cfg.n_modalities, (b, l), dtype=torch.long)
    mask = torch.ones((b, l), dtype=torch.bool)
    mono_feats = torch.randn(b, len(MONO_FEATURE_NAMES), dtype=torch.float32)

    out = model(token_ids, values, modalities, mask, mono_feats)
    assert out["mcm_out"].shape == (b, l, 2)
    assert out["malnutrition_logits"].shape == (b, 4)
    assert out["at_risk_logit"].shape == (b,)
    assert out["severe_logit"].shape == (b,)
    assert out["trajectory_pred"].shape == (b, 2)

    loss = (
        out["mcm_out"].pow(2).mean()
        + out["malnutrition_logits"].pow(2).mean()
        + out["at_risk_logit"].pow(2).mean()
        + out["severe_logit"].pow(2).mean()
        + out["trajectory_pred"].pow(2).mean()
    )
    loss.backward()

    missing_or_nonfinite = []
    for name, p in model.named_parameters():
        if p.grad is None or not torch.isfinite(p.grad).all():
            missing_or_nonfinite.append(name)
    assert not missing_or_nonfinite, f"Inactive or non-finite gradients: {missing_or_nonfinite[:10]}"


def test_foundation_monotonic_safety_skip_non_decreasing():
    model = SmileFoundationModel()
    model.eval()
    b, l = 1, model.cfg.max_seq_len
    token_ids = torch.ones((b, l), dtype=torch.long)
    values = torch.zeros((b, l), dtype=torch.float32)
    modalities = torch.ones((b, l), dtype=torch.long)
    mask = torch.ones((b, l), dtype=torch.bool)
    mono_low = torch.zeros((b, len(MONO_FEATURE_NAMES)), dtype=torch.float32)
    mono_high = torch.full((b, len(MONO_FEATURE_NAMES)), 2.0, dtype=torch.float32)

    with torch.no_grad():
        out_low = model(token_ids, values, modalities, mask, mono_low)
        out_high = model(token_ids, values, modalities, mask, mono_high)

    assert float(out_high["at_risk_logit"][0]) >= float(out_low["at_risk_logit"][0])
    assert float(out_high["severe_logit"][0]) >= float(out_low["severe_logit"][0])


def test_foundation_int8_onnx_export_roundtrip():
    # Use a compact config for fast CI verification while testing the exact export graph & INT8 quantizer
    cfg = SmileFoundationConfig(d_model=64, n_heads=4, n_layers=2, d_ff=128, n_fourier_freqs=16)
    model = SmileFoundationModel(cfg)
    with tempfile.TemporaryDirectory() as tmpdir:
        from app.services.foundation_predictor import FOUNDATION_ONNX_NAME, FoundationOnnxPredictor

        out_path = Path(tmpdir) / FOUNDATION_ONNX_NAME
        meta = export_foundation_int8_onnx(model, out_path, keep_fp32=False)
        assert out_path.exists()
        assert meta["int8_bytes"] > 0
        assert meta["int8_bytes"] < meta["fp32_bytes"]
        assert meta["output_shapes"] == [[2], [2], [2, 2], [2, 4]]

        pred = FoundationOnnxPredictor(Path(tmpdir))
        res = pred.predict_batch(
            token_ids=np.ones((3, cfg.max_seq_len), dtype=np.int64),
            values=np.zeros((3, cfg.max_seq_len), dtype=np.float32),
            modalities=np.ones((3, cfg.max_seq_len), dtype=np.int64),
            mask=np.ones((3, cfg.max_seq_len), dtype=bool),
            mono_feats=np.zeros((3, cfg.n_mono_features), dtype=np.float32),
        )
        assert res["at_risk_prob"].shape == (3,)
        assert res["severe_prob"].shape == (3,)
        assert res["trajectory_pred"].shape == (3, 2)
        assert res["malnutrition_probs"].shape == (3, 4)
        for key, arr in res.items():
            assert np.isfinite(arr).all(), f"Non-finite output in {key}"
        assert ((res["at_risk_prob"] >= 0.0) & (res["at_risk_prob"] <= 1.0)).all()
        assert ((res["malnutrition_probs"] >= 0.0) & (res["malnutrition_probs"] <= 1.0)).all()

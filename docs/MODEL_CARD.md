# Model Card — SMILE Two-Tier Clinical AI (TRIPOD+AI)

SMILE operates a **Two-Tier AI Architecture**:
1. **Foundation Teacher — `smile-fm-65m` (`SMILE-FM-65M`):** `65,012,060` active trainable parameters (`65.012M`) pretrained across **363,399 real empirical records** from **15 open global datasets** and fine-tuned on **13,746 longitudinal transitions** on an **NVIDIA L4 GPU**. **Status: Trained & Verified (`NVIDIA L4 GPU`, `71.82 MB` INT8 ONNX / `124.03 MB` FP16 `.pt` stored in Drive).**
2. **Shipped Edge Student — `smile-global-ensemble`:** **`627 KB` (`641,610 B`)** multi-head Stacked Monotone GBDT ONNX bundle running purely on `onnxruntime` CPU in production today.

---

## Part A — Foundation Teacher: `SMILE-FM-65M` (`smile-fm-65m`)

### A.1 Architecture & Exact Parameter Breakdown (`foundation_model_spec.json`)
Every parameter receives finite gradients (verified via automated full backward gradient audit in `backend/tests/test_foundation_model.py`). Zero dummy/dead parameters.

| Module | Design | Exact Parameters |
|---|---|---:|
| `token_embed` | `4,608` tokens (`516` clinical/WASH/epi + `3,836` WHO GSED + `256` ISO-3 country) × `d=768` | 3,538,944 |
| `value_encoder` | `64` log-spaced trainable Fourier frequencies + 2-layer GELU MLP + `8` modality embeddings | 696,640 |
| `cls_and_norms` | `[CLS_CLINICAL]`, `[CLS_TRAJECTORY]`, `embed_norm`, `final_norm` (RMSNorm) | 3,072 |
| `transformer_blocks` | `8` Pre-RMSNorm Bidirectional Transformer blocks (`d=768`, `12` heads, SwiGLU `d_ff=2,048`, Flash SDPA; `7,079,424` / block) | 56,635,392 |
| `cross_modal_pooler` | Gated residual fusion of `[CLS_CLINICAL]` and `[CLS_TRAJECTORY]` | 2,361,600 |
| `task_heads_and_mono_skips` | 5 heads (`mcm_head`, `malnutrition_head`, `at_risk_head`, `severe_head`, `trajectory_head`) + 2 `MonotonicClinicalSafetySkip` modules | 1,776,412 |
| **Total Active Trainable** | **100% gradient-verified** (`pytest` asserts `>= 50,000,000`) | **65,012,060** |

### A.2 Multi-Task Heads & Safety Guarantees
1. **`mcm_head`:** Self-supervised Masked Clinical & Milestone reconstruction (`mu`, `log_var`, heteroscedastic Gaussian NLL on 25% masked tokens).
2. **`malnutrition_head`:** Multi-label clinical outcomes (`stunting HAZ<-2`, `wasting WHZ<-2`, `anemia Hb<11/12`, `underweight WAZ<-2`).
3. **`at_risk_head` + `MonotonicClinicalSafetySkip`:** Prospective `next DAZ < -1.0` with non-negative `softplus` weights on 8 core risk features (`neg_current_daz_corrected`, `neg_min_historical_daz`, `is_preterm`, `neg_res_language`, `neg_res_gross_motor`, `neg_res_fine_motor`, `neg_res_social_cognitive`, `neg_daz_slope_per_year`).
4. **`severe_head` + `MonotonicClinicalSafetySkip`:** Prospective `next DAZ < -2.0` with identical monotonic safety skip.
5. **`trajectory_head`:** Continuous `[next_daz_corrected, epi_risk_aux]` forecaster.

### A.3 Pretraining Convergence & Corpus (`foundation_l4_results.json`)
- **Hardware & Runtime:** `NVIDIA L4` (`22.0 GB` VRAM, PyTorch `2.14.1+cu130`, `bf16` + Flash SDPA). Stage 1 ran **`12` epochs** in **`3,237.7 s` (~54 min)** across **`363,399` real records** / **`3,650,047` observed tokens** (`0` synthetic rows — see [`docs/DATASHEET.md`](DATASHEET.md)).
- **Stage 1 Loss Progression:** Train total `-0.9082 → -1.5191`, Val total `-1.3036 → -1.5146` (**best `-1.5148` at Epoch 11**, mild `+0.0002` inflection at Epoch 12), Val MCM NLL `-1.3799 → -1.5463` (best `-1.5511`), Val malnutrition multi-label BCE **`0.0580 → 0.0296`** (best `0.0283`).
- **Pretraining Audit Caveats:**
  - `80.52%` of pretraining rows are country-year aggregate nutrition/ECD/IFRC/IPC tables; `19.48%` are individual child records.
  - The initial L4 pretraining run used a row-level 95/5 split (~`74.6%` child overlap in `childdevdata`) and unseeded eval masking — both are fixed with child-grouped splitting and deterministic evaluation masking in `build_colab_50m_notebook.py` for subsequent GPU runs.

### A.4 Measured Stage 2 Fine-Tuning vs Shipped 627 KB Edge Student (`13,746` Transitions)

| Metric | `SMILE-FM-65M` (L4 GPU · `71.82 MB` INT8) | Shipped `627 KB` Edge Student (`Stacked Monotone ONNX`) | Winner / Notes |
|---|---:|---:|---|
| **4-Country Macro LOCO AUROC** | **`0.7754`** | `0.7640` | **+0.0114 FM-65M** (also beats CatBoost `0.7667`) |
| **LOCO Pooled Zero-Shot AUROC** | `0.6962` | **`0.7635`** (`0.7740` recal.) | Edge stronger under extreme `NLD` holdout |
| **5-Fold Child-Grouped CV AUROC** | `0.7823` (AUPRC `0.4578`) | **`0.8001`** (AUPRC `0.5083`) | Edge stronger in-distribution |
| **Severe Delay (`next DAZ < −2`) CV/Test** | `0.8330` (CV) | **`0.8430`** (test) | Comparable discrimination |
| **Trajectory RMSE / MAE** | **`0.9320` / `0.7489`** | `0.9344` / `0.7518` | **FM-65M leads continuous forecasting** |

**Per-Country LOCO Breakdown (`SMILE-FM-65M` vs Edge Ensemble):**

| Held-out Country | n | Pos (`at_risk` / `severe`) | FM-65M AUROC | Edge Ensemble AUROC | FM-65M Severe AUROC | FM-65M RMSE |
|---|---:|---:|---:|---:|---:|---:|
| `COL` | 591 | 12 / 2 | **`0.8925`** | 0.8719 | `0.9610` | `1.1394` |
| `JAM` | 446 | 6 / 0 | **`0.9485`** | 0.8689 | `n/a` *(0 pos)* | `0.8520` |
| `ZAF` | 527 | 22 / 2 | **`0.5922`** | 0.5688 | `0.8676` | `1.0298` |
| `NLD` | 12,182 | 3,065 / 580 | `0.6683` | **`0.7464`** | `0.7525` | `1.2897` |

> **Why `NLD` holdout trails while LMIC cohorts lead (plus Stage 2 audit caveat):** Holding out `NLD` removes **88.6%** of all longitudinal fine-tuning pairs, leaving only **`1,564` non-NLD transitions** (40 total positives across `COL`, `JAM`, and `ZAF`) to fine-tune a `65.0M`-parameter Transformer. Additionally, the initial L4 run used unweighted BCE (contributing to pooled `0.6962` vs macro `0.7754`) and peeked at `va_idx` for max-of-6-epoch checkpoint selection; both are remediated via inverse-country loss weighting and an internal 90/10 child-grouped early-stopping split in `build_colab_50m_notebook.py`.

### A.5 Genuine Zero-Shot External Check — South Africa Limpopo `MDAT DAZ` (`n = 1,095`)
All `1,095` `dev_delay` labels from `zenodo_zaf_limpopo_chw_ecd` (`source_id == 6`) were masked out during Stage 1 pretraining.
- **Transformer-only (`mono_feats = 0`, primary learned transfer metric):** AUROC = **`0.7542`** — genuinely measures cross-instrument representation transfer from WHO GSED + global malnutrition/anemia pretraining onto Malawian Developmental Assessment Tool (`MDAT`) scores without ever seeing Limpopo `dev_delay` labels.
- **With domain-aligned monotonic skip:** AUROC = **`0.9962`** — reported for transparency only; **do NOT treat `0.9962` as a pure ML generalization metric**, because the 4 `mdat_*_daz` domain scores passed into the non-negative monotonic skip are algebraically tautological with the cross-sectional composite MDAT delay target.

### A.6 Post-INT8 Calibration Remediation, Quantization & Runtime Loader
An independent audit detected calibration drift when applying pre-quantization `bf16` Platt/Mondrian parameters to dynamic INT8 ONNX logits. We recalibrated directly on the INT8 ONNX outputs using a strict 50/50 child-grouped split of `cal_va` (`n_platt = 687`, `n_conf = 688`, finite-sample Vovk `method="higher"` conformal quantiles):

| Calibration Parameters (on INT8 `cal_va`) | `platt_a` | `platt_b` | `mondrian_q0` | `mondrian_q1` | ECE | Cal Slope / Intercept | Mondrian Cov (All / C0 / C1) |
|---|---:|---:|---:|---:|---:|---:|---|
| Pre-quant `bf16` *(superseded)* | `0.65487` | `-0.19401` | `0.39171` | `0.87119` | `0.0436` | `1.1608 / 0.3091` | `90.91% / 89.68% / 94.82%` |
| **Post-INT8 split cal *(active)*** | **`0.74034`** | **`0.03040`** | **`0.44698`** | **`0.82912`** | **`0.0348`** | **`1.0488 / 0.1004`** | **`90.70% / 90.56% / 91.12%`** |

- **Exported Artifacts (Google Drive `SMILE_FM_65M`):**
  - `smile_fm_65m_fp16.pt`: **`124.03 MB`**
  - `smile_fm_65m_int8.onnx`: **`71.82 MB`** (`75,305,443 B`, down from `257,808,962 B` FP32 via dynamic INT8 `MatMul` quantization + `quant_pre_process`)
- **Runtime Integration:** `backend/app/services/foundation_predictor.py` runs `smile_fm_65m_int8.onnx` purely on `onnxruntime` CPU (zero `torch` import in `backend/app/`), stripping all country-context epidemiological tokens for de-biased clinical visit inference (`predict_clinical_visit_with_foundation`). Executed outputs & plots are preserved in [`notebooks/SMILE_Colab_L4_Foundation_65M.ipynb`](../notebooks/SMILE_Colab_L4_Foundation_65M.ipynb).

### A.7 Country-Context Shortcut Probe, Hybrid Blend & De-Biased Distillation (`model_diagnostics_report.json`)
- **Causal Epi-Token Swap (`NLD → COL`, `n = 1,220`):** Original `SMILE-FM-65M` Stage 2 inputs carried 5 country-context aggregate tokens present in LMIC cohorts (`seq_len = 16`) and absent in `NLD` (`seq_len = 13`). Swapping only those tokens onto `NLD` rows shifted mean logit from `-1.9475 → -4.8604` (**`-2.9129` logits**, mean predicted risk `23.94% → 7.68%`). All 5 `unicef_*`/`ifrc_*` context tokens are now dropped from Stage 2 fine-tuning and live teacher inference.
- **Strict Zero-Overlap Hybrid Blend (`cal_va ∩ m_test`, `n = 208`, prev `23.56%`):**

| Mix (`FM-65M` / `Edge ONNX`) | AUROC | AUPRC | Brier | Log-Loss |
|---|---:|---:|---:|---:|
| `0% FM / 100% GBDT` | `0.7684` | `0.4820` | `0.1517` | `0.4516` |
| **`20% FM / 80% GBDT`** | **`0.7745`** | **`0.4865`** | **`0.1502`** | **`0.4459`** |
| `35% FM / 65% GBDT` | `0.7782` | `0.4780` | `0.1497` | `0.4435` |
| `50% FM / 50% GBDT` | `0.7795` | `0.4721` | `0.1497` | `0.4425` |
| `100% FM / 0% GBDT` | `0.7812` | `0.4574` | `0.1531` | `0.4487` |

- **De-Biased (No-Epi) Knowledge Distillation → 11-Feature Monotone GBDT (`cal_va`, `n = 1,375`, 5-fold child-grouped CV):**

| Student | Pooled AUROC | Within-`NLD` AUROC | AUPRC | Brier | Trajectory RMSE |
|---|---:|---:|---:|---:|---:|
| Hard-Label Monotone GBDT | `0.7593` | `0.7309` | `0.4385` | `0.1568` | `0.9422` |
| KD (Full-Epi Teacher) | `0.7729` | `0.7460` | `0.4676` | `0.1605` | — |
| **KD (De-Biased No-Epi Teacher)** | **`0.7727`** | **`0.7466`** | **`0.4647`** | **`0.1609`** | **`0.9370`** |

---

## Part B — Shipped Edge Student: `smile-global-ensemble` (627 KB ONNX)

## 1. Model Details
- **Model ID:** `smile-global-ensemble`
- **Family:** Multi-Head Stacked Monotone GBDT ONNX Ensemble (`CatBoost` weight `0.7637` + `LightGBM` weight `0.2363`; `HistGradientBoosting` evaluated in ladder, weight `0.0000`) + Platt logistic calibration + Mondrian class-conditional conformal prediction (`alpha = 0.10`)
- **Runtime Artifacts (Pure `onnxruntime` CPU — zero CatBoost/LightGBM runtime dependencies):**
  - Head 1 (`next DAZ < -1.0`): `prognostic_cb.onnx` (343,144 B, `max_diff = 1.08e-07`), `prognostic_lgb.onnx` (71,138 B, `max_diff = 1.24e-07`), `prognostic_model.onnx` (73,064 B, `max_diff = 7.59e-08`)
  - Head 2 (`next DAZ < -2.0` severe delay): `prognostic_severe_model.onnx` (76,275 B, `max_diff = 9.04e-08`)
  - Head 3 (`next DAZ` continuous forecaster): `trajectory_forecaster.onnx` (77,989 B, `max_diff = 3.94e-07`)
  - Total ONNX bundle size: **641,610 bytes (~627 KB)** · Max `|p_onnx - p_native|` = **`1.24e-07`** · Learned params: `23,120` (`~0.023M`, `174,446` serialized ONNX scalars)
- **Metadata / Calibration Bundle:** `backend/app/artifacts/model_bundle.json`
- **Intended Use:** Research & decision-support triage aid estimating prospective risk that a child's **next-visit preterm-corrected DAZ** (gap ≥ 30 days) falls below `−1.0 SD` (Head 1) or `−2.0 SD` (Head 2), plus continuous next-visit DAZ forecasting with 90% conformal intervals (Head 3). **Not a diagnostic device.** Non-overridable clinical red flags always take precedence.
- **Out-of-Scope Uses:** Autonomous diagnosis; autism classification from photos/faces; replacing clinician evaluation; deployment without local validation and ethics/regulatory review.

## 2. Training & Evaluation Data
- **Source:** `childdevdata` (CC BY 4.0, DOI `10.5281/zenodo.4700229`), harmonized onto the WHO GSED D-score / DAZ scale (`key = gsed2406`, `population = preliminary_standards`)
- **Raw Visits Scored:** 28,465 visits across 10,831 unique children and 8 countries (`CHL`, `CHN`, `COL`, `ECU`, `JAM`, `MDG`, `NLD`, `ZAF`)
- **Prospective Longitudinal Transitions (`gap >= 30d`, `n_items >= 4`):** **13,746 pairs** across **3,445 children** and **4 countries** (`COL: 591`, `JAM: 446`, `NLD: 12,182`, `ZAF: 527`)
- **Targets:** Head 1 `y_at_risk = 1[next_daz_corrected < -1.0]` (prevalence: `22.59%`) · Head 2 `y_severe = 1[next_daz_corrected < -2.0]` (prevalence: `4.25%`) · Head 3 `next_daz_corrected`
- **Splits:**
  - Protocol 1: 5-fold `GroupKFold` strictly grouped by `child_uid`
  - Protocol 2: Leave-One-Country-Out (LOCO) external validation (zero-shot & intercept-recalibrated)
  - Held-out test split: 70% train / 15% calibration (Platt + Mondrian) / 15% test (`2,102` transitions, `517` unique children)

## 3. Predictors (11 Protocol-Free, Instrument-Invariant Clinical Features)
`age_months`, `sex_male`, `is_preterm` (`+1`), `current_daz` (`−1`), `current_daz_corrected` (`−1`), `res_language` (`−1`), `res_fine_motor` (`−1`), `res_gross_motor` (`−1`), `res_social_cognitive` (`−1`), `daz_slope_per_year` (`−1`), `min_historical_daz` (`−1`).

- **Excluded by design:** Country/cohort IDs, future visit information, and protocol-shortcut variables (`horizon_months`, `gagebrth_days_imputed`, `gagebrth_missing`, `current_d`, `current_sem`, `n_items`, `pass_proportion`, `has_prior_visit`).
- **Neutral Defaults:** `0.0` for missing domain residuals and first-visit `daz_slope_per_year` (representing zero deviation from age norm / flat trajectory); training median for `age_months` (`9.199`).

## 4. Shortcut-Feature Discovery (Why 19 Features Failed)
In our initial 19-feature ablation, protocol metadata acted as cohort shortcuts separating `NLD` (88.6% of pairs, mean horizon 3.53 mo, 25.2% prevalence) from `COL/JAM/ZAF` (mean horizon 10.58–18.77 mo, 1.4–4.2% prevalence):
- **Naive 19-feature LOCO (`HistGBDT`):** pooled AUROC = **`0.5284`**, `NLD` AUROC = **`0.4980`** (macro = `0.7204`).
- **11 invariant features + country-balanced weights + monotonicity (Ensemble):** pooled zero-shot AUROC = **`0.7635`** (`0.7740` recalibrated), `NLD` AUROC = **`0.7464`** (macro = **`0.7640`**).

## 5. 6-Model Benchmark Ladder (Measured)

### 5-Fold Child-Grouped Cross-Validation
| Model | AUROC | AUPRC | Brier | ECE |
|---|---:|---:|---:|---:|
| `rule_baseline` (`-current_daz_corrected`) | 0.7196 | 0.4365 | 0.1705 | 0.1049 |
| `regularized_logistic` | 0.7833 | 0.4879 | 0.1442 | 0.0191 |
| `hist_gbdt_monotone` | 0.7981 | 0.5022 | 0.1405 | 0.0075 |
| `lightgbm_monotone` | 0.7989 | 0.5046 | 0.1402 | 0.0079 |
| `catboost_monotone` | 0.7999 | 0.5083 | 0.1399 | 0.0098 |
| **`stacked_monotone_ensemble` (shipped)** | **0.8001** | **0.5083** | **0.1399** | **0.0089** |

### Leave-One-Country-Out (LOCO) External Validation
| Model | Macro AUROC | Pooled Zero-Shot | Pooled Recalibrated | Brier (Zero → Recal) | ECE (Zero → Recal) |
|---|---:|---:|---:|---:|---:|
| `rule_baseline` | 0.7871 | 0.7196 | 0.7196 | 0.1705 → 0.1705 | 0.1049 → 0.1049 |
| `regularized_logistic` | 0.7082 | 0.5213 | 0.5462 | 0.2182 → 0.2288 | 0.1888 → 0.1699 |
| `hist_gbdt_monotone` | 0.7484 | 0.7317 | 0.7445 | 0.1913 → 0.1523 | 0.1663 → 0.0286 |
| `lightgbm_monotone` | 0.7518 | 0.7414 | 0.7545 | 0.1965 → 0.1508 | 0.1775 → 0.0144 |
| `catboost_monotone` | 0.7667 | 0.7664 | 0.7765 | 0.1895 → 0.1465 | 0.1651 → 0.0289 |
| **`stacked_monotone_ensemble`** | **0.7640** | **0.7635** | **0.7740** | **0.1914 → 0.1469** | **0.1688 → 0.0239** |

**Per-country LOCO AUROC:**
| Held-out Country | n | Prev. | Rule | HGB | LightGBM | CatBoost | Ensemble |
|---|---:|---:|---:|---:|---:|---:|---:|
| `COL` | 591 | 2.0% | 0.8889 | 0.8489 | 0.8490 | 0.8742 | 0.8719 |
| `JAM` | 446 | 1.4% | 0.9426 | 0.8686 | 0.8640 | 0.8737 | 0.8689 |
| `NLD` | 12,182 | 25.2% | 0.7014 | 0.7122 | 0.7239 | 0.7492 | 0.7464 |
| `ZAF` | 527 | 4.2% | 0.6153 | 0.5639 | 0.5703 | 0.5695 | 0.5688 |

- **Label-permutation sanity test AUROC:** `0.5080` (no leakage).
- **Verified Google Colab NVIDIA L4 GPU GBDT Run (`notebooks/SMILE_Colab_L4_SOTA_Training.ipynb`):** All 7 code cells executed cleanly on L4 (23.7 GB VRAM, CUDA 13.0) across the same 13,746 transitions (`COL`, `JAM`, `NLD`, `ZAF`). 4-country macro LOCO AUROC: `catboost_monotone` `0.7688`, `lightgbm_monotone` `0.7540`, CUDA `xgboost_monotone` `0.7457`, `hist_gbdt_monotone` `0.7425`, `regularized_logistic` `0.7082`.

## 6. Overfitting / Underfitting Split Diagnostics & Held-Out Test Performance

| Split | n | Head 1 AUROC | Head 1 AUPRC | Brier | ECE | Severe AUROC | Traj RMSE |
|---|---:|---:|---:|---:|---:|---:|---:|
| `Train (70%)` | 9,610 | `0.8029` | `0.5131` | `0.1385` | `0.0203` | `0.8887` | `0.9151` |
| `Platt Cal (7.5%)` | 1,058 | `0.7552` | `0.4552` | `0.1484` | `0.0507` | `0.7869` | `0.9349` |
| `Conformal Cal (7.5%)` | 976 | `0.8001` | `0.5343` | `0.1425` | `0.0219` | `0.8839` | `0.9254` |
| **`Held-Out Test (15%)`** | **2,102** | **`0.7974`** | **`0.5285`** | **`0.1455`** | **`0.0297`** | **`0.8430`** | **`0.9344`** |

- **Overfitting Verdict:** `Train − Test` AUROC gap = **`+0.0055`** (virtually zero overfitting). Head 2 (`next DAZ < −2`, rare `4.47%` prevalence) shows modest `+0.0457` gap (`0.8887 → 0.8430`). Trajectory RMSE generalizes cleanly (`0.9151 → 0.9344`).
- **Operating Thresholds:** `threshold_monitor = 0.1790`, `threshold_refer = 0.3408` (sens `0.5976`, spec `0.7975`, PPV `0.4808`, NPV `0.8633`, referrals/100 = `29.7`).
- **Mondrian Conformal (`alpha = 0.10`, target `90%` coverage):** Overall **`90.10%`** (`class 0`: **`90.06%`**, `class 1`: **`90.24%`**), empty sets **`0.0%`**, singleton predictions **`58.28%`**, honest abstention (`needs_specialist_review`) **`41.72%`**.
- **Head 2 (`next DAZ < -2.0` Severe Delay, prev `4.47%`):** Test AUROC **`0.8430`**, AUPRC `0.2321`, Brier **`0.0387`**, ECE `0.0090` (at `0.15`: spec `0.9676`, NPV `0.9643`, referrals/100 = `4.1`).
- **Head 3 (Continuous `next DAZ` Forecaster):** RMSE **`0.9344`**, MAE **`0.7518`**, 90% conformal interval half-width **`±1.4776 SD`**, empirical test coverage **`88.34%`**.

## 7. Subgroup Fairness Audit & Horizon Diagnostics (Held-Out Test Set)
| Dimension | Group | n | Prev. | AUROC | ECE | Sens @ 0.341 | Spec @ 0.341 |
|---|---|---:|---:|---:|---:|---:|---:|
| Sex | `female` | 1,024 | 20.8% | 0.8073 | 0.0209 | 0.5305 | 0.8237 |
| Sex | `male` | 1,078 | 26.8% | 0.7847 | 0.0381 | 0.6471 | 0.7706 |
| Age band | `0-12m` | 1,251 | 32.1% | 0.7301 | 0.0345 | 0.6708 | 0.6494 |
| Age band | `12-24m` | 840 | 12.0% | 0.8274 | 0.0292 | 0.3069 | 0.9648 |
| Preterm | `preterm` | 122 | 19.7% | 0.8512 | 0.1163 | 0.6250 | 0.8571 |
| Preterm | `term_or_unknown` | 1,980 | 24.1% | 0.7943 | 0.0299 | 0.5962 | 0.7936 |
| Country | `NLD` | 1,865 | 26.5% | 0.7731 | 0.0321 | 0.6061 | 0.7642 |
| Country | `COL` | 89 | 2.3% | 0.9713 | 0.0298 | 0.0000 | 1.0000 |
| Country | `JAM` | 66 | 0.0% | n/a | 0.0366 | n/a | 1.0000 |
| Country | `ZAF` | 82 | 6.1% | 0.4987 | 0.0144 | 0.0000 | 0.9870 |

> **Known Limitations & Threshold Notes:**
> - **12–24m Threshold Sensitivity:** Discrimination is actually *stronger* at `12–24m` (`0.8274` vs `0.7301` at `0–12m`); low sensitivity (`30.69%`) at pooled `0.3408` reflects lower base prevalence (`12.0%`) and rises to **`67.33%`** (`83.49%` specificity) at the monitor threshold `0.1790`.
> - **`ZAF` Horizon & Domain Missingness:** `ZAF` longitudinal pairs span a mean horizon of **`14.40` months** (`r = 0.1024` current-vs-next DAZ, `100%` `res_language` missing) versus `NLD` (`3.53` months, `r = 0.4125`, `100%` `res_social_cognitive` missing). Per-country recalibration and larger external cohorts (MICS, MAL-ED, Young Lives, WHO GSED validation data) are mandatory before local clinical deployment.

## 8. Global TreeSHAP Importance (`HistGradientBoosting`)
1. `age_months` (`0.7209`, 34.4%)
2. `min_historical_daz` (`0.3476`, 16.6%)
3. `res_gross_motor` (`0.2244`, 10.7%)
4. `res_language` (`0.2110`, 10.1%)
5. `res_social_cognitive` (`0.1638`, 7.8%)
6. `current_daz_corrected` (`0.1406`, 6.7%)

# Model Card — SMILE Two-Tier Clinical AI (TRIPOD+AI)

SMILE operates a **Two-Tier AI Architecture**:
1. **Foundation Teacher — `smile-fm-65m-v1.0.0` (`SMILE-FM-65M`):** `65,012,060` active trainable parameters (`65.012M`) pretrained across **363,399 real empirical records** from **15 open global datasets**. **Status: Architecture & 363,399-Record Corpus Verified · Colab L4 GPU Pretraining Ready** (no pretrained metrics claimed until the L4 run completes).
2. **Shipped Edge Student — `smile-global-ensemble-v2.0.0`:** **`627 KB` (`641,610 B`)** multi-head Stacked Monotone GBDT ONNX bundle running purely on `onnxruntime` CPU in production today.

---

## Part A — Foundation Teacher: `SMILE-FM-65M` (`smile-fm-65m-v1.0.0`)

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

### A.3 Pretraining Corpus & Verification Status
- **Corpus:** **363,399 real empirical records** / **3,650,047 observed tokens** across **15 open datasets** (`0` synthetic rows) — see [`docs/DATASHEET.md`](DATASHEET.md).
- **Zero-Shot External Benchmark Setup:** `zenodo_zaf_limpopo_chw_ecd` (`ZAF Limpopo MDAT`, `n=1,095`) `dev_delay` labels are masked out of Stage 1 pretraining so Stage 2 measures genuine cross-instrument zero-shot transfer (reporting both `transformer_only_auroc` and `full_with_mono_skip_auroc`).
- **Deployment Loader:** `backend/app/services/foundation_predictor.py` loads `smile_fm_65m_int8.onnx` purely via `onnxruntime` CPU (zero `torch` runtime dependency in `backend/app/`). Dynamic INT8 `MatMul` quantization + `quant_pre_process` export verified by `pytest`.
- **Training Status:** **`architecture_and_corpus_verified_colab_l4_ready`**. Pretraining and fine-tuning run via [`notebooks/SMILE_Colab_L4_Foundation_65M.ipynb`](../notebooks/SMILE_Colab_L4_Foundation_65M.ipynb) on an NVIDIA L4 GPU (`bf16`, pre-staged corpus in Google Drive).

---

## Part B — Shipped Edge Student: `smile-global-ensemble-v2.0.0` (627 KB ONNX)

## 1. Model Details
- **Model ID:** `smile-global-ensemble-v2.0.0`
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
- **Source:** `childdevdata` v1.1.0 (CC BY 4.0, DOI `10.5281/zenodo.4700229`), harmonized onto the WHO GSED D-score / DAZ scale (`key = gsed2406`, `population = preliminary_standards`)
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
- **Verified Google Colab NVIDIA L4 GPU GBDT Run (`notebooks/SMILE_Colab_L4_SOTA_Training.ipynb`):** All 7 code cells executed cleanly on L4 (23.7 GB VRAM, CUDA 13.0) across the same 13,746 transitions (`COL`, `JAM`, `NLD`, `ZAF`). 4-country macro LOCO AUROC: `catboost_monotone` `0.7688`, `lightgbm_monotone` `0.7540`, CUDA `xgboost_monotone` `0.7457`, `hist_gbdt_monotone` `0.7425`, `regularized_logistic` `0.7082` (`TabPFN v2` skipped due to interactive `TABPFN_TOKEN` license gate).

## 6. Held-Out Test Performance, Conformal Prediction & Secondary Heads
- **Head 1 (`next DAZ < -1.0`, `n = 2,102`, prev `23.88%`):** AUROC **`0.7974`**, AUPRC `0.5285`, Brier `0.1455`, Log-loss `0.4413`, ECE `0.0297`, Cal Slope `1.2132`, Cal Intercept `0.2758`.
- **Operating Thresholds:** `threshold_monitor = 0.1790`, `threshold_refer = 0.3408` (sens `0.5976`, spec `0.7975`, PPV `0.4808`, NPV `0.8633`, referrals/100 = `29.7`).
- **Mondrian Conformal (`alpha = 0.10`, target `90%` coverage):** Overall **`90.10%`** (`class 0`: **`90.06%`**, `class 1`: **`90.24%`**), empty sets **`0.0%`**, singleton predictions **`58.28%`**, honest abstention (`needs_specialist_review`) **`41.72%`**.
- **Head 2 (`next DAZ < -2.0` Severe Delay, prev `4.47%`):** Test AUROC **`0.8430`**, AUPRC `0.2321`, Brier **`0.0387`**, ECE `0.0090` (at `0.15`: spec `0.9676`, NPV `0.9643`, referrals/100 = `4.1`).
- **Head 3 (Continuous `next DAZ` Forecaster):** RMSE **`0.9344`**, MAE **`0.7518`**, 90% conformal interval half-width **`±1.4776 SD`**, empirical test coverage **`88.34%`**.

## 7. Subgroup Fairness Audit (Held-Out Test Set)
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

> **Known Limitations:** Low-prevalence cohorts (`COL`, `JAM`, `ZAF`) have very few positive events at the pooled threshold `0.3408`, illustrating why **per-country intercept recalibration and threshold tuning** are mandatory before local deployment. `ZAF` discrimination remains weak (`0.5688` LOCO / `0.4987` small test slice) and `preterm` ECE (`0.1163`, `n=122`) needs larger external cohorts (e.g., MICS, MAL-ED, Young Lives, WHO GSED validation data).

## 8. Global TreeSHAP Importance (`HistGradientBoosting`)
1. `age_months` (`0.7209`, 34.4%)
2. `min_historical_daz` (`0.3476`, 16.6%)
3. `res_gross_motor` (`0.2244`, 10.7%)
4. `res_language` (`0.2110`, 10.1%)
5. `res_social_cognitive` (`0.1638`, 7.8%)
6. `current_daz_corrected` (`0.1406`, 6.7%)

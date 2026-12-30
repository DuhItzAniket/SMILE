# Model Card — `smile-global-prognostic-v2.0.0` (TRIPOD+AI)

## 1. Model Details
- **Model ID:** `smile-global-prognostic-v2.0.0`
- **Family:** `HistGradientBoostingClassifier` (monotone-constrained, country-balanced sample weights) + Platt logistic calibration + Mondrian class-conditional conformal prediction (`alpha = 0.10`)
- **Runtime Artifact:** `backend/app/artifacts/prognostic_model.onnx` (73,064 bytes; max `|p_onnx - p_sklearn| = 7.59e-08`)
- **Metadata / Calibration Bundle:** `backend/app/artifacts/model_bundle.json`
- **Intended Use:** Research & decision-support triage aid estimating prospective risk that a child's **next-visit preterm-corrected DAZ** (gap ≥ 30 days) falls below `−1.0 SD`. **Not a diagnostic device.** Non-overridable clinical red flags always take precedence.
- **Out-of-Scope Uses:** Autonomous diagnosis; autism classification from photos/faces; replacing clinician evaluation; deployment without local validation and ethics/regulatory review.

## 2. Training & Evaluation Data
- **Source:** `childdevdata` v1.1.0 (CC BY 4.0, DOI `10.5281/zenodo.4700229`), harmonized onto the WHO GSED D-score / DAZ scale (`key = gsed2406`, `population = preliminary_standards`)
- **Raw Visits Scored:** 28,465 visits across 10,831 unique children and 8 countries (`CHL`, `CHN`, `COL`, `ECU`, `JAM`, `MDG`, `NLD`, `ZAF`)
- **Prospective Longitudinal Transitions (`gap >= 30d`, `n_items >= 4`):** **13,746 pairs** across **3,445 children** and **4 countries** (`COL: 591`, `JAM: 446`, `NLD: 12,182`, `ZAF: 527`)
- **Target:** `y_at_risk = 1[next_daz_corrected < -1.0]` (pooled prevalence: `22.59%`)
- **Splits:**
  - Protocol 1: 5-fold `GroupKFold` strictly grouped by `child_uid`
  - Protocol 2: Leave-One-Country-Out (LOCO) external validation (zero-shot & intercept-recalibrated)
  - Held-out test split: 70% train / 15% calibration (split 50/50 Platt vs Mondrian) / 15% test (`2,102` transitions, `517` unique children)

## 3. Predictors (11 Protocol-Free, Instrument-Invariant Clinical Features)
`age_months`, `sex_male`, `is_preterm` (`+1`), `current_daz` (`−1`), `current_daz_corrected` (`−1`), `res_language` (`−1`), `res_fine_motor` (`−1`), `res_gross_motor` (`−1`), `res_social_cognitive` (`−1`), `daz_slope_per_year` (`−1`), `min_historical_daz` (`−1`).

- **Excluded by design:** Country/cohort IDs, future visit information, and protocol-shortcut variables (`horizon_months`, `gagebrth_days_imputed`, `gagebrth_missing`, `current_d`, `current_sem`, `n_items`, `pass_proportion`, `has_prior_visit`).
- **Neutral Defaults:** `0.0` for missing domain residuals and first-visit `daz_slope_per_year` (representing zero deviation from age norm / flat trajectory).

## 4. Shortcut-Feature Discovery (Why 19 Features Failed)
In our initial 19-feature ablation, protocol metadata acted as cohort shortcuts separating `NLD` (88.6% of pairs, `n_items` 4–13, mean horizon 3.5 mo, 25.2% prevalence) from `COL/JAM/ZAF` (`n_items` 22–92, mean horizon 10.6–18.8 mo, 1.4–4.2% prevalence):
- **Naive 19-feature LOCO:** pooled AUROC = **`0.5284`**, `NLD` AUROC = **`0.4980`** (macro = `0.7204`).
- **11 invariant features + country-balanced weights + monotonicity:** pooled zero-shot AUROC = **`0.7317`** (`0.7445` recalibrated), `NLD` AUROC = **`0.7122`** (macro = **`0.7484`**).

## 5. Model Ladder Results (Measured)

### 5-Fold Child-Grouped Cross-Validation
| Model | AUROC | AUPRC | Brier | ECE |
|---|---:|---:|---:|---:|
| `rule_baseline` (`-current_daz_corrected`) | 0.7196 | 0.4365 | 0.1705 | 0.1049 |
| `regularized_logistic` | 0.7833 | 0.4879 | 0.1442 | 0.0191 |
| **`hist_gbdt_monotone` (shipped)** | **0.7981** | **0.5022** | **0.1405** | **0.0075** |
| `lightgbm_monotone` | 0.7989 | 0.5046 | 0.1402 | 0.0079 |

### Leave-One-Country-Out (LOCO) External Validation
| Model | Macro AUROC | Pooled Zero-Shot AUROC | Pooled Recalibrated AUROC | Brier (Zero → Recal) | ECE (Zero → Recal) |
|---|---:|---:|---:|---:|---:|
| `rule_baseline` | 0.7871 | 0.7196 | 0.7196 | 0.1705 → 0.1705 | 0.1049 → 0.1049 |
| `regularized_logistic` | 0.7082 | 0.5213 | 0.5462 | 0.2182 → 0.2288 | 0.1888 → 0.1699 |
| **`hist_gbdt_monotone`** | **0.7484** | **0.7317** | **0.7445** | **0.1913 → 0.1523** | **0.1663 → 0.0286** |
| `lightgbm_monotone` | 0.7518 | 0.7414 | 0.7545 | 0.1965 → 0.1508 | 0.1775 → 0.0144 |

**Per-country LOCO (`hist_gbdt_monotone`):**
| Held-out Country | n | Prev. | Rule AUROC | HGB AUROC | LGB AUROC | Brier (Zero → Recal) | ECE (Zero → Recal) |
|---|---:|---:|---:|---:|---:|---:|---:|
| `COL` | 591 | 2.0% | 0.8889 | 0.8489 | 0.8490 | 0.0184 → 0.0175 | 0.0279 → 0.0062 |
| `JAM` | 446 | 1.4% | 0.9426 | 0.8686 | 0.8640 | 0.0137 → 0.0129 | 0.0232 → 0.0005 |
| `NLD` | 12,182 | 25.2% | 0.7014 | 0.7122 | 0.7239 | 0.2125 → 0.1684 | 0.1875 → 0.0312 |
| `ZAF` | 527 | 4.2% | 0.6153 | 0.5639 | 0.5703 | 0.0451 → 0.0496 | 0.0452 → 0.0481 |

- **Label-permutation sanity test AUROC:** `0.5080` (no leakage).

## 6. Held-Out Test Calibration, Thresholds & Mondrian Conformal Prediction
- **Test set (`n = 2,102`, 517 children, prev `23.88%`):** AUROC **`0.7951`**, AUPRC `0.5207`, Brier `0.1460`, Log-loss `0.4432`, ECE `0.0314`, Cal Slope `1.2078`, Cal Intercept `0.2563`.
- **Operating Thresholds:** `threshold_monitor = 0.1881`, `threshold_refer = 0.3444` (at `0.3444`: sensitivity `0.5896`, specificity `0.7987`, PPV `0.4790`, NPV `0.8612`, referrals/100 = `29.4`).
- **Mondrian Conformal (`alpha = 0.10`, target `90%` coverage):**
  - Overall coverage: **`90.15%`** (`class 0`: **`89.56%`**, `class 1`: **`92.03%`**)
  - Empty sets: **`0.0%`**
  - Singleton predictions: **`55.61%`** | Honest abstention (`needs_specialist_review`): **`44.39%`**

## 7. Subgroup Fairness Audit (Held-Out Test Set)
| Dimension | Group | n | Prev. | AUROC | ECE | Sens @ 0.344 | Spec @ 0.344 |
|---|---|---:|---:|---:|---:|---:|---:|
| Sex | `female` | 1,024 | 20.8% | 0.8047 | 0.0278 | 0.5305 | 0.8348 |
| Sex | `male` | 1,078 | 26.8% | 0.7827 | 0.0376 | 0.6332 | 0.7617 |
| Age band | `0-12m` | 1,251 | 32.1% | 0.7286 | 0.0369 | 0.6584 | 0.6529 |
| Age band | `12-24m` | 840 | 12.0% | 0.8160 | 0.0278 | 0.3168 | 0.9635 |
| Preterm | `preterm` | 122 | 19.7% | 0.8455 | 0.0566 | 0.6250 | 0.8469 |
| Preterm | `term_or_unknown` | 1,980 | 24.1% | 0.7917 | 0.0308 | 0.5879 | 0.7956 |
| Country | `NLD` | 1,865 | 26.5% | 0.7704 | 0.0334 | 0.5980 | 0.7657 |
| Country | `COL` | 89 | 2.3% | 0.9655 | 0.0231 | 0.0000 | 1.0000 |
| Country | `ZAF` | 82 | 6.1% | 0.5506 | 0.0283 | 0.0000 | 0.9870 |

> **Known Fairness & Calibration Limitations:** Low-prevalence cohorts (`COL`, `JAM`, `ZAF`) have very few positive events at the pooled threshold `0.3444`, illustrating why **per-country intercept recalibration and threshold tuning** are mandatory before local deployment. `ZAF` discrimination is weak (`0.5639` LOCO) and requires additional South African / LMIC cohort data (e.g., MICS, MAL-ED, GSED validation sets).

## 8. Global TreeSHAP Importance (`HistGradientBoosting`)
1. `age_months` (`0.7209`, 34.4%)
2. `min_historical_daz` (`0.3476`, 16.6%)
3. `res_gross_motor` (`0.2244`, 10.7%)
4. `res_language` (`0.2110`, 10.1%)
5. `res_social_cognitive` (`0.1638`, 7.8%)
6. `current_daz_corrected` (`0.1406`, 6.7%)

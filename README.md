<p align="center">
  <img src="docs/assets/smile-banner.png" alt="SMILE — Smart Monitoring & Intelligent Learning Environment" width="100%"/>
</p>

<p align="center">
  <a href="https://github.com/DuhItzAniket/SMILE/actions/workflows/ci.yml"><img alt="CI" src="https://github.com/DuhItzAniket/SMILE/actions/workflows/ci.yml/badge.svg"/></a>
  <a href="https://colab.research.google.com/github/DuhItzAniket/SMILE/blob/main/notebooks/SMILE_Colab_L4_Foundation_65M.ipynb"><img alt="Open In Colab" src="https://colab.research.google.com/assets/colab-badge.svg"/></a>
  <img alt="SMILE-FM" src="https://img.shields.io/badge/SMILE--FM-65.0M%20params-4A3322?style=flat-square"/>
  <img alt="Corpus" src="https://img.shields.io/badge/corpus-363K%20real%20rows%20%C2%B7%2015%20sources-6B4735?style=flat-square"/>
  <img alt="Edge ONNX" src="https://img.shields.io/badge/Edge%20ONNX-627%20KB%20CPU-2B5E49?style=flat-square&logo=onnx&logoColor=white"/>
  <img alt="Python" src="https://img.shields.io/badge/Python-FastAPI-4A3322?style=flat-square&logo=python&logoColor=FFFDF9"/>
  <img alt="React" src="https://img.shields.io/badge/React-Offline%20PWA-73563D?style=flat-square&logo=react&logoColor=FFFDF9"/>
  <img alt="HL7 FHIR R4" src="https://img.shields.io/badge/HL7%20FHIR-R4-8B6F54?style=flat-square"/>
  <img alt="WHO GSED" src="https://img.shields.io/badge/WHO%20GSED-D--score-2B5E49?style=flat-square"/>
  <img alt="Languages" src="https://img.shields.io/badge/i18n-7%20langs%20%28RTL%29-A86B19?style=flat-square"/>
  <img alt="Tests" src="https://img.shields.io/badge/pytest-33%2F33%20passing-2B5E49?style=flat-square"/>
  <img alt="License" src="https://img.shields.io/badge/data-CC%20BY%204.0%20%7C%20CC0%20%7C%20PD-6B5646?style=flat-square"/>
</p>

<p align="center">
  <b>SMILE</b> (<i>Smart Monitoring &amp; Intelligent Learning Environment</i>) is a global, open-source, HL7 FHIR R4-native, offline-first Early Childhood Development &amp; Child Nutrition (0–72 months) platform featuring a <b>65.01M-parameter global foundation teacher (<code>SMILE-FM-65M</code>)</b> trained on an NVIDIA L4 GPU over <b>363,399 real empirical records</b>, paired with a shipped <b>627 KB</b> calibrated multi-head ONNX edge ensemble, exact WHO psychometric parity, non-overridable clinical safety rules, hardened authentication, and a Warm Ivory &amp; Espresso editorial interface.
</p>

---

> [!IMPORTANT]
> **Clinical Safety Notice:** SMILE is **decision support, not a medical diagnosis**. Deterministic clinical red flags (skill regression, SAM, severe anemia, extreme head circumference, overdue WHO motor windows, M-CHAT-R ≥ 8, severe DAZ delay) **always trigger referral** and can never be overridden by ML.

## What SMILE Delivers

| Capability | Implementation |
|---|---|
| **Two-Tier Global AI (`SMILE-FM-65M` + Edge ONNX)** | **Tier 1 (Foundation Teacher):** `SMILE-FM-65M` (**65,012,060 active trainable params**, 8-layer Pre-RMSNorm SwiGLU Transformer, 4,608 clinical/GSED/country tokens, 5 heads + monotonic safety skips) — **audit-cleaned NVIDIA L4 GPU run** (`0.7890` GroupCV, `0.8454` Severe Delay, **`0.8663`** zero-shot ZAF MDAT, `0.7615` Macro LOCO, **`71.82 MB` INT8 ONNX** with `0` country-context tokens & post-INT8 ECE `0.0334`). **Tier 2 (Shipped Edge Student):** **627 KB** 3-head Stacked Monotone GBDT ONNX bundle (`CatBoost 0.7637 + LightGBM 0.2363`, pure `onnxruntime` CPU). |
| **Global Psychometric Core (`smile-core`)** | Exact `D-score/dscore` Rasch EAP & BCT/LMS DAZ parity (`gsed2406`, `gsed2510`, `dutch`, `gcdg`) extended seamlessly across **0–72 months**, WHO 2006 LMS growth z-scores (±0.7 cm position adjustment, finite/non-negative guards), AAP/WHO 24-month preterm corrected age, M-CHAT-R (reverse items 2/5/12), WHO 6 motor windows, and PHQ-2. |
| **Honest Uncertainty & Safety** | Platt calibration + Mondrian class-conditional conformal prediction (`90.1%` edge empirical coverage, `90.68%` post-INT8 FM-65M unseen coverage, `0.0%` empty sets). Ambiguous sets abstain to `needs_specialist_review`; monotone late fusion supports all four clinical tiers (`typical`, `monitor`, `needs_specialist_review`, `refer`). |
| **Adaptive Testing (CAT)** | Domain-balanced Rasch Fisher-information selection cuts the 136-item WHO GSED Short Form (`gs1`) down to **12 items (91.2% fewer questions)** while keeping `r = 0.9933`; offline field visits automatically select an **age-centered, domain-balanced 12-item checklist**. |
| **Hardened Auth & Privacy** | Argon2id (`64 MiB, t=3, p=4`, transparent rehash), password-strength policy, PyJWT 30m access + 7d rotating refresh tokens with **JTI revocation** and `pwd_ts` invalidation on password change, unprivileged-only self-registration (`403` on privileged roles, `409` on duplicate email), child-level RBAC ownership, brute-force lockout (**HTTP 429** after 5 failures), fail-fast `SMILE_SECRET_KEY` check in production, **DPDP §9 / GDPR Art. 8–9 tiered consent (`HTTP 403` gate incl. FHIR `$everything`)**, zero raw child video upload, and a **SHA-256 hash-chained audit ledger**. |
| **Grounded Nurturing Care Co-Pilot** | Pre-retrieval deterministic IMCI / regression / crisis danger-sign interceptor across **all 7 languages** (`en`, `es`, `fr`, `ar`, `hi`, `te`, `sw`) before retrieval from approved WHO, UNICEF, CDC, and M-CHAT-R passages. Never generates diagnoses. |
| **Offline-First 7-Language PWA** | React 18 + Vite + Tailwind CSS + Recharts + jsPDF styled in a refined **Warm Ivory & Espresso/Walnut** editorial clinical palette with Service Worker shell caching, IndexedDB outbox queue (poison-pill isolated idempotent batch sync + automatic referral creation + clear-on-logout), Web Speech TTS, PDF passport export, and RTL Arabic support. |
| **HL7 FHIR R4 & DHIS2 Export** | Native `Patient/$everything` (relative `fullUrl`s, `Consent.category`, consent-gated), `Questionnaire/gsed-sf` (136 items, `400` on invalid keys), `Observation`, `Consent`, `RiskAssessment`, `CarePlan`, `ServiceRequest`, `Provenance`, and `k ≥ 5` small-cell + complementary-suppressed `SMILE_ECD_MONTHLY` DHIS2 aggregate export. |

---

## SMILE-FM-65M (65.01M Parameters) — Audit-Cleaned NVIDIA L4 GPU Run

> **Verified Training Run:** Pretrained for **12 epochs** (`3,227.1 s` / ~54 min, `bf16` + Flash SDPA) on **363,399 real empirical records** (**345,765 unique `group_id`s**, **3,650,047 observed tokens**, `0` synthetic rows) with a strict **child-grouped 95/5 split (`0` child overlap)**, then fine-tuned on **13,746 de-biased longitudinal transitions** (`0` country-context tokens, inverse-country weighting, internal `StratifiedGroupKFold` early stopping). Stage 1 descended monotonically through Epoch 12 (`train -0.9313 → -1.5158`, `val -1.3926 → -1.5432`, `val_child -0.9305 → -1.3441`, malnutrition BCE `0.0079 → 0.0044`). **All `65,012,060` parameters** pass an automated backward gradient audit.

- **Executed Colab Notebook:** [![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/drive/1M8MP8fAmv6BSAYWIkVlqovGU1jiU2pN5) · [GitHub Executed Notebook](notebooks/SMILE_Colab_L4_Foundation_65M.ipynb) · [Google Drive Checkpoints (`SMILE_FM_65M`: `71.82 MB` INT8 ONNX · `124.03 MB` FP16 `.pt`)](https://drive.google.com/drive/folders/1OkJRUvM7PjWPNxnXVPi8IxvXbEHThpZW)

### Measured Two-Tier Benchmark (`SMILE-FM-65M` Cleaned L4 vs Shipped `627 KB` Edge Student)

| Benchmark | `SMILE-FM-65M` (`65.012M` · `71.82 MB` INT8 ONNX) | Edge Student (`627 KB` Stacked Monotone ONNX) | Key Takeaway |
|---|---:|---:|---|
| **5-Fold GroupCV AUROC / Severe** | `0.7890` / **`0.8454`** | **`0.8001`** / `0.8430` *(test)* | **FM-65M leads Severe Delay** (`+0.0124` vs initial run) |
| **4-Country Macro LOCO AUROC** | `0.7615` | **`0.7640`** | Virtual parity without `va_idx` peeking or epi shortcuts |
| **LOCO Per-Country (`COL / JAM / ZAF / NLD`)** | `0.8574` / **`0.9155`** / **`0.6045`** / `0.6685` | **`0.8719`** / `0.8689` / `0.5688` / **`0.7464`** | FM-65M leads `JAM` & `ZAF`; `NLD` holdout leaves 1,564 rows |
| **LOCO Pooled Zero-Shot AUROC** | `0.7041` | **`0.7635`** (`0.7740` recal.) | Edge stronger under `NLD` holdout imbalance |
| **Trajectory RMSE / MAE (`next DAZ`)** | `0.9628` / `0.7765` | **`0.9344` / `0.7518`** | Inverse-country weights trade `NLD` RMSE |
| **Zero-Shot ZAF Limpopo MDAT (`n=1,095`)** | **`0.8663`** *(Transformer only)* · `1.0000` *(tautological mono skip)* | n/a | **`+0.1121` cross-instrument jump** vs initial `0.7542` |

<p align="center">
  <img src="docs/assets/smile-fm-stage1-curves.png" alt="SMILE-FM-65M Stage 1 Pretraining Curves on NVIDIA L4 GPU" width="49%"/>
  <img src="docs/assets/smile-fm-stage2-eval.png" alt="SMILE-FM-65M vs Shipped 627 KB Edge ONNX Ensemble" width="49%"/>
</p>

### Independent Generalization, Overfitting, Calibration & Distillation Audit

All diagnostics below are computed directly on exported ONNX artifacts and held-out child splits (`backend/app/artifacts/model_diagnostics_report.json`) — zero cherry-picking:

| Audit Check | Measured Result | Engineering Status / Takeaway |
|---|---|---|
| **Edge Student Overfitting (`Train → CV → Test`)** | `0.8029 → 0.8001 → 0.7974` (**`Δ = +0.0055`**) | Well-regularized; virtually zero overfitting (`label permutation = 0.5080`) |
| **Edge `12–24m` Threshold Sensitivity (`n=840`)** | AUROC **`0.8274`** · `30.7%` sens @ `0.3408` → **`67.3%` sens (`83.5%` spec)** @ `0.1790` | Strong discrimination; pooled threshold under-calls lower-prevalence older toddlers |
| **`ZAF` Longitudinal Ceiling (`n=527`)** | Mean horizon **`14.40 mo`** · `r = 0.1024` (`res_language` 100% missing) | Domain & horizon mismatch explains lower `ZAF` LOCO vs `NLD` (`3.53 mo`, `r = 0.4125`) |
| **`SMILE-FM-65M` Stage 1 Convergence** | Child-grouped `0` overlap · Best val **`-1.5432` at Ep 12** (`val_child -1.3441`) | Monotonic through Ep 12 (`80.52%` macro tables / `19.48%` child rows) |
| **Adversarial Country-Shortcut Test (`NLD → COL`, `n=1,220`)** | **`0` epi tokens in Stage 2** · Mean logit **`-0.0801`** (`24.69% → 22.86%`) | **97.3% sensitivity reduction** vs initial run (`-2.9129` logits) |
| **Post-INT8 Split Calibration (`c_rel`, `n=687`)** | ECE **`0.0375` *(raw)* → `0.0334`** · cov **`90.68%`** (`C0 90.41%`, `C1 91.61%`) | Live CPU ONNX parity within `Δ ≤ 0.0013` of Colab (`bs = 256`) |
| **Strict Zero-Overlap Hybrid Blend (`n=175`)** | Solo Edge **`0.7829` AUROC / `0.5474` AUPRC** vs `20%` FM `0.7807` | Edge student remains primary production engine on disjoint test slice |
| **De-Biased No-Epi KD → 11-Feat Monotone GBDT** | Pooled **`0.7755 → 0.7825`** · Within-`NLD` **`0.7496 → 0.7581`** · AUPRC **`0.4540 → 0.4691`** | Transfers cross-instrument priors cleanly (`0` country-context tokens) |

### Exact Parameter Breakdown (`foundation_model_spec.json`)

| Module | Architecture | Parameters |
|---|---|---:|
| `token_embed` | `4,608` deterministic tokens (`516` clinical/WASH/epi + `3,836` WHO GSED + `256` ISO-3 country) × `d=768` | 3,538,944 |
| `value_encoder` | `64` trainable log-spaced Fourier frequencies + 2-layer GELU MLP + `8` modality embeddings | 696,640 |
| `cls_and_norms` | `[CLS_CLINICAL]`, `[CLS_TRAJECTORY]`, `embed_norm`, `final_norm` (RMSNorm) | 3,072 |
| `transformer_blocks` | `8` Pre-RMSNorm Bidirectional Transformer blocks (`d=768`, `12` heads, SwiGLU `d_ff=2,048`, Flash SDPA; `7,079,424`/block) | 56,635,392 |
| `cross_modal_pooler` | Gated residual interaction over `[CLS_CLINICAL]` & `[CLS_TRAJECTORY]` | 2,361,600 |
| `task_heads_and_mono_skips` | 5 heads (`mcm`, `malnutrition`, `at_risk`, `severe`, `trajectory`) + 2 `MonotonicClinicalSafetySkip` modules | 1,776,412 |
| **Total Active Trainable** | **100% gradient-verified (PyTorch → dynamic INT8 ONNX CPU loader)** | **65,012,060** |

### Verified 15-Source Open Global Corpus (`foundation_corpus_summary.json`)

**Totals:** **`363,399` real records** · **`3,650,047` observed tokens** · Stunting **`28,021`** · Wasting **`17,276`** · Anemia **`21,700`** · Underweight **`17,502`** · Dev. Delay **`27,427`** · Epi/Humanitarian Burden **`292,301`**

| Source | Scope / Agency | Records | Avg Tokens | License | DOI / Source |
|---|---|---:|---:|---|---|
| `childdevdata` | 8 countries (WHO GSED items, 10 cohorts) | 28,465 | 22.09 | CC BY 4.0 | `10.5281/zenodo.4700229` |
| `cdc_nhanes_2011_2023` | USA (CDC, 5 cycles, anthropometry + Hb) | 18,549 | 12.38 | US Public Domain | `wwwn.cdc.gov/nchs/nhanes/` |
| `zenodo_drc_dhs_2023_24` | COD (DHS 2023–24 child malnutrition) | 10,745 | 14.50 | CC BY 4.0 | `10.5281/zenodo.23866748` |
| `zenodo_chn_qinghai_yyb` | CHN (Qinghai 6–23m anemia & stunting) | 8,421 | 10.98 | CC0 | `10.5281/zenodo.5023569` |
| `zenodo_mmr_stunting_wash` | MMR (under-5 stunting & WASH) | 1,207 | 8.29 | CC0 | `10.5281/zenodo.10015315` |
| `zenodo_nga_double_burden` | NGA (2 states double burden of malnutrition) | 1,200 | 13.98 | CC0 | `10.5281/zenodo.5567910` |
| `zenodo_zaf_limpopo_chw_ecd` | ZAF (Limpopo CHW ECD RCT · held-out zero-shot `MDAT DAZ`) | 1,095 | 13.79 | CC0 | `10.5281/zenodo.7826761` |
| `zenodo_mli_irc_cmam` | MLI (IRC CMAM acute malnutrition relapse) | 420 | 16.01 | CC BY 4.0 | `10.5281/zenodo.7938179` |
| `zenodo_zmb_chw_bsid` | ZMB (CHW screening & parenting RCT, BSID/MICS) | 377 | 11.77 | CC0 | `10.5281/zenodo.4947709` |
| `zenodo_tza_arusha_endip` | TZA (Arusha ENDIP undernutrition survey) | 306 | 14.00 | CC BY 4.0 | `10.5281/zenodo.22209146` |
| `unicef_sdmx_nutrition` | 219 economies (UNICEF SDMX nutrition) | 251,822 | 9.00 | CC BY 4.0 | `sdmx.data.unicef.org` |
| `unicef_sdmx_ecd` | 228 economies (UNICEF SDMX ECDI/ECDI2030) | 12,600 | 8.00 | CC BY 4.0 | `sdmx.data.unicef.org` |
| `ifrc_redcross_appeals` | 165 countries (IFRC Red Cross / Red Crescent) | 3,330 | 5.84 | CC BY 4.0 / IFRC | `data.humdata.org` |
| `hdx_ipc_acute_malnutrition` | `SOM, MOZ, HTI, SSD` (UN OCHA HDX IPC) | 487 | 4.17 | CC BY 4.0 / IPC | `data.humdata.org` |
| `unicef_who_wb_jme_2025` | Global (UNICEF/WHO/WB JME 2025) | 24,375 | 4.00 | CC BY 4.0 | `10.5281/zenodo.18851525` |

---

## System Architecture

<p align="center">
  <img src="docs/assets/smile-architecture.png" alt="SMILE 5-Layer Clinical AI and Interoperability Architecture" width="100%"/>
</p>

### Clinical Decision & Safety Fusion Flow

```mermaid
flowchart LR
    A["Child Visit Input (Online or IndexedDB Offline)"] --> B["Preterm-Corrected Age & WHO 2006 LMS Growth"]
    B --> C["WHO GSED D-score / DAZ + 12-Item Adaptive CAT"]
    C --> D{"Non-Overridable Red Flag?"}
    D -- "Yes (Regression / SAM / M-CHAT>=8)" --> R["REFER (Urgent / Priority)"]
    D -- "No" --> E{"Consent: ai_triage?"}
    E -- "Off or shadow mode" --> F["Deterministic Rule Triage"]
    E -- "Active" --> G["Stacked Monotone ONNX Ensemble (3 Heads)"]
    G --> H{"Mondrian 90% Conformal Set"}
    H -- "p_cal >= 0.3408 or high-only" --> R
    H -- "Abstained in [0.1790, 0.3408)" --> S["Needs Specialist Review"]
    H -- "Non-abstained >= 0.1790 or typical-abstained" --> W["Monitor (Follow-up)"]
    H -- "Low Risk" --> M["Typical"]
    R --> N["CarePlan + FHIR R4 + SHA-256 Audit"]
    S --> N
    W --> N
    M --> N
    F --> N
```

---

## Verified Scientific Evidence (All Metrics Reproducible from Disk)

### Study 1 — Legacy Synthetic Hackathon Dataset Forensic Leakage Audit
`dataset/ECD Data sets.xlsx` is preserved **strictly for reproducing this leakage audit** and is never used for training clinical models.

| Audit Check | Measured Finding |
|---|---|
| Actual rows vs legacy paper claim | **1,000 rows** (vs 2,000 claimed; `Low: 713 / Medium: 279 / High: 8`) |
| Exact deterministic target formula match | **1,000 / 1,000 (100.0%)** |
| `age_months` vs `dob` Pearson correlation | **`r = 0.0054`** (uncorrelated synthetic columns) |
| Cross-sheet `autism_risk` disagreement | **`38.6%`** |
| `num_delays` vs `developmental_status` mismatch | **`48.9%`** |

| Feature-Removal Waterfall (5-fold CV) | Features | Accuracy | Macro F1 | AUROC (Med+High vs Low) |
|---|---:|---:|---:|---:|
| Stage 0: Full legacy features (formula inputs present) | 46 | 0.9820 | 0.6535 | **0.9967** |
| Stage 1: Drop neuro-behavioral risk classes | 39 | 0.6860 | 0.3757 | **0.5988** |
| Stage 2: Upstream features only (all formula inputs dropped) | 33 | 0.6510 | 0.3137 | **0.4776** *(chance)* |

---

### Study 2 — Shipped Edge Student Benchmark (`627 KB` ONNX)
Trained strictly on open **`childdevdata`** (CC BY 4.0, DOI `10.5281/zenodo.4700229`): **28,465 visits, 10,831 children, 8 countries** (`CHL`, `CHN`, `COL`, `ECU`, `JAM`, `MDG`, `NLD`, `ZAF`), yielding **13,746 prospective longitudinal pairs** across **3,445 children and 4 countries** (`COL: 591`, `JAM: 446`, `NLD: 12,182`, `ZAF: 527`). Vectorized vs scalar EAP max difference: **`0.000000`**.

> **Shortcut Discovery:** Our naive 19-feature ablation suffered severe cohort-shortcut collapse under Leave-One-Country-Out validation (**pooled AUROC `0.5284`**, `NLD 0.4980`). Removing 8 protocol-shortcut columns (`horizon_months`, `gagebrth_days_imputed`, `gagebrth_missing`, `current_d`, `current_sem`, `n_items`, `pass_proportion`, `has_prior_visit`), applying neutral defaults (`0.0`), country-balanced sample weights, and monotonicity constraints recovered genuine cross-country signal.

#### 6-Model Ladder (Head 1: Next-Visit Corrected `DAZ < −1.0`, gap ≥ 30 days)

| Model | CV AUROC | CV AUPRC | CV Brier | CV ECE | LOCO Zero-Shot | LOCO Recal. | LOCO Macro |
|---|---:|---:|---:|---:|---:|---:|---:|
| `rule_baseline` (`-current_daz_corrected`) | 0.7196 | 0.4365 | 0.1705 | 0.1049 | 0.7196 | 0.7196 | 0.7871 |
| `regularized_logistic` | 0.7833 | 0.4879 | 0.1442 | 0.0191 | 0.5213 | 0.5462 | 0.7082 |
| `hist_gbdt_monotone` | 0.7981 | 0.5022 | 0.1405 | 0.0075 | 0.7317 | 0.7445 | 0.7484 |
| `lightgbm_monotone` | 0.7989 | 0.5046 | 0.1402 | 0.0079 | 0.7414 | 0.7545 | 0.7518 |
| `catboost_monotone` *(w = 0.7637)* | 0.7999 | 0.5083 | 0.1399 | 0.0098 | 0.7664 | 0.7765 | 0.7667 |
| **`stacked_monotone_ensemble` (shipped)** | **0.8001** | **0.5083** | **0.1399** | **0.0089** | **0.7635** | **0.7740** | **0.7640** |

- **Per-country LOCO AUROC (Ensemble vs Rule):** `COL` `0.8719` (`n=591`, rule `0.8889`) · `JAM` `0.8689` (`n=446`, rule `0.9426`) · `NLD` `0.7464` (`n=12,182`, rule `0.7014`) · `ZAF` `0.5688` (`n=527`, rule `0.6153`).
- **Label-permutation sanity test:** AUROC **`0.5080`** (no leakage).
- **Held-out Test (`n = 2,102`, 517 children):** Head 1 AUROC **`0.7974`**, Brier `0.1455`, ECE `0.0297`, Mondrian 90% coverage **`90.10%`** (`class 0: 90.06%`, `class 1: 90.24%`, abstention `41.72%`, empty sets `0.0%`).
- **Head 2 — Severe Delay (`next DAZ < −2.0`):** Test AUROC **`0.8430`**, Brier **`0.0387`**, ECE **`0.0090`**.
- **Head 3 — Continuous Next-Visit DAZ Forecaster:** RMSE **`0.9344`**, MAE **`0.7518`**, 90% PI half-width **`±1.4776 SD`**, empirical coverage **`88.34%`**.
- **Honest Limitation:** `ZAF` LOCO discrimination (`0.5688` edge / `0.6045` FM-65M) and small-test `preterm` ECE (`0.1163`, `n=122`) motivate region-specific recalibration cohorts. See [`docs/MODEL_CARD.md`](docs/MODEL_CARD.md).

---

### Study 3 — WHO GSED Short Form (`gs1`) Adaptive Testing (CAT) Simulation
Simulated across `n = 400` multi-country children and all `136` calibrated `gs1` items (`gsed2510`):

| Strategy | Mean Items | Items Saved | Pearson *r* vs Full 136 | RMSE (D-score pts) |
|---|---:|---:|---:|---:|
| Full GSED Short Form (`gs1`) | 136.0 | 0.0% | 1.0000 | 0.000 |
| **Adaptive CAT (≤12 items, target SEM 1.5)** | **12.0** | **91.2%** | **0.9933** | **1.614** |
| Adaptive CAT (8 items) | 8.0 | 94.1% | 0.9893 | 2.042 |
| Random 8-item baseline | 8.0 | 94.1% | 0.9746 | 3.169 |

---

## Google Colab L4 GPU Training Tracks

| Track | Model | Notebook | Status & Drive Artifacts |
|---|---|---|---|
| **Foundation Model** | **`SMILE-FM-65M`** (`65.012M` active params, 15 sources / `363,399` rows) | [`SMILE_Colab_L4_Foundation_65M.ipynb`](notebooks/SMILE_Colab_L4_Foundation_65M.ipynb) · [![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/drive/1M8MP8fAmv6BSAYWIkVlqovGU1jiU2pN5) | **Cleaned L4 Run (`0.7890` GroupCV · `0.8454` Severe · `0.8663` ZAF MDAT · post-INT8 ECE `0.0334`)** · [Drive `SMILE_FM_65M`](https://drive.google.com/drive/folders/1OkJRUvM7PjWPNxnXVPi8IxvXbEHThpZW) |
| **GBDT / Tabular Benchmark** | CatBoost / LightGBM / CUDA XGBoost (`13,746` pairs) | [`SMILE_Colab_L4_SOTA_Training.ipynb`](notebooks/SMILE_Colab_L4_SOTA_Training.ipynb) · [Drive Copy](https://colab.research.google.com/drive/1xbP6H3rc7Z7Y7C_CqGYqRuuMEsPz9ev8) | Verified on L4 (`catboost_monotone` macro LOCO **`0.7688`**) |

---

## Quickstart

### Option A — Local Development
```bash
git clone https://github.com/DuhItzAniket/SMILE.git
cd SMILE

# 1. Python environment + editable smile-core
pip install -r backend/requirements.txt
pip install --no-build-isolation --no-deps -e packages/smile-core

# 2. Optional (for SMILE-FM-65M architecture & export tests)
pip install --index-url https://download.pytorch.org/whl/cpu torch onnx

# 3. Verify test suite (smile-core + backend E2E + security + foundation model)
PYTHONPATH=backend pytest packages/smile-core/tests backend/tests -v

# 4. Run API server (SQLite WAL seeded automatically in dev)
cp .env.example .env
PYTHONPATH=backend uvicorn app.main:app --app-dir backend --host 127.0.0.1 --port 8000

# 5. Run React PWA in a second terminal
npm --prefix frontend install
npm --prefix frontend run dev   # http://127.0.0.1:5173
```

### Option B — Docker Compose (PostgreSQL 16 + FastAPI + Nginx PWA)
```bash
cp .env.example .env   # set a 32+ char SMILE_SECRET_KEY in production!
docker compose up --build
```

### Demo Accounts (disabled automatically when `SMILE_ENV=production` & `SMILE_SEED_DEMO=false`)
- **Password:** `SmileDemo!2026`
- **Personas:** `chw_demo` (India · offline visits & CAT), `parent_demo` (Kenya · passport & Co-Pilot), `clinician_demo` (Global · outcomes & FHIR), `supervisor_demo` (Global · equity & benchmarks), `admin`.

### Reproducing the Research & Foundation Model Pipelines
```bash
python research/global_model/download_data.py                        # Fetches D-score, WHO LMS, childdevdata (CC BY 4.0)
python research/audit/run_leakage_audit.py                           # Study 1 leakage waterfall
python research/global_model/harmonize.py                            # Harmonizes 28,465 visits & 13,746 pairs
python research/global_model/train_trajectories.py                   # Global D-score centiles (0–48 mo)
python research/global_model/simulate_cat.py                         # Study 3 CAT simulation
python research/global_model/train_prognostic.py                     # Study 2 6-model ladder + 627 KB ONNX heads
python -m research.foundation_model.build_foundation_corpus          # Builds 363,399-row 15-source corpus NPZs
python -m research.foundation_model.model_50m                        # Writes SMILE-FM-65M parameter spec JSON
python -m research.foundation_model.run_diagnostics_and_distillation # Post-INT8 recalibration, overfitting, shortcut & KD audit
```

---

## Security & Privacy Architecture
- **Password Storage:** Argon2id (`memory_cost=64 MiB`, `time_cost=3`, `parallelism=4`) with automatic login-time rehash and 4-rule strength enforcement.
- **Session Lifecycle:** Short-lived JWT access tokens (`30 min`, `iss="smile-api"`), rotating `7 d` refresh tokens, single-use revocation on `/api/auth/refresh`, immediate JTI revocation on `/api/auth/logout` (works even if the access token expired), `pwd_ts` invalidation on password change, and silent frontend refresh interceptor.
- **Abuse & Production Safety:** 5 failed logins trigger a `15 min` lockout (`HTTP 429`) logged to the audit ledger. Privileged self-registration is blocked (`403`). Production refuses to boot without a `≥32`-character `SMILE_SECRET_KEY`.
- **Browser Headers:** `X-Content-Type-Options: nosniff`, `X-Frame-Options: DENY`, `Referrer-Policy`, `Permissions-Policy`, and `Cache-Control: no-store` on `/api/` & `/fhir/`.
- **Child Data Privacy:** Tiered revocable parental consent (DPDP §9 / GDPR Art. 8–9) enforced on pose evaluation, referrals, and FHIR `$everything`; zero raw video storage; no national IDs; `k ≥ 5` + complementary DHIS2 suppression; live tamper detection at `GET /api/audit/verify`.

---

## Project Roadmap

- [x] **Phase 0 — Forensic Audit & Global Re-Architecture**
  - [x] Reproduce Study 1 leakage audit on legacy synthetic workbook (`1000/1000` formula match)
  - [x] Archive legacy regional hackathon prototype separately for transparency and audit reproducibility
- [x] **Phase 1 — Global Psychometric & Growth Core (`smile-core`)**
  - [x] Exact `D-score/dscore` parity across 0–72 months, WHO 2006 LMS growth, preterm corrected age, finite/NaN guards
  - [x] M-CHAT-R, WHO 6 motor windows, PHQ-2, non-overridable red flags, domain-balanced CAT
- [x] **Phase 2 — Multi-Country ML, Multi-Head ONNX & Colab L4 GBDT Track**
  - [x] Harmonize 28,465 visits / 8 countries (`childdevdata`)
  - [x] Eliminate 8 cohort-shortcut features; ship 6-model ladder + 3-head ONNX ensemble (627 KB CPU)
  - [x] Platt calibration, Mondrian 90% conformal abstention, TreeSHAP & fairness audit
  - [x] Complete Google Colab L4 GPU GBDT benchmark run (`catboost_monotone` macro LOCO `0.7688`)
- [x] **Phase 3 — Hardened Backend, FHIR R4 & Offline-First 7-Language PWA**
  - [x] FastAPI + Argon2id + JWT rotation/revocation/`pwd_ts` + lockout + RBAC ownership + SHA-256 audit chain
  - [x] HL7 FHIR R4 endpoints + `k ≥ 5` complementary DHIS2 export + 7-language danger-sign RAG Co-Pilot
  - [x] Warm Ivory & Espresso 7-language RTL PWA, IndexedDB age-centered offline outbox, Security modal, ML Audit dashboard, PDF passport
  - [x] Blind blackbox software, security & ML generalization audits completed and remediated
- [ ] **Phase 4 — `SMILE-FM-65M` Foundation Model & External Multi-Region Validation**
  - [x] Assemble & verify **15-source, 363,399-record real open global corpus**
  - [x] Train, audit, post-INT8 recalibrate & deploy pure-`onnxruntime` **`SMILE-FM-65M` (`65,012,060` active trainable parameters)**
  - [x] Run de-biased no-epi distillation (`0.7755 → 0.7825`) and strict zero-overlap hybrid blend evaluation
  - [x] Re-run GPU pretraining/fine-tuning with child-grouped Stage 1 split, stripped country tokens, and inverse-country weighting
  - [ ] File investigator DUAs for restricted microdata (UNICEF MICS6/7, DHS/NFHS-5, Young Lives, ClinEpiDB MAL-ED, WHO GSED validation data)
- [ ] **Phase 5 — Prospective Field Pilot & Clinical Governance**
  - [ ] Prospective shadow-mode (`SMILE_AI_MODE=shadow`) pilot with Ethics/IRB approval
  - [ ] Full IEC 62304 / ISO 14971 QMS evidence & human-administered CAT field validation
  - [ ] Expand localized audio prompts and low-bandwidth SMS/WhatsApp caregiver nudges

---

## Documentation & Attribution
- [`docs/MODEL_CARD.md`](docs/MODEL_CARD.md) — TRIPOD+AI Two-Tier Model Card (`SMILE-FM-65M` + `627 KB` Edge Student), post-INT8 calibration, overfitting & fairness audit
- [`docs/DATASHEET.md`](docs/DATASHEET.md) — Complete 15-source open corpus table (`363,399` real records), licenses & DOIs
- [`docs/ECD_DAK_FHIR_IG.md`](docs/ECD_DAK_FHIR_IG.md) — ECD Digital Adaptation Kit decision table & HL7 FHIR R4 profile map
- [`docs/ARCHITECTURE_AND_QMS.md`](docs/ARCHITECTURE_AND_QMS.md) — System design, privacy controls & ISO 14971 hazard matrix

> **Data Attribution:** Uses `childdevdata` (van Buuren et al., 2021, CC BY 4.0, DOI `10.5281/zenodo.4700229`), `D-score/dscore` (Apache-2.0), WHO 2006 Child Growth Standards, CDC/NCHS NHANES (`2011–2023`, US Public Domain), UNICEF SDMX Nutrition & ECD (CC BY 4.0), UNICEF/WHO/WB JME 2025 (CC BY 4.0), IFRC Red Cross Global Appeals (HDX), UN OCHA HDX IPC Acute Malnutrition, and 8 Zenodo open LMIC cohorts.

<details>
<summary><b>Legacy Synthetic Hackathon Prototype Notice</b></summary>

The original regional hackathon prototype is archived separately on GitHub for full historical transparency and reproducing Study 1's leakage audit. All reported legacy headline metrics are excluded from SMILE because the synthetic workbook embeds the label formula directly in its input columns.
</details>

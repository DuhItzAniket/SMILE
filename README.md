<p align="center">
  <img src="docs/assets/smile-banner.png" alt="SMILE — Smart Monitoring & Intelligent Learning Environment" width="100%"/>
</p>

<p align="center">
  <a href="https://github.com/DuhItzAniket/SMILE/actions/workflows/ci.yml"><img alt="CI" src="https://github.com/DuhItzAniket/SMILE/actions/workflows/ci.yml/badge.svg"/></a>
  <a href="https://github.com/DuhItzAniket/SMILE/releases/tag/v2.0.0"><img alt="Release" src="https://img.shields.io/badge/release-v2.0.0-0f766e?style=flat-square"/></a>
  <a href="https://colab.research.google.com/github/DuhItzAniket/SMILE/blob/main/notebooks/SMILE_Colab_L4_SOTA_Training.ipynb"><img alt="Open In Colab" src="https://colab.research.google.com/assets/colab-badge.svg"/></a>
  <img alt="Python" src="https://img.shields.io/badge/python-3.12-3776ab?style=flat-square&logo=python&logoColor=white"/>
  <img alt="FastAPI" src="https://img.shields.io/badge/FastAPI-0.115-009688?style=flat-square&logo=fastapi&logoColor=white"/>
  <img alt="React" src="https://img.shields.io/badge/React-18%20PWA-61dafb?style=flat-square&logo=react&logoColor=0f172a"/>
  <img alt="ONNX Runtime" src="https://img.shields.io/badge/ONNX-627%20KB%20CPU-005CED?style=flat-square&logo=onnx&logoColor=white"/>
  <img alt="HL7 FHIR R4" src="https://img.shields.io/badge/HL7%20FHIR-R4%20(4.0.1)-d93b2b?style=flat-square"/>
  <img alt="WHO GSED" src="https://img.shields.io/badge/WHO%20GSED-D--score%20v2.1.0-0093d5?style=flat-square"/>
  <img alt="Languages" src="https://img.shields.io/badge/i18n-7%20langs%20%28RTL%29-f59e0b?style=flat-square"/>
  <img alt="Tests" src="https://img.shields.io/badge/pytest-26%2F26%20passing-10b981?style=flat-square"/>
  <img alt="License" src="https://img.shields.io/badge/data-CC%20BY%204.0%20%7C%20Apache--2.0-64748b?style=flat-square"/>
</p>

<p align="center">
  <b>SMILE</b> (<i>Smart Monitoring &amp; Intelligent Learning Environment</i>) is a global, open, FHIR R4-native, offline-first Early Childhood Development (0–72 months) passport and screening platform built from the ground up with exact WHO psychometric parity, leak-free prognostic AI, non-overridable clinical safety rules, and hardened authentication.
</p>

---

> [!IMPORTANT]
> **Clinical Safety Notice:** SMILE is **decision support, not a medical diagnosis**. Deterministic clinical red flags (skill regression, SAM, severe anemia, extreme head circumference, overdue WHO motor windows, M-CHAT-R ≥ 8, severe DAZ delay) **always trigger referral** and can never be overridden by ML.

## ✨ What SMILE Delivers

| Capability | Implementation |
|---|---|
| **Global Psychometric Core (`smile-core`)** | Exact `D-score/dscore` v2.1.0 Rasch EAP & BCT/LMS DAZ parity (`gsed2406`, `gsed2510`, `dutch`, `gcdg`), WHO 2006 LMS growth z-scores (±0.7 cm position adjustment), AAP/WHO 24-month preterm corrected age, M-CHAT-R (reverse items 2/5/12), WHO 6 motor windows, and PHQ-2. |
| **Multi-Head Stacked Monotone ONNX AI** | 3-head CPU inference bundle (**627 KB total**, zero CatBoost/LightGBM runtime deps): **Head 1** Stacked Monotone Ensemble (CatBoost `0.7637` + LightGBM `0.2363`, next `DAZ < −1.0`), **Head 2** Severe Delay (`next DAZ < −2.0`), **Head 3** Next-Visit DAZ Trajectory Forecaster with 90% conformal prediction intervals. |
| **Honest Uncertainty & Safety** | Platt calibration + Mondrian class-conditional conformal prediction (`90.1%` empirical test coverage, `0.0%` empty sets). Ambiguous sets abstain to `needs_specialist_review` instead of guessing. |
| **Adaptive Testing (CAT)** | Domain-balanced Rasch Fisher-information selection cuts the 136-item WHO GSED Short Form (`gs1`) down to **12 items (91.2% fewer questions)** while keeping `r = 0.9933`. |
| **Hardened Auth & Privacy** | Argon2id (`64 MiB, t=3, p=4`, transparent rehash), password-strength policy, PyJWT 30m access + 7d rotating refresh tokens with **JTI revocation** on `/refresh` & `/logout`, brute-force lockout (**HTTP 429** after 5 failures), fail-fast `SMILE_SECRET_KEY` check in production, strict security headers, **DPDP §9 / GDPR Art. 8–9 tiered consent (`HTTP 403` gate)**, zero raw child video upload, and a **SHA-256 hash-chained audit ledger**. |
| **Grounded Nurturing Care Co-Pilot** | Pre-retrieval deterministic IMCI / regression / crisis danger-sign interceptor before grounded retrieval from approved WHO, UNICEF, CDC, and M-CHAT-R passages. Never generates diagnoses. |
| **Offline-First 7-Language PWA** | React 18 + Vite + Tailwind CSS + Recharts + jsPDF with Service Worker shell caching, IndexedDB outbox queue (`client_uuid` idempotent batch sync), Web Speech TTS, PDF passport export, and 7 languages: `en`, `es`, `fr`, **`ar` (RTL)**, `hi`, `te`, `sw`. |
| **HL7 FHIR R4 & DHIS2 Export** | Native `Patient/$everything`, `Questionnaire/gsed-sf` (136 items), `Observation`, `Consent`, `RiskAssessment` (multi-head + conformal + forecast), `CarePlan`, `ServiceRequest`, `Provenance`, and `k ≥ 5` small-cell-suppressed `SMILE_ECD_MONTHLY` DHIS2 aggregate export. |

---

## 🏗️ System Architecture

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
    H -- "Ambiguous (size != 1)" --> S["Needs Specialist Review (Abstain)"]
    H -- "p_cal >= 0.3408" --> R
    H -- "Low / Moderate Risk" --> M["Typical or Monitor"]
    R --> N["CarePlan + FHIR R4 + SHA-256 Audit"]
    S --> N
    M --> N
    F --> N
```

---

## 📊 Verified Scientific Evidence (All Metrics Reproducible from Disk)

### Study 1 (Paper A) — Legacy Synthetic Hackathon Dataset Forensic Leakage Audit
`dataset/ECD Data sets.xlsx` is preserved **strictly for reproducing this leakage audit** and is never used for training clinical models.

| Audit Check | Measured Finding |
|---|---|
| Actual rows vs v1 paper claim | **1,000 rows** (vs 2,000 claimed; `Low: 713 / Medium: 279 / High: 8`) |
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

### Study 2 (Paper B) — Global Multi-Country Harmonization & Multi-Head Prognostic Benchmark
Trained strictly on open **`childdevdata` v1.1.0** (CC BY 4.0, DOI `10.5281/zenodo.4700229`): **28,465 visits, 10,831 children, 8 countries** (`CHL`, `CHN`, `COL`, `ECU`, `JAM`, `MDG`, `NLD`, `ZAF`), yielding **13,746 prospective longitudinal pairs** across **3,445 children and 4 countries** (`COL: 591`, `JAM: 446`, `NLD: 12,182`, `ZAF: 527`). Vectorized vs scalar EAP max difference: **`0.000000`**.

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
- **Honest Limitation:** `ZAF` LOCO discrimination (`0.5688`) and small-test `preterm` ECE (`0.1163`, `n=122`) show why additional external LMIC cohorts (MICS, DHS, Young Lives, MAL-ED, WHO GSED validation data) and local intercept recalibration are essential prior to clinical deployment. See [`docs/MODEL_CARD.md`](docs/MODEL_CARD.md).

---

### Study 3 (Paper C) — WHO GSED Short Form (`gs1`) Adaptive Testing (CAT) Simulation
Simulated across `n = 400` multi-country children and all `136` calibrated `gs1` items (`gsed2510`):

| Strategy | Mean Items | Items Saved | Pearson *r* vs Full 136 | RMSE (D-score pts) |
|---|---:|---:|---:|---:|
| Full GSED Short Form (`gs1`) | 136.0 | 0.0% | 1.0000 | 0.000 |
| **Adaptive CAT (≤12 items, target SEM 1.5)** | **12.0** | **91.2%** | **0.9933** | **1.614** |
| Adaptive CAT (8 items) | 8.0 | 94.1% | 0.9893 | 2.042 |
| Random 8-item baseline | 8.0 | 94.1% | 0.9746 | 3.169 |

---

## 🚀 Google Colab L4 GPU Training Track

Want to push beyond CPU GBDTs with deep tabular/sequence foundation models? Open our self-contained **Colab L4 GPU notebook** covering Optuna-tuned TabPFN / FT-Transformer / GRU trajectory modeling and ONNX distillation:

- **GitHub / One-Click Colab:** [`notebooks/SMILE_Colab_L4_SOTA_Training.ipynb`](notebooks/SMILE_Colab_L4_SOTA_Training.ipynb) · [![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/DuhItzAniket/SMILE/blob/main/notebooks/SMILE_Colab_L4_SOTA_Training.ipynb)
- **Google Drive Copy:** [Open in Google Colab (Drive)](https://colab.research.google.com/drive/1xbP6H3rc7Z7Y7C_CqGYqRuuMEsPz9ev8)
- **Verified L4 Run:** All 7 code cells executed cleanly on **NVIDIA L4 (23.7 GB VRAM, CUDA 13.0)** with outputs & plots committed in [`notebooks/SMILE_Colab_L4_SOTA_Training.ipynb`](notebooks/SMILE_Colab_L4_SOTA_Training.ipynb) (`catboost_monotone` macro LOCO **`0.7688`**, `lightgbm_monotone` **`0.7540`**, CUDA `xgboost_monotone` **`0.7457`**, `hist_gbdt_monotone` **`0.7425`**, `regularized_logistic` **`0.7082`**; `TabPFN v2` skipped pending interactive `TABPFN_TOKEN`). Production `backend/app/artifacts/` retains our stronger 3-head 627 KB Stacked Monotone ONNX Ensemble.

---

## ⚡ Quickstart

### Option A — Local Development
```bash
git clone https://github.com/DuhItzAniket/SMILE.git
cd SMILE

# 1. Python environment + editable smile-core
pip install -r backend/requirements.txt
pip install --no-build-isolation --no-deps -e packages/smile-core

# 2. Verify test suite (smile-core + backend E2E + security checks)
PYTHONPATH=backend pytest -v

# 3. Run API server (SQLite WAL seeded automatically in dev)
cp .env.example .env
PYTHONPATH=backend uvicorn app.main:app --app-dir backend --host 127.0.0.1 --port 8000

# 4. Run React PWA in a second terminal
cd frontend
npm install
npm run dev   # http://127.0.0.1:5173
```

### Option B — Docker Compose (PostgreSQL 16 + FastAPI + Nginx PWA)
```bash
cp .env.example .env   # set a 32+ char SMILE_SECRET_KEY in production!
docker compose up --build
```

### Demo Accounts (disabled automatically when `SMILE_ENV=production` & `SMILE_DEMO_ENABLED=false`)
- **Password:** `Smile2Demo!2026`
- **Personas:** `chw_demo` (India · offline visits & CAT), `parent_demo` (Kenya · passport & Co-Pilot), `clinician_demo` (Global · outcomes & FHIR), `supervisor_demo` (Global · equity & benchmarks), `admin`.

### Reproducing the Research Pipelines
```bash
python research/global_model/download_data.py          # Fetches D-score, WHO LMS, childdevdata (CC BY 4.0)
python research/audit/run_leakage_audit.py             # Study 1 leakage waterfall
python research/global_model/harmonize.py              # Harmonizes 28,465 visits & 13,746 pairs
python research/global_model/train_trajectories.py     # Global D-score centiles (0–48 mo)
python research/global_model/simulate_cat.py           # Study 3 CAT simulation
python research/global_model/train_prognostic.py       # Study 2 6-model ladder + 3 ONNX heads
```

---

## 🔒 Security & Privacy Architecture
- **Password Storage:** Argon2id (`memory_cost=64 MiB`, `time_cost=3`, `parallelism=4`) with automatic login-time rehash and 4-rule strength enforcement.
- **Session Lifecycle:** Short-lived JWT access tokens (`30 min`, `iss="smile-api"`), rotating `7 d` refresh tokens, single-use revocation on `/refresh`, immediate JTI revocation on `/logout`, and silent frontend refresh interceptor.
- **Abuse & Production Safety:** 5 failed logins trigger a `15 min` lockout (`HTTP 429`) logged to the audit ledger. Production refuses to boot without a `≥32`-character `SMILE_SECRET_KEY`.
- **Browser Headers:** `X-Content-Type-Options: nosniff`, `X-Frame-Options: DENY`, `Referrer-Policy`, `Permissions-Policy`, and `Cache-Control: no-store` on `/api/` & `/fhir/`.
- **Child Data Privacy:** Tiered revocable parental consent (DPDP §9 / GDPR Art. 8–9), zero raw video storage, no national IDs, `k ≥ 5` DHIS2 suppression, and live tamper detection at `GET /api/v2/audit/verify`.

---

## 🗺️ Project Roadmap

- [x] **Phase 0 — Forensic Audit & Global Re-Architecture**
  - [x] Reproduce Study 1 leakage audit on legacy synthetic workbook (`1000/1000` formula match)
  - [x] Archive legacy hackathon codebase under branch `legacy/v1-hackathon` (`v1.0.0-legacy`)
- [x] **Phase 1 — Global Psychometric & Growth Core (`smile-core`)**
  - [x] Exact `D-score/dscore` v2.1.0 parity, WHO 2006 LMS growth, preterm corrected age
  - [x] M-CHAT-R, WHO 6 motor windows, PHQ-2, non-overridable red flags, domain-balanced CAT
- [x] **Phase 2 — Multi-Country ML, Multi-Head ONNX & Colab L4 Track**
  - [x] Harmonize 28,465 visits / 8 countries (`childdevdata` v1.1.0)
  - [x] Eliminate 8 cohort-shortcut features; ship 6-model ladder + 3-head ONNX ensemble (627 KB CPU)
  - [x] Platt calibration, Mondrian 90% conformal abstention, TreeSHAP & fairness audit
  - [x] Publish Google Colab L4 GPU deep tabular/sequence training notebook
- [x] **Phase 3 — Hardened Backend, FHIR R4 & Offline-First 7-Language PWA**
  - [x] FastAPI + Argon2id + JWT rotation/revocation + lockout + security headers + SHA-256 audit chain
  - [x] HL7 FHIR R4 endpoints + `k ≥ 5` DHIS2 aggregate export + grounded RAG Co-Pilot
  - [x] 7-language RTL PWA, IndexedDB offline outbox, Security & Password modal, multi-head AI cards, PDF passport
  - [x] 26/26 automated tests passing + zero-warning production Vite build
- [ ] **Phase 4 — External Multi-Region Validation (Next)**
  - [ ] File investigator DUAs & validate on UNICEF MICS6/7, DHS/NFHS-5, Young Lives, ClinEpiDB MAL-ED, and WHO GSED validation data
  - [ ] Execute Google Colab L4 GPU deep sequence benchmarks & ONNX distillation experiments
  - [ ] Improve `ZAF` and preterm subgroup calibration via region-specific recalibration cohorts
- [ ] **Phase 5 — Prospective Field Pilot & Clinical Governance**
  - [ ] Prospective shadow-mode (`SMILE_AI_MODE=shadow`) pilot with Ethics/IRB approval
  - [ ] Full IEC 62304 / ISO 14971 QMS evidence & human-administered CAT field validation
  - [ ] Expand localized audio prompts and low-bandwidth SMS/WhatsApp caregiver nudges

---

## 📚 Documentation & Attribution
- [`docs/MODEL_CARD.md`](docs/MODEL_CARD.md) — TRIPOD+AI multi-head model card, calibration, conformal & fairness audit
- [`docs/DATASHEET.md`](docs/DATASHEET.md) — Open dataset licenses, required attributions & restricted DUA roadmap
- [`docs/ECD_DAK_FHIR_IG.md`](docs/ECD_DAK_FHIR_IG.md) — ECD Digital Adaptation Kit decision table & HL7 FHIR R4 profile map
- [`docs/ARCHITECTURE_AND_QMS.md`](docs/ARCHITECTURE_AND_QMS.md) — System design, privacy controls & ISO 14971 hazard matrix

> **Data Attribution:** Uses `childdevdata` v1.1.0 (van Buuren et al., 2021, CC BY 4.0, DOI `10.5281/zenodo.4700229`), `D-score/dscore` v2.1.0 (Apache-2.0), and WHO 2006 Child Growth Standards.

<details>
<summary><b>Legacy Hackathon Prototype (v1) Notice</b></summary>

The original regional hackathon prototype is preserved untouched on branch [`legacy/v1-hackathon`](https://github.com/DuhItzAniket/SMILE/tree/legacy/v1-hackathon) (tag `v1.0.0-legacy`) for full historical transparency and reproducing Study 1's leakage audit. All reported legacy headline metrics are excluded from SMILE because the synthetic workbook embeds the label formula directly in its input columns.
</details>

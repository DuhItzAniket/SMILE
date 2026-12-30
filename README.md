<div align="center">

# 🌟 SMILE 2.0
### Smart Monitoring & Intelligent Learning Environment

**An open, FHIR R4-native, offline-first child development passport helping caregivers and frontline workers worldwide _notice early, act early_, and close the referral loop.**

[![Status](https://img.shields.io/badge/status-v2.0%20working%20build-teal?style=for-the-badge)](#-verified-results)
[![Version](https://img.shields.io/badge/version-2.0.0--alpha-blue?style=for-the-badge)](#-project-structure)
[![License: MIT](https://img.shields.io/badge/license-MIT-yellow?style=for-the-badge)](LICENSE)
[![WHO GSED](https://img.shields.io/badge/metric-WHO%20GSED%20D--score-009ADE)](https://www.who.int/teams/mental-health-and-substance-use/data-research/global-scale-for-early-development)
[![WHO Growth](https://img.shields.io/badge/growth-WHO%202006%20LMS-009ADE)](https://www.who.int/tools/child-growth-standards)
[![HL7 FHIR R4](https://img.shields.io/badge/interop-HL7%20FHIR%20R4-E34F26)](https://hl7.org/fhir/R4/)
[![ONNX](https://img.shields.io/badge/ONNX-73%20KB%20runtime-005CED?logo=onnx&logoColor=white)](docs/MODEL_CARD.md)
[![TRIPOD+AI](https://img.shields.io/badge/reporting-TRIPOD%2BAI-6f42c1)](docs/MODEL_CARD.md)
[![Tests](https://img.shields.io/badge/pytest-23%20passed-brightgreen)](#-quick-start)

</div>

---

## 🎯 What Changed in SMILE 2.0

SMILE 1.0 (preserved on branch [`legacy/v1-hackathon`](https://github.com/DuhItzAniket/SMILE/tree/legacy/v1-hackathon) and tag `v1.0.0-legacy`) was trained on a synthetic hackathon workbook whose target label was a deterministic formula of its own input columns. **Its previously reported 95–99% accuracy numbers are invalid and retracted.**

**SMILE 2.0 is a complete ground-up rebuild for worldwide use (0–72 months):**
- **Validated psychometric & clinical core (`packages/smile-core`):** exact port of `D-score/dscore` v2.1.0 Rasch EAP & BCT/LMS DAZ (verified against official golden test vectors), WHO Child Growth Standards (0–60 mo) LMS z-scores, AAP/WHO 24-month preterm corrected age, domain-balanced CAT, M-CHAT-R (16–30 mo, reverse items 2/5/12), WHO 6 gross motor windows, PHQ-2, non-overridable red flags, and Nurturing Care activity plans.
- **Real multi-country prognostic ML (`research/global_model`):** trained on `childdevdata` v1.1.0 (CC BY 4.0 — **28,465 visits, 10,831 children, 8 countries**; **13,746 longitudinal pairs** across 4 countries), evaluated with child-grouped CV and **Leave-One-Country-Out (LOCO)** external validation, calibrated with Platt scaling + **Mondrian conformal abstention**, exported to a **73 KB ONNX model**.
- **Production FastAPI + HL7 FHIR R4 backend (`backend/`):** Argon2 + PyJWT RBAC, tiered revocable parental consent (DPDP Act §9 / GDPR / COPPA), HTTP 403 gate on pose keypoints (zero raw video stored), SHA-256 hash-chained tamper-evident audit ledger, closed-loop 45d/90d referral SLAs, safety-intercepted WHO/UNICEF/CDC RAG co-pilot, and DHIS2 `k ≥ 5` aggregate export.
- **Offline-first multilingual PWA (`frontend/`):** React 18 + Vite + Tailwind + Recharts + jsPDF with **7 languages** (`en`, `es`, `fr`, `ar` RTL, `hi`, `te`, `sw`), Web Speech API TTS read-aloud, IndexedDB offline outbox sync, interactive D-score P10/P50/P90 Developmental Growth Charts, and a live Scientific Benchmarks tab rendering real artifact JSONs.

---

## 📊 Verified Results (Measured on This Build)

### Study 1 (Paper A) — Forensic Leakage Audit of SMILE 1.0 (`research/audit/run_leakage_audit.py`)
- Actual records: **1,000** (paper claimed 2,000) | Classes: **Low 713 / Medium 279 / High 8**
- Formula recovery (`5·num_delays + autism + adhd + 7·behavior_High`): **1000 / 1000 (100.0%)** exact match on both score and category
- Internal contradictions: `age_months` vs `dob` Pearson `r = 0.0054` | cross-sheet `autism_risk` disagreement **`38.6%`** | `num_delays` vs `developmental_status` mismatch **`48.9%`**

| Waterfall Stage (5-fold Stratified CV) | Features | Accuracy | Macro F1 | AUROC (Med+High vs Low) |
|---|---:|---:|---:|---:|
| Stage 0: Full v1 features (with formula inputs) | 46 | 0.9820 | 0.6535 | **0.9967** |
| Stage 1: Drop neuro-behavioral & risk-class labels | 39 | 0.6860 | 0.3757 | 0.5988 |
| Stage 2: Upstream features only (all formula inputs removed) | 33 | 0.6510 | 0.3137 | **0.4776** |

### Study 2 (Paper B) — Global Prognostic Model (`research/global_model/train_prognostic.py`)
- Data: `childdevdata` v1.1.0 (CC BY 4.0) harmonized onto WHO GSED D-score/DAZ (`gsed2406`); vectorized vs scalar EAP max diff = **`0.000000`**
- **Shortcut-feature discovery:** naive 19-feature LOCO collapsed to pooled AUROC **`0.5284`** (`NLD` = **`0.4980`**). Removing 8 study-protocol shortcut features + using country-balanced sample weights + clinical monotonicity restored strong zero-shot transportability:

| Model (11 invariant features) | 5-Fold GroupCV AUROC | GroupCV ECE | LOCO Macro AUROC | LOCO Pooled Zero-Shot | LOCO Pooled Recalibrated |
|---|---:|---:|---:|---:|---:|
| `rule_baseline` (`-current_daz_corrected`) | 0.7196 | 0.1049 | 0.7871 | 0.7196 | 0.7196 |
| `regularized_logistic` | 0.7833 | 0.0191 | 0.7082 | 0.5213 | 0.5462 |
| **`hist_gbdt_monotone` (ONNX)** | **0.7981** | **0.0075** | **0.7484** | **0.7317** | **0.7445** |
| `lightgbm_monotone` | 0.7989 | 0.0079 | 0.7518 | 0.7414 | 0.7545 |

- Label-permutation sanity AUROC: **`0.5080`**
- Held-out test set (`n = 2,102`, 517 children): AUROC **`0.7951`**, Brier `0.1460`, ECE `0.0314`
- Mondrian conformal (`α = 0.10`): **`90.15%`** overall coverage (`class 0`: `89.56%`, `class 1`: `92.03%`, `0.0%` empty sets, **`44.39%`** honest abstention → `needs_specialist_review`)
- ONNX verification: **`73,064 bytes`**, max `|p_onnx - p_sklearn| = 7.59e-08`
- Full details & fairness audit: [`docs/MODEL_CARD.md`](docs/MODEL_CARD.md)

### Study 3 (Paper C) — Adaptive CAT Simulation (`research/global_model/simulate_cat.py`)
400 sampled multi-country children (`CHL`, `CHN`, `COL`, `ECU`, `JAM`, `NLD`, `ZAF`) over 136 calibrated GSED `gs1` items:

| Strategy | Mean Items | Items Saved vs Full SF | Pearson r vs Full | RMSE (D-score) |
|---|---:|---:|---:|---:|
| Full GSED Short Form (`gs1`) | 136.0 | 0.0% | 1.0000 | 0.000 |
| **Adaptive CAT (12 items)** | **12.0** | **91.2%** | **0.9933** | **1.614** |
| **Adaptive CAT (8 items)** | **8.0** | **94.1%** | **0.9893** | **2.042** |
| Random 8-item baseline | 8.0 | 94.1% | 0.9746 | 3.169 |

---

## 🚀 Quick Start

### Option A: Local Development
```bash
# 1. Install dependencies & smile-core
make setup

# 2. (Optional) Re-download data & rerun pipelines
make data && make audit && make train

# 3. Run all unit & end-to-end tests (23 tests)
make test

# 4. Run Backend (http://localhost:8000/docs)
PYTHONPATH=backend uvicorn app.main:app --app-dir backend --reload --port 8000

# 5. Run Frontend PWA (http://localhost:5173)
cd frontend && npm run dev
```

### Option B: Docker Compose (PostgreSQL 16 + FastAPI + Nginx PWA)
```bash
docker compose up --build
# Frontend: http://localhost:8080  |  API Docs: http://localhost:8000/docs  |  FHIR R4: http://localhost:8000/fhir/R4/metadata
```

**Demo Accounts** (password for all: `Smile2Demo!2026`):
- `chw_demo` (Frontline CHW, India)
- `parent_demo` (Parent / Caregiver, Kenya)
- `clinician_demo` (Pediatric Clinician, Global — can confirm reference outcomes)
- `supervisor_demo` (Programme Supervisor, Global)
- `admin` (Administrator)

---

## 📁 Project Structure

```
SMILE/
├── packages/smile-core/       # Clinical & psychometric core (WHO LMS, D-score/DAZ, CAT, M-CHAT-R, red flags)
├── research/
│   ├── audit/                 # Study 1: SMILE 1.0 forensic leakage audit
│   └── global_model/          # Studies 2 & 3: download, harmonize, LOCO training, ONNX export, CAT sim
├── backend/                   # FastAPI + SQLAlchemy 2.0 + FHIR R4 + ONNX Runtime + SHA-256 audit ledger
├── frontend/                  # Offline-first multilingual React 18 PWA (7 languages incl. Arabic RTL)
├── docs/                      # MODEL_CARD.md, DATASHEET.md, ECD_DAK_FHIR_IG.md, ARCHITECTURE_AND_QMS.md
├── dataset/                   # Legacy audit-only synthetic workbook (+ README notice)
├── Dockerfile.backend
├── Dockerfile.frontend
├── docker-compose.yml
├── Makefile
└── .github/workflows/ci.yml
```

## 📄 License & Ethics
Code is released under the [MIT License](LICENSE). Third-party reference data and datasets remain under their respective licenses (see [`docs/DATASHEET.md`](docs/DATASHEET.md)). Screening is decision support, not diagnosis.

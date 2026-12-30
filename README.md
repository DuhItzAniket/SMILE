<div align="center">

# 🌟 SMILE 2.0
### Smart Monitoring & Intelligent Learning Environment

**An open, AI-assisted child development passport that helps every caregiver and frontline worker _notice early, act early_ and get children to the right help, in any language, online or offline.**

<!-- Project status -->
[![Status](https://img.shields.io/badge/status-rebuild%20in%20progress-orange?style=for-the-badge)](#-project-status)
[![Version](https://img.shields.io/badge/version-2.0.0--alpha-blue?style=for-the-badge)](#-roadmap)
[![License: MIT](https://img.shields.io/badge/license-MIT-yellow?style=for-the-badge)](LICENSE)
[![PRs Welcome](https://img.shields.io/badge/PRs-welcome-brightgreen?style=for-the-badge)](#-contributing)

<!-- Scope & standards -->
[![Scope](https://img.shields.io/badge/scope-worldwide-0A66C2)](#-why-smile)
[![Ages](https://img.shields.io/badge/ages-0--72%20months-ff69b4)](#-why-smile)
[![WHO GSED](https://img.shields.io/badge/metric-WHO%20GSED%20D--score-009ADE)](https://www.who.int/teams/mental-health-and-substance-use/data-research/global-scale-for-early-development)
[![WHO Growth Standards](https://img.shields.io/badge/growth-WHO%20Child%20Growth%20Standards-009ADE)](https://www.who.int/tools/child-growth-standards)
[![HL7 FHIR R4](https://img.shields.io/badge/interop-HL7%20FHIR%20R4-E34F26)](https://hl7.org/fhir/R4/)
[![Offline First](https://img.shields.io/badge/offline--first-✓-success)](#-platform-architecture)
[![i18n](https://img.shields.io/badge/i18n-100%2B%20languages%20(planned)-8A2BE2)](#-going-global)

<!-- Methods -->
[![TRIPOD+AI](https://img.shields.io/badge/reporting-TRIPOD%2BAI-6f42c1)](https://www.bmj.com/content/385/bmj-2023-078378)
[![Calibrated](https://img.shields.io/badge/AI-calibrated%20%2B%20conformal-informational)](#-ai-stack)
[![Explainable](https://img.shields.io/badge/AI-explainable%20(SHAP)-informational)](#-ai-stack)
[![Privacy by Design](https://img.shields.io/badge/privacy-by%20design-critical)](#-privacy-safety--regulation)

<!-- Tech -->
[![Python](https://img.shields.io/badge/Python-3.11+-3776AB?logo=python&logoColor=white)](https://www.python.org/)
[![FastAPI](https://img.shields.io/badge/FastAPI-009688?logo=fastapi&logoColor=white)](https://fastapi.tiangolo.com/)
[![React](https://img.shields.io/badge/React-18-61DAFB?logo=react&logoColor=black)](https://react.dev/)
[![Android](https://img.shields.io/badge/Android-offline%20CHW%20app-3DDC84?logo=android&logoColor=white)](#-platform-architecture)
[![PostgreSQL](https://img.shields.io/badge/PostgreSQL-4169E1?logo=postgresql&logoColor=white)](https://www.postgresql.org/)
[![ONNX](https://img.shields.io/badge/ONNX-on--device%20ML-005CED?logo=onnx&logoColor=white)](https://onnxruntime.ai/)
[![Docker](https://img.shields.io/badge/Docker-2496ED?logo=docker&logoColor=white)](https://www.docker.com/)

[Why SMILE](#-why-smile) • [Status](#-project-status) • [How it works](#-how-smile-works) • [AI Stack](#-ai-stack) • [Data](#-data) • [Architecture](#-platform-architecture) • [Roadmap](#-roadmap) • [Research](#-research--publications) • [Contributing](#-contributing)

</div>

---

## 🎯 Why SMILE

- **About 250 million children under 5** in low- and middle-income countries are at risk of not reaching their developmental potential (*Lancet* ECD Series). Only about **1 in 4** children aged 3–4 receive adequate nurturing care (*Lancet* 2024).
- Common screening questionnaires have **modest sensitivity**, especially for mild delays. Gold-standard assessments need specialists and 45–60 minutes per child.
- Existing tools each cover **one piece** of the journey:
  - Consumer apps give tips but don't screen.
  - Clinical AI tools are US-centric, English-only and specialist-gated.
  - Community-health platforms capture data but rarely close the referral loop.

**SMILE 2.0 aims to connect the whole loop:**

```
screen → explain → act (activities at home) → refer → appointment → outcome → re-screen
```

It uses one shared, portable **child development passport** for parents, frontline workers (CHWs, Anganwadi/ASHA workers, health extension workers, home visitors), clinicians and programme managers. It is built on open global standards so results stay comparable **across countries and over time**.

---

## 🚧 Project Status

> [!IMPORTANT]
> **SMILE is being rebuilt from scratch as SMILE 2.0.**
>
> SMILE 1.0 was built for the *AI-Based Early Childhood Development Innovation Hackathon* (Women Development & Child Welfare Department, Govt. of Andhra Pradesh, with RTIH). It was trained on a **synthetic** benchmark.
>
> An internal audit found that the benchmark's risk label is a **deterministic formula of its own input columns**: it reproduces 100% of rows. The benchmark also contains only 8 high-risk cases. **The accuracy figures previously reported for SMILE 1.0 (≈95–99%) reflect this label leakage, not real-world performance. They should not be cited.**
>
> SMILE 2.0 replaces that work with:
> - real multi-country data
> - a globally standardised outcome metric
> - calibrated, honestly evaluated models
>
> The 1.0 prototype code is still in this repository for reference and is scheduled to move to a `legacy` branch.

| Component | State |
|---|---|
| Global master plan & deep research | ✅ Complete |
| Leakage audit of the v1 benchmark | ✅ Findings confirmed · 📝 notebook in progress |
| `smile-core` (WHO z-scores, D-score/DAZ engine, instrument scoring, red-flag rules) | 🔜 Next |
| Global prognostic model on open multi-country data | 🔜 Next |
| FHIR-native platform MVP (offline CHW app, caregiver PWA/WhatsApp, web console) | 🗓️ Planned |
| Multimodal research modules (video, gaze, speech) | 🗓️ Planned (research-flagged) |

---

## 🧠 How SMILE Works

```mermaid
flowchart LR
  subgraph Inputs
    Q["Milestone items<br/>(WHO GSED, CDC, local item banks)"]
    I["Validated instruments<br/>(M-CHAT-R/F, SWYC, EPDS)"]
    G["Growth<br/>(weight, height, HC, MUAC, Hb)"]
    C["Context<br/>(birth, caregiving, stimulation, WASH, SES)"]
    PC["Parent concern"]
    V["Optional: video · gaze · speech"]
  end
  Q --> L1["L1 Measurement<br/>Rasch → D-score / DAZ<br/>+ adaptive testing"]
  G --> L2["L2 Clinical rules<br/>WHO z-scores, corrected age,<br/>red flags, instrument scoring"]
  I --> L2
  L1 --> L3["L3 Prognostic ML<br/>calibrated GBDT + conformal"]
  L2 --> L3
  C --> L3
  PC --> L3
  L1 --> L4["L4 Personal trajectory<br/>D-score curve + predictive bands"]
  V --> L5["L5 Modality modules<br/>(research flag)"]
  L3 --> F["Late fusion + safety rules"]
  L4 --> F
  L5 --> F
  L2 --> F
  F --> O["Typical · Monitor · Refer · Needs specialist review"]
  O --> A["Action: activity plan · referral loop · explanations"]
```

**Core principles**
1. **Measure with validated science.** The **WHO GSED D-score / DAZ** is SMILE's global "growth chart for development". It is a psychometric scale, not a black box.
2. **Rule-based red flags always win.** Loss of skills, severe acute malnutrition or no babbling by 12 months means **refer**, whatever any model says.
3. **Honest uncertainty.** Models are calibrated and use conformal prediction. When confidence is low, SMILE says *"needs specialist review"* instead of guessing.
4. **Independent labels only.** Models are trained against reference assessments (e.g., Bayley, GSED Long Form, clinical diagnosis, future DAZ), never against formulas of their own inputs.
5. **Screening is not diagnosis.** SMILE is decision support; diagnoses are made by qualified clinicians.

---

## 🤖 AI Stack

| Layer | ✅ Core (ships) | 🧪 Experimental (consented research only) | ⛔ Will not build |
|---|---|---|---|
| **Measurement** | GSED SF/LF → D-score/DAZ; M-CHAT-R/F, SWYC, CDC checklists scored by published rules | Computerised adaptive testing; D-score extension to 72 months | Unvalidated home-made questionnaires |
| **Risk prediction** | Logistic baseline → CatBoost/LightGBM, calibration, **Mondrian conformal** abstention, SHAP reason codes, per-country recalibration | Tabular foundation models (e.g., TabPFN) as teachers → distilled models | Large deep models trained on small data; metrics on synthetic data |
| **Trajectories** | Mixed-effects / GAMLSS D-score curves with personal bands | Gaussian-process trajectories | Opaque sequence models without validation |
| **Motor / video** | Guided capture + on-device quality checks → human review | Pose-based milestone verification; **AI General Movements Assessment** for high-risk infants | Pose or "development" from a single photo |
| **Autism / social attention** | M-CHAT-R/F + follow-up interview, referral pathways | Smartphone gaze / response-to-name tasks (SenseToKnow-style) | Autism prediction from face photos; emotion recognition as a marker |
| **Speech & language** | Voice-first multilingual UI (open ASR/TTS) | Child vocalisation analysis (babbling, conversational turns) | Cry-based diagnosis |
| **Generative co-pilot** | Retrieval-grounded on WHO Nurturing Care / Care for Child Development / CDC content; guardrails; danger-sign rules before the LLM | Clinician summaries | LLM-generated diagnoses or risk scores |
| **Edge** | Core screening runs offline on **2 GB Android** (ONNX / LiteRT) | WebGPU / NPU acceleration | Requiring connectivity for core screening |

**Evaluation standard for every model:**
- **Validation design:** nested grouped cross-validation and **leave-one-country-out** validation.
- **Metrics:** AUROC/AUPRC, calibration, sensitivity/specificity/PPV/NPV at pre-registered thresholds, decision-curve analysis, conformal coverage, and subgroup fairness by sex, age, region, language and wealth.
- **Reporting:** **TRIPOD+AI**.

> [!WARNING]
> Real-world developmental screeners typically reach **75–90%** sensitivity/specificity. In SMILE, any result above ~95% triggers a mandatory leakage review.

---

## 🌍 Data

SMILE 2.0 is designed for **worldwide** use, so it is trained and validated on data from many countries, cultures and income levels.

| Tier | Source | Coverage | Role |
|---|---|---|---|
| Open | [**childdevdata**](https://d-score.org/childdevdata/) (CC BY 4.0): 10,831 children, 1.1 M milestone responses | Chile, China, Colombia, Ecuador, Jamaica, Madagascar, Netherlands, South Africa | D-score engine, trajectory & prognostic models |
| Open | WHO Child Growth Standards, INTERGROWTH-21st, WHO motor milestone windows, CDC 2022 milestones | Global | Clinical rules & content |
| Registration | [UNICEF **MICS**](https://mics.unicef.org/) (ECDI / ECDI2030) | 120+ countries | Large-scale training & equity analysis (24–59 mo) |
| Registration | [**DHS** Program](https://dhsprogram.com/) | 90+ countries | Nutrition & context priors |
| Registration | [**Young Lives**](https://www.younglives.org.uk/) | Ethiopia, India, Peru, Vietnam | External validation, long-term outcomes |
| Registration | [ClinEpiDB **MAL-ED**](https://clinepidb.org/) and related cohorts | Bangladesh, Brazil, India, Nepal, Pakistan, Peru, South Africa, Tanzania | Bayley-linked longitudinal data |
| Application | WHO **GSED** validation data, NIMH Data Archive, INTERGROWTH-21st | Multi-country | Gold-standard & autism-pathway data |
| Federated | EU Child Cohort Network (DataSHIELD), programme partners | EU/AUS + partners | Train/evaluate without moving data |

> [!NOTE]
> Restricted datasets are **never committed** to this repository. Only download and harmonisation scripts are versioned, in line with each provider's terms. The original synthetic hackathon dataset is kept only for software testing and the leakage-audit case study.

---

## 🏗️ Platform Architecture

```mermaid
flowchart TB
  subgraph Clients
    A["CHW / Supervisor Android app<br/>(offline, encrypted)"]
    B["Caregiver PWA + WhatsApp / SMS / IVR"]
    C["Clinician & programme web console"]
    K["smile-core shared library<br/>(z-scores, D-score, scoring, rules)"]
  end
  subgraph Cell["Deployment cell (per region / country)"]
    GW["API gateway + consent-aware access control"]
    IDP["OIDC identity ↔ national ID"]
    FHIR["HL7 FHIR R4 server (PostgreSQL)"]
    CR["Clinical reasoning (CQL)"]
    CMS["Versioned content packages<br/>(per country & language)"]
    ML["ML services + model registry"]
    INT["Integration layer"]
    AUD["Append-only audit log"]
  end
  subgraph External
    DHIS2["DHIS2"]
    CHT["CHT / CommCare / OpenSRP / national systems"]
    EMR["EMRs / national HIEs"]
  end
  A <--> GW
  B <--> GW
  C <--> GW
  K -.-> A
  K -.-> B
  GW --> FHIR
  GW --> IDP
  FHIR --> CR
  CMS --> FHIR
  FHIR --> ML
  FHIR --> AUD
  FHIR --> INT
  INT <--> DHIS2
  INT <--> CHT
  INT <--> EMR
```

- **Interoperability first:**
  - HL7 FHIR R4 (Questionnaire/SDC, Observation, CarePlan, ServiceRequest/Task, Consent), with decision logic in CQL.
  - Plans to author an open **ECD / Nurturing Care Digital Adaptation Kit** following WHO SMART Guidelines conventions.
- **Offline-first:** append-only clinical events, conflict-safe sync, and works on low-end Android devices.
- **Deployment models (one codebase):**
  - **Regional cloud "cells"** for NGOs and clinics.
  - **Sovereign country instances** for ministries, with data residency enforced per jurisdiction.
- **Integrate, don't compete:** connectors for DHIS2, CHT, CommCare, OpenSRP and national health information exchanges.

---

## 🌐 Going Global

- **Many languages:** ICU MessageFormat, right-to-left scripts, local calendars (e.g., Ethiopian, Nepali, Islamic). Translations are community-managed.
- **Low-literacy design:** icon-first screens, audio-narrated items, illustrated and video exemplars featuring diverse children, voice input.
- **Cultural validation:** translation → back-translation → cognitive interviews → field testing → differential item functioning (DIF) analysis. Only validated language versions are enabled for clinical use.
- **Local item banks:** countries can add culturally specific milestones, calibrated onto the shared D-score scale.

---

## 🔒 Privacy, Safety & Regulation

- **Children's data is treated as maximally sensitive:**
  - Tiered, revocable parental consent (service · video · research · AI training · sharing).
  - Data minimisation and encryption at rest and in transit.
  - No cross-border personal data.
- **Child video:** processed **on the device** by default, storing keypoints only. Raw clips are kept only with explicit per-clip consent and time-limited retention.
- **Frameworks considered:** GDPR, COPPA, HIPAA, India DPDP Act 2023, UK Age Appropriate Design Code, LGPD, POPIA and the EU AI Act.
- **Regulatory strategy:**
  - **Core features:** passport, growth, validated instruments scored by published rules, activities and the referral loop are designed as non-device / decision-support functionality.
  - **AI triage and multimodal modules:** treated as software as a medical device (SaMD). They run in **research / shadow mode** until validated and certified, under an ISO 13485 / IEC 62304 / ISO 14971-aligned quality process.
- **Ethics:**
  - Screen only where support pathways exist.
  - Neurodiversity-affirming language.
  - Community advisory boards.
  - Ethics approval and trial registration for all studies.

---

## 🗺️ Roadmap

| Phase | Focus | Key deliverables |
|---|---|---|
| **0 · Foundations** | Repo & governance | Monorepo, CI/CD, legacy branch, data access requests, leakage-audit notebook |
| **1 · Science core** | Measurement & modelling | `smile-core` (WHO z-scores, D-score/DAZ, scorers, red flags); global prognostic model with leave-one-country-out validation; trajectory bands; adaptive-testing simulator; model card |
| **2 · Platform MVP** | Non-device product | FHIR server, auth/RBAC/consent, offline CHW app, caregiver PWA + WhatsApp, activity engine, referral loop, supervisor dashboard, 3–5 languages, DHIS2 export |
| **3 · AI v1 + pilots** | Decision support | On-device risk model with abstention (shadow mode), explanations, grounded multilingual co-pilot, monitoring, external validation, partner pilots |
| **4 · Multimodal + validation** | Research modules | Guided milestone video, GMA research module, gaze task, vocalisation metrics, federated learning, multi-country diagnostic-accuracy study |
| **5 · Certification + scale** | Impact | SaMD submission, Digital Public Good application, sovereign deployments, cluster RCT |

---

## 📚 Research & Publications

| Paper | Status |
|---|---|
| **A.** Leakage audit of a synthetic developmental-risk benchmark (corrects the SMILE 1.0 results) | In preparation |
| **B.** A globally transportable prognostic model of early developmental delay on the D-score scale | Planned |
| **C.** Computerised adaptive testing on the GSED item bank | Planned |
| **D.** SMILE: an open, FHIR-native ECD Digital Adaptation Kit & platform | Planned |
| **E.** Prospective multi-country diagnostic-accuracy study protocol (STARD-AI) | Planned |

Reporting follows **TRIPOD+AI**, **PROBAST+AI**, **STARD-AI**, **DECIDE-AI** and **CONSORT-/SPIRIT-AI** as applicable.

---

<details>
<summary><b>🗄️ Legacy: SMILE 1.0 prototype (hackathon build, for reference only)</b></summary>

The current `backend/`, `frontend/` and `ml/` folders contain the SMILE 1.0 hackathon prototype:

- **Backend:** FastAPI + SQLAlchemy (SQLite), JWT auth with roles (AWW / Supervisor / Admin)
- **ML:** XGBoost / Random Forest trained on the synthetic hackathon dataset (`dataset/ECD Data sets.xlsx`)
- **Vision:** OpenCV-based heuristic emotion/pose analysis
- **Frontend:** React + Vite + Tailwind + Recharts

> ⚠️ Its model metrics are **not valid** (see [Project Status](#-project-status)). Do not use it for any real child assessment.

**Run locally**
```bash
# Backend
cd backend && pip install -r requirements.txt && python main.py   # http://localhost:8000/docs

# Frontend
cd frontend && npm install && npm run dev                          # http://localhost:5173
```

</details>

---

## 🤝 Contributing

SMILE 2.0 is at an early stage. We especially welcome:
- 🧒 **Clinicians and child-development researchers**: instrument selection, validation design, cultural adaptation
- 🌍 **Localisation volunteers**: translation and cognitive interviewing in your language
- 🧪 **ML / biostatistics**: psychometrics (IRT, D-score), calibration, transportability, fairness
- 📱 **Engineers**: FHIR, offline-first Android, accessibility, DHIS2/CHT integrations

To contribute:
1. Open an [issue](https://github.com/DuhItzAniket/SMILE/issues) describing the change.
2. Fork → create a feature branch → submit a pull request.
3. Never commit personal data or restricted datasets.

---

## 👥 Authors

- **Aniket Kumar**, Dept. of CSE, RV University, Bengaluru ([@DuhItzAniket](https://github.com/DuhItzAniket))
- **Aryaman Misra**, Dept. of CSE, RV University, Bengaluru
- **Ayush Bhanja**, Dept. of CSE, RV University, Bengaluru
- **Prof. Monesh N** (Faculty advisor), Dept. of CSE, RV University, Bengaluru

---

## 🙏 Acknowledgments

- Women Development & Child Welfare Department, Govt. of Andhra Pradesh, and the Ratan Tata Innovation Hub (RTIH): the hackathon that started SMILE
- WHO GSED team and the D-score project (childdevdata, `dscore`)
- UNICEF MICS, the DHS Program, Young Lives, ClinEpiDB and every cohort that shares child-development data openly
- The open-source health community: HL7 FHIR, Open Health Stack, DHIS2, OpenSRP, Medic CHT

---

## 📄 License

Released under the [MIT License](LICENSE). Third-party instruments (e.g., ASQ, PEDS, M-CHAT-R/F, GSED) remain subject to their own licences and terms of use.

<div align="center">

**SMILE: because every child deserves to be noticed early.** 💛

</div>

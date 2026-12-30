# SMILE — ECD Digital Adaptation Kit (DAK) & HL7 FHIR R4 Profile Map

WHO currently publishes SMART Guidelines Digital Adaptation Kits for child health (humanitarian IMCI), immunizations, and postnatal care, but **no dedicated ECD / Nurturing Care DAK**. This document defines SMILE's L2 decision logic and L3 FHIR R4 resource mapping as an open foundation.

## 1. FHIR R4 Resource Mapping
| Clinical Concept | FHIR R4 Resource | Terminology / System |
|---|---|---|
| Child & preterm gestational age | `Patient` | `extension/gestational-age-weeks`, BCP-47 `communication.language` |
| Tiered parental consent | `Consent` | `https://smile-ecd.org/consent-scope` (`service`, `ai_triage`, `video_keypoints`, `research_export`, `data_sharing`) |
| GSED Short Form (`gs1`) | `Questionnaire` (`/fhir/R4/Questionnaire/gsed-sf`) | `https://d-score.org/itembank` (136 calibrated items, Rasch `tau` extension) |
| Length/Height, Weight, Head Circ | `Observation` | LOINC `8302-2`, `29463-7`, `9843-4` |
| WHO Z-scores (HAZ, WAZ, WHZ) | `Observation` | `https://www.who.int/tools/child-growth-standards` |
| D-score & corrected DAZ | `Observation` | `https://d-score.org` (`D-SCORE`, `DAZ`) |
| Triage, multi-head risk, forecast & abstention | `RiskAssessment` | `rule_triage`, `conformal_set`, `abstained`, `severe_delay_next_visit_daz_lt_neg2`, `predicted_next_daz` + `ci90`, `model_version` |
| Closed-loop referral | `ServiceRequest` | Priority (`urgent` / `routine`), `reasonCode` |
| Nurturing Care play plan | `CarePlan` | Domain-tagged daily activities citing WHO CCD / 2020 ECD Guidelines |
| Version traceability | `Provenance` | Pins `smile-core` version, ONNX `model_version`, and `dscore_key` |

## 2. L2 Decision Logic Table (Non-Overridable Safety Rules)
| Trigger Condition | Severity | Required Action | Overridable by ML? |
|---|---|---|---|
| Loss of previously acquired skills | `urgent_48h` | Refer (`SKILL_REGRESSION`) | **No** |
| `WHZ < -3` or `MUAC < 11.5 cm` (≥6 mo) | `urgent_48h` | Refer (`SEVERE_ACUTE_MALNUTRITION`) | **No** |
| `Hemoglobin < 7.0 g/dL` (≥6 mo) | `urgent_48h` | Refer (`SEVERE_ANEMIA`) | **No** |
| `|HCZ| > 3.0` | `priority_30d` | Refer (`EXTREME_HEAD_CIRCUMFERENCE`) | **No** |
| WHO 6 motor milestone unachieved > 99th percentile | `priority_30d` | Refer (`WHO_MOTOR_WINDOW_OVERDUE`) | **No** |
| `M-CHAT-R >= 8` (16–30 mo) | `priority_30d` | Refer (`MCHAT_HIGH_RISK`) | **No** |
| `DAZ_corrected < -2.0` (≥4 items) | `priority_30d` | Refer (`SEVERE_DAZ_DELAY`) | **No** |
| Conformal set size != 1 (`active` AI mode) | `priority_30d` | `needs_specialist_review` (abstain) | N/A |
| Calibrated risk ≥ `threshold_refer` (`0.3408`) | `priority_30d` | Upgrade to `refer` | N/A |
| `-2.0 <= DAZ_corrected < -1.0` or `M-CHAT-R 3–7` or `MAM` or `high` concern | Routine | `monitor` + rescreen 4–8 wk | Can only upgrade |

## 3. Aggregate Interoperability (DHIS2)
- Endpoint: `GET /api/v2/analytics/dhis2-export?k_min=5` (`dataSet: "SMILE_ECD_MONTHLY"`)
- Enforces **k-anonymity small-cell suppression** (`<5_SUPPRESSED`) per org unit (`country_code`). Zero PII is exported.

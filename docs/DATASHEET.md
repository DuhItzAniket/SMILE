# Datasheets for SMILE 2.0 Datasets & Reference Tables

## 1. Open Datasets Used in SMILE 2.0

| Dataset | Source / DOI | License | Contents | Committed to Repo? |
|---|---|---|---|---|
| **`childdevdata` v1.1.0** | https://github.com/D-score/childdevdata (DOI `10.5281/zenodo.4700229`) | **CC BY 4.0** | 10 cohorts across 8 countries (`CHL`, `CHN`, `COL`×2, `ECU`, `JAM`×2, `MDG`, `NLD`, `ZAF`); 28,465 visits, 10,831 unique children, 21 instruments | No (gitignored under `data/external/`; fetched via `download_data.py`) |
| **`dscore` v2.1.0 reference tables** | https://github.com/D-score/dscore | **Apache-2.0** | 6 keys (`dutch`, `gcdg`, `gsed1912`, `gsed2212`, `gsed2406`, `gsed2510`), 5,602 calibrated itembank entries, 3,836 item labels, 3,529 reference rows (incl. 7 GSED site curves) | Exported CSV/JSON subsets inside `packages/smile-core/smile_core/data/` with SHA-256 `manifest.json` |
| **WHO Child Growth Standards (0–60 mo)** | https://github.com/WorldHealthOrganization/anthro | WHO reference tables (repo GPL-3) | LMS tables for length/height, weight, WFL, WFH, head circumference, MUAC, and BMI | Normalized CSVs inside `packages/smile-core/smile_core/data/who_growth/` |

**Required Attribution (`childdevdata`):**
> Stef van Buuren, Iris Eekhout, Marta Rubio Codina, et al. (2021). *D-score/childdevdata: childdevdata 1.1.0*. Zenodo. https://doi.org/10.5281/zenodo.4700229 (and Weber et al. 2019, *BMJ Global Health* 4:e001724).

## 2. Legacy Audit-Only File
- **`dataset/ECD Data sets.xlsx`** — SMILE 1.0 synthetic hackathon workbook (Women Development & Child Welfare Dept., Govt. of Andhra Pradesh / RTIH).
  - Contains 1,000 rows (`Low: 713`, `Medium: 279`, `High: 8`).
  - Retained **strictly** for reproducing Study 1 (`research/audit/run_leakage_audit.py`). Never used for model training or clinical claims.

## 3. Future Restricted Datasets (Not Committed)
Access requests must be filed personally by project investigators (never redistribute raw files):
1. **UNICEF MICS6/MICS7** (`https://mics.unicef.org/surveys`) — ECDI/ECDI2030 across 120+ countries
2. **The DHS Program** (`https://dhsprogram.com/data/`) — 90+ countries incl. India NFHS-5
3. **Young Lives** (`https://www.younglives.org.uk/using-our-data`) — Ethiopia, India, Peru, Vietnam
4. **ClinEpiDB** (`https://clinepidb.org/`) — MAL-ED (incl. Vellore, India), PROVIDE, WASH Benefits
5. **WHO GSED Validation Data** — upon request to WHO GSED team & site PIs
6. **NIMH Data Archive (NDA)** (`https://nda.nih.gov/`) — infant-sibling autism cohorts

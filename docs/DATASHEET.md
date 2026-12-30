# Datasheets for SMILE Datasets & Reference Tables

## 1. SMILE-FM-65M Open Global Pretraining Corpus (15 Real Empirical Sources)

All **363,399 records** (**3,650,047 observed tokens**) in `data/external/foundation/smile_foundation_corpus.npz` originate strictly from real open empirical repositories (`CC BY 4.0`, `CC0`, or `US Public Domain`). **Zero synthetic training rows** are included.

- **Corpus summary artifact:** `backend/app/artifacts/foundation_corpus_summary.json`
- **Harmonized sequence vocabulary:** `4,608` deterministic tokens (`MAX_SEQ_LEN = 32`, `3,836` WHO GSED item slots + `256` ISO-3 country slots + standardized clinical/anthropometry/WASH/hematology/humanitarian tokens)
- **Label coverage across all 363,399 rows:** Stunting `28,021` · Wasting `17,276` · Anemia `21,700` · Underweight `17,502` · Developmental delay `27,427` · Epi/humanitarian burden (`epi_risk_norm`) `292,301`
- **Pre-staged Drive NPZ sizes (gitignored locally):** `smile_foundation_corpus.npz` (`5,516,107 B` / `5.52 MB`) and `smile_longitudinal_finetune.npz` (`507,697 B` / `0.51 MB`, `13,746` transitions)

| # | Source ID (`schema.py`) | Scope / Organization | Records | Avg Tokens | Real Targets | License | Reference / DOI |
|---:|---|---|---:|---:|---|---|---|
| 0 | `childdevdata_v1.1` | **8 countries** (`CHL, CHN, COL, ECU, JAM, MDG, NLD, ZAF`), 10 cohorts, 21 instruments | 28,465 | 22.09 | `dev_delay: 26,332` | CC BY 4.0 | [`10.5281/zenodo.4700229`](https://doi.org/10.5281/zenodo.4700229) |
| 1 | `cdc_nhanes_2011_2023` | **USA** — CDC NHANES (5 cycles `G/H/I/J/L`, `DEMO+BMX+CBC`, ≤19y) | 18,549 | 12.38 | `stunting: 5,621`, `wasting: 5,607`, `anemia: 13,325`, `underweight: 5,662` | US Public Domain | [`wwwn.cdc.gov/nchs/nhanes`](https://wwwn.cdc.gov/nchs/nhanes/) |
| 2 | `zenodo_drc_dhs_2023_24` | **COD** — DRC 2023–24 DHS child malnutrition (`haz.dta`) | 10,745 | 14.50 | `stunting: 10,745`, `wasting: 10,678`, `underweight: 10,740` | CC BY 4.0 | [`10.5281/zenodo.23866748`](https://doi.org/10.5281/zenodo.23866748) |
| 3 | `zenodo_chn_qinghai_yyb` | **CHN** — Qinghai infant anemia & stunting (`Data of YYB surveys.xlsx`, 6–23 mo) | 8,421 | 10.98 | `stunting: 8,360`, `anemia: 8,375` | CC0 | [`10.5281/zenodo.5023569`](https://doi.org/10.5281/zenodo.5023569) |
| 4 | `zenodo_mmr_stunting_wash` | **MMR** — Myanmar under-5 stunting & WASH survey | 1,207 | 8.29 | `stunting: 1,207` | CC0 | [`10.5281/zenodo.10015315`](https://doi.org/10.5281/zenodo.10015315) |
| 5 | `zenodo_nga_double_burden` | **NGA** — Two-state double burden of malnutrition | 1,200 | 13.98 | Unsupervised clinical/SES tokens | CC0 | [`10.5281/zenodo.5567910`](https://doi.org/10.5281/zenodo.5567910) |
| 6 | `zenodo_zaf_limpopo_chw_ecd` | **ZAF** — Limpopo CHW home-visit ECD RCT (`MDAT DAZ` held out for zero-shot eval) | 1,095 | 13.79 | `stunting: 1,095`, `dev_delay: 1,095` | CC0 | [`10.5281/zenodo.7826761`](https://doi.org/10.5281/zenodo.7826761) |
| 7 | `zenodo_mli_irc_cmam` | **MLI** — International Rescue Committee CMAM relapse cohort | 420 | 16.01 | `stunting: 328`, `wasting: 329`, `underweight: 420` | CC BY 4.0 | [`10.5281/zenodo.7938179`](https://doi.org/10.5281/zenodo.7938179) |
| 8 | `zenodo_zmb_chw_bsid` | **ZMB** — Zambia CHW screening & parenting groups RCT (`BSID/MICS`) | 377 | 11.77 | `stunting: 359`, `wasting: 356`, `underweight: 374` | CC0 | [`10.5281/zenodo.4947709`](https://doi.org/10.5281/zenodo.4947709) |
| 9 | `zenodo_tza_arusha_endip` | **TZA** — Tanzania Arusha ENDIP undernutrition survey | 306 | 14.00 | `stunting: 306`, `wasting: 306`, `underweight: 306` | CC BY 4.0 | [`10.5281/zenodo.22209146`](https://doi.org/10.5281/zenodo.22209146) |
| 10 | `unicef_sdmx_nutrition` | **219 economies** — UNICEF Global SDMX disaggregated nutrition | 251,822 | 9.00 | `epi_risk_norm: 251,822` | CC BY 4.0 | [UNICEF SDMX Nutrition](https://sdmx.data.unicef.org/ws/public/sdmxapi/rest/data/UNICEF,NUTRITION,1.0/.NT_ANT_HAZ_NE2+NT_ANT_WHZ_NE2+NT_ANT_WHZ_NE3+NT_ANT_WAZ_NE2..?format=csv) |
| 11 | `unicef_sdmx_ecd` | **228 economies** — UNICEF Global SDMX ECDI / ECDI2030 | 12,600 | 8.00 | `epi_risk_norm: 12,600` | CC BY 4.0 | [UNICEF SDMX ECD](https://sdmx.data.unicef.org/ws/public/sdmxapi/rest/data/UNICEF,ECD,1.0/all?format=csv) |
| 12 | `ifrc_redcross_appeals` | **165 countries** — IFRC Red Cross / Red Crescent Global Appeals | 3,330 | 5.84 | `epi_risk_norm: 3,211` | CC BY 4.0 / IFRC Open Data | [HDX IFRC Appeals](https://data.humdata.org/dataset/db9eb2a2-c223-4d7f-a6a1-61d27da48ab9/resource/52f38260-b4ec-452a-804a-65ccdd019b53/download/appeals_data_global.csv) |
| 13 | `hdx_ipc_acute_malnutrition` | **4 crisis contexts** (`SOM, MOZ, HTI, SSD`) — UN OCHA HDX IPC | 487 | 4.17 | `epi_risk_norm: 293` | CC BY 4.0 / HDX IPC | [`data.humdata.org`](https://data.humdata.org/) |
| 14 | `unicef_who_wb_jme_2025` | **Global** — UNICEF/WHO/WB Joint Malnutrition Estimates 2025 | 24,375 | 4.00 | `epi_risk_norm: 24,375` | CC BY 4.0 | [`10.5281/zenodo.18851525`](https://doi.org/10.5281/zenodo.18851525) |
| **Total** | **15 real open datasets** | **228 economies · WHO GSED · UNICEF · IFRC · CDC · Zenodo** | **363,399** | **10.04** | **All 6 domains covered** | **Open empirical** | Reproducible via `build_foundation_corpus.py` |

## 2. Core Reference Tables Committed Inside `smile-core`

| Reference Package | Source | License | Contents | Committed to Repo? |
|---|---|---|---|---|
| **`dscore` v2.1.0 reference tables** | https://github.com/D-score/dscore | **Apache-2.0** | 6 keys (`dutch`, `gcdg`, `gsed1912`, `gsed2212`, `gsed2406`, `gsed2510`), 5,602 calibrated itembank entries, 3,836 item labels, 3,529 reference rows (incl. 7 GSED site curves) | Exported CSV/JSON subsets inside `packages/smile-core/smile_core/data/` with SHA-256 `manifest.json` |
| **WHO Child Growth Standards (0–60 mo)** | https://github.com/WorldHealthOrganization/anthro | WHO reference tables (repo GPL-3) | LMS tables for length/height, weight, WFL, WFH, head circumference, MUAC, and BMI | Normalized CSVs inside `packages/smile-core/smile_core/data/who_growth/` |

**Required Attribution (`childdevdata`):**
> Stef van Buuren, Iris Eekhout, Marta Rubio Codina, et al. (2021). *D-score/childdevdata: childdevdata 1.1.0*. Zenodo. https://doi.org/10.5281/zenodo.4700229 (and Weber et al. 2019, *BMJ Global Health* 4:e001724).

**Additional Attributions:** CDC/NCHS NHANES (`2011–2023`, US Public Domain), UNICEF Data Warehouse SDMX API (`NUTRITION`, `ECD`, CC BY 4.0), UNICEF/WHO/World Bank Joint Malnutrition Estimates 2025 (CC BY 4.0), IFRC Go / Red Cross Global Appeals (HDX Open Data), UN OCHA HDX IPC Acute Malnutrition CSVs, and Zenodo cohort authors (`23866748`, `5023569`, `10015315`, `5567910`, `7826761`, `7938179`, `4947709`, `22209146`).

## 3. Legacy Audit-Only File
- **`dataset/ECD Data sets.xlsx`** — Legacy synthetic hackathon workbook (Women Development & Child Welfare Dept., Govt. of Andhra Pradesh / RTIH).
  - Contains 1,000 rows (`Low: 713`, `Medium: 279`, `High: 8`).
  - Retained **strictly** for reproducing Study 1 (`research/audit/run_leakage_audit.py`). Never used for model training or clinical claims.

## 4. Future Restricted Datasets (Not Committed)
Access requests must be filed personally by project investigators (never redistribute raw files):
1. **UNICEF MICS6/MICS7** (`https://mics.unicef.org/surveys`) — microdata ECDI/ECDI2030 across 120+ countries
2. **The DHS Program** (`https://dhsprogram.com/data/`) — 90+ countries incl. India NFHS-5
3. **Young Lives** (`https://www.younglives.org.uk/using-our-data`) — Ethiopia, India, Peru, Vietnam
4. **ClinEpiDB** (`https://clinepidb.org/`) — MAL-ED (incl. Vellore, India), PROVIDE, WASH Benefits
5. **WHO GSED Validation Data** — upon request to WHO GSED team & site PIs
6. **NIMH Data Archive (NDA)** (`https://nda.nih.gov/`) — infant-sibling autism cohorts

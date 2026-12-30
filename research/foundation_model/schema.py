"""Shared deterministic vocabulary & schema for SMILE-FM-65M (4,608 tokens).

Single source of truth imported by:
  - research/foundation_model/build_foundation_corpus.py
  - research/foundation_model/model_50m.py
  - notebooks/SMILE_Colab_L4_Foundation_65M.ipynb
"""

from __future__ import annotations

import csv
import zlib
from pathlib import Path

VOCAB_SIZE = 4608
MAX_SEQ_LEN = 32
COUNTRY_OFFSET = 4352
COUNTRY_SLOTS = 256
GSED_OFFSET = 516
GSED_SLOTS = 3836

# Fixed monotonic clinical safety features (8 features aligned with non-negative softplus skip):
# Higher value MUST weakly increase risk probability (never decrease risk).
MONO_FEATURE_NAMES = [
    "neg_current_daz_corrected",
    "neg_min_historical_daz",
    "is_preterm",
    "neg_res_language",
    "neg_res_gross_motor",
    "neg_res_fine_motor",
    "neg_res_social_cognitive",
    "neg_daz_slope_per_year",
]

# Standardized clinical, nutrition, WASH, hematology, developmental & humanitarian tokens (1..515)
SCHEMA_TOKENS: list[str] = [
    "__PAD__",
    # Demographics & birth
    "age_months",
    "age_years",
    "sex_male",
    "is_preterm",
    "gestational_age_weeks",
    "birth_weight_kg",
    "birth_order",
    "hospital_delivery",
    "urban",
    "household_size",
    "wealth_quantile",
    "poverty_income_ratio",
    "maternal_age_years",
    "maternal_education",
    "maternal_employment",
    "maternal_bmi",
    "father_education",
    # Anthropometry & WHO 2006 growth Z-scores
    "weight_kg",
    "length_height_cm",
    "head_circ_cm",
    "muac_cm",
    "bmi",
    "haz",
    "waz",
    "whz",
    "hcz",
    "muacz",
    "bmiz",
    "stunted_flag",
    "underweight_flag",
    "wasted_flag",
    "sam_flag",
    "mam_flag",
    "overweight_flag",
    # Hematology & morbidity
    "hemoglobin_g_dl",
    "anemia_flag",
    "severe_anemia_flag",
    "days_sick_per_month",
    "diarrhea_flag",
    "fever_flag",
    "ari_flag",
    "vaccinated_flag",
    # Feeding & WASH
    "breastfeeding_flag",
    "breastfeeding_months",
    "complementary_feed_age_m",
    "dietary_diversity_score",
    "food_variety_score",
    "food_insecurity_flag",
    "improved_water_flag",
    "water_treatment_flag",
    "improved_sanitation_flag",
    "handwashing_water_flag",
    "handwashing_soap_flag",
    "yyb_supplement_flag",
    # Child development & caregiving
    "d_score",
    "d_sem",
    "daz",
    "daz_corrected",
    "res_language",
    "res_fine_motor",
    "res_gross_motor",
    "res_social_cognitive",
    "daz_slope_per_year",
    "min_historical_daz",
    "mdat_gm_daz",
    "mdat_fm_daz",
    "mdat_lang_daz",
    "mdat_soc_daz",
    "mics_ecdi_score",
    "home_stimulation_score",
    "caregiver_distress_score",
    "mchat_score",
    # CMAM / relapse longitudinal nutrition
    "enrol_whz",
    "enrol_waz",
    "enrol_haz",
    "enrol_muac_cm",
    "los_days",
    # Epidemiological & humanitarian context (UNICEF SDMX, JME, IFRC Red Cross, OCHA IPC)
    "unicef_stunting_pct",
    "unicef_wasting_pct",
    "unicef_severe_wasting_pct",
    "unicef_underweight_pct",
    "unicef_overweight_pct",
    "unicef_ecdi_on_track_pct",
    "unicef_obs_year",
    "unicef_indicator_code",
    "unicef_sex_code",
    "unicef_wealth_code",
    "unicef_residence_code",
    "unicef_age_group_code",
    "unicef_maternal_edu_code",
    "jme_country_stunting_pct",
    "jme_country_wasting_pct",
    "jme_country_overweight_pct",
    "ifrc_severity_level",
    "ifrc_beneficiaries_log10",
    "ifrc_amount_requested_log10",
    "ifrc_funding_ratio",
    "ifrc_appeal_count_log10",
    "ifrc_year",
    "ipc_gam_caseload_log10",
    "ipc_sam_caseload_log10",
    "ipc_mam_caseload_log10",
    "ipc_phase_severity",
    "ipc_year",
    # Additional WASH / SES / survey generic continuous slots
    "source_survey_year",
    "n_items_observed",
    "pass_proportion",
    "cohort_context_flag",
]

TOKEN_TO_ID: dict[str, int] = {name: idx for idx, name in enumerate(SCHEMA_TOKENS)}

# Source ID registry (uint8)
SOURCE_NAMES: list[str] = [
    "childdevdata_v1.1",          # 0
    "cdc_nhanes_2011_2023",       # 1
    "zenodo_drc_dhs_2023_24",     # 2
    "zenodo_chn_qinghai_yyb",     # 3
    "zenodo_mmr_stunting_wash",   # 4
    "zenodo_nga_double_burden",   # 5
    "zenodo_zaf_limpopo_chw_ecd", # 6
    "zenodo_mli_irc_cmam",        # 7
    "zenodo_zmb_chw_bsid",        # 8
    "zenodo_tza_arusha_endip",    # 9
    "unicef_sdmx_nutrition",      # 10
    "unicef_sdmx_ecd",            # 11
    "ifrc_redcross_appeals",      # 12
    "hdx_ipc_acute_malnutrition", # 13
    "unicef_who_wb_jme_2025",     # 14
]

# Modality IDs for value encoder (0=PAD, 1=demographic/SES, 2=anthropometry/lab, 3=WASH/caregiving, 4=ECD/GSED, 5=humanitarian/epi, 6=country)
MODALITY_PAD = 0
MODALITY_DEMO = 1
MODALITY_ANTHRO = 2
MODALITY_WASH = 3
MODALITY_ECD = 4
MODALITY_EPI = 5
MODALITY_COUNTRY = 6

# Domain target slots in corpus:
# [0]=stunting (HAZ < -2), [1]=wasting (WHZ < -2), [2]=anemia (Hb < 11 g/dL),
# [3]=underweight (WAZ < -2), [4]=dev_delay (DAZ < -1 or MDAT<-1), [5]=normalized_continuous_risk (0..1)
TARGET_NAMES = [
    "stunting",
    "wasting",
    "anemia",
    "underweight",
    "dev_delay",
    "epi_risk_norm",
]


def load_gsed_item_vocab(itemtable_csv: Path | None = None) -> dict[str, int]:
    """Load deterministic sorted mapping of WHO GSED item codes to token IDs [516..4351]."""
    if itemtable_csv is None:
        itemtable_csv = (
            Path(__file__).resolve().parents[2]
            / "packages"
            / "smile-core"
            / "smile_core"
            / "data"
            / "dscore_itemtable.csv"
        )
    if not itemtable_csv.exists():
        return {}
    items: list[str] = []
    with itemtable_csv.open(encoding="utf-8") as f:
        reader = csv.DictReader(f)
        for row in reader:
            code = str(row.get("item", "")).strip()
            if code:
                items.append(code)
    items = sorted(set(items))[:GSED_SLOTS]
    return {code: GSED_OFFSET + idx for idx, code in enumerate(items)}


def country_token_id(iso3: str | None) -> int:
    code = (str(iso3 or "UNK").strip().upper()[:3]) or "UNK"
    return COUNTRY_OFFSET + (zlib.crc32(code.encode("utf-8")) % COUNTRY_SLOTS)


def modality_for_token(token_id: int) -> int:
    if token_id == 0:
        return MODALITY_PAD
    if token_id >= COUNTRY_OFFSET:
        return MODALITY_COUNTRY
    if token_id >= GSED_OFFSET:
        return MODALITY_ECD
    name = SCHEMA_TOKENS[token_id] if token_id < len(SCHEMA_TOKENS) else ""
    if name in {
        "age_months", "age_years", "sex_male", "is_preterm", "gestational_age_weeks",
        "birth_weight_kg", "birth_order", "hospital_delivery", "urban", "household_size",
        "wealth_quantile", "poverty_income_ratio", "maternal_age_years", "maternal_education",
        "maternal_employment", "maternal_bmi", "father_education",
    }:
        return MODALITY_DEMO
    if name in {
        "weight_kg", "length_height_cm", "head_circ_cm", "muac_cm", "bmi", "haz", "waz",
        "whz", "hcz", "muacz", "bmiz", "stunted_flag", "underweight_flag", "wasted_flag",
        "sam_flag", "mam_flag", "overweight_flag", "hemoglobin_g_dl", "anemia_flag",
        "severe_anemia_flag", "days_sick_per_month", "diarrhea_flag", "fever_flag",
        "ari_flag", "vaccinated_flag", "enrol_whz", "enrol_waz", "enrol_haz", "enrol_muac_cm", "los_days",
    }:
        return MODALITY_ANTHRO
    if name in {
        "breastfeeding_flag", "breastfeeding_months", "complementary_feed_age_m",
        "dietary_diversity_score", "food_variety_score", "food_insecurity_flag",
        "improved_water_flag", "water_treatment_flag", "improved_sanitation_flag",
        "handwashing_water_flag", "handwashing_soap_flag", "yyb_supplement_flag",
        "home_stimulation_score", "caregiver_distress_score",
    }:
        return MODALITY_WASH
    if name.startswith(("unicef_", "jme_", "ifrc_", "ipc_", "source_", "cohort_")):
        return MODALITY_EPI
    return MODALITY_ECD

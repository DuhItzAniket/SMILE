"""Download, harmonize, and tokenize 13+ real open global child health, malnutrition & ECD datasets.

Zero synthetic data — every single record originates from open empirical repositories
(CC BY 4.0, CC0, or US Public Domain):
  1. D-score/childdevdata v1.1.0 (8 countries, 28,465 visits, 560+ WHO GSED items)
  2. CDC NHANES 2011-2023 (5 cycles, pediatric anthropometry + hemoglobin, USA)
  3. DRC 2023-24 DHS Child Malnutrition (Zenodo 23866748, COD)
  4. China Qinghai YYB Infant Anemia & Stunting (Zenodo 5023569, CHN)
  5. Myanmar Under-5 Stunting & WASH Survey (Zenodo 10015315, MMR)
  6. Nigeria Two-State Double Burden of Malnutrition (Zenodo 5567910, NGA)
  7. South Africa Limpopo CHW Home-Visit ECD RCT (Zenodo 7826761, ZAF)
  8. IRC Mali CMAM Acute Malnutrition Relapse Cohort (Zenodo 7938179, MLI)
  9. Zambia CHW Screening & Parenting Groups RCT (Zenodo 4947709, ZMB)
 10. Tanzania Arusha ENDIP Undernutrition Survey (Zenodo 22209146, TZA)
 11. UNICEF Global SDMX Disaggregated Child Malnutrition (~219 countries)
 12. UNICEF Global SDMX Early Childhood Development ECDI/ECDI2030 (~228 countries)
 13. IFRC Red Cross Global Humanitarian Appeals + UN OCHA HDX IPC Acute Malnutrition + JME 2025

Writes (gitignored):
  data/external/foundation/smile_foundation_corpus.npz
  data/external/foundation/smile_longitudinal_finetune.npz
Writes (committed summary):
  backend/app/artifacts/foundation_corpus_summary.json
"""

from __future__ import annotations

import hashlib
import io
import json
import math
import sys
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import httpx
import numpy as np
import pandas as pd

REPO_ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO_ROOT / "packages" / "smile-core"))
sys.path.insert(0, str(REPO_ROOT))

from smile_core.growth import evaluate_growth  # noqa: E402
from research.foundation_model.schema import (  # noqa: E402
    MAX_SEQ_LEN,
    MONO_FEATURE_NAMES,
    SOURCE_NAMES,
    TARGET_NAMES,
    TOKEN_TO_ID,
    VOCAB_SIZE,
    country_token_id,
    load_gsed_item_vocab,
    modality_for_token,
)

RAW_DIR = REPO_ROOT / "data" / "external" / "foundation" / "raw"
OUT_DIR = REPO_ROOT / "data" / "external" / "foundation"
SUMMARY_PATH = REPO_ROOT / "backend" / "app" / "artifacts" / "foundation_corpus_summary.json"

IPC_CSVS = {
    "SOM": "https://data.humdata.org/dataset/105bd7fb-dcb3-4bb0-a3f5-9689f7339bf2/resource/4764349a-c4ea-467c-b852-18330519519d/download/somalia_acute_malnutrition_burden_historical.csv",
    "MOZ": "https://data.humdata.org/dataset/3af7aa97-3195-4fc1-9dd7-afd6ce020aca/resource/28c96b2a-583f-45b4-afc0-b8edfd961390/download/mozambique_acute_malnutrition_historical.csv",
    "HTI": "https://data.humdata.org/dataset/bf71bac2-106a-47fb-b6d8-24ff19f3033a/resource/20b706c5-31f1-4747-916b-c95d7e0717db/download/haiti_acute_malnutrition_historical.csv",
    "SSD": "https://data.humdata.org/dataset/e8cf0720-45d4-4f7a-b1a4-b2b602c8f655/resource/627560a0-86ca-4391-97cc-e47d453f9485/download/south-sudan-acute-malnutrion-july-2024-june-2025.csv",
}
IFRC_URL = "https://data.humdata.org/dataset/db9eb2a2-c223-4d7f-a6a1-61d27da48ab9/resource/52f38260-b4ec-452a-804a-65ccdd019b53/download/appeals_data_global.csv"
UNICEF_NUT_URL = "https://sdmx.data.unicef.org/ws/public/sdmxapi/rest/data/UNICEF,NUTRITION,1.0/.NT_ANT_HAZ_NE2+NT_ANT_WHZ_NE2+NT_ANT_WHZ_NE3+NT_ANT_WAZ_NE2..?format=csv"
UNICEF_ECD_URL = "https://sdmx.data.unicef.org/ws/public/sdmxapi/rest/data/UNICEF,ECD,1.0/all?format=csv"

NHANES_CYCLES = [
    ("2011-2012", "2011", "G"),
    ("2013-2014", "2013", "H"),
    ("2015-2016", "2015", "I"),
    ("2017-2018", "2017", "J"),
    ("2021-2023", "2021", "L"),
]


def _sha256(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def _download_cached(client: httpx.Client, url: str, dest: Path, retries: int = 3) -> Path:
    dest.parent.mkdir(parents=True, exist_ok=True)
    if dest.exists() and dest.stat().st_size > 100:
        return dest
    last_err: Exception | None = None
    for attempt in range(1, retries + 1):
        try:
            r = client.get(url)
            r.raise_for_status()
            dest.write_bytes(r.content)
            return dest
        except Exception as exc:
            last_err = exc
            time.sleep(1.5 * attempt)
    raise RuntimeError(f"Failed downloading {url}: {last_err}")


def _download_zenodo_file(client: httpx.Client, record_id: int, filename_substr: str, out_name: str) -> Path:
    dest = RAW_DIR / out_name
    if dest.exists() and dest.stat().st_size > 100:
        return dest
    meta = client.get(f"https://zenodo.org/api/records/{record_id}").json()
    files = meta.get("files", [])
    exact = [f for f in files if f["key"].lower() == filename_substr.lower()]
    if exact:
        return _download_cached(client, exact[0]["links"]["self"], dest)
    matches = [
        f for f in files
        if filename_substr.lower() in f["key"].lower() and "readme" not in f["key"].lower()
    ]
    if not matches:
        matches = [f for f in files if filename_substr.lower() in f["key"].lower()]
    if not matches:
        raise FileNotFoundError(f"'{filename_substr}' not found in Zenodo record {record_id}")
    return _download_cached(client, matches[0]["links"]["self"], dest)


def _norm_val(token_name: str, val: float) -> float:
    """Clip and scale continuous feature into a clean bounded numeric range for Fourier encoding."""
    if token_name in ("age_months", "complementary_feed_age_m", "breastfeeding_months"):
        return float(np.clip(val / 60.0, -0.2, 4.0))
    if token_name == "age_years":
        return float(np.clip(val / 20.0, 0.0, 2.0))
    if token_name == "weight_kg" or token_name == "birth_weight_kg":
        return float(np.clip(val / 20.0, 0.0, 6.0))
    if token_name == "length_height_cm":
        return float(np.clip((val - 80.0) / 30.0, -3.0, 4.0))
    if token_name == "head_circ_cm":
        return float(np.clip((val - 45.0) / 10.0, -3.0, 3.0))
    if token_name in ("muac_cm", "enrol_muac_cm"):
        return float(np.clip((val - 14.0) / 4.0, -3.0, 5.0))
    if token_name in ("bmi", "maternal_bmi"):
        return float(np.clip((val - 20.0) / 10.0, -2.0, 5.0))
    if token_name == "hemoglobin_g_dl":
        return float(np.clip((val - 11.0) / 3.0, -4.0, 4.0))
    if token_name == "d_score":
        return float(np.clip((val - 50.0) / 25.0, -3.0, 3.0))
    if token_name == "d_sem":
        return float(np.clip(val / 5.0, 0.0, 4.0))
    if token_name in ("haz", "waz", "whz", "hcz", "muacz", "bmiz", "daz", "daz_corrected", "enrol_whz", "enrol_waz", "enrol_haz", "min_historical_daz", "mdat_gm_daz", "mdat_fm_daz", "mdat_lang_daz", "mdat_soc_daz"):
        return float(np.clip(val / 3.0, -3.0, 3.0))
    if token_name in ("unicef_stunting_pct", "unicef_wasting_pct", "unicef_severe_wasting_pct", "unicef_underweight_pct", "unicef_overweight_pct", "unicef_ecdi_on_track_pct", "jme_country_stunting_pct", "jme_country_wasting_pct", "jme_country_overweight_pct"):
        return float(np.clip(val / 100.0, 0.0, 1.0))
    if token_name in ("unicef_obs_year", "ifrc_year", "ipc_year", "source_survey_year"):
        return float(np.clip((val - 2000.0) / 25.0, -2.0, 2.0))
    return float(np.clip(val, -6.0, 6.0))


class CorpusBuilder:
    def __init__(self, gsed_vocab: dict[str, int]):
        self.gsed_vocab = gsed_vocab
        self.tids: list[np.ndarray] = []
        self.vals: list[np.ndarray] = []
        self.mods: list[np.ndarray] = []
        self.masks: list[np.ndarray] = []
        self.targets: list[np.ndarray] = []
        self.tmasks: list[np.ndarray] = []
        self.sids: list[np.ndarray] = []
        self.gids: list[np.ndarray] = []
        self._next_group_id: int = 1
        self.source_stats: list[dict[str, Any]] = []

    def add_records(
        self,
        source_id: int,
        rows_kv: list[tuple[list[tuple[int, float]], dict[int, float]]],
        meta: dict[str, Any],
        group_keys: list[str] | None = None,
    ) -> None:
        if not rows_kv:
            return
        n = len(rows_kv)
        if group_keys is not None and len(group_keys) != n:
            raise ValueError(f"group_keys length ({len(group_keys)}) != rows_kv length ({n})")
        tid_arr = np.zeros((n, MAX_SEQ_LEN), dtype=np.uint16)
        val_arr = np.zeros((n, MAX_SEQ_LEN), dtype=np.float32)
        mod_arr = np.zeros((n, MAX_SEQ_LEN), dtype=np.uint8)
        msk_arr = np.zeros((n, MAX_SEQ_LEN), dtype=bool)
        tgt_arr = np.zeros((n, len(TARGET_NAMES)), dtype=np.float32)
        tmk_arr = np.zeros((n, len(TARGET_NAMES)), dtype=bool)
        sid_arr = np.full(n, source_id, dtype=np.uint8)

        if group_keys is not None:
            gmap: dict[str, int] = {}
            gid_arr = np.empty(n, dtype=np.int32)
            for i, gkey in enumerate(group_keys):
                gid = gmap.get(gkey)
                if gid is None:
                    gid = self._next_group_id
                    self._next_group_id += 1
                    gmap[gkey] = gid
                gid_arr[i] = gid
        else:
            gid_arr = np.arange(self._next_group_id, self._next_group_id + n, dtype=np.int32)
            self._next_group_id += n

        for i, (pairs, tgts) in enumerate(rows_kv):
            for j, (tid, v) in enumerate(pairs[:MAX_SEQ_LEN]):
                if tid <= 0 or tid >= VOCAB_SIZE or not math.isfinite(v):
                    continue
                tid_arr[i, j] = tid
                val_arr[i, j] = v
                mod_arr[i, j] = modality_for_token(tid)
                msk_arr[i, j] = True
            for k, tv in tgts.items():
                if 0 <= k < len(TARGET_NAMES) and math.isfinite(tv):
                    tgt_arr[i, k] = float(tv)
                    tmk_arr[i, k] = True

        self.tids.append(tid_arr)
        self.vals.append(val_arr)
        self.mods.append(mod_arr)
        self.masks.append(msk_arr)
        self.targets.append(tgt_arr)
        self.tmasks.append(tmk_arr)
        self.sids.append(sid_arr)
        self.gids.append(gid_arr)

        stat = {
            "source_id": source_id,
            "name": SOURCE_NAMES[source_id],
            "n_records": int(n),
            "n_unique_groups": int(len(np.unique(gid_arr))),
            "avg_tokens_per_record": round(float(msk_arr.sum(axis=1).mean()), 2),
            "labeled_targets": {TARGET_NAMES[k]: int(tmk_arr[:, k].sum()) for k in range(len(TARGET_NAMES)) if tmk_arr[:, k].sum() > 0},
            **meta,
        }
        self.source_stats.append(stat)
        print(f"  [+{n:>7,} rows | groups={stat['n_unique_groups']:>7,} | avg_tok={stat['avg_tokens_per_record']:4.1f}] {SOURCE_NAMES[source_id]}")

    def finalize(self) -> tuple[dict[str, np.ndarray], dict[str, Any]]:
        corpus = {
            "token_ids": np.concatenate(self.tids, axis=0),
            "values": np.concatenate(self.vals, axis=0),
            "modalities": np.concatenate(self.mods, axis=0),
            "mask": np.concatenate(self.masks, axis=0),
            "domain_targets": np.concatenate(self.targets, axis=0),
            "target_mask": np.concatenate(self.tmasks, axis=0),
            "source_id": np.concatenate(self.sids, axis=0),
            "group_id": np.concatenate(self.gids, axis=0).astype(np.int32),
        }
        total_rows = int(corpus["token_ids"].shape[0])
        total_tokens = int(corpus["mask"].sum())
        summary = {
            "generated_at": datetime.now(timezone.utc).isoformat(),
            "vocab_size": VOCAB_SIZE,
            "max_seq_len": MAX_SEQ_LEN,
            "n_sources": len(self.source_stats),
            "total_records": total_rows,
            "n_unique_groups": int(len(np.unique(corpus["group_id"]))),
            "total_observed_tokens": total_tokens,
            "target_counts": {
                TARGET_NAMES[k]: int(corpus["target_mask"][:, k].sum())
                for k in range(len(TARGET_NAMES))
            },
            "sources": self.source_stats,
        }
        return corpus, summary


def _kv(pairs_dict: dict[str, float | None], country: str | None = None, gsed_items: list[tuple[int, float]] | None = None) -> list[tuple[int, float]]:
    out: list[tuple[int, float]] = []
    if country:
        out.append((country_token_id(country), 1.0))
    for k, v in pairs_dict.items():
        if v is None:
            continue
        fv = float(v)
        if not math.isfinite(fv):
            continue
        tid = TOKEN_TO_ID.get(k)
        if tid is not None:
            out.append((tid, _norm_val(k, fv)))
    if gsed_items:
        out.extend(gsed_items)
    return out


def _safe_float(x: Any) -> float | None:
    try:
        v = float(x)
        return v if math.isfinite(v) else None
    except Exception:
        return None


def _hash_cat(val: Any, mod: int = 32) -> float | None:
    if val is None or (isinstance(val, float) and not math.isfinite(val)):
        return None
    s = str(val).strip()
    if not s or s.lower() == "nan":
        return None
    import zlib
    return float(zlib.crc32(s.encode("utf-8")) % mod) / float(mod)


def _load_country_context(unicef_nut: pd.DataFrame, unicef_ecd: pd.DataFrame, jme_df: pd.DataFrame | None, ifrc_df: pd.DataFrame | None) -> dict[str, dict[str, float]]:
    ctx: dict[str, dict[str, float]] = {}

    def set_latest(df: pd.DataFrame, area_col: str, ind_col: str, val_col: str, ind_map: dict[str, str]) -> None:
        if df is None or df.empty:
            return
        sub = df.copy()
        sub["_v"] = pd.to_numeric(sub[val_col], errors="coerce")
        sub = sub[sub["_v"].notna()]
        if "TIME_PERIOD" in sub.columns:
            sub["_yr"] = pd.to_numeric(sub["TIME_PERIOD"].astype(str).str[:4], errors="coerce").fillna(0)
            sub = sub.sort_values("_yr")
        for ind_code, feat_name in ind_map.items():
            m = sub[sub[ind_col].astype(str).str.contains(ind_code, na=False)]
            for iso, grp in m.groupby(area_col):
                key = str(iso).strip().upper()[:3]
                if len(key) == 3:
                    ctx.setdefault(key, {})[feat_name] = float(grp["_v"].iloc[-1])

    set_latest(
        unicef_nut, "REF_AREA", "INDICATOR", "OBS_VALUE",
        {
            "NT_ANT_HAZ_NE2": "unicef_stunting_pct",
            "NT_ANT_WHZ_NE2": "unicef_wasting_pct",
            "NT_ANT_WHZ_NE3": "unicef_severe_wasting_pct",
            "NT_ANT_WAZ_NE2": "unicef_underweight_pct",
        },
    )
    set_latest(unicef_ecd, "REF_AREA", "INDICATOR", "OBS_VALUE", {"ECD_": "unicef_ecdi_on_track_pct"})

    if ifrc_df is not None and not ifrc_df.empty and "country.iso3" in ifrc_df.columns:
        sev = pd.to_numeric(ifrc_df.get("event_details.ifrc_severity_level"), errors="coerce")
        ben = pd.to_numeric(ifrc_df.get("initial_num_beneficiaries"), errors="coerce").fillna(0)
        tmp = pd.DataFrame({
            "iso3": ifrc_df["country.iso3"].astype(str).str.upper().str[:3],
            "sev": sev.fillna(0),
            "ben": ben,
        })
        for iso, grp in tmp.groupby("iso3"):
            if len(iso) == 3:
                c = ctx.setdefault(iso, {})
                c["ifrc_appeal_count_log10"] = math.log10(len(grp) + 1.0)
                c["ifrc_severity_level"] = float(grp["sev"].max())
                c["ifrc_beneficiaries_log10"] = math.log10(float(grp["ben"].sum()) + 1.0)

    if jme_df is not None and not jme_df.empty:
        # Attempt to locate country ISO3 & stunting/wasting columns
        iso_col = next((c for c in jme_df.columns if "iso" in str(c).lower()), None)
        st_col = next((c for c in jme_df.columns if "stunt" in str(c).lower() and ("est" in str(c).lower() or "point" in str(c).lower() or "value" in str(c).lower())), None)
        if iso_col and st_col:
            vals = pd.to_numeric(jme_df[st_col], errors="coerce")
            for iso, v in zip(jme_df[iso_col].astype(str).str.upper().str[:3], vals):
                if len(iso) == 3 and pd.notna(v):
                    ctx.setdefault(iso, {})["jme_country_stunting_pct"] = float(v)
    return ctx


def _build_childdevdata_records(gsed_vocab: dict[str, int]) -> tuple[list[tuple[list[tuple[int, float]], dict[int, float]]], list[str]]:
    hz_path = REPO_ROOT / "data" / "external" / "harmonized_visits.csv.gz"
    df = pd.read_csv(hz_path)
    # Optionally pull up to 10 real milestone items per child visit from raw .rda files for GSED item tokens
    cd_dir = REPO_ROOT / "data" / "external" / "childdevdata"
    item_lookup: dict[tuple[str, str, int], list[tuple[int, float]]] = {}
    try:
        import pyreadr
        for rda in sorted(cd_dir.glob("*.rda")):
            res = pyreadr.read_r(str(rda))
            raw = pd.DataFrame(list(res.values())[0])
            raw.columns = [str(c) for c in raw.columns]
            if "subjid" not in raw.columns or "agedays" not in raw.columns:
                continue
            item_cols = [c for c in raw.columns if c in gsed_vocab]
            if not item_cols:
                continue
            stem = rda.stem
            sub_ids = raw["subjid"].astype(str).str.strip().tolist()
            ages = pd.to_numeric(raw["agedays"], errors="coerce").fillna(-1).astype(int).tolist()
            mat = raw[item_cols].apply(pd.to_numeric, errors="coerce").to_numpy(float)
            tids_arr = np.array([gsed_vocab[c] for c in item_cols], dtype=np.int32)
            for row_idx in range(len(raw)):
                vals_row = mat[row_idx]
                ok = np.where((vals_row == 0) | (vals_row == 1))[0]
                if len(ok) > 0:
                    chosen = ok[:10]
                    uid = f"{stem}__{sub_ids[row_idx]}"
                    item_lookup[(uid, stem, ages[row_idx])] = [(int(tids_arr[j]), float(vals_row[j])) for j in chosen]
    except Exception as exc:
        print(f"  [warn] optional raw GSED item attach skipped: {exc}")

    rows = []
    group_keys: list[str] = []
    for idx, rec in enumerate(df.to_dict("records")):
        cc = str(rec.get("country", "UNK")).upper()
        age_d = _safe_float(rec.get("agedays"))
        child_uid = str(rec.get("child_uid") or idx)
        gs_items = item_lookup.get((child_uid, str(rec.get("cohort")), int(age_d) if age_d is not None else -1))
        daz_c = _safe_float(rec.get("daz_corrected"))
        tgts: dict[int, float] = {}
        if daz_c is not None:
            tgts[4] = 1.0 if daz_c < -1.0 else 0.0
        pairs = _kv(
            {
                "age_months": _safe_float(rec.get("age_months")),
                "sex_male": _safe_float(rec.get("sex_male")),
                "is_preterm": _safe_float(rec.get("is_preterm")),
                "gestational_age_weeks": (_safe_float(rec.get("gagebrth_days")) / 7.0) if _safe_float(rec.get("gagebrth_days")) else None,
                "d_score": _safe_float(rec.get("d_score")),
                "d_sem": _safe_float(rec.get("sem")),
                "daz": _safe_float(rec.get("daz")),
                "daz_corrected": daz_c,
                "res_language": _safe_float(rec.get("res_language")),
                "res_fine_motor": _safe_float(rec.get("res_fine_motor")),
                "res_gross_motor": _safe_float(rec.get("res_gross_motor")),
                "res_social_cognitive": _safe_float(rec.get("res_social_cognitive")),
                "n_items_observed": (_safe_float(rec.get("n_items")) / 50.0) if _safe_float(rec.get("n_items")) else None,
                "pass_proportion": _safe_float(rec.get("pass_proportion")),
            },
            country=cc,
            gsed_items=gs_items,
        )
        rows.append((pairs, tgts))
        group_keys.append(f"s0:{child_uid}")
    return rows, group_keys


def _build_nhanes(client: httpx.Client) -> tuple[list[tuple[list[tuple[int, float]], dict[int, float]]], list[str]]:
    rows = []
    hashes = []
    for label, yr, suf in NHANES_CYCLES:
        d_p = _download_cached(client, f"https://wwwn.cdc.gov/Nchs/Data/Nhanes/Public/{yr}/DataFiles/DEMO_{suf}.xpt", RAW_DIR / f"nhanes_DEMO_{suf}.xpt")
        b_p = _download_cached(client, f"https://wwwn.cdc.gov/Nchs/Data/Nhanes/Public/{yr}/DataFiles/BMX_{suf}.xpt", RAW_DIR / f"nhanes_BMX_{suf}.xpt")
        c_p = _download_cached(client, f"https://wwwn.cdc.gov/Nchs/Data/Nhanes/Public/{yr}/DataFiles/CBC_{suf}.xpt", RAW_DIR / f"nhanes_CBC_{suf}.xpt")
        hashes.append(_sha256(b_p)[:12])
        dm = pd.read_sas(d_p, format="xport")
        bm = pd.read_sas(b_p, format="xport")
        cb = pd.read_sas(c_p, format="xport")
        m = dm.merge(bm, on="SEQN", how="inner").merge(cb[["SEQN", "LBXHGB"]], on="SEQN", how="left")
        m = m[m["RIDAGEYR"] <= 19]
        survey_yr = float(yr)
        for rec in m.to_dict("records"):
            age_y = _safe_float(rec.get("RIDAGEYR"))
            age_m = _safe_float(rec.get("RIDAGEMN"))
            if age_m is None and age_y is not None:
                age_m = (age_y + 0.5) * 12.0
            sex_raw = _safe_float(rec.get("RIAGENDR"))
            sex_male = 1.0 if sex_raw == 1.0 else (0.0 if sex_raw == 2.0 else 0.5)
            wt = _safe_float(rec.get("BMXWT"))
            recum = _safe_float(rec.get("BMXRECUM"))
            ht = _safe_float(rec.get("BMXHT"))
            lh = recum if (recum is not None and (age_m or 999) < 24.0) else (ht if ht is not None else recum)
            pos = "L" if (recum is not None and lh == recum) else "H"
            hc = _safe_float(rec.get("BMXHEAD"))
            muac = _safe_float(rec.get("BMXARMC"))
            bmi = _safe_float(rec.get("BMXBMI"))
            hb = _safe_float(rec.get("LBXHGB"))
            pir = _safe_float(rec.get("INDFMPIR"))

            haz = waz = whz = hcz = muacz = None
            tgts: dict[int, float] = {}
            if age_m is not None and age_m <= 60.0 and (wt is not None or lh is not None):
                g = evaluate_growth(
                    sex="male" if sex_male == 1.0 else "female",
                    age_days=age_m * 30.4375,
                    weight_kg=wt,
                    length_height_cm=lh,
                    position=pos,
                    head_circ_cm=hc,
                    muac_cm=muac,
                    hemoglobin_g_dl=hb,
                )
                haz, waz, whz, hcz, muacz = g.haz, g.waz, g.whz, g.hcz, g.muacz
                if haz is not None:
                    tgts[0] = 1.0 if haz < -2.0 else 0.0
                if whz is not None:
                    tgts[1] = 1.0 if whz < -2.0 else 0.0
                if waz is not None:
                    tgts[3] = 1.0 if waz < -2.0 else 0.0
            if hb is not None:
                tgts[2] = 1.0 if hb < (11.0 if (age_m or 999) < 60 else 12.0) else 0.0

            pairs = _kv(
                {
                    "age_months": age_m,
                    "age_years": age_y,
                    "sex_male": sex_male,
                    "weight_kg": wt,
                    "length_height_cm": lh,
                    "head_circ_cm": hc,
                    "muac_cm": muac,
                    "bmi": bmi,
                    "haz": haz,
                    "waz": waz,
                    "whz": whz,
                    "hcz": hcz,
                    "muacz": muacz,
                    "hemoglobin_g_dl": hb,
                    "anemia_flag": tgts.get(2),
                    "poverty_income_ratio": pir,
                    "source_survey_year": survey_yr,
                },
                country="USA",
            )
            rows.append((pairs, tgts))
    return rows, hashes


def _build_zenodo_drc(client: httpx.Client) -> tuple[list[tuple[list[tuple[int, float]], dict[int, float]]], str]:
    p = _download_zenodo_file(client, 23866748, "haz.dta", "zenodo_drc_haz.dta")
    df = pd.read_stata(p, convert_categoricals=False)
    rows = []
    for rec in df.to_dict("records"):
        age_m = _safe_float(rec.get("b19")) or _safe_float(rec.get("agechild"))
        sex_raw = _safe_float(rec.get("b4")) or _safe_float(rec.get("gender"))
        sex_male = 1.0 if sex_raw == 1.0 else (0.0 if sex_raw == 2.0 else None)
        hw70 = _safe_float(rec.get("hw70"))
        hw71 = _safe_float(rec.get("hw71"))
        hw72 = _safe_float(rec.get("hw72"))
        haz = _safe_float(rec.get("haz"))
        if haz is None and hw70 is not None and abs(hw70) < 900:
            haz = hw70 / 100.0
        waz = (hw71 / 100.0) if (hw71 is not None and abs(hw71) < 900) else None
        whz = (hw72 / 100.0) if (hw72 is not None and abs(hw72) < 900) else None
        mbmi = _safe_float(rec.get("v445"))
        if mbmi is not None and mbmi > 100:
            mbmi = mbmi / 100.0 if mbmi < 9000 else None
        tgts: dict[int, float] = {}
        if haz is not None and -6.5 <= haz <= 6.5:
            tgts[0] = 1.0 if haz < -2.0 else 0.0
        if whz is not None and -6.5 <= whz <= 6.5:
            tgts[1] = 1.0 if whz < -2.0 else 0.0
        if waz is not None and -6.5 <= waz <= 6.5:
            tgts[3] = 1.0 if waz < -2.0 else 0.0
        rows.append((
            _kv({
                "age_months": age_m,
                "sex_male": sex_male,
                "haz": haz,
                "waz": waz,
                "whz": whz,
                "stunted_flag": tgts.get(0),
                "wasted_flag": tgts.get(1),
                "underweight_flag": tgts.get(3),
                "wealth_quantile": (_safe_float(rec.get("v190")) / 5.0) if _safe_float(rec.get("v190")) else None,
                "maternal_education": (_safe_float(rec.get("v133")) / 20.0) if _safe_float(rec.get("v133")) is not None else None,
                "maternal_age_years": (_safe_float(rec.get("v012")) / 50.0) if _safe_float(rec.get("v012")) else None,
                "maternal_bmi": mbmi,
                "urban": 1.0 if _safe_float(rec.get("v025")) == 1.0 else (0.0 if _safe_float(rec.get("v025")) == 2.0 else None),
                "source_survey_year": 2023.0,
            }, country="COD"),
            tgts,
        ))
    return rows, _sha256(p)[:12]


def _build_zenodo_china_yyb(client: httpx.Client) -> tuple[list[tuple[list[tuple[int, float]], dict[int, float]]], str]:
    p = _download_zenodo_file(client, 5023569, "Data of YYB surveys.xlsx", "zenodo_chn_yyb.xlsx")
    df = pd.read_excel(p)
    cols_l = {str(c).lower(): c for c in df.columns}
    hb_col = cols_l.get("hb")
    ht1_col = cols_l.get("ht1")
    ht2_col = cols_l.get("ht2")
    hb_vals = pd.to_numeric(df[hb_col], errors="coerce") if hb_col else pd.Series([np.nan] * len(df))
    hb_div = 10.0 if (not hb_vals.dropna().empty and hb_vals.dropna().median() > 30.0) else 1.0
    ht_vals1 = pd.to_numeric(df[ht1_col], errors="coerce") if ht1_col else pd.Series([np.nan] * len(df))
    ht_vals2 = pd.to_numeric(df[ht2_col], errors="coerce") if ht2_col else pd.Series([np.nan] * len(df))
    age_map = {1: 8.5, 2: 14.5, 3: 20.5}
    rows = []
    for idx, rec in enumerate(df.to_dict("records")):
        ag = _safe_float(rec.get("agegroup"))
        age_m = age_map.get(int(ag), None) if ag is not None else None
        agem_raw = _safe_float(rec.get("Agem"))
        if age_m is None and agem_raw is not None and 0.0 < agem_raw <= 60.0:
            age_m = agem_raw
        sex_raw = _safe_float(rec.get("ID6"))
        sex_male = 1.0 if sex_raw == 1.0 else (0.0 if sex_raw == 2.0 else None)
        h1, h2 = _safe_float(ht_vals1.iloc[idx]), _safe_float(ht_vals2.iloc[idx])
        valid_h = [h for h in (h1, h2) if h is not None and 45.0 <= h <= 110.0]
        lh = float(np.mean(valid_h)) if valid_h else None
        hb_raw = _safe_float(hb_vals.iloc[idx]) if hb_col else None
        hb = (hb_raw / hb_div) if (hb_raw is not None and 2.0 <= hb_raw / hb_div <= 22.0) else None
        haz = None
        tgts: dict[int, float] = {}
        if age_m is not None and sex_male is not None and (lh is not None or hb is not None):
            g = evaluate_growth(
                sex="male" if sex_male == 1.0 else "female",
                age_days=age_m * 30.4375,
                length_height_cm=lh,
                position="L",
                hemoglobin_g_dl=hb,
            )
            haz = g.haz
            if haz is not None:
                tgts[0] = 1.0 if haz < -2.0 else 0.0
        if hb is not None:
            tgts[2] = 1.0 if hb < 11.0 else 0.0
        rows.append((
            _kv({
                "age_months": age_m,
                "sex_male": sex_male,
                "length_height_cm": lh,
                "haz": haz,
                "hemoglobin_g_dl": hb,
                "stunted_flag": tgts.get(0),
                "anemia_flag": tgts.get(2),
                "breastfeeding_flag": 1.0 if _safe_float(rec.get("BN6")) == 1.0 else (0.0 if _safe_float(rec.get("BN6")) == 2.0 else None),
                "improved_water_flag": _safe_float(rec.get("HH18")),
                "improved_sanitation_flag": _safe_float(rec.get("HH21")),
                "handwashing_water_flag": 1.0 if _safe_float(rec.get("HH30a")) == 1.0 else (0.0 if _safe_float(rec.get("HH30a")) == 2.0 else None),
                "handwashing_soap_flag": 1.0 if _safe_float(rec.get("HH30b")) == 1.0 else (0.0 if _safe_float(rec.get("HH30b")) == 2.0 else None),
                "yyb_supplement_flag": 1.0 if _safe_float(rec.get("YYB4")) == 1.0 else (0.0 if _safe_float(rec.get("YYB4")) == 2.0 else None),
                "household_size": (_safe_float(rec.get("HH1")) / 10.0) if _safe_float(rec.get("HH1")) else None,
                "maternal_age_years": (_safe_float(rec.get("HH4")) / 50.0) if _safe_float(rec.get("HH4")) else None,
            }, country="CHN"),
            tgts,
        ))
    return rows, _sha256(p)[:12]


def _build_zenodo_mmr(client: httpx.Client) -> tuple[list[tuple[list[tuple[int, float]], dict[int, float]]], str]:
    p = _download_zenodo_file(client, 10015315, "stuntung_sanitation.xlsx", "zenodo_mmr_stunting.xlsx")
    df = pd.read_excel(p)
    # Detect stunting outcome column heuristically (binary 0/1 with name containing 'stunt' or 'haz')
    st_col = next((c for c in df.columns if "stunt" in str(c).lower() or "haz" in str(c).lower()), None)
    rows = []
    for rec in df.to_dict("records"):
        tgts: dict[int, float] = {}
        st_v = _safe_float(rec.get(st_col)) if st_col else None
        if st_v is not None and st_v in (0.0, 1.0):
            tgts[0] = st_v
        rows.append((
            _kv({
                "age_months": (_safe_float(rec.get("cageg")) * 12.0) if _safe_float(rec.get("cageg")) else None,
                "sex_male": 1.0 if _safe_float(rec.get("b2")) == 1.0 else (0.0 if _safe_float(rec.get("b2")) == 2.0 else None),
                "stunted_flag": tgts.get(0),
                "improved_water_flag": _hash_cat(rec.get("d1")),
                "improved_sanitation_flag": _hash_cat(rec.get("d2")),
                "handwashing_water_flag": _hash_cat(rec.get("d5")),
                "household_size": (_safe_float(rec.get("fsg")) / 10.0) if _safe_float(rec.get("fsg")) else None,
                "wealth_quantile": _hash_cat(rec.get("a6")),
            }, country="MMR"),
            tgts,
        ))
    return rows, _sha256(p)[:12]


def _build_zenodo_nga(client: httpx.Client) -> tuple[list[tuple[list[tuple[int, float]], dict[int, float]]], str]:
    p = _download_zenodo_file(client, 5567910, "Double_burden", "zenodo_nga_dbm.xlsx")
    df = pd.read_excel(p)
    rows = []
    for rec in df.to_dict("records"):
        age_raw = _safe_float(rec.get("Age_Child"))
        sex_s = str(rec.get("gender", "")).lower()
        sex_male = 1.0 if ("m" in sex_s or sex_s == "1") else (0.0 if ("f" in sex_s or sex_s == "2") else None)
        bwt = _safe_float(rec.get("weight_at_birth"))
        if bwt is not None and bwt > 20:
            bwt = bwt / 1000.0
        res_s = str(rec.get("residence", "")).lower()
        urban = 1.0 if "urban" in res_s else (0.0 if "rural" in res_s else None)
        rows.append((
            _kv({
                "age_years": age_raw,
                "sex_male": sex_male,
                "birth_weight_kg": bwt,
                "birth_order": _hash_cat(rec.get("Birth_order_new"), 8),
                "breastfeeding_months": _safe_float(rec.get("BF_duration")),
                "breastfeeding_flag": _hash_cat(rec.get("child_EBF_status"), 4),
                "hospital_delivery": 1.0 if str(rec.get("Hosp_delivery", "")).lower() in ("1", "yes", "true") else 0.0,
                "vaccinated_flag": _hash_cat(rec.get("Immunization_New"), 4),
                "wealth_quantile": _hash_cat(rec.get("wealth_index"), 5),
                "maternal_education": _hash_cat(rec.get("Maternal_education"), 5),
                "father_education": _hash_cat(rec.get("Father_education_2"), 5),
                "maternal_employment": _hash_cat(rec.get("Maternal_unemployment"), 3),
                "urban": urban,
                "bmi": _hash_cat(rec.get("BMI_FA_Categories")),
            }, country="NGA"),
            {},
        ))
    return rows, _sha256(p)[:12]


def _build_zenodo_zaf(client: httpx.Client) -> tuple[list[tuple[list[tuple[int, float]], dict[int, float]]], str]:
    p = _download_zenodo_file(client, 7826761, "Rockers_et_al_(2023).csv", "zenodo_zaf_rockers2023.csv")
    df = pd.read_csv(p, low_memory=False)
    rows = []
    for rec in df.to_dict("records"):
        haz = _safe_float(rec.get("el_haz"))
        st = _safe_float(rec.get("el_stunted"))
        gm = _safe_float(rec.get("el_mdat_gm_daz"))
        fm = _safe_float(rec.get("el_mdat_fm_daz"))
        lg = _safe_float(rec.get("el_mdat_lang_daz"))
        sc = _safe_float(rec.get("el_mdat_soc_daz"))
        tgts: dict[int, float] = {}
        if st is not None and st in (0.0, 1.0):
            tgts[0] = st
        elif haz is not None:
            tgts[0] = 1.0 if haz < -2.0 else 0.0
        daz_vals = [x for x in (gm, fm, lg, sc) if x is not None]
        if daz_vals:
            tgts[4] = 1.0 if float(np.mean(daz_vals)) < -1.0 else 0.0
        rows.append((
            _kv({
                "age_months": _safe_float(rec.get("el_age")),
                "sex_male": 1.0 if _safe_float(rec.get("sex")) == 1.0 else (0.0 if _safe_float(rec.get("sex")) in (0.0, 2.0) else None),
                "haz": haz,
                "stunted_flag": tgts.get(0),
                "mdat_gm_daz": gm,
                "mdat_fm_daz": fm,
                "mdat_lang_daz": lg,
                "mdat_soc_daz": sc,
                "mics_ecdi_score": _safe_float(rec.get("el_mics")),
                "dietary_diversity_score": (_safe_float(rec.get("el_dd")) / 7.0) if _safe_float(rec.get("el_dd")) is not None else None,
                "wealth_quantile": _safe_float(rec.get("bl_wealth_z")),
                "maternal_age_years": (_safe_float(rec.get("bl_caregiver_age")) / 50.0) if _safe_float(rec.get("bl_caregiver_age")) else None,
                "maternal_education": _safe_float(rec.get("bl_caregiver_matric")),
            }, country="ZAF"),
            tgts,
        ))
    return rows, _sha256(p)[:12]


def _build_zenodo_mli_irc(client: httpx.Client) -> tuple[list[tuple[list[tuple[int, float]], dict[int, float]]], str]:
    p = _download_zenodo_file(client, 7938179, "IRC_Mali_Relape_Study_Analysis_Dataset.dta", "zenodo_mli_irc_cmam.dta")
    df = pd.read_stata(p, convert_categoricals=False)
    rows = []
    for rec in df.to_dict("records"):
        whz = _safe_float(rec.get("whz_adm")) or _safe_float(rec.get("enrol_whz"))
        waz = _safe_float(rec.get("waz_adm")) or _safe_float(rec.get("enrol_waz"))
        haz = _safe_float(rec.get("haz_adm")) or _safe_float(rec.get("enrol_haz"))
        tgts: dict[int, float] = {}
        if haz is not None:
            tgts[0] = 1.0 if haz < -2.0 else 0.0
        if whz is not None:
            tgts[1] = 1.0 if whz < -2.0 else 0.0
        if waz is not None:
            tgts[3] = 1.0 if waz < -2.0 else 0.0
        rows.append((
            _kv({
                "age_months": _safe_float(rec.get("enrol_age")),
                "sex_male": 1.0 if _safe_float(rec.get("sex")) == 1.0 else (0.0 if _safe_float(rec.get("sex")) in (0.0, 2.0) else None),
                "whz": whz,
                "waz": waz,
                "haz": haz,
                "enrol_whz": _safe_float(rec.get("enrol_whz")),
                "enrol_waz": _safe_float(rec.get("enrol_waz")),
                "enrol_haz": _safe_float(rec.get("enrol_haz")),
                "sam_flag": _safe_float(rec.get("adm_muac_sam")),
                "los_days": (_safe_float(rec.get("los")) / 90.0) if _safe_float(rec.get("los")) is not None else None,
                "improved_water_flag": _safe_float(rec.get("improved_water")),
                "improved_sanitation_flag": _safe_float(rec.get("latrine")),
                "water_treatment_flag": _safe_float(rec.get("socio_eau_traitement")),
                "food_variety_score": (_safe_float(rec.get("biheb1_food_variety")) / 10.0) if _safe_float(rec.get("biheb1_food_variety")) is not None else None,
                "days_sick_per_month": (_safe_float(rec.get("days_sick_per_month")) / 30.0) if _safe_float(rec.get("days_sick_per_month")) is not None else None,
                "household_size": (_safe_float(rec.get("socio_taille_menage")) / 10.0) if _safe_float(rec.get("socio_taille_menage")) else None,
            }, country="MLI"),
            tgts,
        ))
    return rows, _sha256(p)[:12]


def _build_zenodo_zmb(client: httpx.Client) -> tuple[list[tuple[list[tuple[int, float]], dict[int, float]]], str]:
    p = _download_zenodo_file(client, 4947709, "Rockers et al (2018).csv", "zenodo_zmb_rockers2018.csv")
    df = pd.read_csv(p, low_memory=False)
    mics_cols = [c for c in ("MICS_1_bl", "MICS_2_bl", "MICS_3_bl", "MICS_4_bl", "MICS_5_bl", "MICS_6_bl") if c in df.columns]
    rows = []
    for rec in df.to_dict("records"):
        haz = _safe_float(rec.get("haz_bl"))
        waz = _safe_float(rec.get("waz_bl"))
        whz = _safe_float(rec.get("whz_bl"))
        st = _safe_float(rec.get("stunted_bl"))
        tgts: dict[int, float] = {}
        if st is not None and st in (0.0, 1.0):
            tgts[0] = st
        elif haz is not None:
            tgts[0] = 1.0 if haz < -2.0 else 0.0
        if whz is not None:
            tgts[1] = 1.0 if whz < -2.0 else 0.0
        if waz is not None:
            tgts[3] = 1.0 if waz < -2.0 else 0.0
        mics_vals = [_safe_float(rec.get(c)) for c in mics_cols]
        mics_valid = [x for x in mics_vals if x is not None]
        rows.append((
            _kv({
                "age_months": _safe_float(rec.get("age_months")),
                "sex_male": 1.0 if _safe_float(rec.get("sex")) == 1.0 else (0.0 if _safe_float(rec.get("sex")) in (0.0, 2.0) else None),
                "is_preterm": _safe_float(rec.get("bornearly")),
                "haz": haz,
                "waz": waz,
                "whz": whz,
                "stunted_flag": tgts.get(0),
                "caregiver_distress_score": (_safe_float(rec.get("SRQ_bl")) / 20.0) if _safe_float(rec.get("SRQ_bl")) is not None else None,
                "home_stimulation_score": float(np.mean(mics_valid)) if mics_valid else None,
                "maternal_education": _safe_float(rec.get("mother_primary")),
                "father_education": _safe_float(rec.get("father_primary")),
            }, country="ZMB"),
            tgts,
        ))
    return rows, _sha256(p)[:12]


def _build_zenodo_tza(client: httpx.Client) -> tuple[list[tuple[list[tuple[int, float]], dict[int, float]]], str]:
    p = _download_zenodo_file(client, 22209146, "ENDIP_baseline_deidentified.csv", "zenodo_tza_endip.csv")
    df = pd.read_csv(p, low_memory=False)
    rows = []
    for rec in df.to_dict("records"):
        haz = _safe_float(rec.get("haz_bl"))
        waz = _safe_float(rec.get("waz_bl"))
        whz = _safe_float(rec.get("whz_bl"))
        muac = _safe_float(rec.get("muac_bl"))
        tgts: dict[int, float] = {}
        if haz is not None:
            tgts[0] = 1.0 if haz < -2.0 else 0.0
        if whz is not None:
            tgts[1] = 1.0 if whz < -2.0 else 0.0
        if waz is not None:
            tgts[3] = 1.0 if waz < -2.0 else 0.0
        rows.append((
            _kv({
                "age_months": _safe_float(rec.get("child_age_m")) or _safe_float(rec.get("age_bl")),
                "sex_male": 1.0 if _safe_float(rec.get("child_sex_cd")) == 1.0 else (0.0 if _safe_float(rec.get("child_sex_cd")) == 2.0 else None),
                "muac_cm": muac,
                "haz": haz,
                "waz": waz,
                "whz": whz,
                "stunted_flag": _safe_float(rec.get("stunted")),
                "underweight_flag": _safe_float(rec.get("underweight")),
                "sam_flag": _safe_float(rec.get("sam_bl_whz")),
                "mam_flag": _safe_float(rec.get("mam_bl_whz")),
                "complementary_feed_age_m": _safe_float(rec.get("compfeed_age")),
                "household_size": (_safe_float(rec.get("hh_size")) / 10.0) if _safe_float(rec.get("hh_size")) else None,
                "maternal_age_years": (_safe_float(rec.get("mother_age")) / 50.0) if _safe_float(rec.get("mother_age")) else None,
            }, country="TZA"),
            tgts,
        ))
    return rows, _sha256(p)[:12]


def _build_unicef_sdmx(client: httpx.Client, url: str, cache_name: str, is_ecd: bool) -> tuple[list[tuple[list[tuple[int, float]], dict[int, float]]], pd.DataFrame, str]:
    p = _download_cached(client, url, RAW_DIR / cache_name)
    df = pd.read_csv(p, low_memory=False)
    ind_col = "INDICATOR" if "INDICATOR" in df.columns else df.columns[1]
    area_col = "REF_AREA" if "REF_AREA" in df.columns else df.columns[0]
    val_col = "OBS_VALUE" if "OBS_VALUE" in df.columns else "VALUE"
    yr_col = "TIME_PERIOD" if "TIME_PERIOD" in df.columns else None

    obs = pd.to_numeric(df[val_col], errors="coerce")
    yrs = pd.to_numeric(df[yr_col].astype(str).str[:4], errors="coerce") if yr_col else pd.Series([np.nan] * len(df))

    rows = []
    areas = df[area_col].astype(str).tolist()
    inds = df[ind_col].astype(str).tolist()
    sexes = df["SEX"].astype(str).tolist() if "SEX" in df.columns else [""] * len(df)
    wealths = df["WEALTH_QUINTILE"].astype(str).tolist() if "WEALTH_QUINTILE" in df.columns else [""] * len(df)
    resids = df["RESIDENCE"].astype(str).tolist() if "RESIDENCE" in df.columns else [""] * len(df)
    ages = df["AGE"].astype(str).tolist() if "AGE" in df.columns else [""] * len(df)
    medus = df["MATERNAL_EDU_LVL"].astype(str).tolist() if "MATERNAL_EDU_LVL" in df.columns else [""] * len(df)

    for i in range(len(df)):
        ov = obs.iloc[i]
        if pd.isna(ov):
            continue
        fv = float(ov)
        if not (0.0 <= fv <= 100.0):
            continue
        ind = inds[i]
        key_name = "unicef_ecdi_on_track_pct" if is_ecd else (
            "unicef_severe_wasting_pct" if "WHZ_NE3" in ind else
            "unicef_wasting_pct" if "WHZ_NE2" in ind else
            "unicef_underweight_pct" if "WAZ_NE2" in ind else
            "unicef_stunting_pct"
        )
        yr_v = float(yrs.iloc[i]) if pd.notna(yrs.iloc[i]) else None
        tgts = {5: float(np.clip(fv / 100.0, 0.0, 1.0))}
        rows.append((
            _kv({
                key_name: fv,
                "unicef_obs_year": yr_v,
                "unicef_indicator_code": _hash_cat(ind, 64),
                "unicef_sex_code": _hash_cat(sexes[i], 8),
                "unicef_wealth_code": _hash_cat(wealths[i], 8),
                "unicef_residence_code": _hash_cat(resids[i], 8),
                "unicef_age_group_code": _hash_cat(ages[i], 16),
                "unicef_maternal_edu_code": _hash_cat(medus[i], 16),
            }, country=areas[i]),
            tgts,
        ))
    return rows, df, _sha256(p)[:12]


def _build_ifrc(client: httpx.Client) -> tuple[list[tuple[list[tuple[int, float]], dict[int, float]]], pd.DataFrame, str]:
    p = _download_cached(client, IFRC_URL, RAW_DIR / "ifrc_appeals_global.csv")
    df = pd.read_csv(p, low_memory=False)
    rows = []
    for rec in df.to_dict("records"):
        iso3 = str(rec.get("country.iso3", "UNK")).upper()[:3]
        sev = _safe_float(rec.get("event_details.ifrc_severity_level"))
        ben = _safe_float(rec.get("initial_num_beneficiaries"))
        req = _safe_float(rec.get("amount_requested"))
        fnd = _safe_float(rec.get("amount_funded"))
        ratio = (fnd / req) if (fnd is not None and req is not None and req > 0) else None
        yr_s = str(rec.get("start_date", ""))[:4]
        yr = float(yr_s) if yr_s.isdigit() else None
        tgts = {}
        if sev is not None and 0.0 <= sev <= 5.0:
            tgts[5] = float(np.clip(sev / 3.0, 0.0, 1.0))
        rows.append((
            _kv({
                "ifrc_severity_level": sev,
                "ifrc_beneficiaries_log10": math.log10(max(0.0, ben) + 1.0) if ben is not None else None,
                "ifrc_amount_requested_log10": math.log10(max(0.0, req) + 1.0) if req is not None else None,
                "ifrc_funding_ratio": float(np.clip(ratio, 0.0, 2.0)) if ratio is not None else None,
                "ifrc_year": yr,
            }, country=iso3),
            tgts,
        ))
    return rows, df, _sha256(p)[:12]


def _parse_num_clean(v: Any) -> float | None:
    if v is None or (isinstance(v, float) and math.isnan(v)):
        return None
    if isinstance(v, str):
        v = v.replace(",", "").strip()
        if not v:
            return None
    return _safe_float(v)


def _build_hdx_ipc(client: httpx.Client) -> tuple[list[tuple[list[tuple[int, float]], dict[int, float]]], list[str]]:
    rows = []
    hashes = []
    for iso3, url in IPC_CSVS.items():
        try:
            p = _download_cached(client, url, RAW_DIR / f"hdx_ipc_{iso3}.csv")
            hashes.append(_sha256(p)[:12])
            if iso3 == "SSD":
                df = pd.read_csv(p, header=1, low_memory=False)
                for rec in df.to_dict("records"):
                    gam = _parse_num_clean(rec.get("GAM"))
                    sam = _parse_num_clean(rec.get("SAM"))
                    mam = _parse_num_clean(rec.get("MAM"))
                    c659 = _parse_num_clean(rec.get("Children 6 - 59\nmonths"))
                    prev = (gam / c659) if (gam is not None and c659 and c659 > 0) else None
                    tgts = {5: float(np.clip(prev, 0.0, 1.0))} if (prev is not None and 0.0 <= prev <= 1.0) else {}
                    rows.append((
                        _kv({
                            "ipc_gam_caseload_log10": math.log10(max(0.0, gam) + 1.0) if gam is not None else None,
                            "ipc_sam_caseload_log10": math.log10(max(0.0, sam) + 1.0) if sam is not None else None,
                            "ipc_mam_caseload_log10": math.log10(max(0.0, mam) + 1.0) if mam is not None else None,
                            "ipc_phase_severity": (prev * 10.0) if prev is not None else None,
                            "ipc_year": 2024.0,
                        }, country=iso3),
                        tgts,
                    ))
                continue

            df = pd.read_csv(p, low_memory=False)
            for rec in df.to_dict("records"):
                if iso3 == "SOM":
                    gam = _parse_num_clean(rec.get("children_gam"))
                    sam = _parse_num_clean(rec.get("children_sam"))
                    mam = _parse_num_clean(rec.get("children_mam"))
                    prev = _parse_num_clean(rec.get("prevalence_gam"))
                    yr_s = str(rec.get("analysis_period_start", ""))[:4]
                elif iso3 == "MOZ":
                    gam = _parse_num_clean(rec.get("criancas_da"))
                    sam = _parse_num_clean(rec.get("criancas_dag"))
                    mam = _parse_num_clean(rec.get("criancas_dam"))
                    prev = _parse_num_clean(rec.get("prevalencia_da"))
                    yr_s = str(rec.get("periodo_analise_inicio", ""))[:4]
                else:  # HTI
                    gam = None
                    sam = _parse_num_clean(rec.get("mas_caseload")) or _parse_num_clean(rec.get("enfants_6_59m"))
                    mam = _parse_num_clean(rec.get("mam_caseload"))
                    pm = _parse_num_clean(rec.get("prevalence_mam"))
                    ps = _parse_num_clean(rec.get("prevalence_mas"))
                    prev = ((pm or 0.0) + (ps or 0.0)) if (pm is not None or ps is not None) else _parse_num_clean(rec.get("prevalence_combinee"))
                    yr_s = str(rec.get("periode_analyse_debut", ""))[:4]
                if prev is not None and prev > 1.0:
                    prev = prev / 100.0
                yr = float(yr_s) if yr_s.isdigit() else None
                tgts = {5: float(np.clip(prev, 0.0, 1.0))} if (prev is not None and 0.0 <= prev <= 1.0) else {}
                rows.append((
                    _kv({
                        "ipc_gam_caseload_log10": math.log10(max(0.0, gam) + 1.0) if gam is not None else None,
                        "ipc_sam_caseload_log10": math.log10(max(0.0, sam) + 1.0) if sam is not None else None,
                        "ipc_mam_caseload_log10": math.log10(max(0.0, mam) + 1.0) if mam is not None else None,
                        "ipc_phase_severity": (prev * 10.0) if prev is not None else None,
                        "ipc_year": yr,
                    }, country=iso3),
                    tgts,
                ))
        except Exception as exc:
            print(f"  [warn] HDX IPC {iso3} skipped: {exc}")
    return rows, hashes


def _build_jme_2025(client: httpx.Client) -> tuple[list[tuple[list[tuple[int, float]], dict[int, float]]], pd.DataFrame | None, str]:
    p = _download_zenodo_file(client, 18851525, "JME Database Country Model 2025.xlsx", "zenodo_jme_2025.xlsx")
    xl = pd.ExcelFile(p)
    rows = []
    out_dfs = []
    sheet_map = [
        ("Stunting Prevalence", "jme_country_stunting_pct"),
        ("Overweight Prevalence", "jme_country_overweight_pct"),
    ]
    for sname, key in sheet_map:
        if sname not in xl.sheet_names:
            continue
        df = pd.read_excel(xl, sheet_name=sname)
        out_dfs.append(df)
        area_col = next((c for c in df.columns if "country" in str(c).lower()), None)
        yr_col = next((c for c in df.columns if "year" in str(c).lower()), None)
        both_col = next((c for c in df.columns if "both sexes" in str(c).lower() and "point" in str(c).lower()), None)
        male_col = next((c for c in df.columns if str(c).lower().startswith("male") and "point" in str(c).lower()), None)
        fem_col = next((c for c in df.columns if str(c).lower().startswith("female") and "point" in str(c).lower()), None)
        if not (area_col and both_col):
            continue
        for rec in df.to_dict("records"):
            iso = str(rec.get(area_col, "UNK")).strip().upper()[:3]
            yr = _safe_float(rec.get(yr_col)) if yr_col else None
            for col_name, sex_v in ((both_col, 0.5), (male_col, 1.0), (fem_col, 0.0)):
                if not col_name:
                    continue
                v = _safe_float(rec.get(col_name))
                if v is None or not (0.0 <= v <= 100.0):
                    continue
                rows.append((
                    _kv({key: v, "sex_male": sex_v, "unicef_obs_year": yr}, country=iso),
                    {5: v / 100.0},
                ))
    # Return first sheet compatible with _load_country_context fallback
    primary_df = out_dfs[0] if out_dfs else None
    return rows, primary_df, _sha256(p)[:12]


def _build_longitudinal_finetune(ctx: dict[str, dict[str, float]] | None = None) -> dict[str, np.ndarray]:
    """Tokenize the longitudinal transitions using strictly protocol-free clinical tokens (no country-context shortcuts)."""
    lt = pd.read_csv(REPO_ROOT / "data" / "external" / "longitudinal_transitions.csv.gz")
    n = len(lt)
    tid_arr = np.zeros((n, MAX_SEQ_LEN), dtype=np.uint16)
    val_arr = np.zeros((n, MAX_SEQ_LEN), dtype=np.float32)
    mod_arr = np.zeros((n, MAX_SEQ_LEN), dtype=np.uint8)
    msk_arr = np.zeros((n, MAX_SEQ_LEN), dtype=bool)
    mono_arr = np.zeros((n, len(MONO_FEATURE_NAMES)), dtype=np.float32)

    for i, rec in enumerate(lt.to_dict("records")):
        daz_c = _safe_float(rec.get("current_daz_corrected")) or 0.0
        min_d = _safe_float(rec.get("min_historical_daz"))
        min_d = daz_c if min_d is None else min_d
        pre = _safe_float(rec.get("is_preterm")) or 0.0
        rl_raw = _safe_float(rec.get("res_language"))
        rg_raw = _safe_float(rec.get("res_gross_motor"))
        rf_raw = _safe_float(rec.get("res_fine_motor"))
        rs_raw = _safe_float(rec.get("res_social_cognitive"))
        sl_raw = _safe_float(rec.get("daz_slope_per_year"))

        # Non-negative monotonic safety skip inputs (higher => higher risk; neutral 0.0 when missing)
        mono_arr[i] = np.array([
            -daz_c,
            -min_d,
            pre,
            -(rl_raw or 0.0),
            -(rg_raw or 0.0),
            -(rf_raw or 0.0),
            -(rs_raw or 0.0),
            -(sl_raw or 0.0),
        ], dtype=np.float32)

        # Strictly protocol-free clinical tokens — omit country-level unicef_*/ifrc_* tokens
        # (which create a seq_len=13 vs 16 bijection with NLD) and leave missing residuals unmasked.
        feat_dict: dict[str, float | None] = {
            "age_months": _safe_float(rec.get("age_months")),
            "sex_male": _safe_float(rec.get("sex_male")),
            "is_preterm": pre,
            "daz": _safe_float(rec.get("current_daz")),
            "daz_corrected": daz_c,
            "res_language": rl_raw,
            "res_fine_motor": rf_raw,
            "res_gross_motor": rg_raw,
            "res_social_cognitive": rs_raw,
            "daz_slope_per_year": sl_raw,
            "min_historical_daz": min_d,
        }
        pairs = _kv(feat_dict, country=None)
        for j, (tid, v) in enumerate(pairs[:MAX_SEQ_LEN]):
            tid_arr[i, j] = tid
            val_arr[i, j] = v
            mod_arr[i, j] = modality_for_token(tid)
            msk_arr[i, j] = True

    return {
        "token_ids": tid_arr,
        "values": val_arr,
        "modalities": mod_arr,
        "mask": msk_arr,
        "mono_feats": mono_arr,
        "y_at_risk": lt["y_at_risk"].to_numpy(dtype=np.int64),
        "y_severe": lt["y_severe"].to_numpy(dtype=np.int64),
        "next_daz_corrected": lt["next_daz_corrected"].to_numpy(dtype=np.float32),
        "child_uid": lt["child_uid"].astype(str).to_numpy(),
        "country": lt["country"].astype(str).to_numpy(),
    }


def main() -> None:
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    RAW_DIR.mkdir(parents=True, exist_ok=True)
    gsed_vocab = load_gsed_item_vocab()
    cb = CorpusBuilder(gsed_vocab)

    print("Building SMILE-FM-65M 15-source real global corpus...")
    cd_rows, cd_gkeys = _build_childdevdata_records(gsed_vocab)
    cb.add_records(0, cd_rows, {"license": "CC BY 4.0", "countries": "8 (CHL, CHN, COL, ECU, JAM, MDG, NLD, ZAF)", "doi": "10.5281/zenodo.4700229"}, group_keys=cd_gkeys)

    with httpx.Client(headers={"User-Agent": "SMILE-Research"}, follow_redirects=True, timeout=60.0) as client:
        nh_rows, nh_h = _build_nhanes(client)
        cb.add_records(1, nh_rows, {"license": "US Public Domain", "countries": "USA (5 cycles 2011–2023)", "url": "https://wwwn.cdc.gov/nchs/nhanes/", "sha256_prefix": nh_h})

        drc_rows, drc_h = _build_zenodo_drc(client)
        cb.add_records(2, drc_rows, {"license": "CC BY 4.0", "countries": "COD (DHS 2023–24)", "doi": "10.5281/zenodo.23866748", "sha256_prefix": drc_h})

        chn_rows, chn_h = _build_zenodo_china_yyb(client)
        cb.add_records(3, chn_rows, {"license": "CC0", "countries": "CHN (Qinghai 6–23m)", "doi": "10.5281/zenodo.5023569", "sha256_prefix": chn_h})

        mmr_rows, mmr_h = _build_zenodo_mmr(client)
        cb.add_records(4, mmr_rows, {"license": "CC0", "countries": "MMR (Under-5)", "doi": "10.5281/zenodo.10015315", "sha256_prefix": mmr_h})

        nga_rows, nga_h = _build_zenodo_nga(client)
        cb.add_records(5, nga_rows, {"license": "CC0", "countries": "NGA (2 states)", "doi": "10.5281/zenodo.5567910", "sha256_prefix": nga_h})

        zaf_rows, zaf_h = _build_zenodo_zaf(client)
        cb.add_records(6, zaf_rows, {"license": "CC0", "countries": "ZAF (Limpopo MDAT)", "doi": "10.5281/zenodo.7826761", "sha256_prefix": zaf_h})

        mli_rows, mli_h = _build_zenodo_mli_irc(client)
        cb.add_records(7, mli_rows, {"license": "CC BY 4.0", "countries": "MLI (IRC CMAM)", "doi": "10.5281/zenodo.7938179", "sha256_prefix": mli_h})

        zmb_rows, zmb_h = _build_zenodo_zmb(client)
        cb.add_records(8, zmb_rows, {"license": "CC0", "countries": "ZMB (BSID/MICS)", "doi": "10.5281/zenodo.4947709", "sha256_prefix": zmb_h})

        tza_rows, tza_h = _build_zenodo_tza(client)
        cb.add_records(9, tza_rows, {"license": "CC BY 4.0", "countries": "TZA (Arusha ENDIP)", "doi": "10.5281/zenodo.22209146", "sha256_prefix": tza_h})

        un_rows, un_df, un_h = _build_unicef_sdmx(client, UNICEF_NUT_URL, "unicef_sdmx_nutrition.csv", is_ecd=False)
        cb.add_records(10, un_rows, {"license": "CC BY 4.0", "countries": f"{un_df['REF_AREA'].nunique()} economies", "url": UNICEF_NUT_URL, "sha256_prefix": un_h})

        ue_rows, ue_df, ue_h = _build_unicef_sdmx(client, UNICEF_ECD_URL, "unicef_sdmx_ecd.csv", is_ecd=True)
        cb.add_records(11, ue_rows, {"license": "CC BY 4.0", "countries": f"{ue_df['REF_AREA'].nunique()} economies", "url": UNICEF_ECD_URL, "sha256_prefix": ue_h})

        ifrc_rows, ifrc_df, ifrc_h = _build_ifrc(client)
        cb.add_records(12, ifrc_rows, {"license": "CC BY 4.0 / IFRC Open Data", "countries": f"{ifrc_df['country.iso3'].nunique()} countries (Red Cross/Red Crescent)", "url": IFRC_URL, "sha256_prefix": ifrc_h})

        ipc_rows, ipc_h = _build_hdx_ipc(client)
        cb.add_records(13, ipc_rows, {"license": "CC BY 4.0 / HDX IPC", "countries": "SOM, MOZ, HTI, SSD", "url": "https://data.humdata.org/", "sha256_prefix": ipc_h})

        jme_rows, jme_df, jme_h = _build_jme_2025(client)
        cb.add_records(14, jme_rows, {"license": "CC BY 4.0", "countries": "UNICEF/WHO/WB JME 2025 global", "doi": "10.5281/zenodo.18851525", "sha256_prefix": jme_h})

    corpus, summary = cb.finalize()
    corpus_path = OUT_DIR / "smile_foundation_corpus.npz"
    np.savez_compressed(corpus_path, **corpus)
    summary["corpus_npz_bytes"] = int(corpus_path.stat().st_size)

    ft = _build_longitudinal_finetune()
    ft_path = OUT_DIR / "smile_longitudinal_finetune.npz"
    np.savez_compressed(ft_path, **ft)
    summary["finetune_npz_bytes"] = int(ft_path.stat().st_size)
    summary["finetune_transitions"] = int(ft["y_at_risk"].shape[0])
    summary["finetune_max_seq_len"] = int(ft["mask"].sum(axis=1).max())
    summary["finetune_country_context_stripped"] = True

    SUMMARY_PATH.parent.mkdir(parents=True, exist_ok=True)
    SUMMARY_PATH.write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(f"\nDONE! Total records: {summary['total_records']:,} | Unique groups: {summary['n_unique_groups']:,} | Observed tokens: {summary['total_observed_tokens']:,}")
    print(f"Finetune transitions: {summary['finetune_transitions']:,} | Max seq len: {summary['finetune_max_seq_len']} (country context stripped)")
    print(f"Saved {corpus_path} ({summary['corpus_npz_bytes']:,} B) & {ft_path} ({summary['finetune_npz_bytes']:,} B)")
    print(f"Saved summary: {SUMMARY_PATH}")


if __name__ == "__main__":
    main()

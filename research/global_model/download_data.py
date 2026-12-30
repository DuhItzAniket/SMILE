"""Download and compile openly licensed WHO & D-score reference tables and multi-country datasets.

Sources:
1. D-score / WHO GSED v2.1.0 reference tables (Apache-2.0):
   https://github.com/D-score/dscore
2. WHO Child Growth Standards 0-60 months LMS tables:
   https://github.com/WorldHealthOrganization/anthro
3. childdevdata v1.1.0 (CC BY 4.0 — 10 cohorts, 8 countries, 10,831 children, 28,465 visits):
   https://github.com/D-score/childdevdata
"""

from __future__ import annotations

import hashlib
import json
import sys
import urllib.request
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

REPO_ROOT = Path(__file__).resolve().parents[2]
EXTERNAL_DIR = REPO_ROOT / "data" / "external"
DSCORE_CACHE = EXTERNAL_DIR / "dscore"
CHILDDEV_CACHE = EXTERNAL_DIR / "childdevdata"
WHO_CACHE = EXTERNAL_DIR / "who_growth"
PACKAGE_DATA = REPO_ROOT / "packages" / "smile-core" / "smile_core" / "data"
WHO_OUT = PACKAGE_DATA / "who_growth"

DSCORE_BASE = "https://raw.githubusercontent.com/D-score/dscore/master/data"
DSCORE_FILES = [
    "builtin_keys.rda",
    "builtin_itembank.rda",
    "builtin_itemtable.rda",
    "builtin_domaintable.rda",
    "builtin_references.rda",
    "sample_sf.rda",
    "sample_lf.rda",
]

WHO_BASE = "https://raw.githubusercontent.com/WorldHealthOrganization/anthro/master/data-raw/growthstandards"
WHO_FILES = [
    "lenanthro.txt",
    "weianthro.txt",
    "wflanthro.txt",
    "wfhanthro.txt",
    "hcanthro.txt",
    "acanthro.txt",
    "bmianthro.txt",
]

CHILDDEV_BASE = "https://raw.githubusercontent.com/D-score/childdevdata/master/data"
CHILDDEV_FILES = [
    "gcdg_chl_1.rda",
    "gcdg_chn.rda",
    "gcdg_col_lt42m.rda",
    "gcdg_col_lt45m.rda",
    "gcdg_ecu.rda",
    "gcdg_jam_lbw.rda",
    "gcdg_jam_stunted.rda",
    "gcdg_mdg.rda",
    "gcdg_nld_smocc.rda",
    "gcdg_zaf.rda",
]


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(65536), b""):
            h.update(chunk)
    return h.hexdigest()


def download_file(url: str, dest: Path, force: bool = False) -> Path:
    dest.parent.mkdir(parents=True, exist_ok=True)
    if dest.exists() and dest.stat().st_size > 0 and not force:
        return dest
    req = urllib.request.Request(url, headers={"User-Agent": "SMILE-2.0-data-downloader"})
    with urllib.request.urlopen(req, timeout=60) as resp:
        content = resp.read()
    dest.write_bytes(content)
    return dest


def load_rda(path: Path) -> dict[str, pd.DataFrame]:
    """Load an .rda file using pyreadr with rdata fallback for R v4 ALTREP objects."""
    try:
        import pyreadr

        result = pyreadr.read_r(str(path))
        if result:
            return {k: pd.DataFrame(v) for k, v in result.items()}
    except Exception as exc:
        print(f"  [fallback] pyreadr failed on {path.name} ({exc}); trying rdata...")

    import rdata

    parsed = rdata.parser.parse_file(str(path))
    converted = rdata.conversion.convert(parsed)
    out: dict[str, pd.DataFrame] = {}
    for key, val in converted.items():
        if isinstance(val, pd.DataFrame):
            out[key] = val.copy()
        else:
            out[key] = pd.DataFrame(val)
    return out


def _clean_str_series(series: pd.Series) -> pd.Series:
    return series.map(
        lambda x: ""
        if pd.isna(x)
        else (x.decode("utf-8", errors="replace") if isinstance(x, (bytes, bytearray)) else str(x))
    )


def _clean_dataframe(df: pd.DataFrame) -> pd.DataFrame:
    df = df.copy()
    df.columns = [str(c) for c in df.columns]
    for col in df.columns:
        if pd.api.types.is_categorical_dtype(df[col]):
            df[col] = df[col].astype(str).replace("nan", "")
        elif pd.api.types.is_object_dtype(df[col]):
            df[col] = df[col].map(
                lambda x: None
                if (x is None or (isinstance(x, float) and np.isnan(x)))
                else (x.decode("utf-8", errors="replace") if isinstance(x, (bytes, bytearray)) else str(x))
            )
    return df


def main() -> None:
    force = "--force" in sys.argv
    PACKAGE_DATA.mkdir(parents=True, exist_ok=True)
    WHO_OUT.mkdir(parents=True, exist_ok=True)
    manifest: dict[str, Any] = {
        "generated_at": datetime.now(timezone.utc).isoformat(),
        "sources": {},
    }

    print("[1/3] Downloading D-score / GSED v2.1.0 reference files (Apache-2.0)...")
    dscore_entries = []
    for fname in DSCORE_FILES:
        url = f"{DSCORE_BASE}/{fname}"
        dest = download_file(url, DSCORE_CACHE / fname, force=force)
        dscore_entries.append({"file": fname, "url": url, "sha256": sha256_file(dest), "bytes": dest.stat().st_size})
        print(f"  OK {fname} ({dest.stat().st_size:,} bytes)")
    manifest["sources"]["dscore"] = {
        "license": "Apache-2.0",
        "repo": "https://github.com/D-score/dscore",
        "files": dscore_entries,
    }

    # Export built-in tables into packages/smile-core/smile_core/data/
    keys_df = _clean_dataframe(list(load_rda(DSCORE_CACHE / "builtin_keys.rda").values())[0])
    keys_records = []
    for _, row in keys_df.iterrows():
        rec: dict[str, Any] = {}
        for col in keys_df.columns:
            val = row[col]
            if pd.isna(val):
                rec[col] = None
            elif isinstance(val, (np.integer, int)):
                rec[col] = int(val)
            elif isinstance(val, (np.floating, float)):
                rec[col] = float(val)
            else:
                rec[col] = str(val)
        keys_records.append(rec)
    (PACKAGE_DATA / "dscore_keys.json").write_text(json.dumps(keys_records, indent=2), encoding="utf-8")
    print(f"  Exported dscore_keys.json ({len(keys_records)} keys; cols={list(keys_df.columns)})")

    itembank_df = _clean_dataframe(list(load_rda(DSCORE_CACHE / "builtin_itembank.rda").values())[0])
    ib_cols = [c for c in ["key", "item", "tau"] if c in itembank_df.columns]
    itembank_out = itembank_df[ib_cols].copy()
    itembank_out["tau"] = pd.to_numeric(itembank_out["tau"], errors="coerce")
    itembank_out.to_csv(PACKAGE_DATA / "dscore_itembank.csv", index=False)
    print(f"  Exported dscore_itembank.csv ({len(itembank_out):,} rows; keys={sorted(itembank_out['key'].dropna().unique())})")

    itemtable_df = _clean_dataframe(list(load_rda(DSCORE_CACHE / "builtin_itemtable.rda").values())[0])
    desired_it = ["item", "instrument", "domain", "mode", "number", "label"]
    it_cols = [c for c in desired_it if c in itemtable_df.columns]
    itemtable_out = itemtable_df[it_cols].copy()
    for c in it_cols:
        if c != "number":
            itemtable_out[c] = _clean_str_series(itemtable_out[c])
    itemtable_out.to_csv(PACKAGE_DATA / "dscore_itemtable.csv", index=False)
    print(f"  Exported dscore_itemtable.csv ({len(itemtable_out):,} rows; cols={it_cols})")

    refs_df = _clean_dataframe(list(load_rda(DSCORE_CACHE / "builtin_references.rda").values())[0])
    desired_ref = ["population", "key", "distribution", "age", "mu", "sigma", "nu", "tau"]
    ref_cols = [c for c in desired_ref if c in refs_df.columns]
    refs_out = refs_df[ref_cols].copy()
    for num_c in ["age", "mu", "sigma", "nu", "tau"]:
        if num_c in refs_out.columns:
            refs_out[num_c] = pd.to_numeric(refs_out[num_c], errors="coerce")
    refs_out.to_csv(PACKAGE_DATA / "dscore_references.csv", index=False)
    print(f"  Exported dscore_references.csv ({len(refs_out):,} rows; cols={ref_cols})")

    # Export GSED gs1 metadata subset for quick inspection / offline caching
    domaintable_df = _clean_dataframe(list(load_rda(DSCORE_CACHE / "builtin_domaintable.rda").values())[0])
    domaintable_df.to_csv(PACKAGE_DATA / "dscore_domaintable.csv", index=False)

    print("[2/3] Downloading WHO Child Growth Standards LMS tables (0-60 mo)...")
    who_entries = []
    for fname in WHO_FILES:
        url = f"{WHO_BASE}/{fname}"
        dest = download_file(url, WHO_CACHE / fname, force=force)
        df_who = pd.read_csv(dest, sep="\t")
        df_who.columns = [c.strip().lower() for c in df_who.columns]
        csv_name = fname.replace(".txt", ".csv")
        df_who.to_csv(WHO_OUT / csv_name, index=False)
        who_entries.append({"file": fname, "csv": csv_name, "rows": len(df_who), "url": url, "sha256": sha256_file(dest)})
        print(f"  OK {csv_name} ({len(df_who):,} rows; cols={list(df_who.columns)})")
    manifest["sources"]["who_growth_standards"] = {
        "license": "WHO Child Growth Standards (public reference tables via WorldHealthOrganization/anthro GPL-3 data-raw)",
        "repo": "https://github.com/WorldHealthOrganization/anthro",
        "files": who_entries,
    }

    print("[3/3] Downloading childdevdata v1.1.0 multi-country cohorts (CC BY 4.0)...")
    cd_entries = []
    for fname in CHILDDEV_FILES:
        url = f"{CHILDDEV_BASE}/{fname}"
        dest = download_file(url, CHILDDEV_CACHE / fname, force=force)
        cd_entries.append({"file": fname, "url": url, "sha256": sha256_file(dest), "bytes": dest.stat().st_size})
        print(f"  OK {fname} ({dest.stat().st_size:,} bytes)")
    manifest["sources"]["childdevdata"] = {
        "license": "CC BY 4.0",
        "doi": "10.5281/zenodo.4700229",
        "repo": "https://github.com/D-score/childdevdata",
        "files": cd_entries,
    }

    (PACKAGE_DATA / "manifest.json").write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    print(f"Done. Manifest written to {PACKAGE_DATA / 'manifest.json'}")


if __name__ == "__main__":
    main()

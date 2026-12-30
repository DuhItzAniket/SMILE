"""Generate age-conditional D-score reference centile curves (P3..P97, 0-48 months) for growth charts."""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np

from smile_core.dscore import get_reference_band

REPO_ROOT = Path(__file__).resolve().parents[2]
OUT_PATH = REPO_ROOT / "packages" / "smile-core" / "smile_core" / "data" / "dscore_centiles.json"


def main() -> None:
    ages = np.round(np.arange(0.0, 48.5, 1.0), 1).tolist()
    payload = {
        "key": "gsed2510",
        "population": "preliminary_standards",
        "description": "WHO GSED D-score reference centiles (P3, P10, P25, P50, P75, P90, P97) across 0-48 months",
        "centiles": get_reference_band(ages, key="gsed2510", population="preliminary_standards"),
        "centiles_gsed2406": get_reference_band(ages, key="gsed2406", population="preliminary_standards"),
    }
    OUT_PATH.write_text(json.dumps(payload, indent=2), encoding="utf-8")
    print(f"Saved {len(payload['centiles'])} age points to {OUT_PATH}")


if __name__ == "__main__":
    main()

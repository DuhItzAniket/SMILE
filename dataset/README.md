# Legacy Dataset Notice — `ECD Data sets.xlsx`

> **Do NOT use `ECD Data sets.xlsx` to train, validate, or evaluate any clinical or production model.**

`ECD Data sets.xlsx` is the **SMILE 1.0 synthetic hackathon benchmark** (originally provided for the AI-Based Early Childhood Development Innovation Hackathon, Andhra Pradesh / RTIH).

An internal forensic audit (`research/audit/run_leakage_audit.py`) established that:
1. It contains **1,000 unique synthetic records** (not 2,000) with severe class imbalance (**713 Low, 279 Medium, 8 High**).
2. Its target label (`baseline_category`) is a **100% deterministic formula** over input columns:
   `baseline_score = 5 * num_delays + autism_risk(High=15, Moderate=8) + adhd_risk(High=8, Moderate=4) + 7 * (behavior_risk == "High")`
   cut at `<= 10` (Low), `11..25` (Medium), `> 25` (High).
3. Columns were generated independently across sheets (DQ scores show no association with delay flags; `age_months` vs `dob` correlation is near zero; cross-sheet risk classifications disagree).

This file is retained **exclusively** so the reproducible leakage-audit notebook/script (Study 1 / Paper A) can run end-to-end.

For real multi-country training and validation in **SMILE 2.0**, see `research/global_model/download_data.py` and `docs/DATASHEET.md`.

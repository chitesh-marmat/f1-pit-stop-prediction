"""
Selective feature engineering — 4 features derived from existing columns only.

Important: train and test share the same races (random row split).
So laps from the same (Year, Race, Driver) appear in both.
We combine train+test to compute lag-based features so test rows
get their true previous-lap context, not zeros.

Features added:
  laps_remaining       : total_laps - LapNumber  (strategic window)
  just_pitted          : did this driver pit on the previous lap?  (almost never pits again immediately)
  laps_since_pit       : laps since last pit stop  (≈ tyre age from a different angle)
  compound_life_ratio  : TyreLife / typical_stint_for_compound  (normalised tyre wear)
"""

import numpy as np
import pandas as pd

# Domain-knowledge priors for typical stint lengths per compound
_TYPICAL_STINT = {
    "SOFT": 20, "MEDIUM": 32, "HARD": 42,
    "INTERMEDIATE": 20, "WET": 15,
}


def add_features(train_df: pd.DataFrame, test_df: pd.DataFrame):
    """
    Compute features on the combined dataset so lag-based features
    are correct for test rows whose previous laps are in train.
    Returns (train_out, test_out) with new columns added.
    """
    train_df = train_df.copy()
    test_df  = test_df.copy()
    train_df["_is_test"] = 0
    test_df["_is_test"]  = 1

    # Align columns — test has no PitNextLap
    target_col = "PitNextLap"
    if target_col not in test_df.columns:
        test_df[target_col] = np.nan

    combined = (
        pd.concat([train_df, test_df], ignore_index=True)
        .sort_values(["Year", "Race", "Driver", "LapNumber"])
        .reset_index(drop=True)
    )

    # ── 1. laps_remaining ──────────────────────────────────────────────────
    # Total laps = max LapNumber seen for that (Year, Race)
    total_laps = combined.groupby(["Year", "Race"])["LapNumber"].transform("max")
    combined["laps_remaining"] = total_laps - combined["LapNumber"]

    # ── 2. just_pitted ─────────────────────────────────────────────────────
    # Did this driver pit on the previous lap?
    combined["just_pitted"] = (
        combined.groupby(["Year", "Race", "Driver"])["PitStop"]
        .shift(1)
        .fillna(0)
        .astype(int)
    )

    # ── 3. laps_since_pit ──────────────────────────────────────────────────
    # How many laps since the last pit stop (resets to 0 after each pit)
    def _laps_since(s: pd.Series) -> pd.Series:
        out, count = [], 0
        for v in s.shift(1).fillna(0):
            count = 0 if v == 1 else count + 1
            out.append(count)
        return pd.Series(out, index=s.index)

    combined["laps_since_pit"] = (
        combined.groupby(["Year", "Race", "Driver"])["PitStop"]
        .transform(_laps_since)
    )

    # ── 4. compound_life_ratio ──────────────────────────────────────────────
    typical = combined["Compound"].astype(str).map(_TYPICAL_STINT).fillna(30)
    combined["compound_life_ratio"] = combined["TyreLife"] / typical

    # ── Split back ──────────────────────────────────────────────────────────
    train_out = combined[combined["_is_test"] == 0].drop(columns=["_is_test"]).reset_index(drop=True)
    test_out  = combined[combined["_is_test"] == 1].drop(columns=["_is_test", target_col]).reset_index(drop=True)

    return train_out, test_out

"""
Race-context features.

TrackStatus is NOT in this dataset — SC/VSC flags cannot be computed.
Instead, we derive context from PitStop history and race position.

Key features:
  just_pitted          : driver pitted on the previous lap (strong negative predictor)
  laps_since_pit       : laps elapsed since last PitStop=1 (≈ TyreLife but with lag)
  in_pit_window        : broad flag for "is it physically sensible to pit now?"
  is_early_stint       : first 8 laps of a stint (fresh tyres, unlikely to pit)
  is_late_race         : RaceProgress > 0.85 (pitting here rarely makes sense)
"""

import numpy as np
import pandas as pd


def add_context_features(df: pd.DataFrame) -> pd.DataFrame:
    df = df.copy().sort_values(["RaceId", "Driver", "LapNumber"])

    # --- PitStop history features ---
    if "PitStop" in df.columns:
        grp = df.groupby(["RaceId", "Driver"], sort=False, observed=True)

        # Did the driver pit on the previous lap?
        df["just_pitted"] = grp["PitStop"].shift(1).fillna(0).astype(int)

        # Laps since last pit stop (reset to 0 on each pit lap)
        def _laps_since_pit(series: pd.Series) -> pd.Series:
            result = []
            count = 0
            for val in series.shift(1).fillna(0):
                if val == 1:
                    count = 0
                else:
                    count += 1
                result.append(count)
            return pd.Series(result, index=series.index)

        df["laps_since_pit"] = grp["PitStop"].transform(_laps_since_pit)

    # --- Pit window flags ---
    if "laps_remaining" in df.columns and "LapNumber" in df.columns:
        df["in_pit_window"] = (
            (df["LapNumber"] > 5) &
            (df["laps_remaining"] > 6)
        ).astype(int)

        df["is_late_race"] = (
            df["laps_remaining"] <= 6
        ).astype(int)

    # --- Early-stint flag (first 8 laps on fresh tyres — pit is rare) ---
    if "TyreLife" in df.columns:
        df["is_early_stint"] = (df["TyreLife"] <= 8).astype(int)

    # --- Race-phase buckets (coarse, model can learn fine-grained from RaceProgress) ---
    if "RaceProgress" in df.columns:
        df["is_late_race_phase"] = (df["RaceProgress"] > 0.85).astype(int)
        df["is_mid_race_phase"]  = (
            (df["RaceProgress"] >= 0.3) & (df["RaceProgress"] <= 0.7)
        ).astype(int)

    return df

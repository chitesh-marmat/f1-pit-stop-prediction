"""
Competitor-relative features.

GapToLeader and Interval are NOT in this dataset.
We use Position and PitStop to build competitive-context features.

Key insight (from Frontiers 2025 paper):
  "The likelihood of a driver pitting increases significantly
   when the driver immediately ahead has already pitted."

This is the undercut threat — if the car ahead just pitted, the driver behind
must pit soon or concede track position on fresh tyres.

CRITICAL sort order: always sort by (RaceId, LapNumber, Position) before
any position-based joins, and by (RaceId, Driver, LapNumber) for lag shifts.
"""

import numpy as np
import pandas as pd


def add_competitor_features(df: pd.DataFrame) -> pd.DataFrame:
    required = {"RaceId", "LapNumber", "Driver", "Position", "PitStop"}
    missing = required - set(df.columns)
    if missing:
        print(f"[competitor_features] skipping — missing: {missing}")
        return df

    df = df.copy()

    # --- Build a per-lap, per-position PitStop lookup ---
    # For each (RaceId, LapNumber), who is at Position P, P-1, P+1?
    df_sorted = df.sort_values(["RaceId", "LapNumber", "Position"])

    # Shift within (RaceId, LapNumber) group to get adjacent position's PitStop
    lap_grp = df_sorted.groupby(["RaceId", "LapNumber"], sort=False, observed=True)

    # PitStop of car one position ahead (Position - 1)
    df_sorted["pitstop_pos_ahead"] = lap_grp["PitStop"].shift(-1)   # lower pos number = ahead
    df_sorted["pitstop_pos_behind"] = lap_grp["PitStop"].shift(1)   # higher pos = behind
    df_sorted["tyrelife_pos_ahead"] = lap_grp["TyreLife"].shift(-1) if "TyreLife" in df_sorted.columns else np.nan

    # --- Merge back to original df index ---
    df = df.merge(
        df_sorted[["RaceId", "LapNumber", "Driver",
                   "pitstop_pos_ahead", "pitstop_pos_behind", "tyrelife_pos_ahead"]],
        on=["RaceId", "LapNumber", "Driver"],
        how="left",
    )

    # --- Rolling: did the car ahead pit in the last 3 laps? ---
    df = df.sort_values(["RaceId", "Driver", "LapNumber"])
    driver_grp = df.groupby(["RaceId", "Driver"], sort=False, observed=True)

    df["ahead_pitted_last3"] = (
        driver_grp["pitstop_pos_ahead"]
        .transform(lambda x: x.shift(1).rolling(3, min_periods=1).max())
        .fillna(0)
    )

    # --- TyreLife of car ahead vs own TyreLife ---
    if "TyreLife" in df.columns:
        df["tyre_gap_to_ahead"] = df["TyreLife"] - df["tyrelife_pos_ahead"]

    # --- Position-based features ---
    if "Position_Change" not in df.columns:
        df["Position_Change"] = driver_grp["Position"].transform(
            lambda x: x.shift(1) - x  # positive = gained positions
        )

    return df

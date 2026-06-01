"""
Driver and race aggregate features — computed from PitStop (not the target PitNextLap).

Why this approach:
  Raw Driver/Race categoricals with 887/26 unique values caused massive CV inflation —
  the model memorised driver identity instead of learning pit-stop physics.
  These aggregates capture the same signal (driver tendency, circuit characteristics)
  but generalise: a new race for the same driver gets a meaningful prior.

Leakage safety:
  All aggregates use PitStop (did they pit THIS lap) and TyreLife, NOT PitNextLap.
  Fitted on train only, applied to test via join — no test-set contamination.

Features produced:
  driver_pit_freq          : how often this driver pits per lap (historical rate)
  driver_avg_tyrelife_pit  : mean TyreLife when this driver pits (stint-length tendency)
  driver_stint_consistency : std of TyreLife at pits (how predictable is this driver)
  race_compound_med_life   : median TyreLife when pitting, per (Race, Compound)
  race_avg_laps            : average race length for this circuit
  tyrelife_vs_driver_habit : TyreLife minus driver's typical pit TyreLife (how overdue)
  tyrelife_vs_race_norm    : TyreLife minus race+compound median pit TyreLife
"""

from __future__ import annotations

import pandas as pd
import numpy as np


def add_driver_race_features(
    df: pd.DataFrame,
    train_df: pd.DataFrame | None = None,
) -> pd.DataFrame:
    """
    Fit aggregates on `train_df` (or `df` if train_df is None), join to `df`.
    Always pass the full training set as `train_df` when processing the test set.
    """
    ref = train_df if train_df is not None else df
    df = df.copy()

    pit_rows = ref[ref["PitStop"] == 1]

    # --- Driver-level aggregates ---
    driver_stats = (
        ref.groupby("Driver", observed=True)
        .agg(
            driver_pit_freq=("PitStop", "mean"),
            driver_total_laps=("LapNumber", "count"),
        )
        .reset_index()
    )

    driver_pit_tyrelife = (
        pit_rows.groupby("Driver", observed=True)["TyreLife"]
        .agg(
            driver_avg_tyrelife_pit="mean",
            driver_std_tyrelife_pit="std",
        )
        .reset_index()
    )

    driver_stats = driver_stats.merge(driver_pit_tyrelife, on="Driver", how="left")

    df = df.merge(
        driver_stats[["Driver", "driver_pit_freq",
                      "driver_avg_tyrelife_pit", "driver_std_tyrelife_pit"]],
        on="Driver", how="left",
    )

    # Fill unseen drivers (test drivers not in train) with global means
    for col in ["driver_pit_freq", "driver_avg_tyrelife_pit", "driver_std_tyrelife_pit"]:
        df[col] = df[col].fillna(ref["PitStop"].mean() if col == "driver_pit_freq"
                                  else ref.loc[ref["PitStop"] == 1, "TyreLife"].mean())

    # --- Race × Compound aggregates ---
    race_compound_stats = (
        pit_rows.groupby(["Race", "Compound"], observed=True)["TyreLife"]
        .agg(
            race_compound_med_life="median",
            race_compound_std_life="std",
        )
        .reset_index()
    )

    race_stats = (
        ref.groupby("Race", observed=True)
        .agg(race_avg_laps=("LapNumber", "max"))
        .reset_index()
    )

    df = df.merge(race_compound_stats, on=["Race", "Compound"], how="left")
    df = df.merge(race_stats, on="Race", how="left")

    global_med = pit_rows["TyreLife"].median()
    df["race_compound_med_life"] = df["race_compound_med_life"].fillna(global_med)
    df["race_compound_std_life"] = df["race_compound_std_life"].fillna(
        pit_rows["TyreLife"].std()
    )

    # --- Interaction: how overdue vs habit ---
    df["tyrelife_vs_driver_habit"] = df["TyreLife"] - df["driver_avg_tyrelife_pit"]
    df["tyrelife_vs_race_norm"]    = df["TyreLife"] - df["race_compound_med_life"]

    # --- Driver stint consistency (low std = very predictable pitstop window) ---
    df["driver_stint_consistency"] = df["driver_std_tyrelife_pit"].fillna(5.0)

    return df

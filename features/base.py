"""
Load raw competition data and apply foundational column fixes.

Actual columns in data (verified against train.csv):
  id, Driver, Compound, Race, Year, PitStop, LapNumber, Stint,
  TyreLife, Position, LapTime (s), LapTime_Delta, Cumulative_Degradation,
  RaceProgress, Position_Change, PitNextLap (train only)

Key transformations:
  - Rename "LapTime (s)" -> "LapTime" to avoid space in column name
  - Build RaceId = "{Year}_{Race}"
  - Derive TotalLaps = max(LapNumber) per RaceId
  - Add is_2023 and is_testing flags (2023 has ~1% pit rate vs ~27% other years)
"""

from pathlib import Path

import pandas as pd


def _find_data_dir() -> Path:
    # Kaggle competition data — try both path formats
    candidates = [
        Path("/kaggle/input/competitions/playground-series-s6e5"),
        Path("/kaggle/input/playground-series-s6e5"),
    ]
    for p in candidates:
        if (p / "train.csv").exists():
            return p
    # Local development
    return Path(__file__).resolve().parents[1] / "data" / "raw"


DATA_DIR = _find_data_dir()

TARGET = "PitNextLap"

_COMPOUND_ORDER = {"SOFT": 0, "MEDIUM": 1, "HARD": 2, "INTER": 3, "INTERMEDIATE": 3, "WET": 4}
_CAT_COLS = ["Driver", "Compound", "Race"]

# Circuits that are not actual races — pit strategy is fundamentally different
_NON_RACE_EVENTS = {"Pre-Season Testing", "Pre-Season Test"}


def load_train() -> pd.DataFrame:
    df = pd.read_csv(DATA_DIR / "train.csv")
    return _fix(df)


def load_test() -> pd.DataFrame:
    df = pd.read_csv(DATA_DIR / "test.csv")
    return _fix(df)


def load_sample_submission() -> pd.DataFrame:
    return pd.read_csv(DATA_DIR / "sample_submission.csv")


def _fix(df: pd.DataFrame) -> pd.DataFrame:
    df = df.copy()

    # Rename the column with a space in its name
    if "LapTime (s)" in df.columns:
        df = df.rename(columns={"LapTime (s)": "LapTime"})

    # RaceId grouping key
    df["RaceId"] = df["Year"].astype(str) + "_" + df["Race"]

    # TotalLaps: max LapNumber observed per race (joined back per row)
    total_laps = df.groupby("RaceId")["LapNumber"].transform("max").rename("TotalLaps")
    df["TotalLaps"] = total_laps

    # Anomaly flags
    df["is_2023"] = (df["Year"] == 2023).astype(int)
    df["is_testing"] = df["Race"].isin(_NON_RACE_EVENTS).astype(int)

    # Compound ordinal
    df["compound_ord"] = df["Compound"].map(_COMPOUND_ORDER)

    # Cast categoricals
    for col in _CAT_COLS:
        if col in df.columns:
            df[col] = df[col].astype("category")

    # Ensure numerics
    for col in ["LapNumber", "TotalLaps", "TyreLife", "Stint", "Position"]:
        if col in df.columns:
            df[col] = pd.to_numeric(df[col], errors="coerce")

    # Target dtype
    if TARGET in df.columns:
        df[TARGET] = df[TARGET].astype(int)

    return df

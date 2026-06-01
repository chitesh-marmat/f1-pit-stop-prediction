"""
Stint and tyre features.

RaceProgress is already in the data (0→1 float).
TotalLaps is derived in base.py as max(LapNumber) per RaceId.

Key features added here:
  laps_remaining       : how much race is left — strategic signal
  compound_life_ratio  : TyreLife / typical stint → how "used up" the tyre is
  pit_viable           : is there enough race left to benefit from fresh rubber?
  tyre_phase           : fresh / mid / old bucket
"""

import pandas as pd

# Typical dry-compound stint lengths (rough priors from FastF1 2020-2024 analysis).
# Update these once EDA confirms actual median stint lengths in this dataset.
_TYPICAL_STINT = {
    "SOFT": 20, "MEDIUM": 32, "HARD": 42,
    "INTERMEDIATE": 20, "INTER": 20, "WET": 15,
}
_PIT_LOSS_LAPS = 1.5  # approximate lap-time equivalent cost of a pit stop


def add_stint_features(df: pd.DataFrame) -> pd.DataFrame:
    df = df.copy()

    # laps_remaining (needs TotalLaps from base.py)
    if "TotalLaps" in df.columns and "LapNumber" in df.columns:
        df["laps_remaining"] = df["TotalLaps"] - df["LapNumber"]
        # pit_viable: is there enough race left to recover the pit-stop time loss?
        df["pit_viable"] = (df["laps_remaining"] > _PIT_LOSS_LAPS + 5).astype(int)

    # RaceProgress is already in the data — no need to recompute

    # compound_life_ratio: relative tyre age vs expected stint length
    if "Compound" in df.columns and "TyreLife" in df.columns:
        typical = df["Compound"].astype(str).map(_TYPICAL_STINT).fillna(30)
        df["compound_life_ratio"] = df["TyreLife"] / typical
        df["tyre_overdue"] = (df["TyreLife"] > typical).astype(int)

    # tyre_phase ordinal: 0=fresh (0-10), 1=mid (11-25), 2=old (26+)
    if "TyreLife" in df.columns:
        df["tyre_phase"] = pd.cut(
            df["TyreLife"],
            bins=[0, 10, 25, 999],
            labels=[0, 1, 2],
        ).astype(float).astype("Int64").astype(float)

    # --- Interaction features ---
    if "laps_remaining" in df.columns and "compound_life_ratio" in df.columns:
        # Both are low when you're nearly out of race AND nearly out of tyre
        df["laps_rem_x_life_ratio"] = df["laps_remaining"] * df["compound_life_ratio"]

    if "Cumulative_Degradation" in df.columns and "TyreLife" in df.columns:
        # Degradation rate per lap — captures how fast this tyre is dying
        df["deg_per_lap"] = df["Cumulative_Degradation"] / df["TyreLife"].replace(0, 1)

    return df

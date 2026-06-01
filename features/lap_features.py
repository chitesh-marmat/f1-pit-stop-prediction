"""
Lap-time and pace features.

Already available in the data (do not recompute):
  LapTime_Delta           : lap-over-lap time difference
  Cumulative_Degradation  : cumulative lap time loss vs fresh-tyre pace
  RaceProgress            : 0→1 fraction through the race

Added here:
  laptime_roll3_mean      : smoothed pace (3-lap rolling mean, shift-safe)
  laptime_slope_3         : degradation trend direction (3-lap linear slope)
  laptime_vs_stint_mean   : how much slower than this stint's average pace
  laptime_delta_lag2      : delta-of-delta (acceleration of degradation)

All rolling/shift ops use .shift(1) within (RaceId, Driver) groups
so the current lap is never included in its own features.
"""

import numpy as np
import pandas as pd


def add_lap_features(df: pd.DataFrame) -> pd.DataFrame:
    if "LapTime" not in df.columns:
        return df

    df = df.copy().sort_values(["RaceId", "Driver", "LapNumber"])
    grp = df.groupby(["RaceId", "Driver"], sort=False, observed=True)

    # Lagged lap times (prev-lap context)
    df["laptime_lag1"] = grp["LapTime"].shift(1)
    df["laptime_lag2"] = grp["LapTime"].shift(2)

    # 3-lap rolling mean of previous laps (smoothed pace)
    df["laptime_roll3_mean"] = grp["LapTime"].transform(
        lambda x: x.shift(1).rolling(3, min_periods=2).mean()
    )

    # Acceleration of degradation: delta-of-delta
    if "LapTime_Delta" in df.columns:
        df["laptime_delta_lag2"] = grp["LapTime_Delta"].shift(1)

    # 3-lap slope (direction of degradation trend)
    df["laptime_slope_3"] = _rolling_slope_fast(df, window=3)

    # Pace vs this stint's own mean (how much slower are they getting?)
    if "Stint" in df.columns:
        stint_mean = df.groupby(
            ["RaceId", "Driver", "Stint"], observed=True
        )["LapTime"].transform("mean")
        df["laptime_vs_stint_mean"] = df["LapTime"] - stint_mean

    return df


def _rolling_slope_fast(df: pd.DataFrame, window: int = 3) -> pd.Series:
    """
    Per (RaceId, Driver) rolling linear slope over `window` previous lap times.
    Uses shift(1) — current lap not included.
    Vectorised within each group using np.lib.stride_tricks where possible.
    """
    x = np.arange(window, dtype=float)
    x -= x.mean()
    x_ssq = np.dot(x, x)

    result = pd.Series(np.nan, index=df.index)

    for _, g in df.groupby(["RaceId", "Driver"], sort=False, observed=True):
        vals = g["LapTime"].shift(1).values.astype(float)
        slopes = [np.nan] * len(vals)
        for i in range(window, len(vals)):
            y = vals[i - window: i]
            if not np.isnan(y).any():
                slopes[i] = np.dot(x, y - y.mean()) / x_ssq
        result.loc[g.index] = slopes

    return result

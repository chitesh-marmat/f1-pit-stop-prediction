"""
Out-of-fold target encoding for high-cardinality categoricals.

Must be fit ONLY on training folds — never on the full train set before CV,
as that leaks target information into validation.

Usage in a CV loop:
    enc = OOFTargetEncoder(cols=["Driver", "Team", "EventName"])
    enc.fit_transform(X_train, y_train)   # on train fold
    enc.transform(X_val)                  # on val fold (uses train-fold stats)
"""

from __future__ import annotations

import numpy as np
import pandas as pd


class OOFTargetEncoder:
    def __init__(
        self,
        cols: list[str],
        smoothing: float = 10.0,
        min_samples: int = 5,
    ):
        self.cols        = cols
        self.smoothing   = smoothing
        self.min_samples = min_samples
        self._stats: dict[str, pd.Series] = {}
        self._global_mean: float = 0.0

    def fit(self, X: pd.DataFrame, y: pd.Series) -> "OOFTargetEncoder":
        self._global_mean = float(y.mean())
        for col in self.cols:
            if col not in X.columns:
                continue
            stats = (
                pd.DataFrame({"col": X[col], "target": y})
                .groupby("col")["target"]
                .agg(["mean", "count"])
            )
            # Bayesian smoothing: blend toward global mean for rare categories
            smoother = stats["count"] / (stats["count"] + self.smoothing)
            stats["smoothed"] = (
                smoother * stats["mean"] + (1 - smoother) * self._global_mean
            )
            self._stats[col] = stats["smoothed"]
        return self

    def transform(self, X: pd.DataFrame) -> pd.DataFrame:
        X = X.copy()
        for col in self.cols:
            if col not in X.columns or col not in self._stats:
                continue
            X[f"{col}_te"] = (
                X[col].map(self._stats[col]).fillna(self._global_mean)
            )
        return X

    def fit_transform(self, X: pd.DataFrame, y: pd.Series) -> pd.DataFrame:
        return self.fit(X, y).transform(X)

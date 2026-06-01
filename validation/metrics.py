"""
Metric utilities for binary pit-stop classification.

With ~3.1% positive rate, 0.5 threshold is almost always wrong.
Always call sweep_threshold() on the validation set before recording a score.
"""

from __future__ import annotations

import numpy as np
import pandas as pd
from sklearn.metrics import f1_score


def macro_f1(
    y_true: np.ndarray,
    y_pred_proba: np.ndarray,
    threshold: float = 0.5,
) -> float:
    y_pred = (y_pred_proba >= threshold).astype(int)
    return f1_score(y_true, y_pred, average="macro")


def sweep_threshold(
    y_true: np.ndarray,
    y_pred_proba: np.ndarray,
    thresholds: np.ndarray | None = None,
) -> tuple[float, float, pd.DataFrame]:
    """
    Returns (best_threshold, best_f1, sweep_df).
    sweep_df has columns [threshold, f1_macro, f1_pos, f1_neg].
    """
    if thresholds is None:
        thresholds = np.arange(0.05, 0.70, 0.01)

    rows = []
    for t in thresholds:
        y_pred = (y_pred_proba >= t).astype(int)
        scores = f1_score(y_true, y_pred, average=None, labels=[0, 1])
        macro  = f1_score(y_true, y_pred, average="macro")
        rows.append({"threshold": round(t, 3), "f1_macro": macro,
                     "f1_neg": scores[0], "f1_pos": scores[1]})

    sweep_df = pd.DataFrame(rows)
    best_row  = sweep_df.loc[sweep_df["f1_macro"].idxmax()]
    return float(best_row["threshold"]), float(best_row["f1_macro"]), sweep_df


def print_fold_report(fold_scores: list[float], label: str = "macro F1") -> None:
    arr = np.array(fold_scores)
    print(f"\n{'='*40}")
    for i, s in enumerate(fold_scores):
        print(f"  Fold {i+1}: {s:.4f}")
    print(f"  {'─'*30}")
    print(f"  Mean ± Std : {arr.mean():.4f} ± {arr.std():.4f}  [{label}]")
    print(f"{'='*40}\n")

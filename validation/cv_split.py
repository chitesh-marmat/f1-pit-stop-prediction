from __future__ import annotations

"""
CV split strategies for S6E5.

Rules:
- GroupKFold on RaceId is the default — no intra-race leakage.
- Season split is for a single hold-out check (no hyperparameter tuning).
- Never use StratifiedKFold or random KFold — both leak intra-race.
"""

from typing import Iterator

import pandas as pd
from sklearn.model_selection import GroupKFold


def get_group_kfold_splits(
    df: pd.DataFrame,
    n_splits: int = 5,
    group_col: str = "RaceId",
) -> list[tuple]:
    """
    Returns list of (train_idx, val_idx) tuples.
    Each fold holds out all laps from a disjoint set of races.
    """
    gkf = GroupKFold(n_splits=n_splits)
    groups = df[group_col]
    splits = list(gkf.split(df, groups=groups))

    _validate_no_group_leakage(df, splits, group_col)
    return splits


def get_season_split(
    df: pd.DataFrame,
    val_seasons: list[int] | None = None,
    season_col: str = "Year",
) -> tuple:
    """
    Single hold-out split: train on earlier seasons, validate on val_seasons.
    Default: last season in df is the validation set.
    """
    seasons = sorted(df[season_col].unique())
    if val_seasons is None:
        val_seasons = [seasons[-1]]

    train_mask = ~df[season_col].isin(val_seasons)
    val_mask   =  df[season_col].isin(val_seasons)
    return df.index[train_mask].tolist(), df.index[val_mask].tolist()


def get_year_kfold_splits(
    df: pd.DataFrame,
    year_col: str = "Year",
) -> list[tuple]:
    """
    Leave-one-year-out CV: each unique year is a validation fold.
    Forces the model to generalise across seasons — closer to true LB behaviour.
    Returns list of (train_idx, val_idx).
    """
    years = sorted(df[year_col].unique())
    splits = []
    for yr in years:
        val_mask  = df[year_col] == yr
        train_idx = df.index[~val_mask].tolist()
        val_idx   = df.index[val_mask].tolist()
        splits.append((train_idx, val_idx))
    return splits


def _validate_no_group_leakage(
    df: pd.DataFrame,
    splits: list[tuple],
    group_col: str,
) -> None:
    for i, (tr, val) in enumerate(splits):
        train_groups = set(df.iloc[tr][group_col].unique())
        val_groups   = set(df.iloc[val][group_col].unique())
        overlap = train_groups & val_groups
        if overlap:
            raise ValueError(
                f"Fold {i}: {len(overlap)} group(s) appear in both train and val: "
                f"{list(overlap)[:5]}"
            )

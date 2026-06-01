import json
from pathlib import Path

import numpy as np
import pandas as pd
import yaml

from utils.kaggle_compat import EXP_DIR


def save_experiment(
    exp_id: str,
    config: dict,
    cv_scores: dict,
    oof_df: pd.DataFrame,
    feature_importance: pd.DataFrame,
    submission: pd.DataFrame,
) -> Path:
    exp_dir = EXP_DIR / exp_id
    exp_dir.mkdir(parents=True, exist_ok=True)

    with open(exp_dir / "config.yaml", "w") as f:
        yaml.dump(config, f, default_flow_style=False)

    with open(exp_dir / "cv_scores.json", "w") as f:
        json.dump(_json_safe(cv_scores), f, indent=2)

    oof_df.to_parquet(exp_dir / "oof_preds.parquet", index=False)
    feature_importance.to_csv(exp_dir / "feature_importance.csv", index=False)
    submission.to_csv(exp_dir / "submission.csv", index=False)

    print(f"[saved] {exp_dir}")
    return exp_dir


def load_oof(exp_id: str) -> pd.DataFrame:
    return pd.read_parquet(EXP_DIR / exp_id / "oof_preds.parquet")


def load_cv_scores(exp_id: str) -> dict:
    with open(EXP_DIR / exp_id / "cv_scores.json") as f:
        return json.load(f)


def _json_safe(obj):
    if isinstance(obj, dict):
        return {k: _json_safe(v) for k, v in obj.items()}
    if isinstance(obj, list):
        return [_json_safe(v) for v in obj]
    if isinstance(obj, (np.integer,)):
        return int(obj)
    if isinstance(obj, (np.floating,)):
        return float(obj)
    if isinstance(obj, np.ndarray):
        return obj.tolist()
    return obj

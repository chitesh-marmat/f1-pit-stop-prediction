"""
LightGBM baseline — 13 raw features, GroupKFold(5) by RaceId, AUC-ROC.

No Driver feature (887 unique codes → memorisation, not generalisation).
Outputs raw probabilities as required by AUC-ROC metric.

Run from project root:
    python3 models/train_lgbm.py
Saves → experiments/lgbm_submission.csv
"""

import warnings
import numpy as np
import pandas as pd
import lightgbm as lgb
from sklearn.model_selection import GroupKFold
from sklearn.metrics import roc_auc_score

warnings.filterwarnings("ignore")

# ── Load ──────────────────────────────────────────────────────────────────────
train = pd.read_csv("data/raw/train.csv").rename(columns={"LapTime (s)": "LapTime"})
test  = pd.read_csv("data/raw/test.csv").rename(columns={"LapTime (s)": "LapTime"})
sub   = pd.read_csv("data/raw/sample_submission.csv")

TARGET = "PitNextLap"

# All raw features except id, Driver, and target
FEATURES = [
    "LapNumber", "Stint", "TyreLife", "Position",
    "LapTime", "LapTime_Delta", "Cumulative_Degradation",
    "RaceProgress", "Position_Change", "PitStop", "Year",
    "Compound", "Race",
]

# Encode categoricals
for col in ["Compound", "Race"]:
    train[col] = train[col].astype("category")
    test[col]  = test[col].astype("category")

train["RaceId"] = train["Year"].astype(str) + "_" + train["Race"].astype(str)

X      = train[FEATURES]
y      = train[TARGET].astype(int)
X_test = test[FEATURES]
groups = train["RaceId"]

# ── Config ────────────────────────────────────────────────────────────────────
neg, pos = (y == 0).sum(), (y == 1).sum()
spw = neg / pos
print(f"Positive rate: {y.mean():.2%}  |  scale_pos_weight = {spw:.2f}")

params = dict(
    objective="binary",
    metric="auc",
    n_estimators=2000,
    learning_rate=0.05,
    num_leaves=63,
    min_child_samples=20,
    feature_fraction=0.8,
    bagging_fraction=0.8,
    bagging_freq=5,
    scale_pos_weight=spw,
    verbose=-1,
    n_jobs=-1,
    random_state=42,
)

# ── CV ────────────────────────────────────────────────────────────────────────
gkf         = GroupKFold(n_splits=5)
oof_proba   = np.zeros(len(train))
test_probas = []
fold_aucs   = []

for fold, (tr_idx, val_idx) in enumerate(gkf.split(X, y, groups=groups)):
    X_tr, X_val = X.iloc[tr_idx], X.iloc[val_idx]
    y_tr, y_val = y.iloc[tr_idx], y.iloc[val_idx]

    model = lgb.LGBMClassifier(**params)
    model.fit(
        X_tr, y_tr,
        eval_set=[(X_val, y_val)],
        callbacks=[lgb.early_stopping(50, verbose=False), lgb.log_evaluation(200)],
    )

    val_proba          = model.predict_proba(X_val)[:, 1]
    oof_proba[val_idx] = val_proba
    auc                = roc_auc_score(y_val, val_proba)
    fold_aucs.append(auc)
    test_probas.append(model.predict_proba(X_test)[:, 1])
    print(f"Fold {fold+1}  AUC={auc:.4f}")

oof_auc = roc_auc_score(y, oof_proba)
print(f"\nCV  AUC: {np.mean(fold_aucs):.4f} ± {np.std(fold_aucs):.4f}")
print(f"OOF AUC: {oof_auc:.4f}")

# ── Submission ────────────────────────────────────────────────────────────────
sub[TARGET] = np.mean(test_probas, axis=0)
sub.to_csv("experiments/lgbm_submission.csv", index=False)
print(f"\nProba range: {sub[TARGET].min():.4f} – {sub[TARGET].max():.4f}")
print("Saved → experiments/lgbm_submission.csv")

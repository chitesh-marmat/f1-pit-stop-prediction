"""
XGBoost baseline — 13 raw features, GroupKFold(5) by RaceId, AUC-ROC.

Categorical columns (Compound, Race) are label-encoded since XGBoost
requires numeric inputs (unlike LightGBM which handles category dtype natively).

Run from project root:
    python3 models/train_xgb.py
Saves → experiments/xgb_submission.csv
"""

import warnings
import numpy as np
import pandas as pd
import xgboost as xgb
from sklearn.model_selection import GroupKFold
from sklearn.metrics import roc_auc_score
from sklearn.preprocessing import LabelEncoder

warnings.filterwarnings("ignore")

train = pd.read_csv("data/raw/train.csv").rename(columns={"LapTime (s)": "LapTime"})
test  = pd.read_csv("data/raw/test.csv").rename(columns={"LapTime (s)": "LapTime"})
sub   = pd.read_csv("data/raw/sample_submission.csv")

TARGET = "PitNextLap"
FEATURES = [
    "LapNumber", "Stint", "TyreLife", "Position",
    "LapTime", "LapTime_Delta", "Cumulative_Degradation",
    "RaceProgress", "Position_Change", "PitStop", "Year",
    "Compound", "Race",
]

# XGBoost needs numeric — label encode categoricals
for col in ["Compound", "Race"]:
    le = LabelEncoder()
    combined = pd.concat([train[col], test[col]]).astype(str)
    le.fit(combined)
    train[col] = le.transform(train[col].astype(str))
    test[col]  = le.transform(test[col].astype(str))

train["RaceId"] = train["Year"].astype(str) + "_" + train["Race"].astype(str)

X      = train[FEATURES].astype(float)
y      = train[TARGET].astype(int)
X_test = test[FEATURES].astype(float)
groups = train["RaceId"]

neg, pos = (y == 0).sum(), (y == 1).sum()
spw = neg / pos
print(f"Positive rate: {y.mean():.2%}  |  scale_pos_weight = {spw:.2f}")

params = dict(
    objective="binary:logistic",
    eval_metric="auc",
    n_estimators=2000,
    learning_rate=0.05,
    max_depth=6,
    subsample=0.8,
    colsample_bytree=0.8,
    scale_pos_weight=spw,
    tree_method="hist",
    verbosity=0,
    random_state=42,
    n_jobs=-1,
)

gkf         = GroupKFold(n_splits=5)
oof_proba   = np.zeros(len(train))
test_probas = []
fold_aucs   = []

for fold, (tr_idx, val_idx) in enumerate(gkf.split(X, y, groups=groups)):
    X_tr, X_val = X.iloc[tr_idx], X.iloc[val_idx]
    y_tr, y_val = y.iloc[tr_idx], y.iloc[val_idx]

    model = xgb.XGBClassifier(**params, early_stopping_rounds=50)
    model.fit(X_tr, y_tr, eval_set=[(X_val, y_val)], verbose=200)

    val_proba          = model.predict_proba(X_val)[:, 1]
    oof_proba[val_idx] = val_proba
    auc                = roc_auc_score(y_val, val_proba)
    fold_aucs.append(auc)
    test_probas.append(model.predict_proba(X_test)[:, 1])
    print(f"Fold {fold+1}  AUC={auc:.4f}")

oof_auc = roc_auc_score(y, oof_proba)
print(f"\nCV  AUC: {np.mean(fold_aucs):.4f} ± {np.std(fold_aucs):.4f}")
print(f"OOF AUC: {oof_auc:.4f}")

sub[TARGET] = np.mean(test_probas, axis=0)
sub.to_csv("experiments/xgb_submission.csv", index=False)
print(f"\nProba range: {sub[TARGET].min():.4f} – {sub[TARGET].max():.4f}")
print("Saved → experiments/xgb_submission.csv")

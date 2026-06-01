"""
CatBoost baseline — 13 raw features, GroupKFold(5) by RaceId, AUC-ROC.

CatBoost handles Compound and Race natively as string categoricals (no encoding needed).
Uses 5000 iterations with early stopping 200 — the shorter 50-round run stopped too early.

Run from project root:
    python3 models/train_catboost.py
Saves → experiments/catboost_submission.csv
"""
import warnings
import numpy as np
import pandas as pd
from catboost import CatBoostClassifier, Pool
from sklearn.model_selection import GroupKFold
from sklearn.metrics import roc_auc_score

warnings.filterwarnings("ignore")

train = pd.read_csv("data/raw/train.csv").rename(columns={"LapTime (s)": "LapTime"})
test  = pd.read_csv("data/raw/test.csv").rename(columns={"LapTime (s)": "LapTime"})
sub   = pd.read_csv("data/raw/sample_submission.csv")

TARGET   = "PitNextLap"
CAT_COLS = ["Compound", "Race"]
FEATURES = [
    "LapNumber", "Stint", "TyreLife", "Position",
    "LapTime", "LapTime_Delta", "Cumulative_Degradation",
    "RaceProgress", "Position_Change", "PitStop", "Year",
    "Compound", "Race",
]

for col in CAT_COLS:
    train[col] = train[col].astype(str)
    test[col]  = test[col].astype(str)

train["RaceId"] = train["Year"].astype(str) + "_" + train["Race"]
X, y, X_test = train[FEATURES], train[TARGET].astype(int), test[FEATURES]
groups = train["RaceId"]

neg, pos = (y == 0).sum(), (y == 1).sum()
print(f"Positive rate: {y.mean():.2%}  |  class weight ratio = {neg/pos:.2f}")

params = dict(
    iterations=5000,
    learning_rate=0.05,
    depth=8,
    eval_metric="AUC",
    class_weights=[1, neg / pos],
    cat_features=CAT_COLS,
    early_stopping_rounds=200,
    verbose=500,
    random_seed=42,
    thread_count=-1,
)

gkf = GroupKFold(n_splits=5)
oof_proba, test_probas, fold_aucs = np.zeros(len(train)), [], []

for fold, (tr_idx, val_idx) in enumerate(gkf.split(X, y, groups=groups)):
    tr_pool  = Pool(X.iloc[tr_idx],  y.iloc[tr_idx],  cat_features=CAT_COLS)
    val_pool = Pool(X.iloc[val_idx], y.iloc[val_idx], cat_features=CAT_COLS)
    te_pool  = Pool(X_test, cat_features=CAT_COLS)

    model = CatBoostClassifier(**params)
    model.fit(tr_pool, eval_set=val_pool)

    val_proba          = model.predict_proba(val_pool)[:, 1]
    oof_proba[val_idx] = val_proba
    auc                = roc_auc_score(y.iloc[val_idx], val_proba)
    fold_aucs.append(auc)
    test_probas.append(model.predict_proba(te_pool)[:, 1])
    print(f"Fold {fold+1}  best_iter={model.best_iteration_}  AUC={auc:.4f}\n")

oof_auc = roc_auc_score(y, oof_proba)
print(f"CV  AUC: {np.mean(fold_aucs):.4f} ± {np.std(fold_aucs):.4f}")
print(f"OOF AUC: {oof_auc:.4f}")

sub[TARGET] = np.mean(test_probas, axis=0)
sub.to_csv("experiments/catboost_submission.csv", index=False)
print("Saved → experiments/catboost_submission.csv")

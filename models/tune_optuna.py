"""
Optuna hyperparameter search for LightGBM and XGBoost.

Runs 50 trials per model using 3-fold GroupKFold (fast search), then retrains
the best params on a full 5-fold CV and produces three submission files.
Best params are saved to experiments/optuna/ for use by train_lgbm_tuned.py.

Run from project root:
    python3 models/tune_optuna.py
Saves → experiments/lgbm_optuna_submission.csv
        experiments/xgb_optuna_submission.csv
        experiments/ensemble_lgbm_xgb_optuna.csv  ← best of the three
        experiments/optuna/lgbm_best_params.json
        experiments/optuna/xgb_best_params.json
"""
import warnings, json
warnings.filterwarnings("ignore")

import numpy as np
import pandas as pd
import lightgbm as lgb
import xgboost as xgb
import optuna
from optuna.samplers import TPESampler
from sklearn.model_selection import GroupKFold
from sklearn.metrics import roc_auc_score
from sklearn.preprocessing import LabelEncoder
from pathlib import Path

optuna.logging.set_verbosity(optuna.logging.WARNING)

# ── Data ──────────────────────────────────────────────────────────────────────
train = pd.read_csv("data/raw/train.csv").rename(columns={"LapTime (s)": "LapTime"})
test  = pd.read_csv("data/raw/test.csv").rename(columns={"LapTime (s)": "LapTime"})
sub   = pd.read_csv("data/raw/sample_submission.csv")

TARGET   = "PitNextLap"
FEATURES = [
    "LapNumber", "Stint", "TyreLife", "Position",
    "LapTime", "LapTime_Delta", "Cumulative_Degradation",
    "RaceProgress", "Position_Change", "PitStop", "Year",
    "Compound", "Race",
]

train["RaceId"] = train["Year"].astype(str) + "_" + train["Race"].astype(str)
neg, pos = (train[TARGET] == 0).sum(), (train[TARGET] == 1).sum()
SPW = neg / pos

# LGBM: category dtype
for col in ["Compound", "Race"]:
    train[col + "_cat"] = train[col].astype("category")
    test[col + "_cat"]  = test[col].astype("category")

# XGB: label-encoded
for col in ["Compound", "Race"]:
    le = LabelEncoder()
    le.fit(pd.concat([train[col], test[col]]).astype(str))
    train[col + "_enc"] = le.transform(train[col].astype(str))
    test[col + "_enc"]  = le.transform(test[col].astype(str))

FEAT_LGBM = [f if f not in ["Compound","Race"] else f+"_cat" for f in FEATURES]
FEAT_XGB  = [f if f not in ["Compound","Race"] else f+"_enc" for f in FEATURES]

X_lgbm  = train[FEAT_LGBM]
X_xgb   = train[FEAT_XGB].astype(float)
X_test_lgbm = test[FEAT_LGBM]
X_test_xgb  = test[FEAT_XGB].astype(float)

y      = train[TARGET].astype(int)
groups = train["RaceId"]

# ── CV helpers ────────────────────────────────────────────────────────────────
def cv_auc(X, y, groups, model_fn, n_splits=3):
    """Return mean OOF AUC over n_splits GroupKFold."""
    gkf = GroupKFold(n_splits=n_splits)
    aucs = []
    for tr, val in gkf.split(X, y, groups=groups):
        m = model_fn()
        if hasattr(m, 'fit'):
            if isinstance(m, lgb.LGBMClassifier):
                m.fit(X.iloc[tr], y.iloc[tr],
                      eval_set=[(X.iloc[val], y.iloc[val])],
                      callbacks=[lgb.early_stopping(50, verbose=False),
                                 lgb.log_evaluation(-1)])
            else:
                m.fit(X.iloc[tr], y.iloc[tr],
                      eval_set=[(X.iloc[val], y.iloc[val])],
                      verbose=False)
        p = m.predict_proba(X.iloc[val])[:, 1]
        aucs.append(roc_auc_score(y.iloc[val], p))
    return float(np.mean(aucs))


# ── LGBM objective ────────────────────────────────────────────────────────────
def lgbm_objective(trial):
    params = dict(
        objective="binary", metric="auc",
        n_estimators=3000,
        learning_rate=trial.suggest_float("learning_rate", 0.01, 0.1, log=True),
        num_leaves=trial.suggest_int("num_leaves", 31, 255),
        max_depth=trial.suggest_int("max_depth", 4, 12),
        min_child_samples=trial.suggest_int("min_child_samples", 10, 100),
        feature_fraction=trial.suggest_float("feature_fraction", 0.5, 1.0),
        bagging_fraction=trial.suggest_float("bagging_fraction", 0.5, 1.0),
        bagging_freq=trial.suggest_int("bagging_freq", 1, 10),
        reg_alpha=trial.suggest_float("reg_alpha", 1e-3, 5.0, log=True),
        reg_lambda=trial.suggest_float("reg_lambda", 1e-3, 5.0, log=True),
        scale_pos_weight=SPW,
        verbose=-1, n_jobs=-1, random_state=42,
    )
    return cv_auc(X_lgbm, y, groups,
                  lambda: lgb.LGBMClassifier(**params), n_splits=3)


# ── XGB objective ─────────────────────────────────────────────────────────────
def xgb_objective(trial):
    params = dict(
        objective="binary:logistic", eval_metric="auc",
        n_estimators=3000,
        learning_rate=trial.suggest_float("learning_rate", 0.01, 0.1, log=True),
        max_depth=trial.suggest_int("max_depth", 3, 10),
        subsample=trial.suggest_float("subsample", 0.5, 1.0),
        colsample_bytree=trial.suggest_float("colsample_bytree", 0.5, 1.0),
        min_child_weight=trial.suggest_int("min_child_weight", 1, 20),
        gamma=trial.suggest_float("gamma", 1e-3, 5.0, log=True),
        reg_alpha=trial.suggest_float("reg_alpha", 1e-3, 5.0, log=True),
        reg_lambda=trial.suggest_float("reg_lambda", 1e-3, 5.0, log=True),
        scale_pos_weight=SPW,
        tree_method="hist", verbosity=0, random_state=42, n_jobs=-1,
        early_stopping_rounds=50,
    )
    return cv_auc(X_xgb, y, groups,
                  lambda: xgb.XGBClassifier(**params), n_splits=3)


# ── Run studies ───────────────────────────────────────────────────────────────
N_TRIALS = 50

print(f"Tuning LGBM  ({N_TRIALS} trials, 3-fold CV) ...")
lgbm_study = optuna.create_study(direction="maximize", sampler=TPESampler(seed=42))
lgbm_study.optimize(lgbm_objective, n_trials=N_TRIALS,
                    callbacks=[lambda s, t: print(f"  trial {t.number:3d}  AUC={t.value:.5f}  best={s.best_value:.5f}")])
print(f"\nLGBM best AUC: {lgbm_study.best_value:.5f}")
print(f"LGBM best params: {lgbm_study.best_params}")

print(f"\nTuning XGBoost  ({N_TRIALS} trials, 3-fold CV) ...")
xgb_study = optuna.create_study(direction="maximize", sampler=TPESampler(seed=42))
xgb_study.optimize(xgb_objective, n_trials=N_TRIALS,
                   callbacks=[lambda s, t: print(f"  trial {t.number:3d}  AUC={t.value:.5f}  best={s.best_value:.5f}")])
print(f"\nXGB best AUC:  {xgb_study.best_value:.5f}")
print(f"XGB best params: {xgb_study.best_params}")

# ── Save best params ──────────────────────────────────────────────────────────
out_dir = Path("experiments/optuna")
out_dir.mkdir(parents=True, exist_ok=True)
with open(out_dir / "lgbm_best_params.json", "w") as f:
    json.dump(lgbm_study.best_params, f, indent=2)
with open(out_dir / "xgb_best_params.json", "w") as f:
    json.dump(xgb_study.best_params, f, indent=2)

# ── Retrain best LGBM on 5-fold ───────────────────────────────────────────────
print("\n\nRetraining LGBM with best params (5-fold) ...")
best_lgbm_params = dict(
    **lgbm_study.best_params,
    objective="binary", metric="auc",
    n_estimators=5000, scale_pos_weight=SPW,
    verbose=-1, n_jobs=-1, random_state=42,
)

gkf5 = GroupKFold(n_splits=5)
oof_lgbm = np.zeros(len(train))
test_lgbm = []
lgbm_aucs = []

for fold, (tr, val) in enumerate(gkf5.split(X_lgbm, y, groups=groups)):
    m = lgb.LGBMClassifier(**best_lgbm_params)
    m.fit(X_lgbm.iloc[tr], y.iloc[tr],
          eval_set=[(X_lgbm.iloc[val], y.iloc[val])],
          callbacks=[lgb.early_stopping(100, verbose=False), lgb.log_evaluation(500)])
    p = m.predict_proba(X_lgbm.iloc[val])[:, 1]
    oof_lgbm[val] = p
    auc = roc_auc_score(y.iloc[val], p)
    lgbm_aucs.append(auc)
    test_lgbm.append(m.predict_proba(X_test_lgbm)[:, 1])
    print(f"  Fold {fold+1}  best_iter={m.best_iteration_}  AUC={auc:.4f}")

lgbm_oof_auc = roc_auc_score(y, oof_lgbm)
print(f"  CV AUC: {np.mean(lgbm_aucs):.4f} ± {np.std(lgbm_aucs):.4f}  OOF: {lgbm_oof_auc:.4f}")

# ── Retrain best XGB on 5-fold ────────────────────────────────────────────────
print("\nRetraining XGB with best params (5-fold) ...")
best_xgb_params = dict(
    **xgb_study.best_params,
    objective="binary:logistic", eval_metric="auc",
    n_estimators=5000, scale_pos_weight=SPW,
    tree_method="hist", verbosity=0, random_state=42, n_jobs=-1,
    early_stopping_rounds=100,
)

oof_xgb = np.zeros(len(train))
test_xgb = []
xgb_aucs = []

for fold, (tr, val) in enumerate(gkf5.split(X_xgb, y, groups=groups)):
    m = xgb.XGBClassifier(**best_xgb_params)
    m.fit(X_xgb.iloc[tr], y.iloc[tr],
          eval_set=[(X_xgb.iloc[val], y.iloc[val])],
          verbose=500)
    p = m.predict_proba(X_xgb.iloc[val])[:, 1]
    oof_xgb[val] = p
    auc = roc_auc_score(y.iloc[val], p)
    xgb_aucs.append(auc)
    test_xgb.append(m.predict_proba(X_test_xgb)[:, 1])
    print(f"  Fold {fold+1}  best_iter={m.best_iteration}  AUC={auc:.4f}")

xgb_oof_auc = roc_auc_score(y, oof_xgb)
print(f"  CV AUC: {np.mean(xgb_aucs):.4f} ± {np.std(xgb_aucs):.4f}  OOF: {xgb_oof_auc:.4f}")

# ── Ensemble ──────────────────────────────────────────────────────────────────
ens_proba = (np.mean(test_lgbm, axis=0) + np.mean(test_xgb, axis=0)) / 2
sub[TARGET] = ens_proba
sub.to_csv("experiments/ensemble_lgbm_xgb_optuna.csv", index=False)

# Individual submissions too
sub_lgbm = sub.copy(); sub_lgbm[TARGET] = np.mean(test_lgbm, axis=0)
sub_xgb  = sub.copy(); sub_xgb[TARGET]  = np.mean(test_xgb,  axis=0)
sub_lgbm.to_csv("experiments/lgbm_optuna_submission.csv", index=False)
sub_xgb.to_csv("experiments/xgb_optuna_submission.csv",   index=False)

ens_oof_auc = roc_auc_score(y, (oof_lgbm + oof_xgb) / 2)
print(f"\n{'='*50}")
print(f"Optuna LGBM  OOF AUC : {lgbm_oof_auc:.4f}")
print(f"Optuna XGB   OOF AUC : {xgb_oof_auc:.4f}")
print(f"Ensemble     OOF AUC : {ens_oof_auc:.4f}")
print(f"{'='*50}")
print("Submissions saved:")
print("  experiments/lgbm_optuna_submission.csv")
print("  experiments/xgb_optuna_submission.csv")
print("  experiments/ensemble_lgbm_xgb_optuna.csv  ← submit this")

# F1 Pit Stop Prediction

Binary classification on per-lap F1 telemetry: predict whether a driver will pit on the next lap. Built for [Kaggle Playground Series S6E5](https://www.kaggle.com/competitions/playground-series-s6e5).

**Metric:** AUC-ROC (submit raw probabilities, not binary predictions)  
**Best result:** 0.94822 AUC on the public leaderboard

---

## Problem

Given the state of a single lap — tyre age, lap time, race progress, position, compound — predict the probability that the driver pits on the following lap.

Class distribution: ~19.9% positive. `scale_pos_weight ≈ 4.0` is applied in LGBM and XGBoost throughout.

---

## Dataset

439,140 training rows across 26 circuits, 4 years (2022–2025). Test is a random row split from the same races — not a temporal holdout.

Key columns and their signal value:

| Column | Notes |
|--------|-------|
| `TyreLife` | Strongest single predictor — pitting probability rises sharply with tyre age |
| `Cumulative_Degradation` | Pre-computed total lap time loss vs fresh-tyre pace |
| `LapTime_Delta` | Lap-over-lap time change — encodes degradation slope |
| `RaceProgress` | 0→1 fraction through race — strategy windows cluster at known thresholds |
| `PitStop` | Did the driver pit this lap — informative for predicting the next |
| `Compound` | Tyre type — correlates with expected stint length |
| `Driver` | **Excluded** — 887 unique synthetic codes; tree models memorise rather than generalise |

**2023 anomaly:** 2023 rows have ~1% pit rate vs ~27% for all other years. Pre-Season Testing was included as a race in the synthetic generation process, where drivers rarely pit. 2023 comprises 31% of the test set. `Year` is included as a feature and the model partially learns this distribution shift, but residual miscalibration remains (~18% predicted vs ~1% actual for 2023 rows).

---

## Approach

### Features

The dataset ships with pre-engineered temporal signal (`Cumulative_Degradation`, `RaceProgress`, `LapTime_Delta`). Attempts to add further features - laps remaining, laps since last pit, rolling lap-time slopes, tyre compound normalisation, competitor undercut pressure - produced marginal or slightly negative AUC. The raw 13-column feature set already encodes what those derivations would compute.

Final feature set (13 columns): `LapNumber`, `Stint`, `TyreLife`, `Position`, `LapTime`, `LapTime_Delta`, `Cumulative_Degradation`, `RaceProgress`, `Position_Change`, `PitStop`, `Year`, `Compound`, `Race`.

The `features/` directory contains a modular pipeline that was built to explore engineered features systematically. It is kept as reference; the active training scripts do not use it.

### Validation

**GroupKFold(n_splits=5) on `RaceId = "{Year}_{Race}"`** — 104 unique groups.

Each fold holds out all laps from a disjoint set of complete races. This is the correct strategy because:
- The dataset is a random row split, not temporal — laps from the same race appear in both train and test
- Year-based CV would simulate predicting a year the model has never seen, which doesn't reflect the actual test structure
- StratifiedKFold or random KFold would leak intra-race context into validation

### Tuning

Optuna search (50 trials, 3-fold GroupKFold during search, maximising OOF AUC). Best params are cached in `experiments/optuna/` and used by `train_lgbm_tuned.py`.

**XGB best params:** `lr=0.0116, max_depth=10, subsample=0.958, colsample_bytree=0.577, min_child_weight=18, gamma=0.398, reg_alpha=4.94, reg_lambda=4.79`

**LGBM best params:** `lr=0.0145, num_leaves=150, max_depth=8, min_child_samples=84, feature_fraction=0.613, bagging_fraction=0.736, bagging_freq=3, reg_alpha=0.096, reg_lambda=0.504`

The tuned XGB favours deeper trees and heavier regularisation than the baseline. The tuned LGBM adds leaf count and reduces learning rate.

---

## Models

| Script | Architecture | Notes |
|--------|-------------|-------|
| `train_lgbm.py` | LightGBM, 2000 trees, lr=0.05 | Baseline; category dtype for Compound/Race |
| `train_xgb.py` | XGBoost, 2000 trees, lr=0.05 | Label-encoded categoricals |
| `train_catboost.py` | CatBoost, 5000 trees, early stop 200 | Native categorical handling |
| `tune_optuna.py` | Optuna HPO + 5-fold retrain | Runs both LGBM and XGB searches |
| `train_lgbm_tuned.py` | LGBM with Optuna best params | Uses cached params, skips search |
| `train_mlp.py` | MLP, embeddings for Compound/Race | 256→256→128→64, BatchNorm, OneCycleLR |
| `train_lstm.py` | LSTM, 10-lap sequences | Not recommended — see below |

**Why LSTM doesn't fit here:** The train/test split is random across rows, not temporal. Laps from the same driver-race appear in both sets. Constructing sequences requires combining train and test before building windows, which means test rows are present in the training context. The tabular tree approach, which treats each lap independently, is structurally more appropriate.

**MLP note:** Reached 0.8826 OOF AUC — weaker than trees but 0.933 correlated (vs 0.997 between tree models). Insufficient diversity to lift the ensemble meaningfully.

---

## Key findings

**Probability output is required.** AUC-ROC evaluates ranked predictions. Submitting binary 0/1 values produces near-random scores regardless of model quality — every prediction is either maximally confident or maximally wrong.

**High-cardinality categorical features need careful handling.** With 887 unique driver codes, tree models allocate high feature importance to Driver while learning race-specific lookup tables rather than generalizable patterns. Removing Driver entirely was more effective than any encoding attempted. OOF target encoding (driver pit rate computed per fold) is the principled alternative and remains untested.

**Engineered features did not improve over raw columns.** The dataset's pre-computed columns already encode the temporal context that feature engineering attempts to add. Adding derived features introduced noise rather than signal.

**Tree models plateau at ~0.934 OOF AUC.** Hyperparameter tuning, feature selection, and ensembling all converge to the same ceiling. The ~0.011 gap to top-ranked submissions is consistent with using the source dataset ([vault data](https://www.kaggle.com/datasets/anthonytherrien/predicting-f1-pit-stops-vault)) as additional training — adding it is legal in Playground Series.

---

## Results

| Model | OOF AUC |
|-------|---------|
| LightGBM baseline | 0.9303 |
| XGBoost baseline | 0.9325 |
| CatBoost | 0.9298 |
| LGBM tuned (Optuna) | 0.9313 |
| XGB tuned (Optuna) | 0.9343 |
| MLP (150 epochs) | 0.8826 |
| **XGB tuned + LGBM tuned ensemble** | **0.94822 LB** |

Tree model pairwise correlation on test predictions: LGBM/XGB 0.997, LGBM/CatBoost 0.996, XGB/CatBoost 0.994. Ensemble gains are marginal because base models are nearly collinear.

---

## Setup

```bash
git clone https://github.com/chiteshmarmat/f1-pit-stop-s6e5.git
cd f1-pit-stop-s6e5
pip install -r requirements.txt
```

Download the competition data:
```bash
kaggle competitions download -c playground-series-s6e5
unzip playground-series-s6e5.zip -d data/raw/
```

All scripts assume the working directory is the project root.

---

## Usage

Run any baseline:
```bash
python3 models/train_lgbm.py
python3 models/train_xgb.py
python3 models/train_catboost.py
```

Run hyperparameter search (~30–60 min, saves params to `experiments/optuna/`):
```bash
python3 models/tune_optuna.py
```

Retrain with cached Optuna params:
```bash
python3 models/train_lgbm_tuned.py
```

Reproduce the best submission (after running `tune_optuna.py` and `train_lgbm_tuned.py`):
```python
import pandas as pd

xgb  = pd.read_csv("experiments/xgb_optuna_submission.csv")
lgbm = pd.read_csv("experiments/lgbm_tuned_submission.csv")
xgb["PitNextLap"] = (xgb["PitNextLap"] + lgbm["PitNextLap"]) / 2
xgb.to_csv("experiments/ensemble_best.csv", index=False)
```

---

## Repository structure

```
f1-pit-stop-s6e5/
├── data/raw/                   # gitignored — download from Kaggle
│                               # No data/processed/: models load raw CSVs directly.
│                               # Preprocessing (column rename, RaceId, encoding) is
│                               # inlined per script — the dataset needs no heavy cleaning.
├── models/
│   ├── train_lgbm.py           # LightGBM baseline
│   ├── train_xgb.py            # XGBoost baseline
│   ├── train_catboost.py       # CatBoost baseline
│   ├── train_lgbm_tuned.py     # LGBM with Optuna best params
│   ├── tune_optuna.py          # Optuna HPO for LGBM + XGB
│   ├── train_mlp.py            # MLP with learned embeddings
│   └── train_lstm.py           # LSTM — kept for reference, see Models section
├── features/
│   ├── base.py                 # data loading, RaceId construction, anomaly flags
│   ├── engineered.py           # lag features (explored, didn't improve AUC)
│   ├── stint_features.py       # tyre age ratios, pit window flags
│   ├── lap_features.py         # rolling lap-time trends
│   ├── context_features.py     # just_pitted, laps_since_pit
│   ├── competitor_features.py  # undercut pressure features
│   ├── driver_race_features.py # driver/circuit aggregate stats (leakage-safe)
│   └── target_encoding.py      # OOF target encoder
├── validation/
│   ├── cv_split.py             # GroupKFold by RaceId
│   └── metrics.py              # sweep_threshold utility
├── utils/
│   ├── seed.py
│   ├── io.py                   # save_experiment() helper
│   └── kaggle_compat.py        # local vs Kaggle path detection
├── experiments/
│   └── optuna/
│       ├── lgbm_best_params.json
│       └── xgb_best_params.json
├── notebooks/
│   ├── 00_eda.ipynb            # data exploration, distribution analysis
│   └── 01_baseline_lgbm.ipynb  # early prototype (superseded by train_lgbm.py)
├── requirements.txt
└── .gitignore
```

---

## Future work

**Per-year calibration.** Scale predictions by year using `actual_rate / predicted_rate` computed on OOF. For 2023, this factor is ~0.055 — a significant correction given 2023 is 31% of the test set.

**Driver OOF target encoding.** Compute driver pit rate within each CV fold rather than using the raw category. Captures strategic tendencies without memorisation.

**External training data.** The competition was generated from [`anthonytherrien/predicting-f1-pit-stops-vault`](https://www.kaggle.com/datasets/anthonytherrien/predicting-f1-pit-stops-vault). Adding original rows as extra training is legal in Playground Series.

**Stacking.** Logistic regression meta-learner on OOF predictions from all base models. Most useful if a diversity model (e.g. a better-trained MLP) can be included.

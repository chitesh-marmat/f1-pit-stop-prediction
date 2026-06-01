"""
LSTM model — kept for reference, not the recommended approach for this dataset.

WHY IT WAS ABANDONED: The train/test split in this competition is a random row
split, not temporal. Laps from the same race and driver appear in both train and
test. Building LSTM sequences therefore requires combining train+test before
constructing windows — which works, but the resulting sequences are then randomly
split back, destroying the causal ordering LSTM depends on. The model sees future
laps during training even after this fix due to the data generation mechanism.
Trees on tabular features outperform this approach significantly.

Architecture:
  - Numeric(11) + Compound/Race label-encoded → sequences of last SEQ_LEN=10 laps
  - LSTM (128 hidden, 2 layers) → linear head → sigmoid
  - StandardScaler fit on train fold only (no leakage)
  - Sequences combined from train+test so test rows get real prior-lap context
  - MPS (Apple Silicon) / CUDA / CPU auto-detected

Run from project root:
    python3 models/train_lstm.py
"""
from __future__ import annotations

import json
import warnings
from pathlib import Path

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import GroupKFold
from sklearn.preprocessing import LabelEncoder, StandardScaler
from torch.utils.data import DataLoader, Dataset

warnings.filterwarnings("ignore")

# ── Config ─────────────────────────────────────────────────────────────────
SEQ_LEN    = 10
BATCH_SIZE = 2048
EPOCHS     = 20
HIDDEN     = 128
LAYERS     = 2
DROPOUT    = 0.3
LR         = 1e-3
PATIENCE   = 4
N_SPLITS   = 5
SEED       = 42
TARGET     = "PitNextLap"
EXP_ID     = "exp_005_lstm"

DEVICE = (
    torch.device("mps")  if torch.backends.mps.is_available() else
    torch.device("cuda") if torch.cuda.is_available()          else
    torch.device("cpu")
)

NUMERIC = [
    "LapNumber", "Stint", "TyreLife", "Position",
    "LapTime", "LapTime_Delta", "Cumulative_Degradation",
    "RaceProgress", "Position_Change", "PitStop", "Year",
]
CATEGORICAL = ["Compound", "Race"]   # no Driver
FEATURES    = NUMERIC + CATEGORICAL  # 13 total


# ── Data loading ────────────────────────────────────────────────────────────
def load_raw() -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    train = pd.read_csv("data/raw/train.csv").rename(columns={"LapTime (s)": "LapTime"})
    test  = pd.read_csv("data/raw/test.csv").rename(columns={"LapTime (s)": "LapTime"})
    sub   = pd.read_csv("data/raw/sample_submission.csv")

    # Build RaceId BEFORE encoding Race
    train["RaceId"] = train["Year"].astype(str) + "_" + train["Race"]
    test["RaceId"]  = test["Year"].astype(str)  + "_" + test["Race"]

    # Label-encode categoricals — fit on combined so test values map correctly
    for col in CATEGORICAL:
        le = LabelEncoder()
        le.fit(pd.concat([train[col], test[col]], axis=0).astype(str))
        train[col] = le.transform(train[col].astype(str)).astype(np.float32)
        test[col]  = le.transform(test[col].astype(str)).astype(np.float32)

    return train, test, sub


# ── Sequence construction ───────────────────────────────────────────────────
def build_sequences(df: pd.DataFrame, feature_cols: list[str]) -> np.ndarray:
    """
    For each row, build a padded sequence of the last SEQ_LEN laps
    from the same (Year, Race, Driver) group.

    Returns float32 array of shape (n_rows, SEQ_LEN, n_features).
    Rows with fewer than SEQ_LEN previous laps are zero-padded at the front.
    """
    df = df.sort_values(["RaceId", "Driver", "LapNumber"])
    n_feat = len(feature_cols)
    all_seqs = np.zeros((len(df), SEQ_LEN, n_feat), dtype=np.float32)

    row_ptr = 0
    for _, grp in df.groupby(["RaceId", "Driver"], sort=False, observed=True):
        feats = grp[feature_cols].values.astype(np.float32)
        n = len(feats)
        # Pad front with zeros
        padded = np.zeros((SEQ_LEN - 1 + n, n_feat), dtype=np.float32)
        padded[SEQ_LEN - 1:] = feats
        for i in range(n):
            all_seqs[row_ptr + i] = padded[i: i + SEQ_LEN]
        row_ptr += n

    return all_seqs


# ── PyTorch Dataset ─────────────────────────────────────────────────────────
class LapDataset(Dataset):
    def __init__(self, sequences: np.ndarray, targets: np.ndarray | None = None):
        self.X = torch.tensor(sequences, dtype=torch.float32)
        self.y = torch.tensor(targets, dtype=torch.float32) if targets is not None else None

    def __len__(self) -> int:
        return len(self.X)

    def __getitem__(self, idx):
        if self.y is not None:
            return self.X[idx], self.y[idx]
        return self.X[idx]


# ── Model ───────────────────────────────────────────────────────────────────
class PitStopLSTM(nn.Module):
    def __init__(self, input_size: int, hidden: int = 128, layers: int = 2, dropout: float = 0.3):
        super().__init__()
        self.lstm = nn.LSTM(
            input_size=input_size,
            hidden_size=hidden,
            num_layers=layers,
            batch_first=True,
            dropout=dropout if layers > 1 else 0.0,
        )
        self.head = nn.Sequential(
            nn.Linear(hidden, 64),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(64, 1),
            nn.Sigmoid(),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        out, _ = self.lstm(x)
        return self.head(out[:, -1, :]).squeeze(1)  # last timestep


# ── Training utilities ──────────────────────────────────────────────────────
def train_epoch(model, loader, criterion, optimizer, device):
    model.train()
    total_loss = 0.0
    for X_batch, y_batch in loader:
        X_batch, y_batch = X_batch.to(device), y_batch.to(device)
        optimizer.zero_grad()
        pred = model(X_batch)
        loss = criterion(pred, y_batch)
        loss.backward()
        nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        optimizer.step()
        total_loss += loss.item() * len(y_batch)
    return total_loss / len(loader.dataset)


@torch.no_grad()
def predict_proba(model, loader, device) -> np.ndarray:
    model.eval()
    preds = []
    for batch in loader:
        X_batch = batch[0] if isinstance(batch, (list, tuple)) else batch
        preds.append(model(X_batch.to(device)).cpu().numpy())
    return np.concatenate(preds)


# ── Main training loop ──────────────────────────────────────────────────────
def train() -> None:
    torch.manual_seed(SEED)
    np.random.seed(SEED)

    print(f"\n[{EXP_ID}]  device={DEVICE}")
    train_df, test_df, sub = load_raw()

    print("Building sequences ...")
    # Train/test is a RANDOM ROW SPLIT — laps from the same race appear in both.
    # A test row at lap 21 has laps 11-20 in the TRAINING set.
    # We must build sequences from the full combined dataset so test rows get
    # their true lap history, not zero-padded gaps.

    train_df["_split"] = "train"
    test_df["_split"]  = "test"
    test_df[TARGET]    = -1  # placeholder — never used for test rows

    combined = pd.concat([train_df, test_df], ignore_index=True)
    combined = combined.sort_values(["RaceId", "Driver", "LapNumber"]).reset_index(drop=True)

    all_seqs = build_sequences(combined, FEATURES)  # (N_train+N_test, SEQ_LEN, 13)

    train_mask = combined["_split"] == "train"
    test_mask  = combined["_split"] == "test"

    train_sorted = combined[train_mask].reset_index(drop=True)
    test_sorted  = combined[test_mask].reset_index(drop=True)

    train_seqs = all_seqs[train_mask.values]
    test_seqs  = all_seqs[test_mask.values]

    y_all    = train_sorted[TARGET].values.astype(np.float32)
    groups   = train_sorted["RaceId"].values
    test_ids = test_sorted["id"].values

    print(f"Train sequences: {train_seqs.shape}  |  Test: {test_seqs.shape}")
    print(f"Positive rate: {y_all.mean():.2%}")

    # CV
    gkf         = GroupKFold(n_splits=N_SPLITS)
    oof_proba   = np.zeros(len(train_sorted))
    test_probas = []
    fold_aucs   = []

    for fold, (tr_idx, val_idx) in enumerate(gkf.split(train_seqs, y_all, groups=groups)):
        print(f"\n── Fold {fold+1}/{N_SPLITS} ──────────────────────────────────")

        # Scale: fit on train fold, apply to val and test
        scaler = StandardScaler()
        n_feat = train_seqs.shape[2]

        X_tr_flat  = train_seqs[tr_idx].reshape(-1, n_feat)
        scaler.fit(X_tr_flat)

        X_tr  = scaler.transform(train_seqs[tr_idx].reshape(-1, n_feat)).reshape(-1, SEQ_LEN, n_feat)
        X_val = scaler.transform(train_seqs[val_idx].reshape(-1, n_feat)).reshape(-1, SEQ_LEN, n_feat)
        X_te  = scaler.transform(test_seqs.reshape(-1, n_feat)).reshape(-1, SEQ_LEN, n_feat)

        y_tr  = y_all[tr_idx]
        y_val = y_all[val_idx]

        # Dataloaders
        tr_loader  = DataLoader(LapDataset(X_tr, y_tr),    batch_size=BATCH_SIZE, shuffle=True,  num_workers=0)
        val_loader = DataLoader(LapDataset(X_val, y_val),  batch_size=BATCH_SIZE, shuffle=False, num_workers=0)
        te_loader  = DataLoader(LapDataset(X_te),          batch_size=BATCH_SIZE, shuffle=False, num_workers=0)

        # Model
        model     = PitStopLSTM(input_size=n_feat, hidden=HIDDEN, layers=LAYERS, dropout=DROPOUT).to(DEVICE)
        criterion = nn.BCELoss()
        optimizer = torch.optim.Adam(model.parameters(), lr=LR)
        scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(optimizer, patience=2, factor=0.5)

        # Train
        best_auc, best_weights, wait = 0.0, None, 0
        for epoch in range(1, EPOCHS + 1):
            tr_loss  = train_epoch(model, tr_loader, criterion, optimizer, DEVICE)
            val_pred = predict_proba(model, val_loader, DEVICE)
            val_auc  = roc_auc_score(y_val, val_pred)
            scheduler.step(-val_auc)

            print(f"  Epoch {epoch:2d}  loss={tr_loss:.4f}  val_auc={val_auc:.4f}")

            if val_auc > best_auc:
                best_auc     = val_auc
                best_weights = {k: v.cpu().clone() for k, v in model.state_dict().items()}
                wait = 0
            else:
                wait += 1
                if wait >= PATIENCE:
                    print(f"  Early stop at epoch {epoch}")
                    break

        # Restore best
        model.load_state_dict(best_weights)
        oof_proba[val_idx] = predict_proba(model, val_loader, DEVICE)
        test_probas.append(predict_proba(model, te_loader, DEVICE))
        fold_aucs.append(best_auc)
        print(f"  Fold {fold+1} best AUC: {best_auc:.4f}")

    oof_auc = roc_auc_score(y_all, oof_proba)
    print(f"\n{'='*50}")
    for i, a in enumerate(fold_aucs):
        print(f"  Fold {i+1}: {a:.4f}")
    print(f"  Mean ± Std : {np.mean(fold_aucs):.4f} ± {np.std(fold_aucs):.4f}")
    print(f"  OOF AUC    : {oof_auc:.4f}")
    print(f"{'='*50}")

    # Build submission aligned to original test id order
    test_proba_mean = np.mean(test_probas, axis=0)

    # test_sorted may differ from original test order — realign by id
    result = pd.DataFrame({"id": test_ids, TARGET: test_proba_mean})
    sub = sub.merge(result, on="id", suffixes=("_orig", ""))
    sub = sub[["id", TARGET]].sort_values("id")

    out_dir = Path(f"experiments/{EXP_ID}")
    out_dir.mkdir(parents=True, exist_ok=True)
    sub.to_csv(out_dir / "submission.csv", index=False)

    pd.DataFrame({"id": train_sorted["id"].values, "oof_proba": oof_proba, TARGET: y_all}) \
      .to_parquet(out_dir / "oof_preds.parquet", index=False)

    with open(out_dir / "cv_scores.json", "w") as f:
        json.dump({
            "fold_aucs": fold_aucs,
            "mean": float(np.mean(fold_aucs)),
            "std":  float(np.std(fold_aucs)),
            "oof_auc": float(oof_auc),
            "public_lb": None,
        }, f, indent=2)

    print(f"\nSaved → {out_dir}")
    print(f"Proba range: {test_proba_mean.min():.4f} – {test_proba_mean.max():.4f}")


if __name__ == "__main__":
    train()

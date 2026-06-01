"""
MLP (Multi-Layer Perceptron) for F1 pit stop prediction.

Architecture:
  - Numeric features → StandardScaler → dense layers
  - Categorical features (Compound, Race) → nn.Embedding
  - Combined → BN → 256 → BN → 256 → BN → 128 → 64 → 1 → Sigmoid
  - Dropout + BatchNorm for regularisation
  - BCEWithLogitsLoss with pos_weight for class imbalance

Key difference from trees: learns smooth, continuous decision boundaries
and captures feature interactions through learned representations.
"""
import warnings
warnings.filterwarnings("ignore")

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
from torch.utils.data import Dataset, DataLoader
from sklearn.model_selection import GroupKFold
from sklearn.preprocessing import StandardScaler, LabelEncoder
from sklearn.metrics import roc_auc_score

# ── Config ─────────────────────────────────────────────────────────────────────
DEVICE     = (torch.device("mps")  if torch.backends.mps.is_available() else
              torch.device("cuda") if torch.cuda.is_available() else
              torch.device("cpu"))
BATCH_SIZE = 4096
EPOCHS     = 150
LR         = 5e-4
DROPOUT    = 0.3
PATIENCE   = 15
N_SPLITS   = 5
SEED       = 42
TARGET     = "PitNextLap"

NUMERIC = [
    "LapNumber", "Stint", "TyreLife", "Position",
    "LapTime", "LapTime_Delta", "Cumulative_Degradation",
    "RaceProgress", "Position_Change", "PitStop", "Year",
]
# Categorical features get embeddings
CAT_COMPOUND_DIM = 3   # 5 unique values  → embed to 3
CAT_RACE_DIM     = 8   # 26 unique values → embed to 8

print(f"Device: {DEVICE}")

# ── Data ───────────────────────────────────────────────────────────────────────
train = pd.read_csv("data/raw/train.csv").rename(columns={"LapTime (s)": "LapTime"})
test  = pd.read_csv("data/raw/test.csv").rename(columns={"LapTime (s)": "LapTime"})
sub   = pd.read_csv("data/raw/sample_submission.csv")

train["RaceId"] = train["Year"].astype(str) + "_" + train["Race"]

# Label encode categoricals — consistent across train/test
le_compound = LabelEncoder().fit(pd.concat([train["Compound"], test["Compound"]]).astype(str))
le_race     = LabelEncoder().fit(pd.concat([train["Race"],     test["Race"]]).astype(str))

train["compound_idx"] = le_compound.transform(train["Compound"].astype(str))
train["race_idx"]     = le_race.transform(train["Race"].astype(str))
test["compound_idx"]  = le_compound.transform(test["Compound"].astype(str))
test["race_idx"]      = le_race.transform(test["Race"].astype(str))

N_COMPOUND = len(le_compound.classes_)
N_RACE     = len(le_race.classes_)

y      = train[TARGET].astype(np.float32).values
groups = train["RaceId"].values
neg, pos = (y == 0).sum(), (y == 1).sum()
POS_WEIGHT = torch.tensor([neg / pos], dtype=torch.float32).to(DEVICE)
print(f"Positive rate: {y.mean():.2%}  |  pos_weight = {neg/pos:.2f}")


# ── Dataset ────────────────────────────────────────────────────────────────────
class PitDataset(Dataset):
    def __init__(self, num_feats, compound_idx, race_idx, targets=None):
        self.num      = torch.tensor(num_feats,    dtype=torch.float32)
        self.compound = torch.tensor(compound_idx, dtype=torch.long)
        self.race     = torch.tensor(race_idx,     dtype=torch.long)
        self.targets  = torch.tensor(targets, dtype=torch.float32) if targets is not None else None

    def __len__(self):  return len(self.num)

    def __getitem__(self, i):
        if self.targets is not None:
            return self.num[i], self.compound[i], self.race[i], self.targets[i]
        return self.num[i], self.compound[i], self.race[i]


# ── Model ──────────────────────────────────────────────────────────────────────
class PitMLP(nn.Module):
    def __init__(self, n_numeric, n_compound, n_race,
                 compound_dim=3, race_dim=8, dropout=0.3):
        super().__init__()
        self.embed_compound = nn.Embedding(n_compound, compound_dim)
        self.embed_race     = nn.Embedding(n_race,     race_dim)

        in_dim = n_numeric + compound_dim + race_dim

        self.net = nn.Sequential(
            nn.Linear(in_dim, 256), nn.BatchNorm1d(256), nn.ReLU(), nn.Dropout(dropout),
            nn.Linear(256, 256),    nn.BatchNorm1d(256), nn.ReLU(), nn.Dropout(dropout),
            nn.Linear(256, 128),    nn.BatchNorm1d(128), nn.ReLU(), nn.Dropout(dropout * 0.7),
            nn.Linear(128, 64),     nn.BatchNorm1d(64),  nn.ReLU(), nn.Dropout(dropout * 0.5),
            nn.Linear(64, 1),
        )
        self._init_weights()

    def _init_weights(self):
        for m in self.modules():
            if isinstance(m, nn.Linear):
                nn.init.kaiming_normal_(m.weight, nonlinearity="relu")
                nn.init.zeros_(m.bias)

    def forward(self, num, compound, race):
        e = torch.cat([num,
                       self.embed_compound(compound),
                       self.embed_race(race)], dim=1)
        return self.net(e).squeeze(1)   # logits


# ── Training utilities ─────────────────────────────────────────────────────────
def train_epoch(model, loader, criterion, optimizer, device):
    model.train()
    total_loss = 0.0
    for num, comp, race, tgt in loader:
        num, comp, race, tgt = num.to(device), comp.to(device), race.to(device), tgt.to(device)
        optimizer.zero_grad()
        loss = criterion(model(num, comp, race), tgt)
        loss.backward()
        nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        optimizer.step()
        total_loss += loss.item() * len(tgt)
    return total_loss / len(loader.dataset)


@torch.no_grad()
def predict(model, loader, device):
    model.eval()
    preds = []
    for batch in loader:
        num, comp, race = batch[0].to(device), batch[1].to(device), batch[2].to(device)
        logits = model(num, comp, race)
        preds.append(torch.sigmoid(logits).cpu().numpy())
    return np.concatenate(preds)


# ── CV loop ────────────────────────────────────────────────────────────────────
torch.manual_seed(SEED)
np.random.seed(SEED)

gkf         = GroupKFold(n_splits=N_SPLITS)
oof_proba   = np.zeros(len(train))
test_probas = []
fold_aucs   = []

num_all  = train[NUMERIC].values.astype(np.float32)
comp_all = train["compound_idx"].values
race_all = train["race_idx"].values

num_test  = test[NUMERIC].values.astype(np.float32)
comp_test = test["compound_idx"].values
race_test = test["race_idx"].values

for fold, (tr_idx, val_idx) in enumerate(gkf.split(num_all, y, groups=groups)):
    print(f"\n── Fold {fold+1}/{N_SPLITS} ──────────────────────────")

    # Scale numeric features — fit on train fold only
    scaler = StandardScaler()
    X_tr_num = scaler.fit_transform(num_all[tr_idx])
    X_val_num = scaler.transform(num_all[val_idx])
    X_te_num  = scaler.transform(num_test)

    tr_ds  = PitDataset(X_tr_num,  comp_all[tr_idx],  race_all[tr_idx],  y[tr_idx])
    val_ds = PitDataset(X_val_num, comp_all[val_idx], race_all[val_idx], y[val_idx])
    te_ds  = PitDataset(X_te_num,  comp_test,         race_test)

    tr_loader  = DataLoader(tr_ds,  batch_size=BATCH_SIZE, shuffle=True,  num_workers=0, pin_memory=False)
    val_loader = DataLoader(val_ds, batch_size=BATCH_SIZE, shuffle=False, num_workers=0)
    te_loader  = DataLoader(te_ds,  batch_size=BATCH_SIZE, shuffle=False, num_workers=0)

    model     = PitMLP(len(NUMERIC), N_COMPOUND, N_RACE, CAT_COMPOUND_DIM, CAT_RACE_DIM, DROPOUT).to(DEVICE)
    criterion = nn.BCEWithLogitsLoss(pos_weight=POS_WEIGHT)
    optimizer = torch.optim.Adam(model.parameters(), lr=LR, weight_decay=1e-4)
    scheduler = torch.optim.lr_scheduler.OneCycleLR(
        optimizer, max_lr=LR, steps_per_epoch=len(tr_loader), epochs=EPOCHS, pct_start=0.1
    )

    best_auc, best_weights, wait = 0.0, None, 0

    for epoch in range(1, EPOCHS + 1):
        loss = train_epoch(model, tr_loader, criterion, optimizer, DEVICE)
        scheduler.step()
        val_pred = predict(model, val_loader, DEVICE)
        auc      = roc_auc_score(y[val_idx], val_pred)

        if auc > best_auc:
            best_auc     = auc
            best_weights = {k: v.cpu().clone() for k, v in model.state_dict().items()}
            wait = 0
        else:
            wait += 1
            if wait >= PATIENCE:
                print(f"  Early stop at epoch {epoch}  best_auc={best_auc:.4f}")
                break

        if epoch % 5 == 0 or epoch == 1:
            print(f"  Epoch {epoch:3d}  loss={loss:.4f}  val_auc={auc:.4f}  best={best_auc:.4f}")

    model.load_state_dict(best_weights)
    oof_proba[val_idx] = predict(model, val_loader, DEVICE)
    test_probas.append(predict(model, te_loader, DEVICE))
    fold_aucs.append(best_auc)
    print(f"  Fold {fold+1} AUC: {best_auc:.4f}")

oof_auc = roc_auc_score(y, oof_proba)
print(f"\n{'='*50}")
for i, a in enumerate(fold_aucs):
    print(f"  Fold {i+1}: {a:.4f}")
print(f"  CV  AUC : {np.mean(fold_aucs):.4f} ± {np.std(fold_aucs):.4f}")
print(f"  OOF AUC : {oof_auc:.4f}")
print(f"{'='*50}")

# Submissions
test_proba = np.mean(test_probas, axis=0)
sub[TARGET] = test_proba
sub.to_csv("experiments/mlp_submission.csv", index=False)
print(f"\nProba range: {test_proba.min():.4f} – {test_proba.max():.4f}")
print("Saved → experiments/mlp_submission.csv")

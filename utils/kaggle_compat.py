import os
from pathlib import Path

KAGGLE = os.path.exists("/kaggle/input")

if KAGGLE:
    DATA_DIR = Path("/kaggle/input/competitions/playground-series-s6e5")
    EXP_DIR  = Path("/kaggle/working/experiments")
else:
    _ROOT    = Path(__file__).resolve().parents[1]
    DATA_DIR = _ROOT / "data" / "raw"
    EXP_DIR  = _ROOT / "experiments"

EXP_DIR.mkdir(parents=True, exist_ok=True)

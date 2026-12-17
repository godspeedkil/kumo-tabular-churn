import json
from pathlib import Path

import numpy as np
from sklearn.model_selection import train_test_split

from src.telco import load_telco

SEEDS = list(range(5))
OUT = Path("results/churn/splits.json")

X, y = load_telco()
splits = {}

for seed in SEEDS:
    train_idx, test_idx = train_test_split(
        np.arange(len(y)), test_size=0.2, stratify=y, random_state=seed
    )
    splits[seed] = {
        "train": sorted(train_idx.tolist()),
        "test": sorted(test_idx.tolist()),
    }
    print(
        f"seed {seed}: train {len(train_idx)}, test {len(test_idx)}, "
        f"churn train {y.iloc[train_idx].mean():.4f}, test {y.iloc[test_idx].mean():.4f}"
    )

print(f"missing TotalCharges: {X['TotalCharges'].isna().sum()}")
OUT.write_text(json.dumps(splits))

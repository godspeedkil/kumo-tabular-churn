import json
import time
from pathlib import Path

import numpy as np
import torch
from causilo import CausiloClassifier

from src.telco import load_telco

X, y = load_telco()
train = json.loads(Path("results/churn/splits.json").read_text())["0"]["train"]
context, query = train[:4000], train[4000:]


def timed_fit(model):
    torch.cuda.synchronize()
    start = time.perf_counter()
    model.fit(X.iloc[context], y.iloc[context])
    torch.cuda.synchronize()
    return time.perf_counter() - start


other_context = X.iloc[train].sample(n=len(context), replace=True, random_state=1).index


def timed_fit_rows(model, rows):
    torch.cuda.synchronize()
    start = time.perf_counter()
    model.fit(X.loc[rows], y.loc[rows])
    torch.cuda.synchronize()
    return time.perf_counter() - start


reused = CausiloClassifier(
    n_estimators=4, device="cuda", use_kv_cache=True, random_state=0
)
first_fit_s = timed_fit(reused)
same_rows_s = timed_fit(reused)
other_rows_s = timed_fit_rows(reused, other_context)
proba_reused = reused.predict_proba(X.iloc[query])[:, 1]

fresh = CausiloClassifier(
    n_estimators=4, device="cuda", use_kv_cache=True, random_state=0
)
timed_fit_rows(fresh, other_context)
proba_fresh = fresh.predict_proba(X.iloc[query])[:, 1]

print(
    f"first fit {first_fit_s:.2f} s, same rows {same_rows_s:.2f} s, different rows {other_rows_s:.2f} s"
)
print(
    f"max probability difference, reused vs fresh: {np.abs(proba_reused - proba_fresh).max():.2e}"
)

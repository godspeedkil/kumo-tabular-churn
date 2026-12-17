import json
from pathlib import Path

from causilo import CausiloClassifier
from sklearn.metrics import roc_auc_score

from src.telco import load_telco

X, y = load_telco()
train = json.loads(Path("results/churn/splits.json").read_text())["0"]["train"]
fit_idx, check_idx = train[:1000], train[1000:1500]

clf = CausiloClassifier(random_state=0)
clf.fit(X.iloc[fit_idx], y.iloc[fit_idx])
proba = clf.predict_proba(X.iloc[check_idx])[:, 1]
print(
    f"rows fit {len(fit_idx)}, checked {len(check_idx)}, AUC {roc_auc_score(y.iloc[check_idx], proba):.3f}"
)

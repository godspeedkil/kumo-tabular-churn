import json
import time
from pathlib import Path

import lightgbm as lgb
import numpy as np
import optuna
import pandas as pd
from sklearn.metrics import log_loss, roc_auc_score
from sklearn.model_selection import StratifiedKFold, cross_val_score
from threadpoolctl import threadpool_limits

from src.telco import load_telco

RESULTS = Path("results/churn")
SPLITS = RESULTS / "splits.json"
CPU_THREADS = 8
TRIALS = 100
BUDGETS = {"lgbm-10": 10, "lgbm-100": 100}


def make_model(params, seed):
    return lgb.LGBMClassifier(
        **params,
        bagging_freq=1,
        random_state=seed,
        n_jobs=CPU_THREADS,
        verbose=-1,
    )


def sample_params(trial):
    return {
        "learning_rate": trial.suggest_float("learning_rate", 0.005, 0.2, log=True),
        "num_leaves": trial.suggest_int("num_leaves", 8, 256, log=True),
        "min_child_samples": trial.suggest_int("min_child_samples", 5, 200, log=True),
        "feature_fraction": trial.suggest_float("feature_fraction", 0.4, 1.0),
        "bagging_fraction": trial.suggest_float("bagging_fraction", 0.4, 1.0),
        "lambda_l2": trial.suggest_float("lambda_l2", 1e-8, 10.0, log=True),
        "n_estimators": trial.suggest_int("n_estimators", 100, 3000, log=True),
    }


def main():
    optuna.logging.set_verbosity(optuna.logging.WARNING)

    X, y = load_telco()
    splits = json.loads(SPLITS.read_text())

    predictions_dir = RESULTS / "preds"
    predictions_dir.mkdir(parents=True, exist_ok=True)

    result_rows = {name: [] for name in BUDGETS}
    trial_rows = []

    with threadpool_limits(limits=CPU_THREADS):
        for seed_key, split in splits.items():
            seed = int(seed_key)
            train, test = split["train"], split["test"]
            X_train, X_test = X.iloc[train], X.iloc[test]
            y_train, y_test = y.iloc[train], y.iloc[test]

            # The search only ever sees the training split.
            folds = StratifiedKFold(n_splits=5, shuffle=True, random_state=seed)

            def objective(trial):
                model = make_model(sample_params(trial), seed)
                scores = cross_val_score(
                    model, X_train, y_train, cv=folds, scoring="roc_auc"
                )
                return scores.mean()

            study = optuna.create_study(
                direction="maximize",
                sampler=optuna.samplers.TPESampler(seed=seed),
            )
            study.optimize(objective, n_trials=TRIALS)

            for trial in study.trials:
                trial_rows.append(
                    {
                        "seed": seed,
                        "trial": trial.number,
                        "cv_auc": trial.value,
                        "duration_s": trial.duration.total_seconds(),
                        **trial.params,
                    }
                )

            for name, budget in BUDGETS.items():
                # The 10-trial result is the best of the first 10 trials
                # of the same study.
                trials = study.trials[:budget]
                best = max(trials, key=lambda trial: trial.value)
                search_s = sum(trial.duration.total_seconds() for trial in trials)

                model = make_model(best.params, seed)
                start = time.perf_counter()
                model.fit(X_train, y_train)
                refit_s = time.perf_counter() - start

                start = time.perf_counter()
                proba = np.asarray(model.predict_proba(X_test))[:, 1]
                predict_s = time.perf_counter() - start

                np.save(predictions_dir / f"{name}_seed{seed}.npy", proba)

                row = {
                    "model": name,
                    "seed": seed,
                    "auc": roc_auc_score(y_test, proba),
                    "log_loss": log_loss(y_test, proba),
                    "fit_s": search_s + refit_s,
                    "predict_s": predict_s,
                    "n_train": len(train),
                    "n_test": len(test),
                    "cpu_threads": CPU_THREADS,
                    "search_s": search_s,
                    "refit_s": refit_s,
                    "best_trial": best.number,
                    "cv_auc": best.value,
                    "n_estimators": best.params["n_estimators"],
                }
                result_rows[name].append(row)
                print(row)

    for name, rows in result_rows.items():
        pd.DataFrame(rows).to_csv(RESULTS / f"accuracy_{name}.csv", index=False)
    pd.DataFrame(trial_rows).to_csv(RESULTS / "tuning_trials.csv", index=False)


if __name__ == "__main__":
    main()

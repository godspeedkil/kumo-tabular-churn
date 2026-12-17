from itertools import combinations
from pathlib import Path

import numpy as np
import pandas as pd
from scipy import stats

RESULTS = Path("results/churn")
MODELS = [
    "logistic-regression",
    "lgbm-default",
    "lgbm-10",
    "lgbm-100",
    "kumo-l",
    "causilo",
]
METRICS = ["auc", "log_loss"]
EQUIVALENCE_MARGIN = 0.01


def corrected_interval(differences, n_train, n_test):
    # Nadeau and Bengio (2003) correction for overlapping train/test splits.
    count = len(differences)
    mean = differences.mean()
    variance = differences.var(ddof=1)
    standard_error = np.sqrt((1 / count + n_test / n_train) * variance)
    half_width = stats.t.ppf(0.975, df=count - 1) * standard_error
    return mean, mean - half_width, mean + half_width


def verdict(low, high):
    if -EQUIVALENCE_MARGIN < low and high < EQUIVALENCE_MARGIN:
        return "equivalent"
    if low > 0 or high < 0:
        return "difference"
    return "no detectable difference"


def main():
    results = pd.concat(
        pd.read_csv(RESULTS / f"accuracy_{model}.csv") for model in MODELS
    )
    n_train = results["n_train"].iloc[0]
    n_test = results["n_test"].iloc[0]

    summary = (
        results.groupby("model")[METRICS + ["fit_s", "predict_s"]]
        .agg(["mean", "std"])
        .loc[MODELS]
    )
    summary.to_csv(RESULTS / "summary.csv")
    print(summary.round(4).to_string())

    rows = []
    for metric in METRICS:
        scores = results.pivot(index="seed", columns="model", values=metric)
        for first, second in combinations(MODELS, 2):
            differences = (scores[second] - scores[first]).to_numpy()
            mean, low, high = corrected_interval(differences, n_train, n_test)
            rows.append(
                {
                    "metric": metric,
                    "comparison": f"{second} minus {first}",
                    "mean_difference": mean,
                    "ci_low": low,
                    "ci_high": high,
                    "second_wins": int(
                        (differences > 0).sum()
                        if metric == "auc"
                        else (differences < 0).sum()
                    ),
                    "excludes_zero": bool(low > 0 or high < 0),
                    "verdict": verdict(low, high) if metric == "auc" else "",
                }
            )

    paired = pd.DataFrame(rows)
    paired.to_csv(RESULTS / "paired.csv", index=False)
    print(paired.round(4).to_string(index=False))


if __name__ == "__main__":
    main()

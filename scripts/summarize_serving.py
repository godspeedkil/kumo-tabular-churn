import json
from pathlib import Path

import numpy as np
import pandas as pd

SERVING = Path("results/churn/serving")


def main():
    rows = []
    for path in sorted(SERVING.glob("*_run*.json")):
        result = json.loads(path.read_text())
        batch_seconds = result.pop("batch_seconds")

        # Throughput per batch size, from the median timed call.
        for batch_rows, seconds in batch_seconds.items():
            result[f"rows_per_s_batch_{batch_rows}"] = int(batch_rows) / np.median(
                seconds
            )
        rows.append(result)

    runs = pd.DataFrame(rows)
    runs.to_csv(SERVING / "runs.csv", index=False)

    throughput = [c for c in runs.columns if c.startswith("rows_per_s_batch_")]
    memory = [c for c in runs.columns if c.startswith(("gpu_", "ram_"))]

    grouped = runs.groupby(["model", "device"], sort=False)
    summary = pd.concat(
        [
            grouped["run"].count().rename("runs"),
            grouped["single_median_ms"].median(),
            grouped["single_median_ms"].min().rename("single_median_ms_low"),
            grouped["single_median_ms"].max().rename("single_median_ms_high"),
            grouped["single_p95_ms"].median(),
            grouped["single_max_ms"].max(),
            grouped["startup_s"].median(),
            grouped[throughput].median(),
            grouped[memory].max(),
            grouped["auc"].first(),
            grouped["max_single_vs_batch_difference"].max(),
        ],
        axis=1,
    )
    summary.to_csv(SERVING / "summary.csv")

    print(summary.T.to_string(float_format=lambda value: f"{value:.4g}"))


if __name__ == "__main__":
    main()

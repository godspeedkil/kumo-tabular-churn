from pathlib import Path

import pandas as pd

SERVING = Path("results/churn/serving")

# On-demand Linux prices in US East (N. Virginia), in US dollars per hour.
PRICE_DATE = "2026-12-18"
INSTANCES = {
    "cuda": {
        "instance": "g6e.xlarge",
        "hardware": "1 NVIDIA L40S (48 GB), 4 vCPUs, 32 GiB",
        "usd_per_hour": 1.861,
    },
    "cpu": {
        "instance": "c7i.4xlarge",
        "hardware": "16 vCPUs, 32 GiB",
        "usd_per_hour": 0.714,
    },
}
MINIMUM_BILLED_SECONDS = 60


def main():
    summary = pd.read_csv(SERVING / "summary.csv")

    # Use the largest batch each configuration was measured on.
    large = summary["rows_per_s_batch_10000"]
    small = summary["rows_per_s_batch_1409"]

    cost = summary[["model", "device"]].copy()
    cost["batch_rows"] = large.notna().map({True: 10000, False: 1409})
    cost["rows_per_s"] = large.fillna(small)
    cost["seconds_per_million"] = 1_000_000 / cost["rows_per_s"]

    for key in ["instance", "hardware", "usd_per_hour"]:
        cost[key] = cost["device"].map(lambda device: INSTANCES[device][key])

    cost["usd_per_million"] = cost["seconds_per_million"] / 3600 * cost["usd_per_hour"]

    # Start the process, get the model ready, score a million customers, and stop.
    job_seconds = summary["startup_s"] + cost["seconds_per_million"]
    cost["usd_one_off_job"] = (
        job_seconds.clip(lower=MINIMUM_BILLED_SECONDS) / 3600 * cost["usd_per_hour"]
    )
    cost["price_date"] = PRICE_DATE

    cost.to_csv(SERVING / "cost.csv", index=False)

    shown = cost.drop(columns=["hardware", "price_date"])
    print(shown.to_string(index=False, float_format=lambda value: f"{value:.4g}"))


if __name__ == "__main__":
    main()

"""Plot mean ROC AUC against the median time to score one customer."""

from pathlib import Path

import matplotlib.pyplot as plt
import pandas as pd

RESULTS = Path("results/churn")

# The two tuned LightGBM models are almost on top of each other.
# The last pair in each row shifts the label by (x, y) points.
MODELS = [
    ("lgbm-default", "cpu", "LightGBM, default", (11, 0)),
    ("lgbm-10", "cpu", "LightGBM, 10 trials", (11, -2)),
    ("lgbm-100", "cpu", "LightGBM, 100 trials", (11, 2)),
    ("logistic-regression", "cpu", "Logistic regression", (11, -5)),
    ("causilo", "cuda", "Causilo 1.5", (-11, 0)),
]

KUMO_BATCHES = {
    "kumo-l-batch16": "16",
    "kumo-l-batch4": "4",
    "kumo-l": "1 (default)",
}

DEVICE_STYLES = {
    "cpu": {"label": "CPU", "color": "#10635e", "marker": "o"},
    "cuda": {"label": "GPU", "color": "#a84218", "marker": "D"},
}


def configure_axes(ax):
    ax.set_xscale("log")
    ax.set_xlim(0.94, 1000)
    ax.set_ylim(0.831, 0.8575)

    ticks_ms = [1, 3, 10, 30, 100, 300, 1000]
    ax.set_xticks(ticks_ms, [f"{ms:,}" for ms in ticks_ms])
    ax.set_yticks([0.835, 0.840, 0.845, 0.850, 0.855])
    ax.minorticks_off()
    ax.spines[:].set_visible(False)
    ax.tick_params(length=0, pad=8, colors="#46576b")
    ax.grid(color="#e4e9ef", linewidth=0.8)
    ax.set_axisbelow(True)

    ax.set_title("Mean ROC AUC", loc="left", pad=10, weight="bold", color="#182d42")
    ax.set_xlabel(
        "Median time to score one customer (ms, log scale)",
        labelpad=11,
        fontsize=11,
        color="#182d42",
    )


def plot_kumo(ax, latency_ms, mean_auc):
    # Only the default setting was evaluated on all five splits.
    # The three markers show how batching changes latency on the same model.
    times = [latency_ms.loc[model, "cuda"] for model in KUMO_BATCHES]
    style = DEVICE_STYLES["cuda"]
    color = style["color"]
    ax.hlines(mean_auc, min(times), max(times), color=color, linewidth=1.2, alpha=0.7)
    ax.scatter(
        times,
        [mean_auc] * len(times),
        s=82,
        edgecolors="white",
        linewidth=1.2,
        zorder=3,
        **style,
    )

    # The midpoint on a log axis is the geometric mean.
    center = (min(times) * max(times)) ** 0.5
    ax.annotate(
        "Kumo-L · estimators per batch",
        (center, mean_auc),
        xytext=(0, 16),
        textcoords="offset points",
        ha="center",
        weight="bold",
        fontsize=11,
        color=color,
        bbox={"facecolor": "white", "edgecolor": "none", "pad": 1},
    )
    for label, ms in zip(KUMO_BATCHES.values(), times):
        ax.annotate(
            f"{label}\n{ms:.0f} ms",
            (ms, mean_auc),
            xytext=(0, -11),
            textcoords="offset points",
            ha="center",
            va="top",
            fontsize=10,
            weight="bold",
            color=color,
            bbox={"facecolor": "white", "edgecolor": "none", "pad": 1},
        )


def main():
    # AUC is averaged over five splits. Latency was measured on seed 0.
    accuracy = pd.read_csv(RESULTS / "summary.csv", header=[0, 1], index_col=0)
    serving = pd.read_csv(RESULTS / "serving/summary.csv", index_col=["model", "device"])
    mean_auc = accuracy["auc", "mean"]
    latency_ms = serving["single_median_ms"]

    fig, ax = plt.subplots(figsize=(10, 5.3))
    fig.subplots_adjust(left=0.09, right=0.96, top=0.88, bottom=0.23)
    configure_axes(ax)

    for model, device, label, offset in MODELS:
        ms = latency_ms.loc[model, device]
        auc = mean_auc.loc[model]
        style = DEVICE_STYLES[device]

        ax.scatter(ms, auc, s=82, edgecolors="white", linewidth=1.2, **style)
        ax.annotate(
            label,
            (ms, auc),
            xytext=offset,
            textcoords="offset points",
            ha="right" if offset[0] < 0 else "left",
            va="center",
            fontsize=11,
            weight="bold",
            color=style["color"],
        )

    plot_kumo(ax, latency_ms, mean_auc.loc["kumo-l"])

    handles = [ax.scatter([], [], s=55, **style) for style in DEVICE_STYLES.values()]
    ax.legend(
        handles=handles,
        loc="lower right",
        bbox_to_anchor=(1, 1),
        ncol=2,
        frameon=False,
        handletextpad=0.2,
        columnspacing=1.1,
        labelcolor="#182d42",
    )

    fig.text(
        0.5,
        0.036,
        "All three Kumo-L points use the default model’s five-split mean AUC. "
        "Batching was tested on split 0 only.",
        ha="center",
        color="#46576b",
        fontsize=10,
    )
    fig.savefig(RESULTS / "auc_vs_latency.png", dpi=200, facecolor="white")
    plt.close(fig)


if __name__ == "__main__":
    main()

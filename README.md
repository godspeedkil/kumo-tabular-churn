# Can Kumo Tabular replace tuned LightGBM for churn prediction?

Could I skip tuning LightGBM and get the same accuracy with NVIDIA’s Kumo-L? On IBM’s Telco churn data, I got slightly better results. I’d still pick LightGBM if I had to score one customer at a time.

## TL;DR

- Kumo-L and Causilo 1.5 beat 100-trial LightGBM on all five splits. Their **average gains of 0.0044 and 0.0048 AUC** were inside the ±0.01 margin I set before the runs.
- Tuned LightGBM scored one customer in **1.3 ms**. Kumo-L took **539 ms** by default and **90 ms** with `estimator_batch_size=16`.
- I estimate **$0.07 per million predictions** for Kumo-L on GPU in batches of 10,000. That assumes the GPU stays busy.
- On TabArena-Lite, all three Kumo sizes came within **6 Elo** of NVIDIA’s published entries when I used the same splits and comparison pool.

| Model | Mean AUC | One customer (median) | Est. cost per million | Fit or tune per split |
| --- | ---: | ---: | ---: | ---: |
| Logistic regression | 0.845 | 2.4 ms | $0.0003 | 0.02 s |
| LightGBM, default | 0.833 | 1.2 ms | $0.0001 | 0.05 s |
| LightGBM, 10 trials | 0.847 | 1.3 ms | $0.0001 | 15 s |
| LightGBM, 100 trials | 0.848 | 1.3 ms | $0.0005 | 74 s |
| Kumo-L, GPU | 0.853 | 539 ms (90 ms with estimator batching) | $0.07 | 1.3 s |
| Causilo 1.5, GPU | 0.853 | 59 ms | $0.03 | 0.45 s |

[<img src="assets/icons/csv.svg" width="16" height="16" align="absmiddle" alt="">&nbsp;AUC and fit time](results/churn/summary.csv) are averages across five splits. [<img src="assets/icons/csv.svg" width="16" height="16" align="absmiddle" alt="">&nbsp;Latency](results/churn/serving/summary.csv) and [<img src="assets/icons/csv.svg" width="16" height="16" align="absmiddle" alt="">&nbsp;batch cost](results/churn/serving/cost.csv) use the first split with models already loaded. LightGBM and logistic regression ran on CPU.

## What the papers claim

[NVIDIA](https://arxiv.org/abs/2611.23001) reports that Kumo improves from Small to Medium to Large, with Large ranking first on TabArena. The paper also reports that Kumo-L predicts 36× faster than LimiX-2 with the training context cached. [Nums AI](https://arxiv.org/abs/2612.08668) found that simply reordering the columns can change Kumo’s predictions.

I recorded the reference numbers in [<img src="assets/icons/markdown.svg" width="16" height="16" align="absmiddle" alt="">&nbsp;CLAIMS.md](CLAIMS.md) and my predictions in [<img src="assets/icons/markdown.svg" width="16" height="16" align="absmiddle" alt="">&nbsp;NOTES.md](NOTES.md).

## Setup

RTX 5090 (32 GB), Intel Core Ultra 9 285K (8 threads for the churn runs), Ubuntu 24.04 under WSL2, Python 3.12.3, PyTorch 2.15 with CUDA 13.2. [<img src="assets/icons/text.svg" width="16" height="16" align="absmiddle" alt="">&nbsp;Full environment and weight revisions](env/env.txt)

<details>
<summary>Install dependencies and download the Telco data</summary>

Run this from the repo root with `uv` installed. I needed `python3.12-dev` for Triton and `--prerelease=allow` for TabArena. I installed NVIDIA’s repo in editable mode. Set the Triton flag again if you open a new shell.

```bash
sudo apt-get install python3.12-dev
git submodule update --init --recursive
uv venv --python /usr/bin/python3.12
source .venv/bin/activate
uv pip install --prerelease=allow -r env/requirements.lock.txt -e third_party/structured-data-models
export TRITON_DEFAULT_FP_FUSION=1

mkdir -p data
curl -fL https://raw.githubusercontent.com/IBM/telco-customer-churn-on-icp4d/d5371f5d83a446ad5673cbcca3b814b926491f8a/data/Telco-Customer-Churn.csv \
  -o data/Telco-Customer-Churn.csv
```

If you downloaded a ZIP, replace the submodule command with the following two commands.

```bash
git clone https://github.com/NVIDIA/structured-data-models.git third_party/structured-data-models
git -C third_party/structured-data-models checkout 1a77692d6da4bcbdf8e4abfb3aafe6144f06407e
```

The [<img src="assets/icons/python.svg" width="16" height="16" align="absmiddle" alt="">&nbsp;data loader](src/telco.py) checks the CSV’s SHA-256 before reading it.

</details>

<details>
<summary>Run the churn experiments and rebuild the chart</summary>

These commands overwrite the saved churn results. The tuning script runs one 100-trial search per split and uses the best of the first 10 trials for the smaller budget.

```bash
python -m scripts.make_splits
for model in logistic-regression lgbm-default kumo-l causilo
do
  python -m scripts.run_accuracy --model "$model"
done
python -m scripts.tune_lgbm
python -m scripts.column_order
bash scripts/run_serving.sh full

# The original serving sweep uses one Kumo estimator at a time.
for size in 4 16
do
  for run in 0 1 2
  do
    python -m scripts.serve --model kumo-l --device cuda --run "$run" \
      --estimator-batch-size "$size"
  done
done
```

To rebuild the tables and chart from the checked-in runs, skip straight to this block. It only needs NumPy, pandas, SciPy, and Matplotlib.

```bash
python -m scripts.compare_models
python -m scripts.summarize_serving
python -m scripts.cost
python -m scripts.plot_churn
```

</details>

<details>
<summary>Run TabArena-Lite separately</summary>

I used [NVIDIA’s benchmark harness](https://github.com/NVIDIA/structured-data-models/tree/1a77692d6da4bcbdf8e4abfb3aafe6144f06407e/benchmark/tabular) for one split per dataset. The [<img src="assets/icons/folder.svg" width="16" height="16" align="absmiddle" alt="">&nbsp;logs and exported results](results/claims/) cover all 51 datasets for each size. The saved command ends at `--subset`. I’ve reconstructed it below with `--subset lite`.

```bash
(
  cd third_party/structured-data-models || exit 1
  for size in small medium large
  do
    python -m benchmark.tabular.tabarena.main --model "kumo-tabular-$size" --subset lite
  done
  python -m benchmark.tabular.tabarena.evaluate
)
```

</details>

## What I could reproduce

| Claim | Verdict | What I found |
| --- | --- | --- |
| Larger Kumo models score higher | **Holds** | [<img src="assets/icons/csv.svg" width="16" height="16" align="absmiddle" alt="">&nbsp;Elo](results/claims/tabarena_leaderboard.csv) rose from 1,794.5 to 1,917.3 to 2,075.1. NVIDIA’s entries scored 1,794.7, 1,916.0, and 2,069.1. |
| Kumo-L and LimiX-2 are close | **Consistent** | My run and NVIDIA’s published Kumo-L both [<img src="assets/icons/csv.svg" width="16" height="16" align="absmiddle" alt="">&nbsp;won 41%](results/claims/winrate_matrix.csv) of the Lite comparisons. The paper reports 49% across 816 splits. |
| Column order changes Kumo’s predictions | **Holds on this split** | Across eight shuffles, [<img src="assets/icons/csv.svg" width="16" height="16" align="absmiddle" alt="">&nbsp;9 of 1,409 customers](results/churn/column_order/summary.csv) changed class at least once. All nine started within 0.003 of the 0.5 cutoff. Causilo’s probabilities stayed identical. |

I didn’t time LimiX-2 on my machine, so the 36× speedup remains untested. [<img src="assets/icons/markdown.svg" width="16" height="16" align="absmiddle" alt="">&nbsp;CLAIMS.md](CLAIMS.md) lists the paper references. [<img src="assets/icons/markdown.svg" width="16" height="16" align="absmiddle" alt="">&nbsp;DEVIATIONS.md](DEVIATIONS.md) covers the differences in splits, hardware, and fitting protocol.

## Telco churn

### Accuracy

I used the same five stratified 80/20 splits of 7,043 customers for every model. LightGBM tuning used five-fold cross-validation within each training split. For Kumo and Causilo, fitting means processing the 5,634 training rows as context. The pretrained weights stay fixed.

Kumo-L beat default LightGBM by about 0.020 AUC. Ten tuning trials closed most of that gap. Going from 10 to 100 trials added another 0.0016 AUC and took the average tuning time from 15 to 74 seconds.

![Mean ROC AUC versus median latency on a log scale. Tuned LightGBM scores one customer in 1.3 ms at 0.848 AUC. Causilo reaches 0.853 at 59 ms. Kumo-L reaches 0.853 at 539 ms by default, 169 ms with four estimators per batch, and 90 ms with 16.](results/churn/auc_vs_latency.png)

Before the churn runs, I set 0.01 AUC as the smallest difference that would change my choice. Against 100-trial LightGBM, the [<img src="assets/icons/csv.svg" width="16" height="16" align="absmiddle" alt="">&nbsp;paired 95% intervals](results/churn/paired.csv) were +0.0011 to +0.0078 for Kumo-L and +0.0007 to +0.0090 for Causilo. Both fit inside that margin. With five overlapping splits, those intervals are approximate.

Kumo-L and Causilo also had lower log loss on every split. Both averaged 0.407 against 0.413 for 100-trial LightGBM. I’d look more closely at that difference if I were using churn probabilities to set a retention budget.

### One customer at a time

With the default settings on the 5090, Kumo-L took **539 ms to score one customer**. In roughly the same time, I could score **all 1,409 test customers** in one call (490 ms). For a single customer, even the CPU was faster at 398 ms.

Kumo normally runs its 16 estimators one at a time. Setting `estimator_batch_size=4` in [<img src="assets/icons/python.svg" width="16" height="16" align="absmiddle" alt="">&nbsp;`model.fit()`](scripts/serve.py) cut latency to 169 ms. Running all 16 together brought it down to **90 ms** without waiting for another customer’s request. That’s a **6× speedup** with the same 0.8595 AUC on this split, though Kumo-L still took about 69 times as long as 100-trial LightGBM to score one customer.

I report the median of three run medians, each based on 1,000 timed calls after 50 warm-ups. The clock starts with a one-row pandas DataFrame and stops when the churn probability is back on the CPU. [<img src="assets/icons/markdown.svg" width="16" height="16" align="absmiddle" alt="">&nbsp;Full timing protocol](METHODS.md#serving-protocol)

### Batch throughput and cost

With 10,000 rows per call, Kumo-L scored **7,445 customers per second**, Causilo 18,219, and 100-trial LightGBM 428,378. Running all 16 Kumo estimators together didn’t help here. Throughput dipped to 7,078 customers per second.

At 7,445 rows per second, a million predictions take about 134 seconds. At [<img src="assets/icons/python.svg" width="16" height="16" align="absmiddle" alt="">&nbsp;$1.861 per GPU hour](scripts/cost.py), that works out to seven cents. That assumes an AWS L40S (`g6e.xlarge`) can match my 5090. I used `c7i.4xlarge` pricing for CPU runs. Both rates are from December 18, 2026. The table excludes startup and idle time. [<img src="assets/icons/csv.svg" width="16" height="16" align="absmiddle" alt="">&nbsp;The cost file](results/churn/serving/cost.csv) also includes a one-off job with startup and a 60-second billing minimum.

### GPU memory

Causilo used more GPU memory despite running four estimators to Kumo’s 16. After fitting, PyTorch had allocated 3.34 GiB for Causilo and 1.60 GiB for Kumo-L. Batch inference peaked at 9.81 and 3.01 GiB, respectively. Running all 16 Kumo estimators together raised the single-customer peak from 1.89 to 3.17 GiB.

## What didn’t match

- **GPU latency.** I guessed 50 ms for Kumo-L. The default was almost 11× slower.
- **LightGBM’s defaults.** I expected all three LightGBM variants to finish within 0.01 AUC. Default LightGBM trailed the 100-trial model by 0.015 and lost to logistic regression on every split.
- **Fit and tuning time.** Kumo-L took 1.3 seconds to fit. I’d guessed 15–30 seconds. I initially budgeted 50–150 minutes for all five 100-trial LightGBM searches, then revised that to 15 minutes. They took about six.
- **The leaderboard.** Kumo-L won 21 of 51 comparisons against LimiX-2. Four more wins would have matched the paper’s 49%. I couldn’t reconstruct the original 97-entry leaderboard, so I couldn’t retest “ranks first.” Kumo-L tied for third in the newer pool.

## What I’d deploy

| Scenario | My pick |
| --- | --- |
| One churn model, real-time scoring | **Tuned LightGBM.** I’d use 100 trials. Ten trials came within 0.002 AUC, but 100 trials had lower log loss on every split (0.413 against 0.430). Both scored a customer in 1.3 ms. |
| No ML engineer or no time to tune | **Kumo-L** if a GPU is available and latency allows it. On CPU I’d start with **logistic regression**. It beat default LightGBM on every split. |
| Nightly batch scoring | **Keep LightGBM** if it’s already running. For a new job with a GPU available, I’d try **Kumo-L** for the lower log loss without a tuning step. |
| Many small tables, one per region | **Try Kumo-L on a few regions first.** Skipping a search per region sounds useful, but each table still needs its own context. I only tested one churn table. |
| Causilo in production | **Only with a separate license.** The [public weights license](https://huggingface.co/nums-ai/causilo-1.5/blob/4ca2275bae85014a19422e8c18fcf8f24c5c14e1/LICENSE) excludes production deployment. |

## Next

I’d rerun the latency test on native Linux, try cuDF and `torch.compile` separately, and measure how long customers wait when requests arrive at the same time.

I’d also repeat the comparison on more churn datasets, especially a private one. Telco has been public for years, and I can’t rule out either foundation model having seen it during pretraining.

## AI disclosure

I used generative AI to help refine the experimental design, review code
and methodology, and check reproducibility. I ran the experiments locally and take
responsibility for the results and conclusions.
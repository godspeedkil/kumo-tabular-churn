# Notes

I will test two of NVIDIA's claims about Kumo Tabular: that benchmark performance improves with model size, and that Kumo-L ranks first on TabArena (a narrow lead the paper itself calls uncertain, superseded as of December 2026 by Causilo 1.5). I'll also check a claim Nums AI makes about it: that its predictions shift when column order changes. Then, I will show whether a team predicting customer churn would be better off serving Kumo Tabular or Causilo 1.5 vs LightGBM at three tuning levels (default, 10 trials, 100 trials), measured on these axes: accuracy, fitting and tuning time, prediction latency, and cost per million predictions, on GPU and CPU.

Who this is for: an ML or product team deciding whether a tabular foundation model can replace their tuned GBDT pipeline without hurting accuracy or blowing up serving costs.

## Predictions

Written 2026-12-15, revised 2026-12-16 after review feedback; before any runs.

### 1. Kumo size scaling on TabArena-Lite

| Model | Predicted | Paper |
|---|---|---|
| Kumo-S | ~1800, rank below M | ~1800 (est. from Fig. 5); rank 5 (Table 4) |
| Kumo-M | ~1900, rank below L | ~1900 (est. from Fig. 5); rank 3 (Table 4) |
| Kumo-L | ~1960, inside [1862, 2124] | 1962 [1862, 2124] (Table 4); rank 1 |

Reasoning: same official code and weights, so results should be close to the paper. Fewer splits in Lite mean wider uncertainty, but not necessarily a shift in either direction. S→M gain should be larger than M→L as returns diminish and the models approach the data's irreducible error. Intervals on Lite will be wider than the paper's. I expect the S < M < L order to hold, but L's lead over LimiX-2 to remain within uncertainty, as the paper itself reports (49% head-to-head win rate). Elo is relative to the comparison pool: if my evaluation includes entries added after TabArena v0.1.9.8 (such as Causilo 1.5), Kumo's Elo and rank will shift even if its own results match the paper's. The Causilo report's pool, for example, puts Kumo-L at 1970 rather than 1962 (Causilo report, Fig. 6).

Assumption to check: whether Lite is representative of the full TabArena benchmark. Whether the TabArena evaluation can be pinned to the v0.1.9.8 comparison pool used in the paper.

### 2. Column-order sensitivity on Telco (original order, a repeat, and 8 shuffles)

Metric: share of test customers whose predicted class changes in at least one of the 8 shuffles, relative to the original order (the definition used by the Causilo report, sec. 3). A second run in the original order measures run-to-run variation, so flips from nondeterminism are not counted as order effects. Also reported: the relative error range of 1 − AUC across orders (a single value, since there is one split), and the mean and maximum absolute change in churn probability per customer across the shuffles.

| Model | Predicted customers with a flip | Predicted probability change | Anchor |
|---|---|---|---|
| Kumo-L | ~0.1–0.5% (~1–7 of ~1,400 test customers) | Rough guess, no anchor: mean < 0.01; max a few hundredths | 0.30% of predictions flipped in at least one reordering across TabArena (Causilo report, sec. 3, Fig. 5) |
| Causilo 1.5 | 0 on CPU; rare flip possible on GPU | 0 on CPU; floating-point noise on GPU | 0% (same source) |

Reasoning: Kumo shuffles columns per estimator with a fixed seed, so changing the input order changes what each estimator sees. Telco has quite a few borderline customers near p = 0.5. Probabilities can shift without any class flipping, which matters if the scores are used to rank customers by churn risk.

Assumption to check: whether most flips occur among customers with probabilities near 0.5.

### 3. Churn accuracy on Telco (5 seeds, stratified 80/20)

| Model | Predicted ROC AUC | Anchor |
|---|---|---|
| Default LightGBM | 0.82–0.85 | 0.831–0.841, all 4 models incl. LightGBM (arXiv:2608.26151) |
| LightGBM, 10 trials | 0.83–0.85 | same band (arXiv:2608.26151) |
| Tuned LightGBM (100 trials) | 0.83–0.85 | same band (arXiv:2608.26151) |
| Kumo-L | 0.83–0.85 | none on Telco |
| Causilo 1.5 | 0.83–0.85 | none on Telco |

Reasoning: published results put several models within a ~0.01 AUC band (0.831–0.841), and logistic regression is among the best of them, suggesting the signal is fairly simple and headroom is limited in that setup. That doesn't establish a ceiling, but it gives me a reasonable range to test against. Default LightGBM may overfit slightly on ~5,600 rows. I expect most of the tuning gain, if there is any, to come from the first few trials. On a saturated dataset I expect default, 10-trial and 100-trial LightGBM to sit within about 0.01 of each other, so tuning effort may buy little here. Foundation models may edge LightGBM, but within seed-to-seed spread. Kumo and Causilo indistinguishable. Any gain more likely in log loss than AUC. Against this: Kumo section 6.1 reports tuned and ensembled trees rank more than 300 Elo below every Kumo size on TabArena. If that carries over to Telco, Kumo should beat LightGBM by more than seed spread. This might not transfer since Elo reflects head-to-head wins, not the size of the performance gap, Telco shows limited headroom in published results, and TabArena's gap is an average over 51 datasets, not just one.

Comparison: each model is compared with each LightGBM variant using per-split AUC differences on the same test customers (see Statistical comparison).

Assumption to check: the paired AUC differences between models are small relative to their variation across splits.

### 4. Latency, one customer (batch of 1), predict only

Scope: Kumo-L and Causilo 1.5 on GPU and CPU; LightGBM on CPU only, since LightGBM's GPU support speeds up training on large data, not single-row prediction. Default and 10-trial LightGBM are measured too, since their tree counts differ from the 100-trial model.

| Model / device | Predicted | Reasoning | Assumption to check |
|---|---|---|---|
| Kumo-L, GPU (5090, fp16) | ~50 ms | Total time dominated by overhead: ~10,000 GPU kernel launches (~30 layers x ~20 ops x 16 estimators) at ~5 µs each, plus a few ms of Python preprocessing | Launch count and per-launch cost; whether the 16 estimators run in parallel or one after another; whether WSL2 adds measurable per-launch overhead |
| Kumo-L, CPU (fp32) | ~100–400 ms | Per row and estimator: ICL transformer layers ≈ 2 × 204M params ≈ 0.41 billion ops (95.3% of 213.67M, Kumo Table 1); attention to the ~5,600 cached context rows ≈ 2 × 2 × 5,600 × 1,024 width × 24 layers ≈ 0.55 billion ops; table encoder ≈ 2 × 10M params × 19 cells ≈ 0.38 billion ops. Total ≈ 1.3 billion ops × 16 estimators ≈ 21 billion ops ≈ 210 ms at ~100 billion ops/s. Range covers effective CPU throughput of ~50–200 billion ops/s | Effective CPU throughput and thread count; whether the encoder's per-cell work matches its parameter count; whether the 16 estimators run one after another |
| Causilo 1.5, GPU (fp16) | ~15–50 ms (rough guess) | Uses 4 estimators by default for classification vs Kumo-L's 16 (Causilo report, sec. 4.2), but architecture, batching and memory behavior may matter more than estimator count | Launch count; whether Causilo supports a cached context for prediction; whether WSL2 adds measurable per-launch overhead |
| Causilo 1.5, CPU (fp32) | ~20–300 ms (rough guess) | Baseline: 2 ops x 275M params x 4 estimators ≈ 2.2 billion ops ≈ 22 ms at ~100 billion ops/s; upper end if its per-cell encoder computation dominates (it encodes each cell individually across 8 blocks) | Same as Kumo |
| Tuned LightGBM, CPU | ~1 ms | ~1,000 trees x ~8 levels = ~8,000 comparisons (microseconds); the rest is Python/pandas overhead | Number of trees after tuning; overhead per call |
| Default / 10-trial LightGBM, CPU | ~1 ms | Default uses 100 trees, so even less tree work; Python/pandas overhead dominates | Overhead per call |

Kumo-L on GPU ≈ 0.3 s per 1,000 rows (estimated from Fig. 1), prediction only with cached context, fit excluded (Kumo section 6, Protocol).

### 5. Verdict: what should a churn team deploy?

| Scenario | Predicted pick | Why |
|---|---|---|
| One churn model, scored in real time | Tuned LightGBM | About the same AUC as Kumo/Causilo (#3), but ~1 ms vs ~50–300 ms per customer (#4). Also runs on any CPU. |
| No ML engineer or no time to tune | Default LightGBM | Both need no tuning, and #3 expects similar accuracy, so the cheaper model wins by default. Kumo-L would need to beat default LightGBM by more than seed spread to change this. |
| Nightly batch scoring | Kumo-L or LightGBM, tie | Individual prediction latency isn't much of a concern, and ~0.3 s per 1,000 rows is already fast enough. |
| Many small tables (e.g. one model per region) | Hypothesis: Kumo-L | Not tested here. Kumo-L avoids per-table tuning, and TabArena found foundation models strongest on small datasets, where defaults may struggle more. But it still processes each table's context, and default LightGBM also needs no tuning. |
| Any production use of Causilo | Not without a license | Weights are non-commercial only (Causilo report, section 7). |

Reasoning: if accuracy is about the same, I'd go with whichever model is cheaper and easier to run. The foundation models only make sense without tuning if they beat default LightGBM, not just tuned LightGBM.

Assumption to check: whether accuracy really ties (#3). If Kumo or Causilo beats LightGBM by more than the seed-to-seed spread, I'd favor them for batch scoring instead.

### 6. Model fitting and tuning time

| Model | Predicted compute time | Reasoning |
|---|---:|---|
| Default LightGBM | ~1–3 s per seed; ~5–15 s for 5 seeds | One fit, no search. |
| LightGBM, 10 trials | ~1–3 min per seed; ~5–15 min for 5 seeds | 10 trials × 5-fold CV = 50 fits per seed, 250 in total. |
| Tuned LightGBM (100 trials) | ~10–30 min per seed; ~50–150 min for 5 seeds | 100 Optuna trials × 5-fold CV = 500 fits per seed, 2,500 in total, at ~1–3 s per fit on ~5,600 rows. Tuned independently per seed so each split gets its own hyperparameter search, using only that split's training data. |
| Kumo-L | ~15–30 s per seed; ~1.5–2.5 min for 5 seeds | One fit over ~5,600 context rows. ~15 s by scaling the Causilo report's measurement of Kumo-L (2.63 s per 1,000 rows, fit + predict, Fig. 7); extra allowance for preprocessing and overhead. |
| Causilo 1.5 (default, 4 estimators) | ~6–15 s per seed; ~0.5–1.5 min for 5 seeds | ~6 s by scaling the Causilo report's figure for its 4-estimator configuration (1.12 s per 1,000 rows, fit + predict, Fig. 7 text); the 8-estimator figure is 1.76 s. |

Not counted: engineer time to write and maintain the tuning pipeline. This likely favors the foundation models, particularly for teams without an existing ML workflow.

Assumptions to check: LightGBM seconds per fit; whether the Causilo report's timings (RTX PRO 6000, KV caching off) carry over to my hardware.

### 7. Cost per million predictions (batched)

Scope: same models and devices as #4.

| Model / device | Predicted compute cost | Reasoning |
|---|---|---|
| Kumo-L, GPU | Cents to tens of cents | ~0.3 s per 1,000 rows implies ~5 min of GPU time per million rows. |
| Kumo-L, CPU | Higher than GPU | Lower throughput likely outweighs the lower hourly CPU price. |
| Causilo 1.5, GPU | Similar order of magnitude to Kumo-L (rough guess) | No prediction-only anchor: the Causilo report's timings (1.12 s per 1,000 rows for 4 estimators, 1.76 s for 8) are fit + predict, so they can't be used to estimate inference cost. |
| Causilo 1.5, CPU | Higher than its GPU cost | Same reasoning as Kumo-L. |
| LightGBM (all three), CPU | Fraction of a cent | Expected to score one million rows in seconds. |

Assumptions to check: actual batch throughput on my hardware; hourly instance prices.

## Measurement plan

- CPU runs use a fixed, recorded thread count and core type. The Core Ultra 9 285K mixes 8 performance and 16 efficiency cores (24 threads), so unpinned runs can vary depending on which cores they land on. Under WSL2, physical core placement is managed by Windows and cannot be pinned; variation is reported across 3 repeats.
- Same data splits and preprocessing for every model.
- Fitting and tuning time is compute only. Weight download and installation are recorded separately; downloads are a one-time cost if cached.
- Cost per million comes from measured prediction throughput with the context already processed (cached where the model supports it), never from fit + predict timings or parameter-count estimates: (measured prediction seconds per million rows / 3,600) × hourly instance price, using dated on-demand cloud prices for named instance types, with the hardware reported next to each result.
- Main cost comparison assumes a continuously running service with weights loaded; model loading and idle time are excluded and startup is reported separately.
- Note minimum billing durations or instance charges that make real cloud costs higher than compute-only estimates.

### Data

- Dataset: IBM Telco Customer Churn, `data/Telco-Customer-Churn.csv` from [github.com/IBM/telco-customer-churn-on-icp4d](https://github.com/IBM/telco-customer-churn-on-icp4d), commit `d5371f5d83a446ad5673cbcca3b814b926491f8a`.
- SHA-256: `16320c9c1ec72448db59aa0a26a0b95401046bef5d02fd3aeb906448e3055e91`
- 7,043 rows, 21 columns; 1,869 churned (26.54%).
- `customerID` is dropped (an identifier rather than a meaningful predictive feature). `Churn` Yes/No becomes 1/0.
- `TotalCharges` is blank for 11 rows, all with `tenure = 0`; these become missing values and are left missing. LightGBM, Kumo and Causilo all handle missing values natively.
- Text columns become pandas categoricals for LightGBM and are passed as categorical to Kumo and Causilo, which encode them themselves.

### LightGBM tuning

- Optuna, TPE sampler with a fixed seed per data split; objective: mean ROC AUC over 5 stratified CV folds of the training split.
- Search space: learning_rate 0.005–0.2 (log), num_leaves 8–256 (log), min_child_samples 5–200 (log), feature_fraction 0.4–1.0, bagging_fraction 0.4–1.0, lambda_l2 1e-8–10 (log), n_estimators 100–3,000 (log). num_leaves, min_child_samples and n_estimators are integers. bagging_freq is fixed at 1 so that bagging_fraction takes effect (LightGBM disables bagging when bagging_freq is 0).
- No early stopping; n_estimators is tuned as a hyperparameter instead.
- 100 trials per split. The 10-trial result is the best of the first 10 trials of the same study; Optuna's TPE sampler runs its first 10 trials as random search by default.
- Default LightGBM uses the library defaults with no search.

### Model configurations

- Kumo-L: 16 estimators, FP16 on GPU (the paper's TabArena setting, sec. 6 Protocol).
- Causilo 1.5: 4 estimators, the default for classification according to the Causilo report (sec. 4.2), except in the column-order test (#2), which uses 8 to match the report's protocol (sec. 3). The report also times 1, 2 and 8 estimators; only the 4-estimator figures are used as anchors here.

### Timing boundaries

- Fit time excludes test prediction for every model. For LightGBM it covers the search (if any) plus the final refit on the full training split. For Kumo and Causilo it covers processing the training split as context so the model is ready to predict; the pretrained weights are not updated, so this is not training in the conventional sense.
- Prediction time is measured separately, on the test split and in the latency benchmark.
- Published fit + predict timings (Causilo report, Fig. 7) are used only as rough anchors for #6, labeled as such, and slightly overstate context-processing time alone.

### Statistical comparison

- For each model: ROC AUC on each of the five test splits, plus mean and standard deviation.
- For each model against each LightGBM variant: the AUC difference on each split (same test customers), the mean paired difference, and an approximate 95% confidence interval using the corrected resampled t-test (Nadeau and Bengio, 2003), which accounts for the five splits overlapping rather than being independent. With only five splits, this is an exploratory uncertainty estimate, not a definitive significance test; an interval excluding zero is not treated as conclusive evidence that one model is better.
- The same paired comparison is reported for log loss.

### Splits and leakage

- Seeds 0–4 each produce one stratified 80/20 train/test split. All models use the same five splits; split indices are saved to `results/` so anyone can reuse them.
- LightGBM tuning uses stratified 5-fold CV inside the training split only, then refits on the full training split with the best parameters.
- Every fitted preprocessing step (encodings, scaling) is learned from the training split only. Kumo and Causilo fit their own encodings on the context rows, which are the training split.
- The test split is used once per seed, for the final scores. No tuning, feature or model decision looks at it.
- The column-order test (#2) reuses seed 0's split.

## Surprises

- Size scaling did not show diminishing returns on TabArena-Lite: M→L (+158 Elo) was a larger step than S→M (+123), against prediction #1.

## Lessons

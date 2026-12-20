# Methods

The experimental protocol. See [NOTES.md](NOTES.md) for predictions and discussion, and the README for results.

## Hardware and serving measurements

- CPU runs use a fixed, recorded thread count. The Core Ultra 9 285K mixes 8 performance and 16 efficiency cores (24 threads), so unpinned runs can vary depending on which cores they land on. Under WSL2, physical core placement is managed by Windows and cannot be pinned; variation is reported across 3 repeats.
- All models use the same data splits and initial data cleaning, with model-specific preprocessing.
- Fitting and tuning time is compute only. Weight download and installation are recorded separately; downloads are a one-time cost if cached.
- Cost per million comes from measured prediction throughput with the context already processed (cached where the model supports it), never from fit + predict timings or parameter-count estimates: (measured prediction seconds per million rows / 3,600) × hourly instance price, using dated on-demand cloud prices for named instance types, with the hardware reported next to each result.
- Main cost comparison assumes a continuously running service with weights loaded; model loading and idle time are excluded and startup is reported separately.
- Prices: AWS on-demand Linux instances in US East (N. Virginia), checked 2026-12-18. GPU runs use g6e.xlarge pricing ($1.861/h; one L40S with 48 GB, 4 vCPUs, 32 GiB RAM). CPU runs use c7i.4xlarge pricing ($0.714/h; 16 vCPUs, 32 GiB RAM), chosen because its 8 physical cores match the 8 threads used in the benchmark. I use the throughput from the largest batch measured for each configuration. I report two cost estimates: one for an already-running service, counting only prediction time, and one for a standalone job, including measured startup time and AWS's 60-second billing minimum. Neither accounts for instance boot, weight downloads, idle time, or redundancy.
- Peak GPU memory (PyTorch's maximum allocated, which counts only the benchmark process) and peak process RAM are recorded for each configuration in the serving runs. GPU memory already in use by other programs is read from nvidia-smi before and after each run, and was about 1.1 GiB during the serving runs.

## Data

- Dataset: IBM Telco Customer Churn, `data/Telco-Customer-Churn.csv` from [github.com/IBM/telco-customer-churn-on-icp4d](https://github.com/IBM/telco-customer-churn-on-icp4d), commit `d5371f5d83a446ad5673cbcca3b814b926491f8a`.
- SHA-256: `16320c9c1ec72448db59aa0a26a0b95401046bef5d02fd3aeb906448e3055e91`
- 7,043 rows, 21 columns; 1,869 churned (26.54%).
- `customerID` is dropped (an identifier rather than a meaningful predictive feature). `Churn` Yes/No becomes 1/0.
- `TotalCharges` is blank for 11 rows, all with `tenure = 0`; these become missing values and are left missing. LightGBM, Kumo and Causilo all handle missing values natively.
- Text columns become pandas categoricals for LightGBM and are passed as categorical to Kumo and Causilo, which encode them themselves.

## LightGBM tuning

- Optuna, TPE sampler with a fixed seed per data split; objective: mean ROC AUC over 5 stratified CV folds of the training split.
- Search space: learning_rate 0.005–0.2 (log), num_leaves 8–256 (log), min_child_samples 5–200 (log), feature_fraction 0.4–1.0, bagging_fraction 0.4–1.0, lambda_l2 1e-8–10 (log), n_estimators 100–3,000 (log). num_leaves, min_child_samples and n_estimators are integers. bagging_freq is fixed at 1 so that bagging_fraction takes effect (LightGBM disables bagging when bagging_freq is 0).
- No early stopping; n_estimators is tuned as a hyperparameter instead.
- 100 trials per split. The 10-trial result is the best of the first 10 trials of the same study; Optuna's TPE sampler runs its first 10 trials as random search by default.
- Default LightGBM uses the library defaults with no search.

## Model configurations

- Kumo-L: 16 estimators, FP16 on GPU (the paper's TabArena setting, sec. 6 Protocol). Weights load before timing; type inference and table conversion are timed.
- Causilo 1.5: 4 estimators, KV cache on, CUDA (mixed precision per its docs), the default for classification according to the Causilo report (sec. 4.2), except in the column-order test (#2), which uses 8 to match the report's protocol (sec. 3). The same estimator object is warmed up and then refit for timing, so weight loading is excluded as for Kumo. The report also times 1, 2 and 8 estimators; the fitting-time prediction uses the 4-estimator figure.
- Logistic regression: scikit-learn defaults (L2, lbfgs, max_iter 1000), with median imputation and standard scaling for numeric columns and one-hot encoding for categorical columns, all fitted on the training split.
- Logistic regression, default LightGBM, Kumo-L and Causilo each get one untimed warm-up fit and predict on resampled training rows, with the same input shapes as the timed run.
- CPU threads fixed at 8 for LightGBM and PyTorch.
- Checked with scripts/check_causilo_reuse.py on seed 0 training rows: first fit 4.85 s, refit on the same rows 0.34 s, refit on different resampled rows of the same shape 0.37 s; no weight reload on refit, no reuse of context across fits, and predictions identical to a freshly loaded model.

## Timing boundaries

- Fit time excludes test prediction for every model. For LightGBM it covers the search (if any) plus the final refit on the full training split. For Kumo and Causilo it covers processing the training split as context so the model is ready to predict; the pretrained weights are not updated, so this is not training in the conventional sense.
- Prediction time is measured separately, on the test split and in the latency benchmark.
- Published fit + predict timings (Causilo report, Fig. 7) are used only as rough estimates for the fitting-time prediction in NOTES.md, labeled as such, and slightly overstate context-processing time alone.

## Statistical comparison

- For each model: ROC AUC on each of the five test splits, plus mean and standard deviation.
- For every pair of models: the AUC difference on each split (same test customers), the mean paired difference, and an approximate 95% confidence interval using the corrected resampled t-test (Nadeau and Bengio, 2003), which accounts for the five splits overlapping rather than being independent. With only five splits, this is an exploratory uncertainty estimate, not a definitive significance test; an interval excluding zero is not treated as conclusive evidence that one model is better.
- The same paired comparison is reported for log loss.
- Practical equivalence margin, set before any churn run: ±0.01 AUC, chosen because it matches the full spread of the four published models on Telco (0.831–0.841, arXiv:2608.26151), so a smaller difference is below what separates published methods on this dataset. Two models are called equivalent only if the 95% interval of their paired AUC difference lies entirely within ±0.01; otherwise the result is reported as "no detectable difference" or as a difference, never as equal performance.

## Splits and leakage

- Seeds 0–4 each produce one stratified 80/20 train/test split. All models use the same five splits; split indices are saved to `results/` so anyone can reuse them.
- LightGBM tuning uses stratified 5-fold CV inside the training split only, then refits on the full training split with the best parameters.
- Every fitted preprocessing step (encodings, scaling) is learned from the training split only. Kumo and Causilo fit their own encodings on the context rows, which are the training split.
- The test split is held out from fitting and hyperparameter tuning and used for final evaluation. The column-order and serving experiments reuse the seed 0 split.

## TabArena reproduction

Use the official code and weights on TabArena-Lite. The original v0.1.9.8 comparison pool could not be reliably reconstructed, so the evaluation uses the models available in the installed TabArena version. Absolute Elo and leaderboard ranks are therefore not directly comparable with the paper's.

## Column-order experiment

Primary metric: share of test customers whose predicted class changes in at least one of the 8 shuffles, relative to the original order (the definition used by the Causilo report, sec. 3). Three runs in the original order measure run-to-run variation; a customer's flip counts as a column-order effect only if it exceeds the variation seen across those three runs. Also reported: the relative error range of 1 − AUC across orders (a single value, since there is one split), and the mean and maximum absolute change in churn probability per customer across the shuffles.

## Serving protocol

Scope: Kumo-L and Causilo 1.5 on GPU and CPU. Logistic regression and LightGBM (default, 10-trial, and 100-trial) on CPU only, since LightGBM's GPU support speeds up training on large data, not single-row prediction. The three LightGBM variants are measured separately because their tree counts differ.

- All serving runs use the seed 0 split. Each model is fitted once on the training split, and stays in memory for every call. The tuned LightGBM models are refit from the best parameters saved in `tuning_trials.csv`.
- One call is one customer: a one-row DataFrame goes in, and one churn probability comes out. The timer covers everything in between, including table conversion and the copy from GPU to CPU.
- Single-row latency: 50 untimed warm-up calls, then 1,000 timed calls, each on a different test customer. Reported as median and 95th percentile.
- Each configuration runs in 3 separate processes. I report the median across the 3 runs, and the range.
- Batch throughput, used for the cost estimate: the test split (1,409 rows) and 10,000 test customers sampled with replacement. Each gets one untimed warm-up call and 5 timed calls. On CPU, Kumo-L and Causilo are measured on the 1,409-row batch only, with 2 timed calls, to keep the run to one night.
- CPU runs use 8 threads, and the GPU is hidden from the process. Kumo-L and Causilo run in FP32 on CPU.
- Startup time (loading the weights and processing the training split) is recorded separately, and is not part of latency.
- Every run recomputes the test AUC and compares its single-row predictions with its batch predictions, to confirm the served model is the one from the accuracy runs.
- Follow-up, added 2026-12-18 after the first serving results: Kumo-L on GPU with `estimator_batch_size` set to 4 and to 16, the setting NVIDIA's acceleration guide suggests for small tables. By default, the 16 estimators run one at a time. Everything else is unchanged. These runs were made in a separate session later the same day, with about 1.5 GiB of GPU memory in use by other programs, against 1.1 GiB during the main serving runs.

## Limitations

- Pretraining contamination: neither foundation model can be guaranteed never to have seen TabArena datasets or Telco, which has been public for years.
- One churn dataset: conclusions apply to this workload, not to churn prediction in general.
- TabArena-Lite: fewer splits can change rankings between close models, not only widen intervals.
- Cost per million predictions assumes a fully utilized, continuously running service; idle capacity, redundancy and operations are not included.
- Column-order results on Telco cannot establish column-order robustness in general.
- Cost estimates combine throughput measured on an RTX 5090 under WSL2 with on-demand prices for a named cloud GPU; the two differ in hardware and software stack, so the costs are projections, not measurements.

## Appendix: how the timing predictions were estimated

These are pre-run estimates, not measured performance or validated architectural explanations.

### Single-row latency

- **Kumo-L, GPU (5090, fp16):** Total time dominated by overhead: ~10,000 GPU kernel launches (~30 layers x ~20 ops x 16 estimators) at ~5 µs each, plus a few ms of Python preprocessing. Check: Launch count and per-launch cost; whether the 16 estimators run in parallel or one after another; whether WSL2 adds measurable per-launch overhead.
- **Kumo-L, CPU (fp32):** Per row and estimator: ICL transformer layers ≈ 2 × 204M params ≈ 0.41 billion ops (95.3% of 213.67M, Kumo Table 1); attention to the ~5,600 cached context rows ≈ 2 × 2 × 5,600 × 1,024 width × 24 layers ≈ 0.55 billion ops; table encoder ≈ 2 × 10M params × 19 cells ≈ 0.38 billion ops. Total ≈ 1.3 billion ops × 16 estimators ≈ 21 billion ops ≈ 210 ms at ~100 billion ops/s. Range covers effective CPU throughput of ~50–200 billion ops/s. Check: Effective CPU throughput and thread count; whether the encoder's per-cell work matches its parameter count; whether the 16 estimators run one after another.
- **Causilo 1.5, GPU (fp16):** Uses 4 estimators by default for classification vs Kumo-L's 16 (Causilo report, sec. 4.2), but architecture, batching and memory behavior may matter more than estimator count. Check: Launch count; whether Causilo supports a cached context for prediction; whether WSL2 adds measurable per-launch overhead.
- **Causilo 1.5, CPU (fp32):** Baseline: 2 ops x 275M params x 4 estimators ≈ 2.2 billion ops ≈ 22 ms at ~100 billion ops/s; upper end if its per-cell encoder computation dominates (it encodes each cell individually across 8 blocks). Check: Same as Kumo.
- **Tuned LightGBM, CPU:** ~1,000 trees x ~8 levels = ~8,000 comparisons (microseconds); the rest is Python/pandas overhead. Check: Number of trees after tuning; overhead per call.
- **Default / 10-trial LightGBM, CPU:** Default uses 100 trees, so even less tree work; Python/pandas overhead dominates. Check: Overhead per call.

Kumo-L on GPU ≈ 0.3 s per 1,000 rows (estimated from Fig. 1), prediction only with cached context, fit excluded (Kumo section 6, Protocol).

### Fitting and tuning time

- **Default LightGBM:** One fit, no search.
- **LightGBM, 10 trials:** 10 trials × 5-fold CV = 50 fits per seed, 250 in total.
- **Tuned LightGBM (100 trials):** 100 Optuna trials × 5-fold CV = 500 fits per seed, 2,500 in total, at ~1–3 s per fit on ~5,600 rows. Tuned independently per seed so each split gets its own hyperparameter search, using only that split's training data.
- **Kumo-L:** One fit over ~5,600 context rows. ~15 s by scaling the Causilo report's measurement of Kumo-L (2.63 s per 1,000 rows, fit + predict, Fig. 7); extra allowance for preprocessing and overhead.
- **Causilo 1.5 (default, 4 estimators):** ~6 s by scaling the Causilo report's figure for its 4-estimator configuration (1.12 s per 1,000 rows, fit + predict, Fig. 7 text); the 8-estimator figure is 1.76 s.

The published timings use an RTX PRO 6000 with KV caching off. Check whether they transfer to my hardware and measure LightGBM seconds per fit. The 4-estimator Causilo figure is used for the main comparison.

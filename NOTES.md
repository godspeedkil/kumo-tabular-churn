# Notes

Can Kumo replace a tuned LightGBM model? I want to check whether larger Kumo models perform better on TabArena, whether Kumo-L's original first-place result holds up, and whether changing column order changes its predictions, as Nums AI reported. NVIDIA's lead was uncertain even in the original paper; Causilo 1.5 has since overtaken it (December 2026).

Then I'll compare Kumo-L and Causilo 1.5 with default LightGBM, LightGBM tuned for 10 and 100 trials, and logistic regression. I'll measure accuracy, fitting and tuning time, prediction latency, and cost per million predictions on CPU and GPU.

**Who this is for:** ML and product teams deciding whether a tabular foundation model can replace a tuned GBDT pipeline without hurting accuracy or blowing up serving costs.

The experimental details are in [METHODS.md](METHODS.md).

## Predictions

Written 2026-12-15, revised 2026-12-16 after review feedback, before any runs. Reworded for readability on 2026-12-17, after the TabArena runs; no predicted value, range or anchor changed.

### 1. Does bigger mean better?

| Model | Predicted | Paper |
|---|---|---|
| Kumo-S | ~1800, rank below M | ~1800 (est. from Fig. 5); rank 5 (Table 4) |
| Kumo-M | ~1900, rank below L | ~1900 (est. from Fig. 5); rank 3 (Table 4) |
| Kumo-L | ~1960, inside [1862, 2124] | 1962 [1862, 2124] (Table 4); rank 1 |

I'm using the official code and weights, so I expect S < M < L. I also expect the gain from Small to Medium to be larger than from Medium to Large as the models approach irreducible error.

I expect wider uncertainty on Lite, but no particular direction of change. I doubt I'll separate Kumo-L from LimiX-2: the paper reports a 49% head-to-head win rate for Kumo. Elo also depends on the comparison pool; the Causilo report puts Kumo-L at 1970 rather than 1962 (Fig. 6). I'll check whether Lite is representative and whether the original v0.1.9.8 pool can be recovered.

### 2. Does column order matter?

| Model | Predicted customers with a flip | Predicted probability change | Basis for prediction |
|---|---|---|---|
| Kumo-L | ~0.1–0.5% (~1–7 of ~1,400 test customers) | Rough guess, no anchor: mean < 0.01; max a few hundredths | 0.30% of predictions flipped in at least one reordering across TabArena (Causilo report, sec. 3, Fig. 5) |
| Causilo 1.5 | 0 on CPU; rare flip possible on GPU | 0 on CPU; floating-point noise on GPU | 0% (same source) |

Kumo shuffles columns for each estimator with a fixed seed, so changing the input order changes what each estimator sees. I expect most flips to occur near p = 0.5. Even without a class flip, a probability change can matter if a team ranks customers by churn risk.

### 3. Can Kumo beat LightGBM on churn?

| Model | Predicted ROC AUC | Basis for prediction |
|---|---|---|
| Logistic regression | 0.83–0.85 | Among the best of 4 models at 0.831–0.841 (arXiv:2608.26151) |
| Default LightGBM | 0.82–0.85 | 0.831–0.841, all 4 models incl. LightGBM (arXiv:2608.26151) |
| LightGBM, 10 trials | 0.83–0.85 | same band (arXiv:2608.26151) |
| Tuned LightGBM (100 trials) | 0.83–0.85 | same band (arXiv:2608.26151) |
| Kumo-L | 0.83–0.85 | none on Telco |
| Causilo 1.5 | 0.83–0.85 | none on Telco |

I don't expect a clear winner. Published Telco results put four models within 0.01 AUC, with logistic regression among the best. That's not a ceiling, but it makes me skeptical that a larger model will buy much here.

Default LightGBM may overfit on roughly 5,600 rows. I expect most tuning gains, if any, to come from the first few trials, and all three LightGBM variants to finish within about 0.01 AUC of each other. Kumo and Causilo may edge LightGBM, but I expect the differences to be small relative to variation across splits. Any advantage is more likely to show up in log loss than AUC.

The strongest counterargument is Kumo's paper (sec. 6.1): tuned and ensembled trees trail every Kumo size by more than 300 Elo. But that's across 51 datasets, and Elo doesn't tell us the size of the accuracy gap on Telco.

### 4. How fast can I score one customer?

| Model | Predicted latency |
|---|---:|
| Kumo-L, GPU FP16 | ~50 ms |
| Kumo-L, CPU FP32 | ~100–400 ms |
| Causilo 1.5, GPU FP16 | ~15–50 ms |
| Causilo 1.5, CPU FP32 | ~20–300 ms |
| LightGBM, all three variants, CPU | ~1 ms |

I expect GPU launch overhead to dominate single-row Kumo predictions. On CPU, the amount of computation per estimator is the bigger concern. Causilo uses fewer estimators, but its architecture could offset that advantage. LightGBM should spend more time in Python and pandas than traversing trees. These are rough estimates; the calculations and assumptions are in Methods.

### 5. What would I deploy?

| Scenario | Predicted pick | Why |
|---|---|---|
| One churn model, scored in real time | Tuned LightGBM | About the same AUC as Kumo/Causilo (#3), but ~1 ms vs ~50–300 ms per customer (#4). Also runs on any CPU. |
| No ML engineer or no time to tune | Default LightGBM | Both need no tuning, and #3 expects similar accuracy, so the cheaper model wins by default. Kumo-L would need to beat default LightGBM by more than seed spread to change this. |
| Nightly batch scoring | Kumo-L or LightGBM, tie | Individual prediction latency isn't much of a concern, and ~0.3 s per 1,000 rows is already fast enough. |
| Many small tables (e.g. one model per region) | Hypothesis: Kumo-L | Not tested here. Kumo-L avoids per-table tuning, and TabArena found foundation models strongest on small datasets, where defaults may struggle more. But it still processes each table's context, and default LightGBM also needs no tuning. |
| Any production use of Causilo | Not without a license | Weights are non-commercial only (Causilo report, section 7). |

If accuracy is similar, I'd pick the cheaper and easier model. Skipping tuning is attractive, but default LightGBM also needs no tuning. If a foundation model beats LightGBM by more than the variation across splits, I'd reconsider it for batch scoring.

### 6. How much time does skipping tuning save?

| Model | Per seed | Five seeds |
|---|---:|---:|
| Default LightGBM | ~1–3 s | ~5–15 s |
| LightGBM, 10 trials | ~1–3 min | ~5–15 min |
| LightGBM, 100 trials | ~10–30 min | ~50–150 min |
| Kumo-L | ~15–30 s | ~1.5–2.5 min |
| Causilo 1.5, 4 estimators | ~6–15 s | ~0.5–1.5 min |

Revised 2026-12-17, after measuring default LightGBM at 0.05 s per fit and before the tuning run: I now expect the 100-trial search to take about 15 minutes for all five seeds (range 5–30), not 50–150.

I expect the foundation models to save time against tuned LightGBM, not against its defaults. This excludes engineering time to build and maintain the tuning pipeline, which may favor foundation models for teams without an existing ML workflow. The estimates use published combined fit and predict timings, not measured fit times on my hardware (see Methods).

### 7. What does a million predictions cost?

| Model / device | Predicted compute cost | Reasoning |
|---|---|---|
| Kumo-L, GPU | Cents to tens of cents | ~0.3 s per 1,000 rows implies ~5 min of GPU time per million rows. |
| Kumo-L, CPU | Higher than GPU | Lower throughput likely outweighs the lower hourly CPU price. |
| Causilo 1.5, GPU | Similar order of magnitude to Kumo-L (rough guess) | No prediction-only anchor: the Causilo report's timings (1.12 s per 1,000 rows for 4 estimators, 1.76 s for 8) are fit + predict, so they can't be used to estimate inference cost. |
| Causilo 1.5, CPU | Higher than its GPU cost | Same reasoning as Kumo-L. |
| LightGBM (all three), CPU | Fraction of a cent | Expected to score one million rows in seconds. |

At the paper's estimated 0.3 s per 1,000 rows, Kumo-L would need about five minutes of GPU time. I expect CPU throughput to be too low to offset cheaper CPU instance prices for either foundation model. Causilo's estimate is especially uncertain because I don't have a prediction-only timing. I'll use measured throughput and dated instance prices for the actual projections.

## What surprised me

**Scaling.** The jump from Medium to Large was bigger than I expected: +158 Elo versus +123 from Small to Medium. But Large is also much bigger. Small, Medium and Large have 27.46M, 61.49M and 213.67M parameters, respectively. Per doubling of parameters, S→M gained about 106 Elo and M→L about 88. I was wrong about the absolute gains, but the gains relative to model size still diminish. Whether that's also true of compute or latency is a separate question.

**LightGBM.** The problem was LightGBM's defaults, not LightGBM itself. I expected all three variants to land within 0.01 AUC of each other. Instead, default LightGBM trailed the tuned versions by about 0.015, and even logistic regression beat it on all five splits. Just ten tuning trials recovered almost all of the gap.

**Foundation model accuracy.** Kumo and Causilo beat 100-trial LightGBM on every split, but only by 0.004–0.005 AUC. The advantage was consistent, though smaller than the 0.01 difference I decided would matter before running the experiments. Against default LightGBM, the gap was about 0.02. My prediction that default LightGBM would be good enough for a team with no time to tune didn't hold up, at least on accuracy.

**Fitting time.** I badly overestimated fitting and tuning time. Kumo-L took 1.3 seconds instead of the predicted 15–30 seconds. The 100-trial LightGBM search across all five seeds took about six minutes, compared with my original estimate of 50–150 minutes and revised estimate of 15 minutes. Tuning LightGBM was nowhere near as expensive as I initially expected.

**Kumo's flips were borderline, and Causilo didn't budge.** Kumo-L flipped 9 of 1,409 predictions (0.64%), slightly above my predicted 1–7. All nine were within 0.003 of the classification threshold, so the practical effect was small.

Causilo didn't move at all, not even by floating-point noise on GPU. It sorts columns by their content before the model sees them. I expected something clever in the architecture, but it turned out to be a preprocessing step.

Three runs in the original order gave identical probabilities for both models, so I didn't observe any run-to-run noise.

**Kumo-L on a 5090 was slower for one customer than Kumo-L on CPU.** A single customer took 539 ms on GPU and 398 ms on CPU. I predicted about 50 ms on GPU. Scoring one customer took about as long as scoring 1,409 at once (0.49 s), so almost all of a single call is fixed overhead.

**The GPU advantage showed up in batches.** On a 10,000-row batch, Kumo-L scored 7,445 customers per second on GPU. On CPU it managed 47 per second, measured on the smaller 1,409-row batch.

**LightGBM settled the real-time question.** It took 1.3 ms per customer, compared with 59 ms for Causilo and 539 ms for Kumo-L, both on GPU. Given how close their AUC scores were, it's hard to justify that extra latency for real-time churn scoring.

**Causilo needed more GPU memory than Kumo-L.** After fitting, PyTorch had allocated 3.34 GiB for Causilo versus 1.60 GiB for Kumo-L. During batch inference, memory peaked at 9.81 GiB and 3.01 GiB, respectively. I wasn't expecting that given Causilo uses four estimators and Kumo uses sixteen.

**One setting cut Kumo-L's single-customer time from 539 ms to 90 ms.** By default, Kumo runs its 16 estimators one at a time. Running all 16 together (`estimator_batch_size=16`) made a single customer 6 times faster, and running 4 at a time got to 169 ms. Accuracy didn't change. The cost was GPU memory: the single-row peak went from 1.89 GiB to 3.17 GiB. It didn't help large batches, where 10,000 rows took about the same time either way.


## Lessons

This was my first time reproducing a paper end to end. Most of my experience as an MLE has been working on proprietary models and infrastructure at large companies. A few things about doing this independently stood out to me.

**Reproducing a result and reproducing a claim are two different things.** I got within 6 Elo of NVIDIA's published entries on the same TabArena-Lite splits, but I still can't tell you whether Kumo-L deserved first place on the original leaderboard. The comparison pool changed, and I couldn't recover the original one. Going into this, I underestimated how much of a benchmark result depends on things outside the model and its weights.

**A fair comparison takes some familiarity with each model.** Had I stopped at default LightGBM, I would have overstated Kumo's accuracy advantage by roughly 4×. Had I stopped at default Kumo, I would have overstated its single-customer latency relative to what I could achieve with one setting by 6×. Both would have been legitimate measurements. Neither would have been a particularly useful comparison for someone deciding what to deploy.

**There's a lot of shared context you take for granted at work.** In an internal experiment, I can point someone to a training job, a dataset, or an existing evaluation pipeline. Here I had to think about what someone cloning the repo six months from now would need to independently check my results. That's why I kept the split indices, individual predictions, tuning trials, raw latency measurements, and environment details. I'd like someone to be able to disagree with my analysis without having to rerun the entire experiment.

**I'd decide what counts as a successful reproduction earlier next time.** I recorded the paper's reference values upfront, but I could have been more explicit about how far my setup could deviate from the original before a comparison stopped being meaningful. I did a better job of this with the churn experiment, where I defined the 0.01 AUC margin before running anything.
# Claims

**Paper:** NVIDIA Kumo Tabular (arXiv:2611.23001)
**Cross-check:** Causilo 1.5 report (arXiv:2612.08668)

Paper reference values recorded 2026-12-15, before running any experiments.

| # | Claim | Source | Dataset / split | Metric | Paper reference | Mine | Gap | Verdict |
|---|---|---|---|---|---|---|---|---|
| 1 | Benchmark performance improves with model size (S < M < L) | Kumo Table 4, Fig. 5 | Paper: TabArena v0.1.9.8 (51 datasets, 816 splits). Mine: TabArena-Lite | Elo; leaderboard rank | Ranks S 5th, M 3rd, L 1st; L 1962. S ~1800, M ~1900 (estimated from Fig. 5). Causilo report Fig. 6 (separate Elo pool): 1798 / 1906 / 1970 | | | |
| 2 | Kumo-L ranks first on TabArena (v0.1.9.8, accessed 19 Oct 2026) | Kumo Table 3, Table 4; sec. 6, Uncertainty; sec. 6.1 | Paper: TabArena v0.1.9.8 (51 datasets, 816 splits, 97 entries). Mine: TabArena-Lite, same splits as the published LimiX-2 results | Head-to-head win rate vs LimiX-2; Elo [95% CI] reported but not comparable (different pool) | L 1962 [1862, 2124] vs LimiX-2 1952 [1866, 2082]; 49% head-to-head win rate; first among 97 single-model entries; the paper states the intervals overlap | | | |
| 3 | Kumo predictions are sensitive to column order (Nums AI claim) | Causilo report, sec. 3, Fig. 5 | Paper: 816 TabArena splits, original order plus a repeat, 8 random permutations and up to 4 single-column moves, Kumo-L at 16 estimators. Mine: Telco, seed 0 split, original order plus a repeat and 8 random permutations | Share of test customers whose class flips in at least one reordering; relative error range of 1 − AUC across orders | 0.30% of classification predictions flipped (7,675 of 2,572,316); median relative error range 0.69% across splits | | | |
| 4 (optional) | Kumo-L predicts ~36× faster than LimiX-2 | Kumo abstract; sec. 6.1 | TabArena, both timed on NVIDIA RTX PRO 6000 | Median prediction time per 1,000 rows, cached context, fit excluded | 36× (stated); L ~0.3 s vs LimiX-2 ~10 s (estimated from Fig. 1) | | | |

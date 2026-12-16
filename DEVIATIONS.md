# Deviations

| Date | What changed | Official setup | Mine | Why | Likely effect |
|---|---|---|---|---|---|
| 2026-12-16 | Benchmark subset (claims 1, 2) | Full TabArena v0.1.9.8: 51 datasets, 816 splits (Kumo Table 3) | TabArena-Lite: 51 datasets, one split each | Compute budget on one GPU | Wider Elo intervals; no expected shift in direction |
| 2026-12-16 | Timing hardware (claim 4, latency) | NVIDIA RTX PRO 6000 (Kumo sec. 6.1) | NVIDIA RTX 5090 | Hardware available | Absolute timings not directly comparable; same Blackwell generation |
| 2026-12-16 | Column-order protocol (claim 3) | 816 TabArena splits; 8 random permutations plus up to 4 single-column moves (Causilo report, sec. 3) | Telco, seed 0 split; 8 random permutations, no single-column moves | Scope: one real-world dataset | Flip rate measured on ~1,400 customers, so the estimate is much noisier than the paper's |
| 2026-12-16 | Operating system | Native Linux (benchmark default) | WSL2 on Windows, Linux 6.18 kernel (env/env.txt) | Machine available | GPU calls go through a Windows translation layer; may add per-operation overhead, mainly affecting small-batch latency. Accuracy unaffected |
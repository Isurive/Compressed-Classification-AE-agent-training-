> **Transcription note (coordinator `claude-orient-20261122-a`, 2026-12-01):** the reviewer returned this re-check note as text; saved verbatim in a separate file so that the submitted `report.md` keeps its recorded hash. The verdict itself is recorded in the ledger (BENCH-001, accept).

**BENCH-001 revision 1: accept** (reviewer-20261130-m, 2026-12-01).

I read the revised report.md in full (sha256 d112cacb…, which matches the ledger). The evidence files are unchanged: bench.json 72f262cd…, bench_log.txt b81948b2…, task.json 234a1e9d… and src/bench_backbones.py aa436224…. No measured number changed.

**Blocking items, all fixed:**
- **B1:** the run conditions now give the evidence (last phase-B result 00:10:03Z, bench.json 00:11:15Z, no other run folder written in that window). They say the utilization check was not saved, and "0% utilization" has been removed.
- **B2:** all three backbones are now on one basis, and I checked the rounding:

  | | ResNet-18 (estimate) | ResNet-34 | ResNet-50 |
  | --- | --- | --- | --- |
  | Training runs | 1.38 h → 1.4 | 1.54 h → 1.5 | 3.47 h → 3.5 |
  | With feature extraction | 1.57 h → 1.6 | 1.71 h → 1.7 | 3.65 h → 3.6 |

  The ResNet-18 figure is labeled an estimate.
- **B3:** the feature cache is now compared with the 0.62 GB level-80 training set for both widths: 98 MiB is about 1/6 of it and 391 MiB about 2/3. The cache is labeled as derived, not part of the stored dataset.

**Optional points, applied correctly:**
- **O-5:** fp32 tensors with default TF32 convolutions, cudnn.benchmark off.
- **O-6:** the 1.3× extraction growth is stated at source only (pool 1.288×, test 1.287×), with the L080/L090 ratios attributed to load.
- **O-7:** the ResNet-18 medians pool FAIR-001's two phases from another day, and the benchmark was one run.

No remaining points.

> **Transcription note (coordinator `claude-orient-20261122-a`, 2026-12-01):** the reviewer's tool environment did not allow it to write this file, so it returned the text and the coordinator saved it verbatim below, as for earlier reviews. The reviewer wrote the check files in this folder itself and is asked to verify this copy before submitting.

# REVIEW-026: independent review of R34-001, R34-001S and BENCH-001; cross-review of REVIEW-025

Reviewer: reviewer-20261130-m. Date: 2026-11-30 (UTC 2026-12-01).
- Everything outside this folder was only read. Checks ran on the CPU; there was no training.
- `src/run_backbone.py` and `src/bench_backbones.py` were not run.

## Verdicts
| Task | Verdict |
| --- | --- |
| R34-001S | **accept** (event 332) |
| R34-001 | **accept** (event 333) |
| BENCH-001 | **revise** (event 334). Three blocking items, all wording only; no re-run needed |
| REVIEW-025 | **accept** (event 335) |

## 1. R34-001S and R34-001

### 1.1 Timing (UTC)
Sources: file modification times, and ledger events from `harness.py show`.

| Event | Time |
| --- | --- |
| `run_backbone.py` last written (never modified afterwards; sha256 e9e788c2… matches the ledger) | 22:22:50 |
| R34-001 `task.json` written / ledger add and claim | 22:23:21 / 22:23:22 |
| ResNet-18 sanity runs | 22:23:32–22:24:44 |
| `resnet34-b627a593.pth` arrives in the hub cache | 22:25:05 |
| `analyze_val.py` / `analyze.py` written | 22:25:22 / 22:26:13 |
| First ResNet-34 output of any kind (`pool_source.pt`) | 22:27:25 |
| S5 result | 22:37:51 |
| Last phase-A `done.json` (no `val/` file is newer than the lock) | 23:42:48 |
| R34-001S add, claim and copies | 23:43:14 |
| `analyze.py` copy | 23:43:27.5 |
| R34-001S submit | 23:43:27 |
| `settings_test.json` | 23:43:36 |
| First phase-B file (`.training.lock`) | 23:43:40 |
| Last phase-B result | 00:10:03 |

- **The refused first submit cannot be confirmed from the ledger.** The harness raises "Artifact is outside assigned write scopes" before it writes any event (harness.py lines 228–229).
  - The file times are consistent with the report's account: the other four copies are at 23:43:14, the `analyze.py` copy at 23:43:27.5, and no phase-B file existed before 23:43:36. Harmless.
- **Nit:** `run_backbone.py` was written 32 s before the claim.
  - This is harmless: no ResNet-34 result existed yet, and the file was never edited afterwards, so every phase ran the submitted hash.
  - It also means REVIEW-025's request not to edit the file during R34-001 was respected.

### 1.2 Hashes
- The five R34-001S copies are byte-identical to the R34-001 files, and both match their ledger records.
- All 19 R34-001 artifacts and all 5 BENCH-001 artifacts match their ledger hashes.
- `harness.py check` reports ok.

### 1.3 `run_backbone.py` against the reviewed `run_r50.py` (full diff read)
The only changes are the stated generalizations:
- An `EXPERIMENTS` table with a `configure()` step. The published top-1 now comes from the weights' metadata; the S3 tolerance is still 0.001.
- `FrozenFeatures(build)`, and an `extract()` copied line for line from `run_grid.extract` with an optional transform swap. For R34-001 `own_transform` is False, so the extraction uses ImageView's resize 256 / crop 224, which is also ResNet-34 V1's transform.
- `dict_cfg`. The sparse `_k` tag applies only to the sparse arm. The heads come from `X.heads` = (linear, dense).
- `val_active_per_image` is added to the dense history.
- sanity18 stores four fewer informational fields, and its tensor check is stricter (the key sets must match).
- `train_run`, both patches, `train_linear`, `head_fn`, `test_run`, the S2 check and `check_phase0` are otherwise unchanged.

**So the R34 code paths are equivalent to `run_r50.py`'s.** The sparse arm exists only for R50V2-001 and was not exercised; S6 is not implemented yet.

**User `src/` is unchanged:** `git diff HEAD -- src` is empty, and the only untracked files are `run_backbone.py`, `bench_backbones.py` and another agent's `run_r101.py`.

### 1.4 Phase 0 (measured)
- **S1, re-checked with my own code** (`check_sanity18.py`): both ResNet-18 runs equal FAIR-001 in
  - split digest, best epoch, val top-1 and val CE;
  - the 20-epoch (epoch, top-1, CE) history;
  - the linear head tensors, and the stripped dense tensors (center, encoder.*, fc.*; k 2048; epoch 13), all `torch.equal`.
- **S2:** 6 of 6 rows exact, with CE difference 0 (`sanity18.json`).
- **S3:** 73.284% against 73.314% published (−0.030 pp).
- **S4:** the key digests equal ResNet-18's, and the split digests for seeds 42–51 equal FAIR-001's.
- **Feature scale:** 0.934 (ResNet-34), 0.857 (ResNet-18), 0.211 (ResNet-50, from `R50-001/reference.json`). Correct.

### 1.5 Analysis scripts
I diffed them against R50-001's reviewed `analyze_val.py` and `analyze.py`. The only changes are:
- paths, labels and M = 2048;
- the `OTHERS` comparison: FAIR-001 linear lr3e-4_wd1e-3 and dense w10; R50-001 linear lr1e-4_wd1e-3 and dense lr3e-5_w30, as pre-registered;
- the S1 reading branches, which implement task.json's rule.

The statistics, the reading function, Holm and the checks are unchanged.

### 1.6 Independent recomputation
My own code (`recompute.py`) uses numpy plus mpmath for the exact t distribution (t(0.975, 6) = 2.4469) and imports nothing from the task.

**Phase A**
- 108 runs, all with 20-epoch histories, one split digest per seed.
- No test field in any val `done.json`, and `results.csv` contains only `r34-001-test` rows.

| Head | c* | Mean val top-1 | CE | Median best epoch | Runner-up |
| --- | --- | --- | --- | --- | --- |
| Linear | lr3e-4_wd1e-3 | 66.087% | 1.50158 | 16.5 | lr1e-4_wd1e-2, 65.76% |
| Dense | lr1e-4_w10 | 66.673% | 1.41070 | 15.5 | lr1e-4_w30, 66.55% |

Both selections are interior with no flags, and both equal the lock.

**Phase B**

| Quantity | Mean (pp) | 95% CI | Positive | Holm p | Reading |
| --- | --- | --- | --- | --- | --- |
| P1 linear L080 | +0.637 | [+0.404, +0.871] | 7/7 | 0.00095 | holds |
| P2 linear L090 | +1.421 | [+1.281, +1.561] | 7/7 | < 0.0001 | shown not to hold |
| P3 dense L080 | +0.776 | [+0.499, +1.053] | 7/7 | 0.00095 | holds on average, not shown |
| P4 dense L090 | +1.471 | [+1.190, +1.753] | 7/7 | 0.00004 | shown not to hold |

- **Headline:** "holds on average, not shown". At 0.5 pp, both heads "do not hold on average".
- **S1 dense − linear:** +0.537 [+0.298, +0.776], 7/7, p 0.002. Per level +0.60 / +0.46 / +0.55. Detected, above 0.5 pp but below 1.0 pp, so "described as measured".
- **Also matched:** the means, top-5 at source (78.56 / 79.00), the median selected epochs (15 / 16; 6 and 3 runs at ≥ 19) and the GPU minutes (22.2 / 43.0 / 9.0 / 16.9).

**Exploratory, checked against FAIR-001 and R50-001 `results.csv`:** all match.
- R34 − R18: +4.93 / +4.78 / +4.96 (linear) and +5.10 / +5.09 / +5.53 (dense).
- R34 − R50: −4.21 / −4.12 / −4.43 and −4.29 / −4.52 / −4.43.
- All eight cost-difference CIs.
- Retention at L080.
- The gap to the untouched classifier (−6.32 / −5.72; R50's −4.29 / −3.61).

**CPU re-scoring** (`rescore.py`, own head code): four phase-B `best.pt` files (linear source s45, linear L080 s49, dense L080 s48, dense L090 s51).
- 7/7 rows have top-1 and top-5 exactly equal to `results.csv`.
- CE is within 2e-7.

### 1.7 Readings and caveats
- The readings follow the pre-declared order, and Holm stays out of them.
- The disclosures are adequate:
  - capacity: 3.10 M against 0.51 M parameters, which I re-derived as 3,100,136; with k = M, nothing about sparsity;
  - ResNet-34 was added late;
  - the grids were copied from R50-001;
  - the test set has been reused;
  - checkpoints are stripped.

**Optional points for R34-001 (not blocking):**
- **O-1.** "About 1.6 h of GPU": the 152 runs sum to 1.54 h, and the task took 1.71 h with feature extraction. Say which.
- **O-2.** The two linear runners-up at lr 1e-4 (−0.33 and −0.41 pp) have median best epoch 20, so a longer budget might have favoured them. The budget flag is pre-declared for c* only, so this changes nothing; one sentence would help a reader.
- **O-3.** "About −4.3 pp under ResNet-50": the range is −4.12 to −4.52, so "−4.1 to −4.5 pp" is more exact.
- **O-4.** Mention the 32 s pre-claim write of `run_backbone.py`.

## 2. BENCH-001

### 2.1 What traces
- `evidence/bench.json` is byte-identical to `runs/BENCH-001/bench.json`.
- **Metadata:** every value matches torchvision 0.26.0 (`check_meta.py`, no download).

  | | R18 | R34 | R50 V1 | R50 V2 | R101 | R152 |
  | --- | --- | --- | --- | --- | --- | --- |
  | GFLOPs | 1.814 | 3.664 | 4.089 | 4.089 | 7.801 | 11.514 |
  | Weight file (MB) | 44.661 | 83.275 | 97.781 | 97.79 | 170.511 | 230.434 |
  | Top-1 (%) | 69.758 | 73.314 | 76.13 | 80.858 | 77.374 | 78.312 |

  Parameters without fc equal `num_params` minus (width × 1000 + 1000).
- **GPU measurements:**
  - throughput 2656 / 1510 / 843 / 461 / 317 img/s, and peak memory 901 / 940 / 1438 / 1511 / 1570 MiB;
  - ratios to ResNet-18 of 1.76 / 3.15 / 5.76 / 8.38;
  - ResNet-50 against ResNet-34: 1.116× the FLOPs and 1.79× slower.
- **Head medians, re-derived from the `done.json` files:** FAIR-001 linear 19.5 s (93 runs) and dense 46.9 s (45 runs); ResNet-34 25.2 / 48.2 s; ResNet-50 27.4 / 138.8 s.
- **Sizes and accuracies:**
  - feature sizes 97.7 / 390.6 MiB;
  - the re-measured top-1s (69.758 / 73.284 / 76.144) trace to the reference files;
  - "0.6 GB" traces to GRID-001 `analysis.md` (q20 train45k, 615,578,103 B).
- The ResNet-50 vs ResNet-34 speed explanation is labeled as an inference.
- **The method is sound:**
  - 10 warm-up batches, `synchronize` per timed batch, the median of 40;
  - the peak-memory counter is reset after warm-up;
  - `no_grad`, eval mode.
- **Run conditions:**
  - phase B's last result was at 00:10:03, `runs/BENCH-001` was created at 00:10:22, and `bench.json` at 00:11:15;
  - no other file under `runs/` or `ai360_runs` was written between 00:09 and 00:12.

### 2.2 Blocking points (revise)
**B1. The idle GPU is asserted, not logged.**
- The acceptance criterion requires it "(logged)". `bench_log.txt` holds only the script's output, and no artifact records the "0% utilization" claim.
- **Fix:** add the saved nvidia-smi record, or reword to: "No other project job was running: R34-001's last phase-B result was at 00:10:03Z and `bench.json` at 00:11:15Z, and no other run folder on this machine was written in that window. Utilization was checked by hand but not saved." Drop "0% utilization" unless the record is added.

**B2. The experiment totals mix bases, and the ResNet-18 figure is wrong as stated.**

| | 152 training runs | Including feature extraction |
| --- | --- | --- |
| ResNet-18 (estimate: 75 × 19.5 s + 75 × 46.9 s) | 1.38 h | 1.57 h (+659 s) |
| ResNet-34 (measured) | 1.54 h | 1.71 h (+628 s) |
| ResNet-50 (measured) | 3.47 h | 3.65 h (+656 s) |

- The report's 1.4 h excludes extraction although the sentence says "plus extraction".
- Its 1.6 h covers the training runs only, while its 3.6 h includes extraction.
- **Fix:** use one basis for all three, e.g. "1.4 / 1.5 / 3.5 h for the 152 training runs; 1.6 / 1.7 / 3.6 h including the roughly 11 min of extraction (ResNet-18 estimated from median run times, not run as one experiment)".

**B3. "Small next to the images" holds only for 512-d features.**
- 2048-d pool features take 391 MiB (410 MB) per level, about two-thirds of the 616 MB level-80 training set.
- **Fix:** "512-d pool features take 98 MiB per level, about 1/6 of the 0.62 GB level-80 training set; 2048-d features take 391 MiB, about 2/3 of it. Cached features are a derived training-time cache, not part of the stored dataset."

### 2.3 Optional points for BENCH-001
- **O-5.** "fp32" is not quite accurate. In torch 2.11 on this Ampere GPU, cuDNN convolutions default to TF32: `cudnn.allow_tf32` is True and `cudnn.conv.fp32_precision` is "tf32" (checked here). Say "fp32 tensors, default TF32 convolutions; cudnn.benchmark off". The project's own extraction used the same defaults, so the comparison stays consistent.
- **O-6.** The "1.3×" extraction growth holds at source (pool 1.29×, test 1.29×), but it is 1.12× at L080 and 0.78× at L090. Say "at source".
- **O-7.** The ResNet-18 medians pool FAIR-001's phases A and B (dense: 43.7 s in validation, 52.0 s in test), measured on another day. The benchmark itself ran once with no repeat, on a laptop whose clocks can vary.

## 3. Cross-review of REVIEW-025 (accept)
- **V2 metadata confirmed:** acc@1 80.858; `resnet50-11ad3fa6.pth`; 97.79 MB; resize 232 / crop 224; antialias True. V1 and ResNet-18 V1 use resize 256.
- **ImageView transform confirmed:**
  - `self.transform` is an instance attribute set in `__init__`.
  - `__getitem__` applies `self.transform(model_image(image, self.level))`, i.e. after the JPEG round trip, so stored bytes are unaffected.
  - Only `run_backbone.extract` replaces it.
  - `run_grid.cache_for` builds a `TensorDataset` from the cached features, so training never builds an ImageView.
- **B2 confirmed:**
  - `cmd_sanity18` trains only linear and dense (k = M = 2048), and `check_phase0` requires only S1–S4.
  - The LOSSK-001 references exist: the seed-45 source row is top-1 0.499, top-5 0.7428, CE 2.26968.
  - The file was not edited during R34-001.
- **REASON-004 revision 1 (48bee358…, equal to the ledger) contains the fixes:**
  - line 40: the Holm rule for family H;
  - lines 46–52: the detected-negative wording;
  - items 5–6: S6 with its gate and stop rule, and the transform assertion.

  The parameter counts and the 27-config grid are also correct.

**Optional points for REVIEW-025 (not blocking):**
- **O-8.** `rereview.md` is not a ledger artifact, so its hash is not fixed; the record of the re-review is REASON-004 event 322. That accept came 22 s after the resubmission. I re-checked the fixes myself, so this is a process note only.
- **O-9.** The "sparse runs 10–15% slower" estimate compares two different tasks. Within FAIR-001, sparse runs (median 44.6 s) took about as long as dense validation runs (median 43.7 s), so the 7–7.5 h estimate is, if anything, conservative.
- **O-10.** The re-review's three nits are still in `plan.md`: line 83 says "225 + 4", line 52 says "positive → described", and line 86 has the E2 wording. They should be fixed in R50V2-001's task.json.

## 4. Next steps
- **BENCH-001 owner:** fix B1–B3 (O-5 to O-7 optional) and resubmit for a re-check.
- **Coordinator:** R34-001 and R34-001S can be integrated. Quote GPU time on one basis (the B2 table).
- **R50V2-001 engineer:** implement S6 and the transform assertion in `run_backbone.py` now that R34-001 has finished, and record the new hash.

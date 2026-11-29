# LOSSK-001: re-tuning the sparse head's reconstruction-loss weight and k at the tuned learning rate

Agent: `claude-orient-20261122-a` (engineer). Date: 2026-11-27 (local; ledger times are UTC 2026-11-28).
Design pre-registered in [task.json](task.json) before any run. User approval: "Yes, run it" (2026-11-27).

Labels follow AGENTS.md: **measured result**, **inference**, **unresolved**. pp = percentage points.

## 1. Answer in brief

- **Phase A (validation only, 72 runs; measured).**
  - The best setting in the grid is reconstruction weight **w = 3, k = 512**: +0.78 pp over the old setting (w 1, k 512), 95% CI [+0.57, +0.99], better in 6/6 cells.
  - The pre-declared switch rule and the ImageNetV2 re-test trigger (at least 0.50 pp) were both met.
  - Flag: **w edge**. w = 3 is the largest weight tried, and accuracy rises steadily with w, so the best weight may lie above 3 (**unresolved**).
- **Phase B (ImageNetV2, seeds 45–51, 21 new runs; confirmatory; measured).**

  | Test | Mean | 95% CI | Seeds positive | Holm p | 1.0 pp tolerance | 0.5 pp tolerance |
  | --- | --- | --- | --- | --- | --- | --- |
  | K1: re-tuned sparse − old sparse (w 1, k 512) | **+0.58** | [+0.35, +0.82] | 7/7 | 0.0018 | detected, not meaningful | meaningful |
  | K2: re-tuned sparse − linear | **+0.60** | [+0.30, +0.89] | 7/7 | 0.0025 | detected, not meaningful | meaningful |

- **Pre-declared readings.**
  - K1: "re-tuning w/k improves the sparse head on ImageNetV2". The improvement is detected and smaller than on validation (0.58 against 0.78), as selection optimism predicts.
  - K2: at the **1.0 pp working tolerance**, the gap is not meaningful, so the head conclusion "sparse ≈ linear within tolerance" **stands**. At **0.5 pp** it is meaningful: "the re-tuned sparse head beats linear". The tolerance is not finalized (a team decision), so both readings are reported.
- **What changed (inference).** The 2026-11-26 conclusion said that at tuned learning rates the sparse M2048 head shows no detected difference from linear. With w and k also re-tuned, a small but consistent advantage of about 0.6 pp appears. That is about the same as the 4096-atom head's +0.6 pp; the two do not differ (−0.05 pp, exploratory).
  - **Tuning budgets are unequal.** The sparse head has now had a learning-rate search plus a 12-setting w/k search. Linear had a learning-rate search, but its weight decay (1e-4) was chosen at lr 1e-3. The dense head's reconstruction weight was never re-tuned.
  - The 0.6 pp advantage is therefore **an upper bound on what sparsity itself contributes**, not an estimate of it (section 5).
- **Compression cost** (exploratory): no detected difference from the old sparse head or from linear at L080 or L090. The compression-tolerance conclusion ("no head reduces the accuracy drop") is unchanged.

## 2. Design (as pre-registered)

- **Head.**
  - Sparse dictionary head with M = 2048 available atoms and k active atoms per image.
  - Xavier classifier init and He encoder init.
  - Adam with a constant lr of 1e-4, batch 128, 20 epochs, reseeded every epoch.
  - Loss = w × feature MSE + CE, with dependency and coherence weights 0.
  - best.pt is the epoch with the best validation top-1, then lower CE.
  - Inputs are the cached GRID-001 frozen ResNet-18 features. The reconstruction target is the backbone feature of the same decoded, compressed image, so no original-image information enters training.
- **Phase A grid.**
  - w ∈ {0.1, 0.3, 1, 3} × k ∈ {256, 512, 1024} = 12 settings.
  - Each setting runs on seeds 42–44 × levels source and L090: the LR-001/LR-002 validation cells, from the 5k validation split of the 50k pool.
  - 72 runs in total, with no test evaluation.
- **Rules.**
  - The baseline b is w1_k512.
  - c* is the setting with the highest mean validation top-1.
  - Adopt c* if its gain over b is at least 0.30 pp and positive in at least 5 of 6 cells.
  - Re-test on ImageNetV2 only if c* is adopted and its gain is at least 0.50 pp.
  - Flags (w edge, k edge, budget binds) are reported but do not change the selection.
- **Phase B.**
  - The adopted setting was trained on seeds 45–51 × source/L080/L090 (21 runs).
  - Each run is scored once on ImageNetV2 at source (primary) and at its training level (exploratory).
  - It is compared, paired by seed, with RETEST-001's existing runs on the same seeds, levels and splits.
  - Confirmatory family: K1 and K2, pooled over levels, n = 7, df 6, Holm over the 2 tests.
- **Code.**
  - New wrapper [src/run_losskcheck.py](../../../src/run_losskcheck.py). The user's `src/` files are unchanged; `git status src/` shows only the new file.
  - Analysis scripts: [analyze_val.py](analyze_val.py) for phase A and [analyze.py](analyze.py) for phase B. Both use the standard library only.

## 3. Phase A results (validation; measured)

Full output: [analysis_val.md](analysis_val.md) / [analysis_val.json](analysis_val.json).

Mean validation top-1 (%), 6 cells:

| w \ k | 256 | 512 | 1024 | mean over k |
| --- | --- | --- | --- | --- |
| 0.1 | 58.21 | 59.20 | 59.78 | 59.06 |
| 0.3 | 59.11 | 59.92 | 60.08 | 59.70 |
| 1 (old) | 59.94 | **60.65** (old setting) | 60.63 | 60.41 |
| 3 | 60.45 | **61.43** (adopted) | 61.36 | 61.08 |
| mean over w | 59.43 | 60.30 | 60.46 | |

- **Reconstruction weight (descriptive).**
  - Accuracy rises with w at every k: 59.06 → 59.70 → 60.41 → 61.08 averaged over k.
  - Since 3 is the largest weight tried, the optimum is not located ("w edge").
  - This agrees with WD-001: removing the reconstruction loss (w ≈ 0) cost this head 1.36 pp on ImageNetV2.
- **k (descriptive).**
  - k = 256 is worst at every w.
  - k = 512 and k = 1024 are within 0.1 pp of each other at w 1 and w 3. At w 3 the difference is 0.07 pp (61.43 against 61.36).
  - k = 1024 is better at small w, where its runs also peak earlier (median best epoch 7.5–8.5).
  - So k = 512 is not an edge, but it is not clearly separated from 1024.
- **Adopted against the old setting:** +0.78 pp, sd 0.20, CI [+0.57, +0.99], 6/6 cells. By level: source 65.63 against 64.97, and L090 57.24 against 56.34. The median best epoch is 15 (budget does not bind).
- **Runner-up:** w3_k1024 at +0.71 pp, 6/6 cells.
- **Exploratory, same validation cells** (the selection used these cells, so the numbers are optimistic):
  - adopted − LR-002 dense M2048: +0.78 pp;
  - adopted − linear (lr 3e-4): +1.14 pp.
- **Checks:**
  - 72/72 runs, each with a 20-epoch history.
  - One split digest per seed.
  - No results.csv existed at the end of phase A, so no test data was touched.
  - The w1_k512 cells reproduce LR-002's sparse-M2048 lr 1e-4 runs exactly in 6/6 cells (validation top-1, best epoch, split digest).
  - No run was unstable (training loss never rose more than 5% between epochs).

## 4. Phase B results (ImageNetV2; measured)

Full output: [analysis.md](analysis.md) / [analysis.json](analysis.json).

**Selection lock.** The selection was locked in LOSSK-001S, submitted at 02:24:52Z. Its files are byte copies of this folder's selected.json, analysis_val.* and analyze_val.py. Phase B started at 02:25:01Z (`runs/LOSSK-001/settings_test.json`).

Mean ImageNetV2-source top-1 (%), seeds 45–51:

| Head | source | L080 | L090 |
| --- | --- | --- | --- |
| **sparse M2048, w 3, k 512 (this task)** | **49.71** | **49.05** | **47.83** |
| sparse M2048, w 1, k 512 (RETEST-001) | 49.29 | 48.45 | 47.10 |
| linear (RETEST-001) | 48.94 | 48.42 | 47.43 |
| dense M2048 (RETEST-001) | 49.10 | 48.42 | 47.06 |
| sparse M4096, w 1, k 1024 (RETEST-001) | 49.90 | 49.11 | 47.72 |

**Confirmatory family** (pooled over the 3 levels, paired by seed):

| Test | Mean (pp) | sd | 95% CI | positive | p | Holm p |
| --- | --- | --- | --- | --- | --- | --- |
| K1 adopted − old sparse | +0.58 | 0.25 | [+0.35, +0.82] | 7/7 | 0.0009 | 0.0018 |
| K2 adopted − linear | +0.60 | 0.32 | [+0.30, +0.89] | 7/7 | 0.0025 | 0.0025 |

- Both tests are detected and survive Holm.
- Neither is meaningful at 1.0 pp; both are meaningful at 0.5 pp.

**Checks:**
- 21/21 runs, each with the locked setting and a 20-epoch history.
- Split digests equal SEED-001's for every seed.
- Median selected epoch 14; 2/21 at epoch 19 or later, none at epoch 2 or earlier.
- 0 unstable runs.
- 35 test rows: 7 source runs × 1 evaluation, plus 14 compressed runs × 2.

**Exploratory (labeled; not part of the confirmatory family):**
- **Adopted against the other heads, pooled:**
  - against dense M2048: +0.67 pp [+0.40, +0.94], 7/7;
  - against sparse M4096: −0.05 pp [−0.30, +0.20], 4/7, so no detected difference.
- **Per level.** The gain over the old sparse head grows with compression (+0.42 / +0.60 / +0.73 pp at source / L080 / L090). The gain over linear shrinks (+0.77 / +0.63 / +0.40).
- **Compression cost** (source minus level):
  - this head: 0.66 pp at L080 and 1.88 pp at L090;
  - old sparse: 0.85 and 2.19;
  - linear: 0.53 and 1.51.
  - No cost difference is detected: against old sparse −0.18 and −0.31; against linear +0.14 and +0.37; all CIs include 0.
- **Top-5 (source evaluation):**
  - this head: 74.77 / 74.13 / 73.48;
  - old sparse: 74.30 / 73.46 / 72.76;
  - linear: 73.91 / 73.30 / 72.84.
- **Top-1 evaluated at the training level:** this head 46.65 (L080) and 41.48 (L090), against linear's 45.68 and 40.72.

## 5. Caveats and disclosures

1. **Unequal tuning budgets (most important).**
   - The sparse head has now had two validation searches at the tuned lr: LR-002 (lr) and this task (w × k).
   - Linear's weight decay (1e-4) and init were chosen in GRID-001/GRID-002 at lr 1e-3, and only its lr was re-tuned (LR-002).
   - The dense head's reconstruction weight is still 1 and was never re-tuned.
   - The K2 gap (+0.60 pp) and the exploratory dense gap (+0.67 pp) may therefore partly reflect extra tuning, not sparsity or the dictionary.
   - A weight-decay re-tune for linear, and a w re-tune for dense, would be needed before attributing the gap to the sparse dictionary (**unresolved**).
2. **w edge.** The best weight may be above 3, so the sparse head may not yet be at its best. Testing larger w would be a post-hoc extension.
3. **Selection optimism.** The validation gain (0.78) shrank to 0.58 on ImageNetV2. The adopted setting was the maximum of 12, and its runner-up was within 0.07 pp.
4. **lr not re-tuned jointly.** A larger w changes the gradient balance; lr stayed at 1e-4. M, init and batch size are not re-tuned either.
5. **k changes the active atoms only.** It does not change the 2048 available atoms or the parameter count. The adopted head has the same parameters as the old one: only the loss weight differs.
6. **Known comparison results.** RETEST-001's test results were known when this task was designed. The comparisons are against those fixed runs, which were not re-run.
7. **Reused test set.** ImageNetV2 has now been used for many evaluations in this project.
8. **Same backbone setting as before.** Frozen pretrained ResNet-18 features, so the claims are about a downstream head, not learning from compressed data alone. The storage figures are unaffected: L080 is 50.3:1 against raw pixels and 89.8% smaller than the stored files (GRID-001).

## 6. Consequences and suggested next steps (inference; not done here)

- **Shared files.** COORD-004/status.md, the draft write-up (§7 and §9) and DECISIONS.md should record that:
  - the sparse head's w/k are now re-tuned;
  - it beats linear by 0.6 pp, which is detected but below the 1.0 pp working tolerance;
  - the tuning budgets are unequal.
  - This belongs in a separate coordinator task after review.
- **Fairness follow-up (recommended before any claim that the sparse dictionary helps).** A validation-only re-tune of:
  - linear's weight decay at lr 3e-4;
  - dense M2048's reconstruction weight at lr 1e-4 (w ∈ {1, 3, 10}).
  - It would use the same cells and rules, plus w = 10 for the sparse head to close the w edge. That is about 40–50 runs, roughly 45 min of GPU, plus a re-test if triggered.
- **Roadmap.** With this task, step 3 ("optimize ResNet-18 + SAE") is done for lr, convergence, w and k. The fairness follow-up above is the remaining piece before step 4 (bigger backbones).

## 7. Files

| File | What |
| --- | --- |
| [task.json](task.json) | Pre-registration |
| [analyze_val.py](analyze_val.py), [analysis_val.md](analysis_val.md), [analysis_val.json](analysis_val.json), [selected.json](selected.json) | Phase A analysis and selection (copied byte-for-byte to LOSSK-001S) |
| [analyze.py](analyze.py), [analysis.md](analysis.md), [analysis.json](analysis.json) | Phase B analysis |
| [val_log.txt](val_log.txt), [test_log.txt](test_log.txt) | Run logs |
| `src/run_losskcheck.py` | Runner |
| `runs/LOSSK-001/` | 93 run folders (best.pt, done.json; not committed) and results.csv (test scores) |

**Timeline (UTC, 2026-11-28):**

| Time | Event |
| --- | --- |
| 01:19:30 | task.json written |
| 01:19:34 | Ledger add and claim |
| 01:20:13 | Phase A starts |
| 01:20:47 | analyze_val.py written, before the first result (01:21:08) |
| 02:24:21 | Phase A ends |
| 02:24:52 | LOSSK-001S submitted |
| 02:25:01 | Phase B starts |
| 02:43:44 | Phase B ends |

analyze.py was adapted from WD-001's after the lock and written at 02:26:14Z, before any phase-B result was read. After that, while checking that results.csv was being written in the expected format, the coordinator saw one test row (seed 45, source, top-1 49.90%). analyze.py was not changed afterwards.

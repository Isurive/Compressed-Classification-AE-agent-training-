# FAIR-001: fairness check, comparable extra tuning for the linear and dense heads

Agent: `claude-orient-20261122-a` (engineer). Dates: 2026-11-29 to 2026-11-30 UTC.
Design pre-registered in [task.json](task.json) before any run. User approval: "Yes, run it" (2026-11-29).

Labels follow AGENTS.md: **measured result**, **inference**, **unresolved**. pp = percentage points.

## 1. Answer in brief

- **The question.** LOSSK-001 found that re-tuning the sparse M2048 head's reconstruction weight (1 → 3) made it +0.60 pp better than linear on ImageNetV2. Only the sparse head got that extra tuning. This task gave the linear head (learning rate × weight decay) and the dense head (reconstruction weight) a comparable extra round, and tried w = 10 for the sparse head.
- **Phase A (validation only; 114 new runs; measured).** The pre-declared switch rule (≥ 0.30 pp and ≥ 5/6 cells) gave:

  | Head | Old setting | Best in grid | Gain on validation | Rule | Adopted | Flag |
  | --- | --- | --- | --- | --- | --- | --- |
  | linear | lr 3e-4, wd 1e-4 | lr 3e-4, **wd 1e-3** | +0.85 [+0.77, +0.92], 6/6 | met | wd 1e-3 | none |
  | dense M2048 | w 1 | **w 10** | +1.02 [+0.80, +1.25], 6/6 | met | w 10 | w edge |
  | sparse M2048 | w 3, k 512 | w 10, k 512 | +0.26 [+0.11, +0.41], 5/6 | not met (below 0.30) | **w 3, k 512 (kept)** | none |

- **Phase B (ImageNetV2, seeds 45–51 × source/L080/L090; 42 new runs for linear and dense; confirmatory; measured).**

  | Test | Mean | 95% CI | Seeds positive | Holm p | Reading |
  | --- | --- | --- | --- | --- | --- |
  | F1: sparse (w 3, k 512) − linear (wd 1e-3) | **−0.20** | [−0.48, +0.08] | 2/7 | 0.125 | not detected |
  | F2: sparse (w 3, k 512) − dense (w 10) | **−0.39** | [−0.48, −0.30] | 0/7 | 0.0001 | detected (dense better); not meaningful at 1.0 pp or 0.5 pp |

- **Pre-declared readings.**
  - F1 not detected: **"the sparse-over-linear gap does not survive comparable tuning; the head conclusion returns to sparse ≈ linear."** The +0.60 pp of LOSSK-001 came from giving only the sparse head extra tuning.
  - F2 detected negative: the re-tuned dense head is slightly **better** than the sparse head (−0.39 pp, all 7 seeds), below both tolerances.
- **Main caveat on F2 (inference).** F2 partly reflects the switch rule, not sparsity. On validation, sparse w 10, k 512 (61.69%) and dense w 10 (61.67%) are equal. The sparse head kept w 3 because w 10's gain (+0.26 pp) fell just short of the 0.30 pp bar, while the dense head's larger gain moved it to w 10. So F2 shows that "dense at w 10 beats sparse at w 3". It is **not** evidence that sparsity hurts. The fair reading: **at their best reconstruction weights the sparse and dense heads are equal on validation, and neither is detectably better than linear at our tolerances.**
- **What the extra tuning did (exploratory).** On ImageNetV2 the new linear setting is +0.80 pp over the old one [+0.59, +1.01] and the new dense setting is +1.06 pp [+0.77, +1.35], both 7/7. Both validation gains carried over.
- **Compression cost** (exploratory): roughly unchanged. Linear loses 0.48 pp at L080 and 1.45 pp at L090; dense 0.76 / 1.90; sparse 0.66 / 1.88.

## 2. Design (as pre-registered)

- **Common.**
  - 20 epochs, batch 128, constant Adam lr, reseeding every epoch, Xavier classifier init.
  - best.pt is the epoch with the best validation top-1, then lower CE.
  - Inputs are the cached GRID-001 frozen ResNet-18 features, with the same pool splits as every earlier task.
  - Dictionary heads use He encoder init and loss = w × feature MSE + CE (dependency 0, coherence 0). The reconstruction target is the backbone feature of the same decoded, compressed image, so no original-image information enters training.
- **Grids.** The validation cells are seeds 42–44 × source/L090, as in LR-002 and LOSSK-001.
  - **Linear:** lr {1e-3, 3e-4, 1e-4} × coupled Adam weight decay {0, 1e-5, 1e-4, 1e-3, 1e-2} = 15 settings. The three wd-1e-4 settings reuse LR-002's runs.
  - **Dense** (k = M = 2048, lr 1e-4): w {0.1, 0.3, 1, 3, 10}. w = 1 reuses LR-002's runs.
  - **Sparse** (M 2048, lr 1e-4): w 10 × k {256, 512, 1024}, added to LOSSK-001's 12 settings for a 15-setting grid.
- **Rules.** Per head: c* = highest mean validation top-1 (ties: lower CE); adopt c* only if it beats the head's current setting by ≥ 0.30 pp and is better in ≥ 5/6 cells.
  - Phase B retrains only the heads that switched, on seeds 45–51 × source/L080/L090, and scores each run once on ImageNetV2.
  - A head that kept its setting reuses its existing test runs. Here that is sparse, from LOSSK-001 phase B.
- **Confirmatory family:** F1 sparse − linear and F2 sparse − dense, each as the adopted settings. Pooled over the three levels as the per-seed mean of per-level differences, paired by seed (n = 7, df 6, t = 2.447), with Holm over the two.
  - Detected = CI excludes 0.
  - Meaningful = detected and |mean| ≥ tolerance, reported at 1.0 pp and 0.5 pp.
- **Code.**
  - New wrapper `src/run_fairness.py`. It reuses `run_grid.train_linear`, with its LR/EPOCHS globals set at call time as in `run_lrcheck2.py`, and `sparse_workflow.train`, both unchanged. The user's `src/` files are not modified.
  - Analysis: [analyze_val.py](analyze_val.py) (phase A) and [analyze.py](analyze.py) (phase B), standard library only.

## 3. Phase A results (validation; measured)

Full tables: [analysis_val.md](analysis_val.md). The main patterns:

- **Linear.** lr 3e-4 remains the best learning rate. Weight decay 1e-3 helps (+0.85 pp) at lr 3e-4 but not at 1e-4 (−0.17 pp against the old setting), and 1e-2 hurts everywhere. wd 1e-3 is not an edge of the wd grid, and lr 3e-4 is not an edge of the lr grid, so no flag applies.
- **Dense.** Accuracy rises with w at every step: 59.84 (w 0.1), 60.04, 60.65, 61.37, 61.67 (w 10). The **w-edge** flag applies: the best dense weight may be above 10 (**unresolved**).
- **Sparse.** Accuracy also rises with w (marginal means over k: 59.06, 59.70, 60.41, 61.08, 61.38). At w = 10, k 512 and k 1024 are within 0.02 pp of each other and k 256 is worse. w 10 beats w 3 by +0.26 pp (k 512) and +0.24 pp (k 1024), close to but below the 0.30 pp bar.
- **Same w, sparse against dense (validation, descriptive):**

  | w | sparse k 512 | dense |
  | --- | --- | --- |
  | 0.1 | 59.20 | 59.84 |
  | 0.3 | 59.92 | 60.04 |
  | 1 | 60.65 | 60.65 |
  | 3 | 61.43 | 61.37 |
  | 10 | 61.69 | 61.67 |

  The two heads track each other closely once w ≥ 1 (inference: the reconstruction weight, not sparsity, drives the gains).
- **Exploratory (validation, same cells as selection):** sparse w3_k512 − linear wd 1e-3 = +0.29 pp [+0.06, +0.52]; sparse − dense w 10 = −0.24 pp [−0.38, −0.10]. On ImageNetV2 the first shrank to −0.20 (F1), consistent with selection optimism and with the linear grid's gain carrying over.

## 4. Phase B results (ImageNetV2; measured)

Full tables: [analysis.md](analysis.md).

- **Mean ImageNetV2-source top-1 (%):**

  | Head | source | L080 | L090 |
  | --- | --- | --- | --- |
  | linear, old (wd 1e-4; RETEST-001) | 48.94 | 48.42 | 47.43 |
  | **linear, new (wd 1e-3)** | 49.71 | 49.22 | 48.26 |
  | dense, old (w 1; RETEST-001) | 49.10 | 48.42 | 47.06 |
  | **dense, new (w 10)** | 50.14 | 49.38 | 48.24 |
  | **sparse (w 3, k 512; LOSSK-001)** | 49.71 | 49.05 | 47.83 |

- **Confirmatory:** see section 1. Per-seed F1 values (pp): −0.18, −0.25, −0.49, +0.01, −0.46, −0.40, +0.35. Per-seed F2: −0.42, −0.46, −0.44, −0.27, −0.29, −0.32, −0.54.
- **Per level (exploratory).** Sparse − linear: 0.00 at source, −0.18 at L080, −0.43 at L090 [−0.78, −0.07]. Sparse − dense: −0.43, −0.33 and −0.41.
- **Top-5 (source eval):** linear 74.68, dense 75.00, sparse 74.77 (exploratory).

## 5. Checks

- **Timing.**
  - task.json and the ledger `add` are from 2026-11-29 09:10:05Z. The runner was written at 09:10:40Z; the sanity runs finished at 09:11:51Z; the first phase-A run finished at 09:12:25Z.
  - `analyze_val.py` was saved at 09:12:50Z and `analyze.py` at 09:13:34Z, while phase A ran. At that time one or two phase-A `done.json` files existed. None was read: only the log's run-header lines were counted.
  - The FAIR-001S lock was submitted at 2026-11-30 00:42:18Z. `runs/FAIR-001/settings_test.json` was written at 00:42:26Z, and the first phase-B run finished at 00:44:54Z.
- **Interruption.**
  - Phase A was stopped once when the PC was shut down, after 84/114 runs (last finished run 2026-11-29 09:50:21Z).
  - One partial run (`val/linear/lr1e-4_wd0/source/seed44`: best.pt without done.json) was deleted and retrained on resume, at 2026-11-30 00:24Z. The resume is logged in `val_log.txt`.
  - The runs are deterministic given the seed (the sanity runs reproduce LR-002 exactly), so the restart does not change any result. `settings_val.json` was rewritten with the same content on resume.
- **Sanity.** The new wrapper's linear (lr 3e-4, wd 1e-4) and dense (w 1) runs on source seed 42 reproduce LR-002 exactly: val top-1, best epoch, val CE and split digest (`runs/FAIR-001/sanity.json`).
- **Splits.** There is one split digest per seed across all arms and reused runs. The phase-B digests equal SEED-001's.
- **Histories and stability.** All 114 phase-A and 42 phase-B runs have 20-epoch histories. No dictionary-head run's training loss rose more than 5% between epochs.
- **Budget.**
  - Median selected epoch: linear 17 and dense 16 in phase B; 4/21 and 2/21 runs selected epoch 19 or later.
  - In phase A every lr-1e-4 linear setting had a median selected epoch of 20 (budget binding), but that lr was not adopted.
- **No test data in phase A.** `results.csv` and the `test/` folder did not exist when phase A was analyzed.
- **User `src/` unchanged.** `git status src/` shows only the new `run_fairness.py`.

## 6. Interpretation and limits

- **Head conclusion (inference, from F1 and the validation table).** With comparable tuning, the sparse M2048 dictionary head is not detectably better than a linear classifier on ImageNetV2 (−0.20 pp [−0.48, +0.08]). It is also no better than a dense head of the same width trained with the same kind of reconstruction loss. Validation shows the sparse and dense heads match at each w ≥ 1.
  - What does help both 2048-wide heads is a **larger reconstruction weight**: dense +1.06 pp on ImageNetV2 (w 1 → 10) and sparse +0.58 pp (w 1 → 3, LOSSK-001).
  - A linear head, given the same tuning effort on its own knob, gains a similar +0.80 pp from weight decay.
  - The 2026-11-28 reading "re-tuned sparse beats linear by 0.6 pp (meaningful at 0.5 pp)" is **superseded**: the gap was a tuning-budget artifact, as REVIEW-016 suspected.
- **F2 is asymmetric** (see section 1): dense was allowed to move to w 10 and sparse was not, because of the 0.30 pp bar. F2 should be read as "the head conclusion is not rescued by sparsity", not as "sparsity is harmful".
- **Edges (unresolved).** Dense w 10 is at the grid edge, and sparse also still improves at w 10. Both may improve further at larger w; whether they would diverge there is not measured.
- **Budgets are comparable, not identical.**
  - Configurations searched: sparse 3 lrs + 15 w/k; linear 4 lrs + 15 lr × wd; dense 3 lrs + 5 w.
  - Dictionary-head lr was not re-tuned jointly with w.
  - The linear head's knob (weight decay) differs in kind from the dictionary heads' (reconstruction weight).
- **Test reuse.** ImageNetV2 has been reused many times in this project; all comparison runs' test results were already known except the 42 new ones.
- **Not affected.** The compression-cost conclusions (accuracy drop at L080/L090) are unchanged: no head reduces the drop.

## 7. Files

- [task.json](task.json): pre-registration.
- `src/run_fairness.py`: runner (phases `sanity`, `val`, `test`).
- [analyze_val.py](analyze_val.py), [analysis_val.md](analysis_val.md), [analysis_val.json](analysis_val.json), [selected.json](selected.json): phase A. Byte copies are locked in [FAIR-001S](../FAIR-001S/task.json).
- [analyze.py](analyze.py), [analysis.md](analysis.md), [analysis.json](analysis.json): phase B.
- [val_log.txt](val_log.txt), [test_log.txt](test_log.txt): run logs.
- `runs/FAIR-001/`: run folders (git-ignored except `results.csv`), plus `sanity.json`, `settings_val.json` and `settings_test.json`. Byte copies of those three files are in [evidence/](evidence/), since `.gitignore` keeps them off GitHub.

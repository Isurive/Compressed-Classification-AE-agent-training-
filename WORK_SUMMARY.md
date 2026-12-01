# Work summary: from dataset download to reviewed results

*Written by the AI agent `claude-orient-20261122-a` for teammates joining the project. Last updated 2026-11-27.*
*Covers everything done after the datasets were downloaded (2026-11-24 to 2026-11-27), up to the confirmatory re-test at tuned learning rates (RETEST-001) and the weight-decay check (WD-001).*
*Detailed, reviewer-checked reports are linked throughout. When this file and a report disagree, the report wins, except where [COORD-004/status.md](ai_harness/artifacts/COORD-004/status.md) lists a correction.*
*A reviewed **draft of the write-up** is at [WRITE-001/report_draft.md](ai_harness/artifacts/WRITE-001/report_draft.md) (see Section 7).*
*The authoritative one-page list of accepted results is now [COORD-004/status.md](ai_harness/artifacts/COORD-004/status.md) (2026-11-26; revisions 2 and 3 on 2026-11-27 add WD-001, Step 14; revisions 4 and 5 on 2026-11-28 add LOSSK-001, Step 15; each revision reviewed). Revision 6 on 2026-11-30 adds the fairness check FAIR-001 (Step 16; COORD-009, reviewed). It replaces `COORD-002/status.md`, which is kept as history. `ai_harness/DECISIONS.md` has a matching "Update, 2026-11-27" above its "Current state, 2026-11-26".*

## TL;DR

**Question.** If we train an image classifier on heavily JPEG-compressed copies of the training images, saving storage, how much test accuracy do we lose? Does the sparse-dictionary head in `src/` help?

**What we found.** Setup: frozen pretrained ResNet-18, a new head trained on 45k images, tested on original ImageNetV2 images.

| Training images (JPEG level → quality) | Storage vs raw pixels | Smaller than original ImageNet files by | Accuracy lost |
| --- | --- | --- | --- |
| 80 → q20 | **50.3 : 1** | **89.8%** | **mean 0.5–0.85 points** at tuned lrs (RETEST-001; 95% CIs up to 1.17) |
| 90 → q10 | 86 : 1 | 94.0% | 1.5–2.2 points at tuned lrs (RETEST-001) |
| 95 → q6 | 130 : 1 | 96.1% | about 2.7–5 points |
| 100 → q1 | 236 : 1 | 97.8% | about 8–19 points |

- **Storage:** level 80 (50:1) costs under 1 point on average; level 90 (86:1) costs about 2 points; beyond that the cost climbs fast. Every head loses about the same.
- **The sparse-dictionary head does not beat a properly tuned linear head** (RETEST-001, confirmatory, ImageNetV2, seeds 45–51, every head at a tuned lr and 20 epochs, accepted in review):
  - sparse (2048 atoms) − linear: **+0.02 points**, 95% CI [−0.25, +0.29]: no detected difference;
  - sparse − dense (same width, all atoms active): **+0.09 points**: too small to matter, and not significant after correcting for 12 tests;
  - the **4096-atom head** (k = 1024) is the most accurate head: **+0.63** over the 2048-atom head and **+0.65** over linear, in all 7 seeds, but below the 1-point tolerance. M, k and parameter count double together, so the cause can't be pinned down.
- **Why this differs from earlier results:** the earlier "sparse beats linear by about 1 point" and "sparsity adds about 0.4 points" (GRID-002, SEED-001) were measured at Adam lr 1e-3, which was wrong for every head; the linear head was under-tuned by about 2 points (LR-001, LR-002). Those measurements are correct as measured, but the head claims are **superseded**.
- **Compression tolerance:** no head makes accuracy drop less under compression. At level 90 the dictionary heads lose 0.5–0.7 points *more* than linear (exploratory), so their edge over linear shrinks toward level 90 (sparse M4096 +0.29 points, sparse M2048 −0.33).
- **Weight decay instead of the reconstruction loss** (WD-001, confirmatory, 2026-11-27): a 2048-wide head trained with cross-entropy and tuned weight decay ends up **0.29 points below** the same head trained with the reconstruction loss (dense; detected but below tolerance) and **1.36 points below** (sparse; meaningful). Neither beats linear. The reconstruction loss therefore does something weight decay does not, at least for the sparse head (Step 14).
- **Re-tuning the sparse head's loss weight and k** (LOSSK-001, confirmatory, 2026-11-27): raising the reconstruction-loss weight from 1 to 3 (k stays 512) improves the sparse head by **+0.58 points** and puts it **+0.60 points above linear** (95% CI [+0.30, +0.89], all 7 seeds).
  - That is detected, but below the 1-point working tolerance, so "no better than linear within tolerance" still holds at 1 point. At a 0.5-point tolerance it would count as beating linear, though only just (the CI goes down to +0.30).
  - The sparse head has now had more tuning than linear or dense, so part of this gap may come from the extra tuning (Step 15). **The fairness check (next bullet) confirmed this: the gap disappears with comparable tuning.**
- **Fairness check** (FAIR-001, confirmatory, 2026-11-30): linear and dense got a comparable extra tuning round on validation (linear: learning rate × weight decay; dense: reconstruction weight), and the sparse head was also tried at w = 10.
  - The selections: linear moved to weight decay 1e-3 (+0.80 points on ImageNetV2 over its old setting); dense moved to w = 10 (+1.06 points); sparse kept w 3 (w 10 was only +0.26 better on validation, below the 0.3-point bar).
  - **Sparse − linear: −0.20 points**, 95% CI [−0.48, +0.08]: not detected. **The +0.60 advantage over linear does not survive comparable tuning; the head conclusion is again "sparse ≈ linear".**
  - Sparse − dense: −0.39 points [−0.48, −0.30], detected, below both tolerances. This compares dense at w 10 with sparse at w 3; on validation, sparse and dense are equal at every w ≥ 1 (61.69 vs 61.67% at w 10), so it says nothing against sparsity itself.
  - What helps a 2048-wide head is a **larger reconstruction weight**, with or without sparsity; linear gains about as much from tuning its weight decay (Step 16).
- **Bigger backbone: frozen ResNet-50** (R50-001, confirmatory, 2026-11-30, accepted in review): the storage result **holds on ResNet-50 too**. Training the head on level 80 costs **+0.73 points** [+0.46, +0.99] (linear) and **+0.54** [+0.42, +0.66] (dense head, M 8192): under 1 point with the whole CI, for both heads. The linear one passes only narrowly (CI upper end 0.99). Level 90 costs 1.20 / 1.33 points (ResNet-18: 1.45 / 1.90). ResNet-50 is about 9 points more accurate than ResNet-18 at every level. Unlike ResNet-18, the dense head is now ahead of linear by **+0.70 points** [+0.55, +0.84] (detected; meaningful at 0.5 points but below the 1-point tolerance), but it has about 12× the parameters, so this may be capacity, and it says nothing about sparsity (Step 18).
- All test results are conditional on the one fixed ImageNetV2 test set (10,000 images) and on frozen pretrained ResNet features (ResNet-18; the storage result also on ResNet-50).
- **Status:**
  - Every experiment was checked by independent reviewer agents and accepted. The reviewers reproduced the numbers.
  - SEED-001, MSWEEP-001 (the M sweep), LR-001 and LR-002 (the lr checks), RETEST-001 (the re-test) and their reviews are accepted (REVIEW-010 was cross-reviewed and accepted by `reviewer-20261126-l`).
  - WD-001 (the weight-decay check), its selection lock WD-001S and their reviews REVIEW-013 and REVIEW-014 are accepted, each review cross-reviewed (Step 14).
  - The status page, `DECISIONS.md`, `RESEARCH_STATUS.md` and the draft write-up include WD-001 (COORD-005 and COORD-006, reviewed).
  - Everything up to WD-001 is on GitHub (commit `e84b138`, 2026-11-27).
  - LOSSK-001 (the loss-weight and k check) and its selection lock LOSSK-001S are accepted (REVIEW-016, cross-reviewed). They are now in the status page, `DECISIONS.md`, `RESEARCH_STATUS.md` and the draft (COORD-007, reviewed), and pushed to GitHub on 2026-11-29 (Step 15).
  - FAIR-001 (the fairness check) and its selection lock FAIR-001S are accepted (REVIEW-018, cross-reviewed, no blocking findings). They are now in the status page, `DECISIONS.md`, `RESEARCH_STATUS.md` and the draft (COORD-009, reviewed), and pushed to GitHub on 2026-11-30 (Step 16).
- **Roadmap:** step 2 ("complete Claude's suggested experiments: additional seeds, weight decay, clean M sweep") is now complete: SEED-001, WD-001 and MSWEEP-001.
  - Step 3 ("optimize ResNet-18 + SAE") is **done**: learning rates and convergence (LR-001, LR-002, RETEST-001), the loss weight and k (LOSSK-001), and the fairness check (FAIR-001).
  - Step 4 (bigger backbone): the frozen ResNet-50 check is **done** (REASON-003 plan, Step 17; R50-001 run and accepted, Step 18). A ResNet-101 run of the same design (R101-001) is being prepared by Codex for the school GPU server. Later steps have not started.

## 1. Setup you need to reproduce anything

| Item | Detail |
| --- | --- |
| Hardware used | RTX 3080 Ti Laptop GPU (16 GB), i9-12900H, 32 GB RAM. The laptop is enough. |
| Python env | conda env `ai360`: Python 3.12, torch 2.11.0+cu128, torchvision 0.26.0, Pillow 13.0.0. Path on this machine: `C:\Users\ericw\miniconda3\envs\ai360\python.exe`. |
| Run style | Always `python -B ...`, so no `__pycache__` lands in `src/`. Most scripts run from `src/`. |
| Training/validation data | `Datasets/imagenet-1k/val/<wnid>/*.JPEG`: the 50,000 ImageNet-1K validation images, used as our training pool. |
| Test data | `Datasets/imagenetv2-matched-frequency/<0-999>/*.jpeg`: 10,000 ImageNetV2 images, **test only, never used for tuning or checkpoint choice**. |
| Data notes | `Datasets/DATASETS.md` (sources, Hugging Face revisions, hashes). ImageNet is gated on Hugging Face; each person must accept its non-commercial terms. **Do not upload the images anywhere.** |
| Code repository | <https://github.com/Isurive/Compressed-Classification-AE-agent-training-> (public). Datasets, checkpoints and cached features are git-ignored. Small result tables, reports and code are included. |

Your own code is in `src/`: `main.py`, `sparse_workflow.py`, `image_data.py`, `compress_jpeg.py` and `resnet18_sparse_ae.py`. It was **not modified**; its hashes were checked after every experiment. Everything the agent added is in **new** files:

| New file | What it does |
| --- | --- |
| `src/build_jpeg_dataset.py` | Writes compressed copies of a dataset to disk and records the exact byte size of every file, with headers counted separately, in `manifest.csv` and `summary.json`. |
| `src/baseline_head.py` | A plain linear classifier on the same frozen features: the conventional baseline. |
| `src/run_grid.py` | Main experiment runner. Caches features once per compression level, then tunes, trains and tests every head. |
| `src/run_grid_xavier.py` | The same grid, with every head starting from random (Xavier) weights. |
| `src/run_ablation.py` | Turns individual loss terms off to find what makes the sparse head work. |
| `src/run_seeds.py` | Repeats the key comparison on 7 new seeds. |
| `src/run_msweep.py` | Dictionary-size sweep at a fixed active fraction (k = M/4). |
| `src/run_lrcheck.py`, `src/run_lrcheck2.py` | Validation-only learning-rate checks (LR-001, LR-002); they save every epoch's validation score. |
| `src/run_retest.py` | The confirmatory ImageNetV2 re-test: four heads at tuned learning rates, 20 epochs each (RETEST-001). |

**How "dictionary learning" appears in the code.**
- `SparseDictionaryAE` in `resnet18_sparse_ae.py` learns M = 2048 unit-length **atoms**: the dictionary.
- Each image's 512-number ResNet feature is rebuilt as a sparse combination of those atoms. Only the top-k atoms are kept (k = 512 in our tuned runs).
- The reconstruction (MSE) loss is what trains the atoms.
- The classifier reads the sparse code.

## 2. Timeline of what was done

### Step 1: first real training run and timing (ENG-004, 2026-11-24)
- **Run:** `main.py train` with the README's 45k/5k settings: k = 32 of M = 2048 atoms, JPEG level 20, 10 epochs.
- **Timing:** feature extraction runs at about 330 images/s and is limited by the CPU. One run takes about 3.5 minutes.
- **Caveat (added in review):** its "held-out" scores used the same 5k images that picked the best checkpoint, so they are slightly optimistic.
- **Report:** `ai_harness/artifacts/ENG-004/report.md`.

### Step 2: a baseline and a dense control (ENG-005)
- **Added:** a linear baseline (`baseline_head.py`) and a dense control (`main.py --k 2048`, all atoms active).
- **Single-seed pilot, same 5k images:**

  | Head | Top-1 |
  | --- | --- |
  | sparse k = 32 | 57.6% |
  | dense | 63.2% |
  | linear | 62.0% |
  | original ImageNet classifier | 70.0% |

- **Caveat:** selection-biased, as above. That is why the real experiments test on ImageNetV2.
- **Report:** `ai_harness/artifacts/ENG-005/report.md`.

### Step 3: experiment plan (REASON-002)
- **Plan:** `ai_harness/artifacts/REASON-002/plan.md`. Approved with three choices: tune first, store outputs in `Final Project/runs`, include a dictionary-size (M) sweep.
- **Fixed in advance:**
  - 8 compression levels: source (original), 20, 60, 80, 85, 90, 95, 100;
  - 3 heads: sparse, dense, linear;
  - seeds 42/43/44;
  - test on original ImageNetV2;
  - a 1.0-point tolerance: only differences ≥ 1 point count as meaningful.

### Step 4: main grid (GRID-001)
- **Ran:**
  - Validation-only tuning: 28 runs. It chose k = 512 for sparse, and chose to start every head **from the original ImageNet classifier's weights**.
  - 72 grid runs.
  - A 36-run M sweep.
  - Byte measurement of all 50k images at 7 levels.
- **Byte result:** level 80 = 50.3:1 against raw pixels (counting each image's real channel count; 50.8 if all were RGB) and 89.8% smaller than the original files. Stored files decode to exactly the pixels we trained on (3,500 of 3,500).
- **Accuracy result:** the linear head was best. No trained head beat the untouched ImageNet classifier (57.3% on ImageNetV2). Because every head started from those weights, this grid mostly measured *how much fine-tuning on compressed data damages a pretrained classifier*.
- **M sweep:** inconclusive. The small dictionaries kept epoch-1 checkpoints.
- **Report:** `ai_harness/artifacts/GRID-001/report.md`.

### Step 5: random-start grid (GRID-002)
- **Ran:** the same 72-run grid, but every head starts from random (Xavier) weights. This is the cleaner test of "learning a head from compressed data". The settings were frozen from the existing validation tuning.
- **Result:** sparse is ahead of linear on every seed, by ≥ 1 point only at source and level 20. Starting from the original classifier's weights was worth 3.3–6.8 points.
  - **⚠ Superseded by RETEST-001 (Step 13):** the sparse-over-linear gap came from the linear head's poor learning rate; at tuned rates it is +0.02 points.
- **Report:** `ai_harness/artifacts/GRID-002/report.md`.

### Step 6: ablation (ABL-001)
- **Ran:** 60 runs switching off loss terms, with random-start heads.
- **Result:**

  | Change | Effect |
  | --- | --- |
  | A wide (2048) head with plain cross-entropy | 1.0 point *worse* than linear (overfits 45 images per class) |
  | Adding the feature-reconstruction (MSE) loss | +1.4 (dense) / +2.0 (sparse) points |
  | Dependency/coherence regularizers | no measurable effect |
  | Top-k sparsity | about 0 without MSE, +0.46 with MSE (resolved in Step 9) |

- **Not ruled out:** any regularizer might do what MSE does, since the wide head had no weight decay.
  - **⚠ Superseded by RETEST-001 (Step 13):** these gains were measured against the under-tuned linear head (lr 1e-3). At tuned rates the MSE-trained sparse head only ties linear, so "MSE is what lets a wide head beat linear" no longer holds. The wide head with plain cross-entropy was not re-tested.
  - **Answered by WD-001 (Step 14):** re-tested at tuned rates with tuned weight decay. Weight decay closes most of the gap for the dense head (0.29 points left) but not for the sparse head (1.36 points left).
- **Report:** `ai_harness/artifacts/ABL-001/report.md`.

### Step 7: first independent review (REVIEW-002)
- **Process:** a reviewer agent re-derived every table and checked checkpoints, bytes, test-set isolation and split pairing.
- **Withdrawn or softened:**
  - the M-sweep conclusion;
  - "sparse beats linear" as established;
  - "MSE alone explains the gain".
- **Outcome:** all three experiments were accepted after revisions.

### Step 8: second review round, covering every remaining task (REVIEW-003 to REVIEW-005, 2026-11-25)
- **Process:** three more reviewer agents ran in parallel and reviewed the 11 tasks still waiting:
  - the code audits;
  - the byte tool;
  - the environment;
  - the dataset download (sampled 400 files: all hashes match; no ImageNetV2 image is in the training pool);
  - the pilots;
  - the plan;
  - the first review;
  - my results summary.
- **Outcome:** 8 were accepted outright and 3 sent back for small fixes. All three were fixed and accepted. The reviewers then cross-reviewed each other's reports.
- **Fixes that came out of it:**
  - A results summary with a **corrections table**. It covers wrong numbers in already-accepted reports (e.g. 3.5 → 3.3 points; per-seed gaps 0.95/0.90/0.89) and two harness summaries that still state withdrawn claims.
  - `ai_harness/DECISIONS.md` and `RESEARCH_STATUS.md` were updated with a dated "Current state" section. Before this, they still described the project as of 2026-11-22.
  - A small **harness bug fix** (HARNESS-001). `harness.py check` used to fail whenever a later task updated a shared file. It now accepts the latest registered version and still catches tampering.

### Step 9: more seeds (SEED-001, 2026-11-26)
- **Ran:** 7 new seeds (45–51) × 3 heads (sparse and dense with MSE, linear) × levels source/80/90 = 63 runs in 28 minutes. The decision rule was written down before the first run.
- **Pre-registered result (new seeds only; pooled over the 3 levels):**

  | Comparison | Gap | 95% CI | Seeds positive | Verdict |
  | --- | --- | --- | --- | --- |
  | sparse − dense | +0.41 | [0.29, 0.53] | 7/7 (per level 6, 6, 7) | **detected, below 1 point** |
  | sparse − linear | +0.97 | [0.78, 1.15] | 7/7 | detected; ≥ 1 point only on uncompressed images (1.23, borderline) |

- **With all 10 seeds:** the numbers are nearly the same. All 8 pre-registered tests survive a multiple-comparison correction.
- **Exploratory, not pre-registered:**
  - dense − linear is +0.55 points.
  - No change in the sparse − dense gap with compression was detected, consistent with a roughly constant ~0.4-point benefit.
  - The wide heads' advantage over linear narrows toward level 90.
- **First review (REVIEW-006):** *revise*, for wording only:
  - per-level sign counts;
  - marking dense − linear and the compression trend as exploratory;
  - scoping the sparsity claim to k = 512.

  Every number reproduced. After the revision, SEED-001 was **accepted**. A second reviewer then accepted REVIEW-006 itself. It noted one more detail: if all 12 printed tests are corrected together, sparse − dense at L80 only just passes (0.0235 against 0.025). The 8 pre-registered tests pass comfortably.
- **Report:** `ai_harness/artifacts/SEED-001/report.md`.
  - **⚠ Superseded by RETEST-001 (Step 13):** at tuned learning rates on the same seeds, sparse − dense is +0.09 and sparse − linear is +0.02 points. Both lr 1e-3 gaps were mostly learning-rate effects.

### Step 10: clean dictionary-size sweep (MSWEEP-001, 2026-11-26)
- **Ran:**
  - Dictionary sizes M = 512, 1024, 2048 and 4096, with 1 in 4 atoms active at every size (k = M/4).
  - Random-start heads with the reconstruction loss.
  - Seeds 45–51; levels source/80/90.
  - 63 new runs; M = 2048 reused from SEED-001.
  - Pre-registered.
- **Interruption:** the first attempt was killed overnight after 57 runs, with no error (the laptop or app shut down). The remaining 6 runs were resumed the next day. The reviewer confirmed there are no duplicate or corrupted runs.
- **Result (pre-registered; pooled over the 3 levels):**

  | M (k) | Accuracy | vs M = 2048 | Verdict |
  | --- | --- | --- | --- |
  | 512 (128) | 44.33% | −2.95 points | real, ≥ 1 point |
  | 1024 (256) | 46.12% | −1.16 points | real, ≥ 1 point |
  | 2048 (512) | 47.28% | — | — |
  | 4096 (1024) | 47.73% | +0.46 points | real, below 1 point |

  The trend is **+1.14 points per doubling of M** (95% CI 1.07–1.20), at every compression level.
- **Important caveats:**
  - M, the number of active atoms and the parameter count (about 1 M to 8 M) all grow together. So this shows "a bigger dictionary at the same sparsity helps", not "more atoms alone helps".
  - **Training becomes unstable as M grows** at the fixed learning rate (1e-3, tuned at M = 2048). The training loss rose partway through 0/21, 0/21, 15/21 and 21/21 runs for M = 512 → 4096. The best-checkpoint selection keeps the numbers valid, but the small gain above 2048 may be held back by the learning rate. This also affects the M = 2048 heads in the earlier experiments. The reviewer found it.
- **Exploratory:**
  - Gains shrink with each doubling (+1.8, +1.2, +0.5), possibly limited by the learning rate.
  - M = 512 is about 2 points below the linear head.
  - No detected change in the M effect with compression.
- **My mistake:** the pre-registration text counted the tests as 10 when its own rule defines 13. The stricter 13 were used, and the same tests come out significant either way.
- **Review (REVIEW-007):** first *revise*: the reviewer added the instability finding and asked for wording fixes. After the revision, MSWEEP-001 was **accepted**.
- **Report:** `ai_harness/artifacts/MSWEEP-001/report.md`.
  - **⚠ Superseded by RETEST-001 (Step 13):** at tuned learning rates, M4096 beats M2048 by +0.63 points (it was +0.46 here). M = 512 and 1024 were not re-run at tuned rates.

### Step 11: learning-rate check (LR-001, 2026-11-26)
- **Why:** MSWEEP-001's reviewer found that the large dictionary heads diverge late in training at lr 1e-3.
- **Ran:** a **validation-only** check with no ImageNetV2 data, pre-registered before the first run.
  - Heads: sparse M2048 (k 512), sparse M4096 (k 1024) and dense M2048.
  - lr ∈ {1e-3, 3e-4, 1e-4}; levels source/L090; seeds 42–44.
  - 54 runs in 23 minutes.
  - The 12 repeated lr-1e-3 cells reproduced ABL-001 exactly.
- **Result (pre-registered rule):** lr 1e-3 is too high for all three heads.

  | Head | Best lr tried | Validation gain vs 1e-3 | Unstable runs at 1e-3 → lower lr |
  | --- | --- | --- | --- |
  | sparse M2048 | 3e-4 (1e-4 tied) | +0.33 points (marginal) | 4/6 → 0/6 |
  | sparse M4096 | 1e-4 | +1.11 points | 6/6 → 0/6 |
  | dense M2048 | 1e-4 | +1.12 points | 6/6 → 0/6 |

- **Not finished:** for sparse M4096 and dense, accuracy is still rising at 1e-4, the lowest lr tried (+0.45 and +0.60 points over 3e-4). Their best lr is not located yet.
- **Exploratory (validation only):**
  - At a stable lr the sparse advantage over dense **disappears**: −0.19 points at 1e-4, with a CI that touches 0. So SEED-001's "sparsity adds +0.4 points" is consistent with dense being hurt more by the too-high lr.
  - The M4096 − M2048 gap grows from +0.53 to +1.33 points, so MSWEEP-001 probably understates the large-dictionary gain.
  - The linear head was not tested; it also used lr 1e-3.
- **Review (REVIEW-008):** first *revise*. Every number reproduced exactly, but the reviewer found a wrong median (9.5 → 8.5) and an understated grid-edge caveat. After the revision, LR-001 was **accepted**.
- **Report:** `ai_harness/artifacts/LR-001/report.md`.

### Step 12: learning-rate check, part 2, including the linear head (LR-002, 2026-11-26)
- **Why:** LR-001 left the best lr for two heads at the edge of its grid and never checked the linear head.
- **Ran:** a **validation-only** check, pre-registered.
  - Dictionary heads at lr 1e-4, 3e-5 and 1e-5; linear head at 3e-3, 1e-3, 3e-4 and 1e-4.
  - Every run lasted 20 epochs. The lr is constant and each epoch is reseeded, so epochs 1–10 equal a 10-epoch run; both budgets come from one run.
  - 78 runs in 47 minutes.
  - 24 repeated cells reproduced LR-001 and GRID-002 exactly.
- **Result (pre-registered rule):**

  | Head | Setting to use | vs old setting |
  | --- | --- | --- |
  | sparse M2048 | 3e-4, 10 epochs (1e-4 at 20 epochs is +0.28, just under the bar) | +0.33 (LR-001) |
  | sparse M4096 | 1e-4, 10 epochs | +1.11 (LR-001) |
  | dense M2048 | 1e-4, 10 epochs | +1.12 (LR-001) |
  | **linear** | **3e-4, 20 epochs** | **+2.14 points** |

  - Lower lrs (3e-5, 1e-5) are worse even with 20 epochs, so the dictionary heads' best lr is now located, within 20 epochs.
- **Exploratory (validation; selected on the same seeds):**

  | Gap (points) | Old lr 1e-3 | Equal 10 epochs | Equal 20 epochs |
  | --- | --- | --- | --- |
  | sparse M2048 − linear | +1.89 | +0.66 | +0.36 |
  | sparse M2048 − dense | +0.62 | — | +0.00 |
  | sparse M4096 − sparse M2048 | +0.53 | +1.33 | +1.04 |

  The earlier sparse-over-linear advantage was mostly the linear head's bad lr. The residual of about 0.4–0.7 points is below the 1-point tolerance.
- **Review (REVIEW-009):** first *revise*. The first report called the heads "tied", but that compared 10-epoch dictionary heads with a 20-epoch linear head. The revision added equal-budget numbers and a separate post-hoc script. After the revision, LR-002 was **accepted**.
- **Report:** `ai_harness/artifacts/LR-002/report.md`; post-hoc numbers are in `posthoc.md`.

### Step 13: confirmatory ImageNetV2 re-test at tuned learning rates (RETEST-001, 2026-11-26)
- **Why:** every earlier head comparison used lr 1e-3. LR-001/LR-002 showed on validation that this was wrong for every head, so the head claims needed a fair test.
- **Ran:** pre-registered (design, 12-test family and write-up rule in `task.json`, before any run).
  - 4 heads: sparse M2048 k512, sparse M4096 k1024, dense M2048 (all lr 1e-4) and linear (lr 3e-4); **all 20 epochs**.
  - Levels source/80/90; seeds 45–51 (never used for lr choice; same splits as SEED-001); 84 runs in 48 minutes; ImageNetV2 scored once per run.
- **Result (ImageNetV2-source top-1, mean of 7 seeds):**

  | Head | source | level 80 | level 90 |
  | --- | --- | --- | --- |
  | sparse M2048 | 49.29 | 48.45 | 47.10 |
  | **sparse M4096** | **49.90** | **49.11** | **47.72** |
  | dense M2048 | 49.10 | 48.42 | 47.06 |
  | linear | 48.94 | 48.42 | 47.43 |

  | Pre-registered test (points) | Mean | 95% CI | Verdict |
  | --- | --- | --- | --- |
  | sparse M2048 − linear | +0.02 | [−0.25, +0.29] | no detected difference |
  | sparse M2048 − dense | +0.09 | [+0.00, +0.17] | below 1 point; not significant after Holm correction |
  | sparse M4096 − sparse M2048 | +0.63 | [+0.47, +0.80] | robust (7/7, Holm), below 1 point |
  | sparse M4096 − linear | +0.65 | [+0.45, +0.85] | robust (7/7, Holm), below 1 point |
  | cost of level 80, per head | 0.53–0.85 | upper ends 0.90–1.17 | below 1 point on average |
  | cost of level 90, per head | 1.51–2.19 | all above 1 | a meaningful cost for every head |

  - Checks: split digests match SEED-001; no training instability; no head cut off by the 20-epoch budget (median selected epoch 11–15).
  - Exploratory: tuning raised every head by 1.0–2.0 points over the lr 1e-3 runs (linear the most). At level 90 the dictionary heads lose 0.5–0.7 points more than linear, a pattern already seen at lr 1e-3.
- **Caveats:** ImageNetV2 has been scored many times in the project; the CIs cover seed variation only, on the same 10,000 images (image-sampling error not quantified); M, k and parameters are confounded in the M4096 result; k, init and weight decay were not re-tuned at the new lrs.
- **Review (REVIEW-010, `reviewer-20261126-k`):** first *revise*, wording only; every number, the timing and the code reproduced. The fixes: give the CI with the level-80 headline, don't call the M4096 gain "capacity", don't call the level-90 pattern a reversal, and state that the CIs are conditional on the fixed test images. **Process slip:** I edited the report before the reviewer's verdict was recorded, so the ledger refused it. The task was recovered, reclaimed and resubmitted, with the revise verdict written in the recover note. Revision 1 was then **accepted**.
- **Report:** `ai_harness/artifacts/RETEST-001/report.md`.

### Step 14: can tuned weight decay replace the reconstruction loss? (WD-001, 2026-11-27)
- **Why:** ABL-001 found that a 2048-wide head trained with plain cross-entropy (CE) overfits and that the feature-reconstruction (MSE) loss rescues it, but that head had no weight decay. This was the one unrun item of roadmap step 2 ("weight decay"); you approved it ("ok lets do the weight decay").
- **Design** (pre-registered in `task.json` before any run):
  - Two CE-only heads: dense-CE (M 2048, all atoms active) and sparse-CE (M 2048, k 512). Weight decay (coupled L2 in Adam, as the linear head uses) on the encoder and classifier weights and biases only.
  - New wrapper `src/run_wdcheck.py`; your `src/` files are unchanged. At weight decay 0 it reproduced an ABL-001 run exactly.
  - **Phase A (validation only, 144 runs, about 2 h 9 min):** lr {3e-4, 1e-4, 3e-5} x weight decay {0, 1e-3, 1e-2, 1e-1}, budgets 10 or 20 epochs, seeds 42–44, levels source/90.
  - The selection was **locked in the ledger (task WD-001S) before any ImageNetV2 run**.
  - **Phase B (ImageNetV2, 42 runs, about 34 min):** each head at its selected setting, seeds 45–51 x source/80/90. Compared with RETEST-001's MSE-trained heads and linear head on the same seeds and splits. 4 pre-registered tests, Holm-corrected.
- **Selected (validation):** weight decay 1e-3 for both heads, 20 epochs.
  - dense-CE: lr 1e-4. It tied exactly with lr 3e-5 and won on the pre-registered tie-break (lower validation loss).
  - sparse-CE: lr 3e-5, the smallest lr in the grid, and most runs peaked at epoch 19–20 of 20. Both are flagged: the head may be under-trained.
  - Weight decay 1e-2 and 1e-1 were far too strong.
- **Result (ImageNetV2, points, seeds 45–51, pooled over levels):**

  | Pre-registered test | Mean | 95% CI | Verdict |
  | --- | --- | --- | --- |
  | W1 dense-CE + wd − dense-MSE | −0.29 | [−0.41, −0.17] | detected (7/7 seeds below), below the 0.5 and 1.0 tolerances |
  | W2 sparse-CE + wd − sparse-MSE | −1.36 | [−1.52, −1.20] | meaningful: the reconstruction loss gives a benefit weight decay does not |
  | W3 dense-CE + wd − linear | −0.35 | [−0.57, −0.14] | detected, below tolerance |
  | W4 sparse-CE + wd − linear | −1.34 | [−1.63, −1.05] | meaningful |

  - Mean top-1 at source / 80 / 90: dense-CE 48.90 / 48.17 / 46.66; sparse-CE 47.95 / 47.10 / 45.70 (compare Step 13's table).
  - W1's outcome (detected but below tolerance) was not one of the two pre-declared readings; "close, but not all the way" is a post-hoc description.
  - Exploratory: swapping MSE for weight decay shows no detected change in the compression cost (all differences within ±0.21 points, CIs include 0, but wide: up to [−0.51, +0.92] at level 90).
- **Caveats:** sparse-CE may be under-trained (lr edge; a longer budget would be a new, post-hoc experiment). The tuning effort favoured the CE heads (24 candidates vs an lr-only check for the MSE heads), so it does not explain the gap. Coupled L2 is not AdamW. One backbone, M 2048 only. ImageNetV2 has been reused many times.
- **Process notes:**
  - You stopped the process overnight with 29/42 phase-B runs done. The one interrupted run (sparse-CE, level 90, seed 49) was deleted and re-run from scratch; its first 8 epochs match the interrupted attempt exactly.
  - A first attempt at the selection-lock task, **WD-001A**, was refused by the harness (its file paths overlapped WD-001's). It stays `pending` with no work and should be ignored; WD-001S replaced it.
- **Reviews:**
  - **REVIEW-013** (`reviewer-20261127-r`) accepted the selection lock after recomputing it. Cross-reviewed and accepted by `reviewer-20261127-s`.
  - **REVIEW-014** (`reviewer-20261127-t`) accepted WD-001: every number recomputed (with a different p-value method). Cross-reviewed by `reviewer-20261127-u`: accepted; it confirmed every number and the interrupted-run match, and added one wording point (the report says swapping MSE for weight decay "does not change" the compression cost; read it as no *detected* change, since the dense level-90 CI is [−0.51, +0.92] points).
  - Optional wording points left in the locked report (carry the corrected wording into any status or write-up update):
    - the report's "CE heads at or slightly below the MSE heads" on top-5 and training-level accuracy fits dense only; sparse-CE is 0.72–0.84 points below on top-5 and 1.47–1.70 below at the training level;
    - "the sparse gap is the same at every level" means about the same (−1.34 to −1.40; descriptive);
    - the sparse conclusion holds within the pre-registered grid and 20-epoch budget.
- **Report:** `ai_harness/artifacts/WD-001/report.md`.
- **Shared files updated (2026-11-27):** with your OK ("Yes, update them"), COORD-005 added WD-001 to the status page (`COORD-004/status.md` section B5, plus the ABL-001 row in C, section D and a table of the wording slips above in E2b), to the draft write-up (new section 7.4, plus small edits to sections 6, 9 and 10), to `DECISIONS.md` and to `RESEARCH_STATUS.md`, using the corrected wording.
  - REVIEW-015 (`reviewer-20261127-v`) accepted it with every number recomputed and seven optional wording points; cross-reviewed and accepted by `reviewer-20261127-w`, who added one more.
  - COORD-006 applied all eight wording points (no number changed), reviewed and accepted by `reviewer-20261127-x`.

### Step 15: re-tuning the sparse head's loss weight and k (LOSSK-001, 2026-11-27)
- **Why:** the sparse head's reconstruction-loss weight w (1) and its number of active atoms k (512 of 2048) were chosen at lr 1e-3, which turned out to be wrong for every head. WD-001 had shown that the reconstruction loss matters for this head. You approved it ("Yes, run it").
- **Design** (pre-registered in `task.json` before any run):
  - Phase A, validation only: w {0.1, 0.3, 1, 3} × k {256, 512, 1024} on the sparse 2048-atom head at lr 1e-4, 20 epochs, seeds 42–44 × source/level 90 = 72 runs.
  - Rules fixed in advance: switch only if the best setting beats the old one by ≥ 0.3 points in ≥ 5 of 6 cells; re-test on ImageNetV2 only if it beats it by ≥ 0.5 points.
  - Phase B (only if triggered): the chosen setting on seeds 45–51 × source/80/90 (21 runs), compared with RETEST-001's runs: K1 against the old sparse setting and K2 against linear.
- **Phase A result (validation):**
  - Best: **w 3, k 512**, +0.78 points over the old setting (all 6 cells), so the switch rule and the re-test trigger were both met.
  - Accuracy rises with w at every k (59.1 → 59.7 → 60.4 → 61.1% averaged over k). w = 3 was the largest weight tried, so the best weight may be higher ("w edge" flag).
  - k = 256 is worst; k = 512 and 1024 are within 0.1 points of each other.
  - Checks: the old setting reproduced LR-002's runs exactly (6 of 6); no test data was touched.
- **Selection lock:** LOSSK-001S (byte copies of the phase-A selection) was submitted before the first ImageNetV2 run, as for WD-001.
- **Phase B result (ImageNetV2, points, seeds 45–51, pooled over levels):**

  | Test | Mean | 95% CI | Seeds | 1-point tolerance | 0.5-point tolerance |
  | --- | --- | --- | --- | --- | --- |
  | K1: w 3 − old sparse (w 1) | **+0.58** | [+0.35, +0.82] | 7/7 | detected, not meaningful | meaningful |
  | K2: w 3 − linear | **+0.60** | [+0.30, +0.89] | 7/7 | detected, not meaningful | meaningful |

  - Mean top-1 (source / 80 / 90): new sparse 49.71 / 49.05 / 47.83; old sparse 49.29 / 48.45 / 47.10; linear 48.94 / 48.42 / 47.43.
  - Exploratory: +0.67 over dense; no difference from the 4096-atom head (−0.05). Compression cost: no detected difference from the old sparse head or from linear.
- **What it means:**
  - At the 1-point working tolerance the head conclusion ("sparse is no better than linear within tolerance") stands; at 0.5 points the re-tuned sparse head beats linear. The tolerance is the team's decision.
  - **Unequal tuning:** the sparse head has now had a learning-rate search and a 12-setting w/k search. Linear's weight decay was chosen at lr 1e-3, and the dense head's reconstruction weight was never re-tuned. So the 0.6-point gap probably overstates what the sparse dictionary itself contributes.
- **Review (REVIEW-016, `reviewer-20261127-y`):** both LOSSK-001S and LOSSK-001 **accepted** on first review; every number reproduced independently. Eight optional points, to fold in when the shared files are updated:
  - call the 0.6-point gap "likely an overstatement" rather than "an upper bound" (O-1), and the validation-to-test shrinkage "consistent with" selection optimism (O-2);
  - for small w and k ≤ 512 the 20-epoch budget binds, so part of the w trend there may be slower convergence; at k = 1024 the trend still holds (O-3);
  - at k = 1024 and large w fewer than 1024 atoms are actually active (about 870 at w 3 at the selected epoch; O-4, refined by the cross-review);
  - one test row (seed 45, source) already existed when the phase-B analysis script was saved; the reviewer judged this harmless, since the analysis was fixed by `task.json` (O-5);
  - a stray `__pycache__` folder (deleted, O-6), a median-epoch slip (O-7), and two run-settings files that `.gitignore` keeps off GitHub (O-8).
- **Cross-review** (`reviewer-20261127-z`): **accepted** REVIEW-016 after recomputing everything independently. Its main extra point (F-3): at the 0.5-point tolerance, "beats linear" rests on the point estimate alone (+0.60 clears 0.5 by 0.10; the CI's lower end is +0.30, and one seed is only +0.06), so say so if the team picks 0.5. The coordinator deleted the `__pycache__` folder before the cross-review, so its timestamp could no longer be checked (F-2).
- **Report:** `ai_harness/artifacts/LOSSK-001/report.md`. Runner: `src/run_losskcheck.py`.
- **Shared files updated (2026-11-28):** with your OK ("Yes, update them"), COORD-007 added LOSSK-001 to the status page (`COORD-004/status.md` revision 4: new section B6, a note in B3, rows in C and D, and a table of the reviewers' wording points in E2c), to the draft write-up (revision 5: new section 7.5, plus edits to sections 6, 8, 9 and 10), to `DECISIONS.md` ("Update, 2026-11-28") and to `RESEARCH_STATUS.md`. It also copied the two git-ignored run-settings files into `COORD-007/evidence/`.
  - REVIEW-017 (`reviewer-20261128-a`) first said *revise*: every number was right, but two wording points were blocking. (1) At the 0.5-point tolerance **both** readings (+0.58 over the old sparse head and +0.60 over linear) rest on the point estimate only; the CIs go down to +0.35 and +0.30. (2) The draft's conclusion still said the sparse head "does not beat a linear classifier", which contradicted the new section 7.5. Both were fixed, with seven optional points, and the revision was **accepted**.
  - REVIEW-017 was cross-reviewed and accepted by `reviewer-20261128-b`, who found two more small slips: two places gave the CI lower ends in the wrong order (+0.30 belongs to the linear comparison, +0.35 to the old-sparse one), and the draft's conclusion still said "no 2048-wide head beats the linear classifier", which clashed with section 7.5.
  - COORD-008 fixed both, plus two cosmetic points (status page revision 5, draft revision 6; wording only); accepted by `reviewer-20261128-c`. Two tiny nits left as is: in draft 7.3, "linear classifier with the reconstruction weight of 1" could be misread, and section 10's compression clause has no "exploratory" label.

### Step 16: fairness check, giving linear and dense the same extra tuning (FAIR-001, 2026-11-29 to 2026-11-30)
- **Why:** LOSSK-001's +0.60 over linear came after only the sparse head got an extra tuning round. You approved the check ("Yes, run it").
- **Design** (pre-registered in `task.json` before any run):
  - Phase A, validation only, seeds 42–44 × source/level 90, 20 epochs:
    - linear: lr {1e-3, 3e-4, 1e-4} × weight decay {0, 1e-5, 1e-4, 1e-3, 1e-2} (15 settings);
    - dense 2048: reconstruction weight w {0.1, 0.3, 1, 3, 10} at lr 1e-4;
    - sparse 2048: w 10 × k {256, 512, 1024}, added to LOSSK-001's 12 settings.
    - Settings already run by LR-002 or LOSSK-001 were reused; 114 new runs plus 2 sanity runs, which reproduced LR-002 exactly.
  - Same switch rule as before for each head (≥ 0.3 points in ≥ 5 of 6 cells). Phase B re-trains only the heads that switch, on seeds 45–51 × source/80/90, and tests on ImageNetV2.
  - Two confirmatory tests, F1 sparse − linear and F2 sparse − dense, each with its adopted setting.
- **Phase A result (validation):**
  - Linear: weight decay 1e-3 at lr 3e-4, +0.85 points over the old setting (6/6 cells) → switched.
  - Dense: w 10, +1.02 points (6/6) → switched. Accuracy still rises at w 10 ("w edge" flag).
  - Sparse: w 10, k 512 was best, but only +0.26 over w 3 → kept w 3, k 512.
  - Same w, sparse k 512 vs dense: 59.20 / 59.84 (w 0.1), 59.92 / 60.04, 60.65 / 60.65, 61.43 / 61.37, 61.69 / 61.67 (w 10). Once w ≥ 1 the two heads are the same.
- **Selection lock:** FAIR-001S was submitted before the first ImageNetV2 run.
- **Interruption:** phase A was stopped once when the PC was shut down (84 of 114 runs done). The one half-finished run was deleted and redone on resume; the reviewer confirmed there are no duplicate or missing runs.
- **Phase B result (ImageNetV2, points, seeds 45–51, pooled over levels; 42 new runs):**

  | Test | Mean | 95% CI | Seeds | Reading |
  | --- | --- | --- | --- | --- |
  | F1: sparse (w 3) − linear (wd 1e-3) | **−0.20** | [−0.48, +0.08] | 2/7 | not detected |
  | F2: sparse (w 3) − dense (w 10) | **−0.39** | [−0.48, −0.30] | 0/7 | detected (dense better); not meaningful at 1 or 0.5 points |

  - Mean top-1 (source / 80 / 90): linear (new) 49.71 / 49.22 / 48.26; dense (new) 50.14 / 49.38 / 48.24; sparse 49.71 / 49.05 / 47.83.
  - The extra tuning carried over to ImageNetV2: linear +0.80 over its old setting, dense +1.06 (both 7/7).
  - Exploratory (from the review): dense (w 10) − linear = +0.19 [−0.14, +0.52], not detected. Compression cost is unchanged (no head loses less).
- **What it means:**
  - The sparse head's +0.60 over linear was a tuning-budget artifact: linear's own extra tuning gained +0.80. **"Sparse beats linear at a 0.5-point tolerance" is superseded; the head conclusion is again "sparse ≈ linear".** The K1 and K2 measurements themselves stay valid.
  - F2 is lopsided: dense was allowed to move to w 10 and sparse was not (its gain fell just short of the bar). It shows that sparsity does not rescue the head, not that sparsity hurts.
  - What helps a 2048-wide head is a larger reconstruction weight, with or without sparsity.
  - **Caveat (reviewers):** both dictionary heads still improve at w 10, and sparse at w 10 was never tested on ImageNetV2. So "no dictionary head beats linear" holds for w ≤ 10. On validation, both w-10 heads were about +0.55 points above the tuned linear head (selection-optimistic); dense's lead shrank to +0.19 on ImageNetV2. Any gap a larger w opened would be shared by the dense head, so it would come from the reconstruction loss, not sparsity.
- **Review (REVIEW-018, `reviewer-20261130-a`):** both FAIR-001S and FAIR-001 **accepted** on first review; every number, the timing, the lock and the interruption were checked independently. Optional points to fold in when the shared files are updated:
  - **O-1:** the report says the first ImageNetV2 run finished at 00:44:54Z; it was 00:42:54Z (still after the lock).
  - **O-2:** when the analysis scripts were saved, 2 and 4 validation results existed (the report says "one or two"); all were unadoptable lr-1e-3 linear runs.
  - **O-4:** add the dense − linear ImageNetV2 number and the w ≤ 10 caveat above.
  - **O-5:** F1's CI rules out any sparse advantage of 0.08 points or more; F2's CI lies inside ±0.5 points.
  - **O-6:** keep K1 and K2 as measured; supersede only their "beats linear" reading.
  - Also O-3 (a log date in local time), O-7 (label the F2 reading as unscripted by the pre-registration) and O-8 (the grids differ in size).
  - The reviewer's tool environment could not write its report file, so I saved its text verbatim with a note; the reviewer confirmed the copy and submitted.
- **Cross-review** (`reviewer-20261130-b`): **accepted** REVIEW-018 and re-derived F1, F2 and the selections from the raw files. It asks that O-4 be treated as required, not optional, before the sentence "neither dictionary head beats linear" goes into the shared files or the draft.
- **Report:** `ai_harness/artifacts/FAIR-001/report.md`. Runner: `src/run_fairness.py`.
- **Shared files updated (2026-11-30):** with your OK ("Yes, update them"), COORD-009 added FAIR-001 to the status page (`COORD-004/status.md` revision 6: new section B7, notes in B3 and B6, rows in C and D, and a table of the reviewers' points in E2d), to the draft write-up (revision 7: new section 7.6, a rewritten sparse-dictionary conclusion, and edits to sections 6, 7.3, 7.5, 8 and 9), to `DECISIONS.md` ("Update, 2026-11-30") and to `RESEARCH_STATUS.md`.
  - **New post-hoc number (exploratory):** RETEST-001's 4096-atom head, until now called "the most accurate head" (+0.65 over the old linear setting), is **−0.15 points [−0.41, +0.11]** against the re-tuned linear head and −0.34 [−0.64, −0.04] against the re-tuned dense head. Its own loss weight was never re-tuned, so this is labeled post-hoc; it is used only to stop the shared files calling it ahead of linear (`COORD-009/posthoc.md`).
  - REVIEW-019 (`reviewer-20261130-c`) first said *revise*: one wrong sign (a −0.05 that should be +0.05), two contradictions inside the draft (section 7.5 still said sparse "would count as better" at 0.5 points; section 9 still listed linear's weight decay as not re-tuned), one mislabel (the M4096 comparison called "comparable tuning") and over-strong wording ("sparsity does not improve accuracy" → "no detected accuracy benefit"; "sparse and dense are the same" → "match on validation"). All fixed, with seven optional points, and the revision was **accepted**.
  - Cross-review (`reviewer-20261130-d`): **accepted** REVIEW-019, re-derived the numbers from the raw files. Small notes left as is: "equal to dense at each w" could say "within 0.06 points"; the draft's 0.5-point box quotes the level-90 extra loss against the old linear setting; the status page's "not re-tuned" list omits the dictionary heads' zero weight decay; REVIEW-019 misplaced one change in section 6.1 (it is in 6.2).

### Step 17: plan for roadmap step 4, a frozen ResNet-50 backbone (REASON-003, 2026-11-30)
- **Why:** with the sparse question settled on ResNet-18, step 4 is framed as "does the storage result hold on a bigger backbone?". You asked for the plan ("yes draft the plan for the ResNet-50"). Plan only: nothing was run or downloaded.
- **Plan:** `ai_harness/artifacts/REASON-003/plan.md` (revision 1).
  - Backbone: frozen ResNet-50 with torchvision's V1 weights (same training recipe and image pipeline as our ResNet-18 weights); 2048-d features cached at source, level 80 and level 90.
  - Heads: linear (primary) and a dense dictionary head with M = 8192, each with the same 9-setting validation grid (linear: lr × weight decay; dense: lr × reconstruction weight {3, 10, 30}).
  - Validation selection on seeds 42–44, locked before the ImageNetV2 test on seeds 45–51 × source/80/90 (42 test runs).
  - Main readings, per head, on the level-80 cost: "holds" (CI entirely below 1 point), "holds on average, not shown", "does not hold on average", "shown not to hold". The headline uses the linear head and takes the weaker reading if the dense head disagrees. Secondary: dense − linear.
  - Code: a new wrapper `src/run_r50.py`; the user's `src/` stays unchanged. The wrapper must work around four places where ResNet-18 / 512-d is hard-coded, and skip writing the large per-epoch `last.pt`. Two equivalence checks on ResNet-18 must reproduce FAIR-001's runs and test scores exactly before any ResNet-50 run, and the untouched ResNet-50 must score 76.13% (± 0.1 point) on our 50k pool.
  - Resources: a 97.8 MiB weight download; about 3–3.5 h of GPU; about 9 GB of checkpoints, proposed to go to a local folder outside OneDrive.
- **Review (REVIEW-020, `reviewer-20261130-e`):** first *revise*, with two blocking points: (1) the readings did not say how the main claim is decided when the two heads disagree, or what the Holm correction was for; (2) the new test scorer had no check, and the code table missed three hard-coded places. It also found that the trainer would write about 0.9 TB of `last.pt` files at ResNet-50 width (fixed by the save patch) and that the ResNet-18 pipeline reproduces torchvision's published 69.758% exactly (so the ResNet-50 check can be tight). Revision 1 fixed everything and was **accepted**. The reviewer's tools could not save its report, so I transcribed it verbatim and it confirmed the copy.
- **Cross-review** (`reviewer-20261130-f`): **accepted**; it re-checked the code claims in `src/` and wrote a test scorer the plan's way, which matched FAIR-001's ImageNetV2 scores exactly on top-1 and top-5.
- **To fold into the R50-001 pre-registration** (reviewers' optional points): store run paths so that a folder outside the project works; say where the features are written and read; allow device-level ties in the per-run backbone check and run the scorer check on the GPU (CE can differ in the 8th digit); count and fix the timing run; score one backbone-stripped checkpoint in phase 0; state the order of the readings, and state negative readings per head.

### Step 18: roadmap step 4 run, frozen ResNet-50 (R50-001, 2026-11-29 to 2026-11-30)
- **Why:** does the storage result hold on a stronger backbone? You approved the plan with "ok lets get started on ResNet-50 then, can you not do something that would degrade the performance", then chose V1 weights. Decisions: M = 8192, no sparse arm, V1, run folders outside OneDrive.
- **Pre-registered** in `ai_harness/artifacts/R50-001/task.json` before the weight download and any run; the analysis scripts were written before any ResNet-50 result. New wrapper `src/run_r50.py` (your `src/` files unchanged).
- **Phase 0 checks (all passed before any ResNet-50 training):**
  - the wrapper reproduced two FAIR-001 ResNet-18 runs and six FAIR-001 test scores **exactly**;
  - one bug in my own check (it expected 4 re-scored rows instead of 6) was fixed and disclosed; all 6 rows had matched;
  - the untouched ResNet-50 scores 76.144% on our 50k pool (published 76.13%);
  - every split and image digest equals the earlier runs'.
- **Phase A (108 validation-only runs):** linear lr 1e-4 / wd 1e-3 (69.89%); dense lr 3e-5 / w 30 (70.63%). Both sit on a grid edge (dense in the corner, with a median best epoch of 19 of 20 on validation), so the results are conditional on the grids. Locked in R50-001S before the test.
- **Phase B (42 runs, ImageNetV2, seeds 45–51):**

  | | Linear | Dense M8192 |
  | --- | --- | --- |
  | Accuracy at source | 58.85% | 59.53% |
  | Cost of level 80 | **+0.73** [+0.46, +0.99] → "holds" | **+0.54** [+0.42, +0.66] → "holds" |
  | Cost of level 90 | +1.20 [+0.96, +1.44] | +1.33 [+1.19, +1.46] |
  | Same cost on ResNet-18 (FAIR-001), L080 / L090 | 0.48 / 1.45 | 0.76 / 1.90 |

  - Headline: **holds** (both heads). At a 0.5-point tolerance neither head passes on average.
  - Dense − linear: **+0.70** [+0.55, +0.84], all 7 seeds; detected, meaningful only at 0.5 points. On ResNet-18 it was +0.19 (not detected). The dense head has 25 M parameters against linear's 2 M (about 12×; on ResNet-18 the dense head was about 6× linear's size), so this may be capacity. It is a dense head (all atoms active), so it says nothing about sparsity.
  - Exploratory: ResNet-50 is +8.9 to +10.0 points more accurate than ResNet-18. The level-80 cost does not change detectably with the backbone; the level-90 cost is clearly smaller only for the dense head (which also changed width).
  - ResNet-50's features have about 4× smaller per-element variance, so the reconstruction weight w is not comparable across backbones (w 30 on ResNet-50 ≈ w 7 on ResNet-18 in loss size).
- **Resources:** 152 training runs, about 3.6 h of GPU; 9.0 GB of checkpoints and features in `C:/Users/ericw/ai360_runs/R50-001` (outside OneDrive). Report: `ai_harness/artifacts/R50-001/report.md`.
- **Review (REVIEW-021, `reviewer-20261130-g`):** both R50-001S and R50-001 **accepted** on first review, no blocking points. It recomputed every number independently (including the ResNet-50 score from the raw features, and re-scored four checkpoints on the CPU) and all matched. Optional points to carry into the status page and the draft: say the linear result "holds, narrowly"; add the capacity ratio (about 12× on ResNet-50 vs about 6× on ResNet-18) and that the change in dense − linear between backbones is untested; describe dense − linear as "detected, meaningful at 0.5 but not 1.0 points"; soften the level-90 backbone comparison for linear. The reviewer's tools could not save its report, so I transcribed it verbatim and it confirmed the copy.
- **Added to the shared files** (COORD-010, at your "Yes, update them"): status page revision 7 (new B8 and E2e), draft revision 8 (new section 7.7 and updates to sections 2, 5, 6, 8, 9, 10), `DECISIONS.md` and `RESEARCH_STATUS.md`. Accepted by REVIEW-023 (`reviewer-20261130-i`) with no blocking points; it traced every number. While setting up that review I accidentally overwrote another session's `ai_harness/artifacts/REVIEW-022/task.json` (the GPU-fleet review) and restored it from the ledger's copy (same content; formatting may differ).
- **Cross-review** (`reviewer-20261130-h`): **accepted**; it re-derived P1–P4, S1, both selections and the timing itself. It corrected one optional point of the review: the ResNet-18 linear head has 0.51 M parameters (512 → 1000), not 2.05 M, so the capacity ratio there is about 6×, not 1.5×.

### Step 19: ResNet-34, compute cost, the 18 / 34 / 50 report and the input-side SAE question (2026-11-30 to 2026-12-01)
- **Why:** you asked for "the report for the backbone of 18, 34, 50 … performance vs their cost in computation power … and their accuracy". ResNet-34 had never been run.
- **ResNet-34 (R34-001, accepted by REVIEW-026, which recomputed its results and re-scored four checkpoints):**
  - **Setup:** the R50-001 design on a frozen ResNet-34 V1, with linear and dense M2048 heads, run with the new general script `src/run_backbone.py`.
  - **Checks:** the script reproduced FAIR-001 exactly; the untouched ResNet-34 scores 73.28% (published 73.31%).
  - **Selected settings:** linear lr 3e-4 / wd 1e-3 and dense lr 1e-4 / w 10, both inside the grid.
  - **Level-80 cost:** linear +0.64 [+0.40, +0.87] ("holds"); dense +0.78 [+0.50, +1.05] ("holds on average, not shown"). Headline: "holds on average, not shown".
  - **Level 90:** about 1.4 to 1.5.
  - **Dense − linear:** +0.54.
  - **Run:** 152 runs, about 1.7 h including extraction.
  - **Process slip:** my first lock submit was refused (a file outside its folder). Phase B had not started; I fixed it and only then ran the test.
- **Compute cost (BENCH-001, accepted after one round of wording fixes):**
  - **GPU forward speed** for ResNet-18 / 34 / 50 / 101 / 152: 2,656 / 1,510 / 843 / 461 / 317 images/s.
  - **Our pipeline:** feature extraction is CPU-bound, so it grows only about 1.3× from ResNet-18 to ResNet-50 (at source). Head training depends on the feature width.
  - **Whole experiment:** about 1.6 / 1.7 / 3.6 h including extraction.
- **The 18 / 34 / 50 report** ([`ai_harness/artifacts/WRITE-003/backbone_report.md`](ai_harness/artifacts/WRITE-003/backbone_report.md); accepted by REVIEW-029 after one round of wording fixes, which recomputed every number):
  - The storage result holds on average on all three backbones (0.5–0.8 points at 50:1). Pre-declared headlines: ResNet-50 holds; ResNet-34 and ResNet-18 (post hoc) hold on average, not shown.
  - A bigger backbone adds about +5 and then +4 points.
- **Your point on input-side SAE scores:** the report now has a section 5.
  - It quantifies the ResNet-18 feature-side sparse SAE results (no better than a comparably tuned linear head, −0.20; no detected benefit from top-k sparsity; it does not lower the storage cost).
  - It explains why the input-side vs feature-side comparison is still open: no input-side SAE exists in the project, and a fair test needs a new pipeline and its own design.
- **ResNet-50 V2 plan** (REASON-004, accepted after one revise): linear vs dense vs sparse-dictionary heads on the V2 backbone, about 7–7.5 h of GPU. **Not run; waiting for your go-ahead.**
- **Not committed or pushed yet.**

## 3. What we can and cannot claim

**Can claim** (measured, reviewed):
- **Storage cost (RETEST-001, tuned lrs):** storing the 45k training images at JPEG quality 20 (50.3:1 against raw pixels; 89.8% smaller than the stored ImageNet files, a saving that includes stripped metadata) costs a mean of 0.5–0.85 points of ImageNetV2 accuracy for a head on frozen ResNet-18 features. The 95% CIs lie below 1 point for the linear and dense heads but reach 1.08–1.17 for the sparse heads. At quality 10 (86:1) it costs 1.5–2.2 points.
- **The sparse-dictionary head is no better than a tuned linear head within the 1-point tolerance** (RETEST-001): +0.02 points, no detected difference. Top-k sparsity at equal width adds +0.09 points, below the tolerance and not robust to multiplicity.
  - With its loss weight also re-tuned (LOSSK-001), the sparse head was +0.60 points above the old linear setting. After linear and dense got comparable tuning (FAIR-001), **sparse − linear is −0.20 points [−0.48, +0.08], not detected**: the gap was a tuning artifact. With the reconstruction weight tuned, sparse and dense are equal on validation at each w ≥ 1, and the re-tuned dense head (w 10) is not detectably better than the re-tuned linear head on ImageNetV2 (+0.19, exploratory). Both dictionary heads still improve at w 10, so this holds for w ≤ 10.
- **The 4096-atom head (k = 1024) is the most accurate**, by +0.63 over the 2048-atom head and +0.65 over linear (robust, all 7 seeds), but below the 1-point tolerance. M, k and the parameter count double together, so this does not show that more atoms, or sparsity, are what helps.
- **lr 1e-3 was a poor setting for every head** (LR-001, LR-002, confirmed on ImageNetV2 by RETEST-001): tuning raised every head by 1.0–2.0 points.
- **Tuned weight decay does not fully replace the reconstruction loss** (WD-001, confirmatory): a CE-only 2048-wide head with tuned weight decay is 0.29 points below the MSE-trained head for the dense head (detected, below tolerance) and 1.36 points below for the sparse head (meaningful, within the pre-registered grid and 20-epoch budget). Neither weight-decay head beats linear.
- **Superseded (correct as measured at lr 1e-3, but lr-conditional):** "sparse beats linear by about 1 point" (GRID-002, SEED-001), "sparsity adds about 0.4 points" (SEED-001) and "the reconstruction loss is what lets a wide head beat linear" (ABL-001), which also rested on comparisons with the under-tuned linear head.

**Cannot claim:**
- **Training from compressed data alone.** The backbone was pretrained on original ImageNet; only the head was trained on compressed data.
- **"Sparse dictionaries make training robust to compression."** No component reduced the accuracy drop.
- **"98% accuracy at 50:1"** in absolute terms. Heads reach about 46–54% against 57% for the original classifier. Relative to each head's own uncompressed accuracy, level 80 retains about 98%, within noise.
- **"More available atoms, with everything else equal, helps."** A larger dictionary at a fixed active fraction helps (MSWEEP-001: +1.1 points per doubling at lr 1e-3; RETEST-001: +0.63 for 4096 vs 2048 at tuned rates), but M, k and the parameter count rise together.
- **"The sparse dictionary is a better head."** At tuned learning rates it ties linear (+0.02) and dense (+0.09). With its loss weight re-tuned it is +0.60 above linear, but below the 1-point tolerance and with more tuning than linear or dense received.
- **"The reconstruction loss makes a head better than linear."** It only makes the wide head as good as linear; without it (even with tuned weight decay) the wide heads fall below linear (WD-001).

**Caveats:**
- ImageNetV2 results guided which experiment to run next, though no settings were tuned on it.
- Test CIs cover seed-to-seed variation on one fixed set of 10,000 test images; the image-sampling component was not quantified (REVIEW-010 S-4).
- 29 duplicate images with conflicting labels exist in the ImageNet-val pool. They affect validation only.
- Effects under 1 point are below the project's own tolerance, even when statistically detected.

## 4. How to reproduce (from `Final Project`, `ai360` env)

```powershell
cd src
python -B -u run_grid.py features      # ~31 min: cache ResNet-18 features, 8 levels x (50k pool + 10k test)
python -B -u run_grid.py tune          # ~15 min: validation-only tuning -> runs/GRID-001/tuned.json
python -B -u run_grid.py grid          # ~39 min: 72 runs + ImageNetV2 test
python -B -u run_grid.py msweep        # ~26 min
python -B -u run_grid.py reference     # original ImageNet classifier on the test features
python -B -u run_grid.py summary
python -B -u run_grid_xavier.py freeze; python -B -u run_grid_xavier.py grid; python -B -u run_grid_xavier.py summary   # ~40 min
python -B -u run_ablation.py grid; python -B -u run_ablation.py summary                                               # ~30 min
python -B -u run_seeds.py grid; python -B -u run_seeds.py summary                                                     # ~28 min
python -B -u run_msweep.py grid; python -B -u run_msweep.py summary                                                   # ~25 min
python -B -u run_lrcheck.py grid                                                                                       # ~23 min, validation only
python -B -u run_lrcheck2.py grid                                                                                      # ~47 min, validation only
python -B -u run_retest.py grid                                                                                        # ~48 min, ImageNetV2 re-test
python -B -u run_wdcheck.py sanity; python -B -u run_wdcheck.py val                                                    # ~2 h 10 min, validation only
python -B -u run_wdcheck.py test                                                                                       # ~34 min, needs ai_harness/artifacts/WD-001/selected.json
cd ..
python -B -u src/build_jpeg_dataset.py Datasets/imagenet-1k runs/GRID-001/jpeg_variants --levels 20 60 80 85 90 95 100 --splits val   # ~90 min CPU
python -B ai_harness/artifacts/GRID-001/pixel_check.py
python -B ai_harness/artifacts/GRID-001/analyze.py      # likewise GRID-002, ABL-001, SEED-001, MSWEEP-001, LR-001, LR-002, RETEST-001, WD-001 (plus WD-001/analyze_val.py)
```

- **Resuming:** every phase skips runs that already finished (it checks for `done.json`).
- **Warning:** the `analyze.py` scripts overwrite `analysis.md`/`analysis.json` next to themselves. Those files are recorded in the harness ledger, so copy the script elsewhere before experimenting with it.

## 5. Where things are

| Path | Contents | Size |
| --- | --- | --- |
| `runs/GRID-001/` | `results.csv` and `summary.csv` (all numbers), tuning files, cached features, checkpoints, JPEG variants with `manifest.csv` | about 14 GB + 5.3 GB of JPEG variants |
| `runs/GRID-002/`, `runs/ABL-001/`, `runs/SEED-001/`, `runs/MSWEEP-001/`, `runs/LR-001/`, `runs/LR-002/`, `runs/RETEST-001/`, `runs/WD-001/` | Results and `best.pt` checkpoints (`last.pt` deleted). The LR-001/LR-002/RETEST-001/WD-001 `done.json` files also hold the per-epoch history; RETEST-001's `results.csv` has no lr column, so join on `done.json`. | 2.7, 3.2, 2.3, 3.3, 3.1, 3.2, 3.7 and 10 GB |
| `runs/ENG-004/`, `runs/ENG-005/` | The pilot runs | small |
| `ai_harness/artifacts/<TASK>/` | Report, logs and analysis for every task | small |
| `ai_harness/artifacts/COORD-004/status.md` | **One-page list of accepted results and corrections** (replaces `COORD-002/status.md`, kept as history) | small |

- All of this lives inside OneDrive. Only the small files are on GitHub.
- About 7 GB of `last.pt` files in `runs/GRID-001` could be deleted if space is needed. Nothing has been deleted without approval.

## 6. Team coordination (the harness)

- **What it is:** a local task ledger.
  - Start with `AGENTS.md`, `ai_harness/START_HERE.md` and the "Current state, 2026-11-26" section of `ai_harness/DECISIONS.md`.
  - `py ai_harness/harness.py status` shows the queue.
  - `py ai_harness/harness.py check` verifies every submitted file's checksum.
- **State on 2026-11-30:**
  - 63 tasks done (27 new since 2026-11-27: WD-001S, REVIEW-013, WD-001, REVIEW-014, COORD-005, REVIEW-015, COORD-006, LOSSK-001S, LOSSK-001, REVIEW-016, COORD-007, REVIEW-017, COORD-008, FAIR-001S, FAIR-001, REVIEW-018, COORD-009, REVIEW-019, REASON-003, REVIEW-020, R50-001S, R50-001, REVIEW-021, COORD-010, REVIEW-023, COORD-011, REVIEW-024); nothing of ours in review. Active: R101-001 (Codex, preparing the ResNet-101 server package) and R101-FLEET-001 (added by the GPU-manager session).
  - SEED-001, MSWEEP-001, LR-001, LR-002, RETEST-001, COORD-004, COORD-005, COORD-006, WRITE-001, WRITE-002, WD-001S, WD-001, LOSSK-001S, LOSSK-001, COORD-007, COORD-008, FAIR-001S, FAIR-001, COORD-009, REASON-003, R50-001S, R50-001, COORD-010, COORD-011, REVIEW-006 to REVIEW-021, REVIEW-023 and REVIEW-024 accepted (REVIEW-022 is the GPU-fleet session's own review).
  - **WD-001A** is an empty `pending` entry (a refused first attempt at the WD-001 selection lock); ignore it. The harness cannot close a pending task.
  - **WD-001 (weight-decay check):** accepted on first review (REVIEW-014, no substantive findings); its selection lock WD-001S was reviewed separately (REVIEW-013). Both reviews were cross-reviewed. Small known slips: REVIEW-013 says it had not submitted itself, which was true when written (it submitted afterwards at the coordinator's request); REVIEW-013 O-1 notes the WD-001 analysis scripts were last saved 10 s after the first of 144 validation runs finished (the rule was already fixed in `task.json`).
  - **COORD-005 / COORD-006 (WD-001 added to the shared files and the draft):** accepted on first review (REVIEW-015, no substantive findings, cross-reviewed); its optional wording points were applied in COORD-006 and accepted. The COORD-005 copies of the four files are superseded by COORD-006's (`harness.py check` lists them).
  - **WRITE-001 (draft write-up):** REVIEW-012 (`reviewer-20261126-o`) checked every number (all correct) and first asked for nine wording fixes: overstatements, where the learning rates came from, the per-level M4096 margin, the 0.5-point tolerance box, the JPEG encoding resolution, and the 98% target (not met). Revision 1 was accepted.
  - **Cross-review of REVIEW-012** (`reviewer-20261126-p`, accepted) found that REVIEW-012's suggested wording had put one factual error into the accepted draft: it called ImageNetV2 "never-compressed", but its files are JPEGs (used as distributed, never re-compressed by us). It also found small imprecisions (duplicate-group counts, what was inspected, "per model pair"). These were fixed in **draft revision 2 (WRITE-002)**, accepted by `reviewer-20261126-q`; WRITE-002's copy of `report_draft.md` supersedes WRITE-001's.
    - Small known slips left as is: REVIEW-012 cites `compress_jpeg.py` line 49 for the quality formula (it is line 51) and computed retention from rounded means (98.28–98.93% unrounded; the 98.3–98.9% range is unchanged). Its re-review addendum has no note on who wrote it, and its acceptance came 31 s after resubmission; `reviewer-20261126-p` re-checked the revision independently. The draft says twice that Tang et al. was abstract-only.
  - **COORD-004 (status refresh):** REVIEW-011 (`reviewer-20261126-m`) first asked for wording fixes. They made "ties" into "no detected difference", limited the compression-tolerance statement to the four re-tested heads, and kept the 1-point tolerance listed as not finalized. This time the reviewer recorded its verdict before any edit. Revision 1 was accepted.
    - Known nit, accepted as is: RESEARCH_STATUS.md's "Accepted since" table says lr 1e-3 "was poor for every head"; it means every head tested (the Xavier-initialized ones). The status page and DECISIONS.md have the precise wording.
  - **Small known slips in COORD-004, found by `reviewer-20261126-n` (cross-review of REVIEW-011); none changes a number or decision:**
    - `COORD-004/status.md` B3's heading says RETEST-001 "supersedes all lr-1e-3 head comparisons". Read it as "all lr-1e-3 comparisons among Xavier-initialized heads": section C correctly keeps the GRID-001 inherited-fc ranking and the ABL-001 CE-only result "as measured, not re-tested".
    - DECISIONS.md "Still open" cites status.md D for every item, but the write-up, the plot and end-to-end fine-tuning come from Section 7 of this file.
    - DECISIONS.md calls the sparse-head question "settled", which rests on the 1.0-point working tolerance. That tolerance is not finalized; under a 0.5-point tolerance, sparse M4096 − linear (+0.65, robust) would count as meaningful.
    - status.md D's "not re-tuned" list omits the dictionary heads' zero weight decay (LR-002 caveat 3).
  - **Small known slips in REVIEW-011:** its addendum's 05:34:00Z report time can no longer be checked (the file was rewritten for the addendum), and it does not mention that its acceptance came 23 s after COORD-004's resubmission (the hash check still ran).
  - **Small known slips in REVIEW-008, found by `reviewer-20261126-h`; none changes a decision:**
    - Of 4 tied-maximum runs, 2 kept the later epoch, not the earlier one; all 4 follow the "top-1 then CE" rule.
    - Dense source − L090 at lr 1e-3 is 8.21 points, not 8.22. This figure was copied into LR-001's report.
    - The sparse M2048 "plateau" holds only within the 10-epoch budget.
  - **Small known slips in LR-002 / REVIEW-009, none changes a decision:**
    - LR-002 says switching the dictionary heads to 20 epochs has a validation "cost of −0.02 to +0.30 pp". It is a *gain* of +0.02 to +0.30 (found by `reviewer-20261126-i`).
    - REVIEW-009's "removes about 1.2–1.5 pp" credits the linear lr fix alone, but the sparse head's lr also changed (found by `reviewer-20261126-j`).
    - REVIEW-009 counted 4 exact-tie windows; there are 2 more in the LR-001 histories.
    - `reviewer-20261126-i` accepted LR-002's revision 46 s after resubmission. It had verified hashes and every post-hoc number against its earlier recompute; that acceptance was not independently re-checked.
  - **RETEST-001 process slip:** the coordinator edited the report before REVIEW-010's *revise* verdict was recorded, so the ledger refused the verdict. The task was recovered (the reason note records the revise), reclaimed, resubmitted and then accepted. Lesson: wait for the reviewer's verdict to be recorded before editing submitted files.
    - More precisely (found by `reviewer-20261126-l`): the edits (analyze.py at 21:55:12 local) came before REVIEW-010 was even submitted (21:56:39 local), not just before the verdict.
    - REVIEW-010 presents the lr 1e-3 cost differences +0.53 and +0.37 as new; they were already in SEED-001's report (from REVIEW-006). Only the sparse M4096 − linear figure (+0.23) is new.
  - REPRO-001, REVIEW-001, SYNTH-001 and LIT-002 have never been claimed. LIT-002 is verifying the "Diverse Dictionary Learning" citation in `src/`.
- **Known stale text:**
  - The one-line ledger summaries of ABL-001 and GRID-002 still state claims that were later withdrawn.
  - The ledger summaries and reports of GRID-002, ABL-001, SEED-001 and MSWEEP-001 state head comparisons at lr 1e-3, now superseded by RETEST-001.
  - `COORD-002/status.md` and the "Previous state, 2026-11-25" section of `DECISIONS.md` predate the lr checks; they are kept as history.
  - Use `COORD-004/status.md`, the RETEST-001 report and Section 3 of this file instead.
- **LOSSK-001 / LOSSK-001S (loss weight and k):** accepted on first review (REVIEW-016, `reviewer-20261127-y`, no blocking findings), cross-reviewed by `reviewer-20261127-z`.
- **COORD-007 (LOSSK-001 added to the shared files and the draft):** first *revise* (REVIEW-017, two wording points), then accepted after revision 1. COORD-008 then fixed two small slips found in the cross-review (accepted). The latest copies of the four files are COORD-008's (status page, draft) and COORD-007's (`DECISIONS.md`, `RESEARCH_STATUS.md`); `harness.py check` lists the superseded ones.
- **FAIR-001 / FAIR-001S (fairness check):** accepted on first review (REVIEW-018, `reviewer-20261130-a`, no blocking findings), cross-reviewed by `reviewer-20261130-b`.
- **COORD-009 (FAIR-001 added to the shared files and the draft):** first *revise* (REVIEW-019), then accepted after revision 1; REVIEW-019 cross-reviewed by `reviewer-20261130-d`. COORD-009's copies of the four files supersede COORD-007's and COORD-008's (`harness.py check` lists them).
- **Reviewer agents:** forty so far, `reviewer-20261125-a` to `-d`, `reviewer-20261126-e` to `-q`, `reviewer-20261127-r` to `-z`, `reviewer-20261128-a` to `-c` and `reviewer-20261130-a` to `-k`. They also cross-reviewed each other's reports. A task is never accepted by the agent that wrote it.

## 7. Next steps

The experiments have answered the project's two questions:
- **Storage:** training a head on JPEG q20 copies (50:1, about 90% fewer bytes) costs under 1 point of ImageNetV2 accuracy on average; q10 (86:1) costs about 2 points.
- **Sparse dictionary:** with comparable tuning it is no better than a linear head (FAIR-001: −0.20 points, not detected) and no better than a dense head of the same width. What helps a wide head is the reconstruction loss and its weight, not sparsity. The 4096-atom dictionary was +0.6 points ahead of linear at the old settings (RETEST-001), but linear has since gained +0.8 from its own tuning.

**Done:** the shared status files and the draft are up to date as of FAIR-001 (COORD-004 on 2026-11-26; COORD-005 and COORD-006 on 2026-11-27; COORD-007 and COORD-008 on 2026-11-28; COORD-009 on 2026-11-30; all reviewed and accepted).

**Done:** the weight-decay check (WD-001, Step 14), completing roadmap step 2.

**Done:** everything up to Step 14 was pushed to GitHub in commit `e84b138` (2026-11-27).

**Done:** the loss-weight and k check (LOSSK-001, Step 15): w 3 adopted, +0.58 over the old sparse setting and +0.60 over linear on ImageNetV2. Accepted after review and added to the shared files and the draft (COORD-007, COORD-008); pushed to GitHub on 2026-11-29.

**Done:** a reviewed draft of the write-up, [`ai_harness/artifacts/WRITE-001/report_draft.md`](ai_harness/artifacts/WRITE-001/report_draft.md) (WRITE-001 and its revision 2, WRITE-002; revisions 3 and 4, COORD-005 and COORD-006, add WD-001 as section 7.4; revisions 5 and 6, COORD-007 and COORD-008, add LOSSK-001 as section 7.5; revision 7, COORD-009, adds FAIR-001 as section 7.6; all accepted after independent review). It follows the course template's section order and adds results, discussion, limitations and conclusion. Every number is checked against the accepted reports.

**Done:** the fairness check (FAIR-001, Step 16): with comparable tuning the sparse head's edge over linear disappears (−0.20, not detected). Roadmap step 3 is finished. Accepted after review, added to the shared files and the draft (COORD-009, draft section 7.6), and pushed to GitHub on 2026-11-30.

**Recommended next: the team decisions below** (the tolerance no longer changes the sparse-head reading, so it matters only for the storage results).
- **Optional, post-hoc (about 15 min of GPU):** test sparse w 10, k 512 on ImageNetV2 (21 runs), so the "w ≤ 10" claim covers both dictionary heads. It would be labeled exploratory, since it was not the adopted setting.

**Step 4 (bigger backbone): a reviewed plan is ready** (REASON-003, Step 17, `ai_harness/artifacts/REASON-003/plan.md`). Before anything runs, it needs your answers to five decisions (plan section 8): D0 go / no go (97.8 MiB download, about 3–3.5 h of GPU); D1 dictionary width (M 8192 recommended, or 2048); D2 the optional sparse arm (leave out, recommended; then step 4 says nothing about sparsity); D3 weights (V1 recommended); D4 where checkpoints go (a local folder outside OneDrive recommended, or `runs/` with OneDrive paused). Then R50-001 is pre-registered and run.
- **Your decisions (2026-11-29):** go; M = 8192; no sparse arm; **V1 weights**; checkpoints outside OneDrive (you asked for choices that do not lower accuracy, and V1 vs V2 was the only choice where they could).
- **Done (2026-11-30):** R50-001 ran and was accepted (Step 18): the storage result holds on ResNet-50. It is now in the status page (revision 7, section B8), the draft (revision 8, section 7.7), `DECISIONS.md` and `RESEARCH_STATUS.md` (COORD-010, accepted by REVIEW-023; wording fixes in COORD-011, accepted by REVIEW-024, which was cross-reviewed). Two tiny wording leftovers for the next update: `DECISIONS.md`'s "Accepted results" row still says status revision 7 (now 8), and the draft's revision-9 log says "no number changed" although two ResNet-50 retention figures were added; and the draft section 9 retention range (98.3–98.9%, RETEST-001) could name its source next to FAIR-001's 99.03 / 98.48% (cross-review note). Not yet committed or pushed.
- **ResNet-101 (R101-001):** Codex is preparing the same design as a package for the school GPU server; I review it before you upload it.

**Framing note:** the plan frames step 4 as "does the result hold on a bigger backbone?" rather than "optimize the SAE". With comparable tuning the sparse head is no better than a plain linear head (FAIR-001), so "optimize the SAE" has little left to optimize on this backbone.

**Next steps for the team (only you can do these; they can run in parallel with the experiment):**
1. **Decide the accuracy tolerance** (draft section 6.4). The draft uses 1.0 point; its box lists exactly what changes at 0.5.
2. **Fill in the placeholders:** names and student IDs, timeline and division of work (Appendix A).
3. **Read and summarize** the four `references.bib` entries the literature audit never inspected (`friedland2020impact`, `kuchnik2021progressive`, `pistono2020training`, `yang2024probing`), or drop them.
4. **Verify `proposed_references.bib`** (9 standard references entered from memory) before adding them to `references.bib`.
5. **Move the text into `AI360_Project_Proposal_Template.tex`** and cut the proposal version to the template's 4-page limit.

**Also open (optional, in order of value for the write-up):**
1. **Storage-vs-accuracy plot** for the report. It needs matplotlib, which is not installed; ask before adding it.
2. **A paired bootstrap over test images** (no training, a few minutes): re-score RETEST-001's 84 `best.pt` files, keep per-image correctness, and add image-sampling error to the CIs (REVIEW-010 S-4). The most fragile result is sparse − dense.
3. **A fixed-k arm and a dense M4096 control** (about 1 hour of GPU) to separate available atoms M, active atoms k and parameter count in the M4096 result: for example k = 256 at M = 1024, 2048 and 4096, at tuned rates. Only worth it if the team wants to make a dictionary-size claim.
4. **Precision/recall/F1** from the saved checkpoints (no retraining), if the course asks for more than top-1/top-5.
5. **A longer budget (or an lr between 3e-5 and 1e-4) for the sparse weight-decay head** (about 30 min of GPU), to see whether its 1.36-point gap to the reconstruction-loss head shrinks once it is no longer under-trained. This would be post-hoc; only worth it if the team wants to say more about why the reconstruction loss helps.
6. **End-to-end fine-tuning** of the whole ResNet on compressed images: a different and larger claim (learning from compressed data, not just training a head), and the team's decision.
7. **ResNet-50 with the V2 weights** (your note, 2026-11-29: an extra to explore only if the core of the project finishes early). The main ResNet-50 check uses torchvision's V1 weights (76.1%; same training recipe and image pipeline as our ResNet-18), so only the model size changes. V2 (about 80.9%) was trained with a different recipe: 600 epochs, heavy augmentation (TrivialAugment, random erasing, mixup, cutmix), label smoothing and weight averaging. It also expects a resize of 232 instead of our 256, which needs a separate image transform and a new feature extraction. A V2 run would show whether a stronger but differently trained backbone changes the JPEG cost. Because size and recipe change together, it would be labeled exploratory. Cost: another ~98 MiB download and about 3–3.5 h of GPU (the R50-001 design with V2 features).

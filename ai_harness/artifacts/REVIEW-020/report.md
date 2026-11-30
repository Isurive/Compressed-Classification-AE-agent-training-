> **Transcription note (coordinator `claude-orient-20261122-a`, 2026-11-30):** the reviewer's tool environment did not allow it to write this file, so it returned the text and the coordinator saved it verbatim below, as for earlier reviews. The reviewer wrote the four check files itself and is asked to verify this copy before submitting.

# REVIEW-020: independent review of REASON-003 (plan for the frozen ResNet-50 storage check)

Reviewer: `reviewer-20261130-e` (role reviewer). Date: 2026-11-30 UTC. Read-only outside this folder. No training, GPU use or downloads. The two check scripts ran on the CPU and used only the locally cached ResNet-18 weights and `runs/GRID-001/features`.

## Verdict

**REASON-003: revise.** The design isolates the backbone well. Every factual claim I could check is correct, and the wrapper approach is feasible without editing the user's `src/` files. Two things must be fixed before R50-001 is pre-registered from sections 4–5 "verbatim". Both are small.
- **B-1:** the pre-declared readings do not yet say how the main claim is decided.
- **B-2:** the new test scorer produces the primary metric but no sanity check covers it, and the code table is incomplete in three places.

Everything else is optional (O-1 to O-12).

## 1. Claim scope and isolation (check 1)

- **Same as RETEST-001 and FAIR-001:**
  - splits: `run_grid.pool_split` → `image_data.training_splits`, which does not depend on the backbone;
  - seeds 42–44 and 45–51; levels source, 80 and 90; validation at the training level; test on the original ImageNetV2 files;
  - batch 128, 20 epochs, constant Adam lr, per-epoch reseeding, best epoch by validation top-1 then CE;
  - phase A cells (seeds 42–44 × source/L090), the same as LR-002, LOSSK-001 and FAIR-001.
- **Preprocessing.** `image_data.ImageView` applies `ResNet18_Weights.IMAGENET1K_V1.transforms()`. I checked locally that its `vars()` equal ResNet-50 V1's: resize 256, crop 224, bilinear, antialias True, same mean and std. The category lists, which `reference_ids` uses, are identical too. So the cached images go through exactly the right pipeline for V1.
- **Claim scope** (§1) is stated correctly. It is a downstream-head claim on a frozen backbone pretrained on original ImageNet. Two backbones are more evidence, not a law. End-to-end training is out of scope. The byte figures do carry over unchanged.
- **Confounds that remain only partly labeled** (O-6): the dense width M changes with the backbone, and the ResNet-18 comparison heads came from different tuning grids.

## 2. Code-approach table against `src/` (check 2)

What I read:
- `sparse_workflow.py`: `new_parts`, `restore_predictor`, `restore_training_parts`, `evaluate`, `_fit`, `maybe_cache`;
- `run_grid.py`: the whole file;
- `baseline_head.py`: `FrozenFeatures`, `evaluate`;
- `image_data.py`: `ImageView`, `reference_ids`;
- `resnet18_sparse_ae.py`: `SparseDictionaryAE`, `sparse_codes`;
- the precedents `run_wdcheck.py` and `run_fairness.py`.

### 2.1 The four listed rows are correct and feasible

**`cmd_features` / `FrozenFeatures`**
- ResNet-18 is hard-coded (`resnet18(weights=WEIGHTS)`), so an own extractor is needed. See B-2(b) for the `extract` interface.

**`sw.new_parts`**
- It hard-codes `resnet18(...)` and `SparseDictionaryAE(512, ...)`.
- `_fit` looks `new_parts` up in the module globals at call time, so a temporary replacement works. `run_wdcheck.py` does exactly this and restores it in a `finally` block.
- The rest of `_fit` works at any width: `initialize_fc` (xavier), `evaluate` (teacher applied to the features), `predictor_state`, and the `teacher.out_features != 1000` check.
- `restore_training_parts` hard-codes 512, but it is used only when resuming. These runs never resume: a partial run is deleted and redone.

**`rg.train_linear`**
- It hard-codes `nn.Linear(512, ...)` and a ResNet-18 teacher, and reads the `LR` and `EPOCHS` module globals.
- A copy that reads the width from the features is feasible. `baseline_head.evaluate` works at any width, because `batch_features` returns 2-D inputs unchanged.

**`rg.predictor` / `sw.restore_predictor`**
- `restore_predictor` builds `resnet18(weights=None)` and then does a strict `load_state_dict`. The ResNet-50 `best.pt` contains ResNet-50 `backbone.*` keys, so loading fails.
- The linear branch hard-codes `nn.Linear(512, ...)`.
- Rebuilding only the head from `encoder.*`, `center` and `fc.*` is feasible.

### 2.2 Missing from the table (part of B-2)

- **(a) Feature paths are module globals.**
  - `run_grid.cache_for` → `pool_features`, and `test_features`, read `run_grid.FEATURES`, which is `runs/GRID-001/features`.
  - The plan says the extractor writes to `runs/R50-001/features/`, but not how training and scoring will read from there.
  - The fix is one line, `rg.FEATURES = ...`, the same way `run_fairness.py` reassigns `rg.OUT`. It belongs in the table because it is what switches between the ResNet-18 equivalence check and the ResNet-50 runs.
  - `cache_for` checks the key digest and labels, so it will also validate the ResNet-50 cache, provided the extractor writes the same fields: `features`, `labels`, `level`, `keys_digest`, `classes`.
- **(b) `run_grid.extract` calls `model.features(images)`.**
  - A bare torchvision `resnet50` with `fc = Identity` has no `features` method, so this raises `AttributeError`.
  - A freshly built torchvision model is also in train mode, so BatchNorm would use batch statistics.
  - The extractor needs a `FrozenFeatures`-style module: `.eval()`, `requires_grad_(False)`, a `features()` method, and a `train()` override that keeps the backbone in eval mode.
- **(c) `run_grid.cmd_reference` hard-codes the ResNet-18 teacher.** The untouched-classifier ceiling in §3.5 and sanity check 2 need their own code.
- **Minor, nothing breaks:**
  - checkpoints will carry the format strings `jpeg-sparse-resnet18/...` (`PREDICTOR`, and `baseline_head.FORMAT` in the `train_linear` copy);
  - `maybe_cache` prints "512-D", but it is not called when a fold cache is supplied.
  - See O-9.

### 2.3 Sanity checks

- **Check 1 (wrapper equivalence on ResNet-18): feasible, and strong for the training path.**
  - The reference runs exist: `runs/FAIR-001/val/linear/lr3e-4_wd1e-3/source/seed42` and `runs/FAIR-001/val/dense/w10/source/seed42`.
  - Exact reproduction has a precedent: FAIR-001's sanity runs reproduced LR-002 bit-for-bit.
  - For an exact match, the replacement `new_parts` in ResNet-18 mode must call `resnet18(weights=WEIGHTS)` before building the SAE, as the original does. Building the model uses random numbers before the SAE's He initialisation.
- **Check 2 (feature sanity):** the right kind of check, but the tolerance is loose. My check shows the pipeline reproduces the published ResNet-18 number exactly (O-1).
- **Check 3 (splits and key digests):** good. One wording point: seeds 42–44 were not in SEED-001; their digests come from the GRID-001, LR-002 and FAIR-001 runs (O-12).
- **Gap: no check covers the scorer (B-2).**
  - Check 1 covers training only, and check 2 covers the features and the teacher.
  - The new head-only scorer is new code that produces every ImageNetV2 number in families P and S.
  - Errors such as a missing centre subtraction, a wrong `k`, or a class-order or `index_select` slip would not be caught.

## 3. Factual claims (check 3)

Checked locally with torchvision 0.26.0, without downloading anything, unless noted.

| Claim | Check | Status |
| --- | --- | --- |
| ResNet-50 V1 URL | `https://download.pytorch.org/models/resnet50-0676ba61.pth` | correct |
| 76.13% top-1 | `meta` acc@1 76.13 | correct |
| 25.6 M parameters | `num_params` 25,557,032; counted 25,557,032 | correct |
| 97.8 MB | `_file_size` 97.781 (MiB; about 102.5 MB decimal) | correct, in MiB |
| V2 80.9% | 80.858 | correct |
| V1 transform equals ResNet-18 V1's | `vars()` equal | correct |
| Same training recipe as ResNet-18 V1 | both `meta['recipe']` are `references/classification#resnet` | correct |
| ResNet-18 69.8% | 69.758 | correct |
| Linear 2.05 M; dense M8192 24.98 M (+16.8 M decoder) | 2.049 / 24.980 / 16.777 M (`check_sizes.py`) | correct |
| M2048 alternative 6.3 M | 6.247 M | should round to 6.2 (trivial) |
| Features about 1.5 GB | 2048 × 4 B × 60k × 3 = 1.47 GB | correct |
| Dense `best.pt` about 98 + 100 MB; about 15 GB for 75 runs | estimate 194 MB (the same method gives 57.1 MB for a ResNet-18 file that is 57.2 MB on disk) | correct |
| Extraction about 15 min | ResNet-18 GRID-001 `seconds`: source 118 + 41, L080 167 + 49, L090 218 + 66 → 11 min for 3 levels, CPU-bound | plausible |
| Linear 18 s per run, about 18 min for 54 | FAIR-001 linear: validation median 19.1 s (17.5–25.8); test median 24.7 s | correct |
| Dense M2048 45 s per run | FAIR-001 dense: validation median 43.7 s (39.7–47.9); test median 52.0 s | correct |
| Dense M8192 60–80 min for 54 runs | see O-3 | probably optimistic |
| Untouched ResNet-18 on ImageNetV2 57.28% | recomputed 57.28% (`check_r18_pool.py`) | correct |

**Disk and I/O.**
- `_fit` saves `last.pt` every epoch: model, decoder, teacher and Adam state.
- That is about 604 MB per epoch for ResNet-50 M8192, against about 97 MB for ResNet-18 M2048.
- So each dense run writes about 12 GB, and the 75 dense runs write about 0.9 TB.
- `best.pt` (about 194 MB) is also rewritten every time validation improves.
- See O-3 and O-4.

## 4. Pre-declared analysis (check 4)

**What is consistent with the earlier pre-registrations:**
- paired by seed, n = 7, df 6, t = 2.447;
- detected means the CI excludes 0; meaningful means detected and |mean| ≥ tolerance, reported at 1.0 and 0.5 pp;
- Holm over a stated family;
- pooling as the per-seed mean of per-level differences (as in FAIR-001 and LOSSK-001);
- the selection rule, the flags, and "budget binds" at ≥ 19 (as in FAIR-001);
- the selection locked in a separate submitted task before any test run.

The three-way "holds" reading is an improvement. RETEST-001's write-up rule treated "not meaningful" as "within 1 pp". The new reading formalises the wording that section B2 of the status page settled on.

**B-1 (blocking): the readings do not decide the main claim.**
- **Where:** plan §4, "Pre-declared readings for the main claim, judged on the level-80 cost of each head". Read it together with §3.2 ("Linear (primary)") and §9 step 5 (the storage conclusion would say "on ResNet-18 and ResNet-50").
- **Problem, part 1: which head decides.** No rule says what the headline is when the heads disagree, for example linear "holds" and dense "holds on average, not shown". §3.2 names linear as primary, but §4 never uses that.
- **Problem, part 2: what Holm is for.**
  - Family P is Holm-corrected for detecting a cost different from 0, but none of the readings uses detection.
  - "Holds" uses the CI's upper end against 1.0 pp, which is a non-inferiority question.
  - The plan does not say whether that CI is the unadjusted two-sided 95% CI (one-sided α 0.025 per head) or an adjusted one. So the Holm family has no stated job.
- **Problem, part 3: "replicates" in S1.**
  - "Not detected → the head conclusion replicates" refers to a ResNet-18 result that was itself exploratory and not detected: FAIR-001 dense w10 − linear wd 1e-3 was +0.19 [−0.14, +0.52], computed post hoc in COORD-009.
  - The pre-registered ResNet-18 head conclusion was sparse ≈ linear (F1).
- **Fix: add three sentences to §4.**
  1. Name the head that carries the headline, or give the combination rule. Example: "The storage result is stated for ResNet-50 if the linear head reads 'holds'. The dense reading is reported beside it. If the two differ, the write-up states the result per head and the headline uses the weaker reading."
  2. Say that the "holds" readings use the unadjusted two-sided 95% CIs of P1 and P3 (or Holm-adjusted ones, if preferred). Say that family P's Holm detection is reported but does not enter the readings, or drop it.
  3. Reword S1's reading as: "no detected difference, as in the exploratory ResNet-18 comparison (dense w10 − linear +0.19 [−0.14, +0.52]); not an equivalence result."
- **Optional tidy-up in the same edit:** "does not hold" (mean ≥ 1.0) should distinguish "mean ≥ 1 pp" from "shown ≥ 1 pp" (the CI's lower end ≥ 1).

**Optional analysis points:**
- **O-5:** compare level 90 with the ResNet-18 costs of the same heads. FAIR-001 gives linear 0.48 / 1.45 and dense 0.76 / 1.90 pp at L080 / L090. The plan's "1.5–2.2" is RETEST-001's range for the older heads, and linear's current 1.45 is below it.
- **O-7:** add the checks every earlier pre-registration had:
  - an instability count: training loss rising more than 5% between consecutive epochs, for the dense head;
  - in phase B, the median selected epoch per head and the number of runs selecting epoch ≥ 19 or ≤ 2;
  - the "budget binds" flag in phase B too.
- **O-11:** the run total "152 + 2" doesn't add up as written. 108 phase-A runs + 42 phase-B runs + 2 sanity runs = 152, so the "+ 2" needs explaining (probably the reference evaluations).

## 5. Tuning budgets and remaining confounds (check 5)

- **Within ResNet-50 the budgets are equal and joint:** 9 settings each, lr × weight decay for linear and lr × w for dense.
  - This improves on FAIR-001, whose grids differed in size and where the dictionary heads' lr was not tuned jointly with w.
  - As FAIR-001 did, disclose that the knobs differ in kind: linear gets weight decay; dense gets the reconstruction weight, with weight decay 0.
- **O-2: the reconstruction weight's scale.**
  - `F.mse_loss` averages over feature elements, and ResNet-50's pooled features have a different per-element scale from ResNet-18's.
  - So w 10 is not the same strength of reconstruction loss on the two backbones, and the grid {3, 10, 30} may not be centred.
  - Suggestion: in phase 0, report the per-element feature variance of both backbones (pool source, training split).
  - Suggestion: pre-declare that a "w edge" at 30 makes the result "conditional on w ≤ 30", as FAIR-001 wrote "conditional on w ≤ 10".
- **O-6: confounds in the ResNet-18 comparison and in S1.**
  - For the dense head, backbone and width change together: M 2048 → 8192, and the deployed head grows from 3.1 M to 25.0 M parameters. If D1 = M8192, the dense "backbone effect" and "cost difference" are backbone-plus-width effects.
  - The ResNet-18 comparison heads were chosen from FAIR-001's different grids: linear had 15 settings including weight decay 0 and 1e-5; dense varied w at a fixed lr of 1e-4.
  - S1 compares a 25 M-parameter head with a 2 M-parameter head, a capacity confound as on ResNet-18.
  - Put all of these in R50-001's disclosures.
- **Weight versions:** V1 for both backbones, which is consistent.

## 6. Decisions D0–D3 and recommendations (check 6)

- **D0:** the download is correctly flagged as needing approval.
  - torchvision checks the file's hash prefix (`0676ba61`) when it downloads.
  - The file goes to the torch hub cache, `~/.cache/torch/hub/checkpoints`, outside the project. That folder currently holds only `resnet18-f37072fd.pth`.
- **D1 (M8192, recommended):** the reasoning holds, since it keeps the 4× expansion. Its costs are the width confound (O-6) and about 2.6× the per-epoch I/O of M2048 (`last.pt` about 604 MB against 228 MB).
- **D2 (leave the sparse arm out):** reasonable, given FAIR-001's sparse = dense validation results at w ≥ 1.
  - **O-10:** D2 should say plainly that without this arm the ResNet-50 check says nothing about the project's second question, whether a sparse-dictionary component helps. A dense head with k = M is not a sparse dictionary (AGENTS.md: keep M distinct from k).
- **D3 (V1, recommended):** agreed.
  - **O-8:** V2 changes three things, not two. Its evaluation transform resizes to **232** (checked in `ResNet50_Weights.IMAGENET1K_V2.transforms()`), while `image_data.ImageView` hard-codes the ResNet-18 V1 transform (resize 256).
  - So V2 could not reuse the cached-image pipeline without a mismatch or a new view class.

## 7. Blocking findings

**B-1** (details in section 4):
- Add a main-claim rule that covers both heads.
- State which CI the "holds" readings use, and what family P's Holm correction is for.
- Reword S1's "replicates".

**B-2: the scorer has no check, and the code table is incomplete** (plan §5 table and its "Sanity checks" list).
- **Problem:**
  - The head-only ImageNetV2 scorer is new code that produces every confirmatory number, and no phase-0 check runs it.
  - The table misses three items (§2.2). The first is the `run_grid.FEATURES` path used by `cache_for`, `pool_features` and `test_features`.
  - The second is that `run_grid.extract` needs a `.features()` method and eval mode. As written ("torchvision `resnet50` with `fc = Identity`, reusing `run_grid.extract`"), it raises `AttributeError`.
  - The third is that `cmd_reference` hard-codes the ResNet-18 teacher.
- **Fix:**
  - Add sanity check 1b: with the wrapper in ResNet-18 mode, re-score existing FAIR-001 test checkpoints on the GRID-001 test features.
    - For example: linear `lr3e-4_wd1e-3` and dense `w10`, seed 45, trained at source and at L080, scored at both evaluation levels.
    - The scores must match the `runs/FAIR-001/results.csv` rows exactly: top-1, top-5 and CE. Those rows exist (70 `fair-test` rows).
  - The scorer should call `resnet18_sparse_ae.sparse_codes(f, center, encoder, k)` with `k` taken from `best.pt`, rather than re-implementing it.
  - Add the three missing rows to the table: set `rg.FEATURES` for each mode, use a `FrozenFeatures`-style extractor module, and write separate reference code.

## 8. Optional points

- **O-1: tighten sanity check 2.**
  - `check_r18_pool.py` shows the project pipeline reproduces torchvision's published ResNet-18 number exactly. The untouched fc on `pool_source` (50,000 images) gives **69.758%**, the published figure, and 57.28% on ImageNetV2 source.
  - So the ResNet-50 features should give 76.13% within about 0.05 pp. A 0.5 pp tolerance would hide small pipeline errors.
  - Suggest "stop if the result is ≥ 0.1 pp from 76.13%", citing this precedent.
  - For reference, ResNet-18 on the pool gives 65.278% at L080 and 58.242% at L090.
- **O-2:** the reconstruction weight's scale on 2048-d features (section 5).
- **O-3: dense timing is probably optimistic** (my inference).
  - Of the ResNet-18 dense runs' 43.7 s median, about 19 s is loader overhead, judging by the linear runs. The remaining about 25 s includes writing about 100 MB of `last.pt` per epoch.
  - For M8192: about 10.5× the head arithmetic; Adam updates on 41.8 M parameters are memory-bound at about 2 ms per step × 7,040 steps; and `last.pt` grows to about 604 MB per epoch.
  - That suggests about 80–100 s per run: 72–90 min for phase A dense and about 3–3.5 h in total, against the plan's 2.5–3 h.
  - The plan already measures this in phase 0. Suggest reporting the measured per-run time before phase A starts.
- **O-4: I/O and OneDrive.**
  - `runs/` is inside the OneDrive-synced project folder. Git ignores it, but OneDrive still syncs it.
  - The plan writes about 0.9 TB of transient `last.pt` data and keeps about 15 GB of `best.pt`. About half of each `best.pt` is a redundant copy of the frozen ResNet-50.
  - Suggestions: ask the user to confirm that `runs/` is excluded from OneDrive sync, or that sync is paused.
  - Optionally strip `backbone.*` from each dense `best.pt` after `done.json` is written, since the scorer never reads it. Disclose this if it is done.
- **O-5:** compare level 90 with FAIR-001's own costs (section 4).
- **O-6:** the width and selection confounds in the ResNet-18 comparison and in S1 (section 5).
- **O-7:** instability count and selected-epoch checks in phase B (section 4).
- **O-8:** under D3, V2 also changes the resize (section 6).
- **O-9:** record `"backbone": "resnet50-IMAGENET1K_V1"` and the feature width in each `done.json` and in the checkpoint settings. The inherited format strings say `resnet18`, and `main.py` and `load_predictor` cannot load these files.
- **O-10:** D2 should state what leaving out the sparse arm costs in scope (section 6).
- **O-11:** explain the "152 + 2" run count (section 4).
- **O-12:**
  - Name where the split digests for seeds 42–44 come from (section 2.3).
  - Add a free per-run check: each source-level run's recorded `backbone_top1` must equal the ResNet-50 teacher's accuracy on that seed's 5k validation split. This catches a teacher or `reference_ids` slip on the ResNet-50 path, which check 1 runs only in ResNet-18 mode.

## 9. Files

- `check_r18_pool.py` → `check_r18_pool.json`: the untouched ResNet-18 fc on the cached GRID-001 pool and test features, plus the transform-equality check. CPU only.
- `check_sizes.py` → `check_sizes.json`: head parameter counts and `best.pt` / `last.pt` size estimates, validated against an existing ResNet-18 dense `best.pt`. CPU only; no weights loaded.
- Run either from the project root: `C:/Users/ericw/miniconda3/envs/ai360/python.exe -B -I ai_harness/artifacts/REVIEW-020/<script>.py`.

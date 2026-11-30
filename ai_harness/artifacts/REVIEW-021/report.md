> **Transcription note (coordinator `claude-orient-20261122-a`, 2026-11-30):** the reviewer's tool environment did not allow it to write this file, so it returned the text and the coordinator saved it verbatim below, as for earlier reviews. The reviewer wrote the check files in this folder itself and is asked to verify this copy before submitting.

# REVIEW-021: independent review of R50-001 and R50-001S

Reviewer: `reviewer-20261130-g` (role reviewer). Date: 2026-11-30.
Scope: R50-001 (frozen ResNet-50 V1 storage check) and its selection lock R50-001S, as specified in the REVIEW-021 task. No training, no GPU. CPU re-scoring of a few `best.pt` files only. I wrote files only in this folder. `src/run_r101.py` and R101 work are out of scope.

## Verdicts

- **R50-001S: accept.** The lock files are byte-identical to R50-001's phase-A outputs. The selection matches the pre-declared rule, which I recomputed independently. The lock was submitted before any phase-B file or run existed.
- **R50-001: accept.** Timing, code plan, rules, numbers and disclosures all check out. Every number I recomputed matches. There are no blocking problems. The optional points in section 7 are wording and caveat suggestions for the status page and the draft.

## 1. Timing (UTC; local time is UTC−7)

| Event | Time (UTC) | Source |
| --- | --- | --- |
| R50-001 `task.json` written | 04:54:42.61 | file creation and write time (equal) |
| R50-001 ledger add and claim | 04:54:43 | ledger events 268–269 |
| Phase-0 sanity log started | 04:56:51 | `sanity18_log.txt` creation time |
| First sanity run done (ResNet-18 linear) | 04:57:22 | `sanity18/.../done.json` |
| `src/run_r50.py` last written (S2 row-count fix) | 04:58:17 | creation and write time (equal) |
| Sanity rerun finished (S1 and S2 pass) | 04:58:22 | `sanity18_log.txt` and `sanity18.json` write time |
| ResNet-50 weights downloaded | 04:58:45 | `~/.cache/torch/hub/checkpoints/resnet50-0676ba61.pth` |
| `analyze_val.py` written | 04:59:11 | creation and write time (equal) |
| `analyze.py` written | 05:00:17 | creation and write time (equal) |
| Features extracted | 05:01:17 to 05:09:43 | feature files in `ai360_runs/R50-001/features` |
| `reference.json` written (S3, S4) | 05:10:42 | file time |
| First ResNet-50 training result (S5 timing run) | 05:13:07 | `val/dense/lr1e-4_w10/source/seed42/done.json` |
| Last phase-A run | 07:40:09 | `val/dense/lr3e-5_w30/L090/seed44/done.json` |
| `selected.json`, `analysis_val.*` written | 07:40:16 | file times |
| R50-001S files copied | 07:40:37 | file times |
| **R50-001S submitted** | **07:40:38** | ledger event 277 |
| `settings_test.json` written | 07:40:49 | creation time |
| First phase-B run done; `results.csv` and `test/` created | 07:41:27 | creation times (original and mirrored copies) |
| R50-001 submitted | 08:41:41 | ledger event 282 |

- **Pre-registration:** `task.json` and the ledger add come before the weight download and before every training run.
- **Analysis scripts before results:** both scripts were written before any ResNet-50 training result, about 13–14 min before the first phase-A `done.json`, and neither was modified afterwards (creation time equals write time). `analyze_val.py`'s hash was fixed in the ledger by R50-001S before phase B. `analyze.py`'s hash was fixed only at the R50-001 submit, so its integrity rests on file times. That is plausible, though not proof (see O-7).
- **The lock came before phase B:** the R50-001S submit precedes `settings_test.json` (by 11 s), `results.csv` and the first phase-B run. `cmd_test` reads the configurations from `R50-001S/selected.json`. Every phase-B `done.json` carries exactly the locked configuration (checked key by key).
- **The S2 fix is disclosed and harmless:**
  - **Cause.** The first sanity run marked S2 failed because the check expected 4 rows. Task.json's S2 description implies 6 rows (two source-trained checkpoints × 1 level, plus two L080-trained checkpoints × 2 levels). The plan's "4 re-scorings" (REASON-003 plan, phase-0 cost line) is where the mismatch began.
  - **What the rerun shows.** The rerun in `sanity18_log.txt` is identical to the first run except `S2_pass` (I diffed the two JSON blocks). All 6 rows had already matched exactly in the first run.
  - **Timing of the fix.** `run_r50.py` was last written at 04:58:17. That is before the weight download and before every ResNet-50 run, so phases A and B all used the fixed code. Its hash at submit (`831e36eb…`) equals the current file.
  - **Why it is harmless.** The fix only tightened the pass criterion to the pre-registered count. No other result changed.

## 2. R50-001S byte identity

I computed SHA-256 for `selected.json`, `analysis_val.md`, `analysis_val.json` and `analyze_val.py`. All four are identical in R50-001 and R50-001S, and they equal the ledger hashes recorded at the R50-001S submit (`3803bfe0…`, `9ee9c6bc…`, `5e956d82…`, `3a7b2d84…`).

## 3. Code and rules against the pre-registration

### `src/run_r50.py`

All seven code-plan items are implemented as pre-registered:

1. **`rg.FEATURES` switch:** `use_backbone` sets it per backbone, and `train_run` calls it on every run.
2. **`FrozenFeatures50`:** ResNet-50 V1 with fc set to Identity, `requires_grad(False)`, eval mode, a `features()` method, and a `train()` override that keeps the backbone in eval mode. It reuses `rg.extract`, `pool_split`, `keys_digest` and `evaluation_split`.
3. **Own reference code:** the untouched fc on cached features, using `reference_ids` and `rg.score`.
4. **`new_parts` patch:**
   - It builds the backbone with its weights first, then `SparseDictionaryAE(bb.width, M, k, ...)`, which is the original RNG order.
   - The teacher is the backbone's fc, captured before `LatentClassifier` replaces fc with Identity, exactly as in the original.
   - It refuses `init_sae`, `backbone_state` and `random_backbone`.
   - The patch is restored in `finally`.
   - `sw.new_parts` and `sw.atomic_torch_save` are module globals looked up at call time inside `sw.train`, so the patch takes effect.
5. **`train_linear` copy:** compared line by line with `run_grid.train_linear`. The only differences are the input width, the teacher taken from the selected backbone, and lr and epochs passed as arguments. It also calls the unpatched `_original_save`, which is the same function as `sw.atomic_torch_save` because `sw` imports it from `resnet18_sparse_ae`.
6. **Head-only scorer:** it rebuilds only the encoder, center, fc and k (or the linear weights), computes codes with `ae.sparse_codes`, and scores with `rg.score`. Rows use `RESULT_FIELDS` and the evaluation levels are `{source, training level}`.
7. **Save patch:** `lean_save` skips `last.pt` and strips `backbone.*` from `best.pt`. No `last.pt` exists anywhere under `ai360_runs/R50-001`. My CPU check found only the keys `center, encoder.*, fc.*` in phase-B dense `best.pt` files.

- **Hard-coded 512:** these remain only in user code paths the wrapper does not use (`restore_training_parts`, `backbone_state`, `run_grid.predictor`, `baseline_head`).
- **MSE definition:** `sparse_workflow.py:251` uses `F.mse_loss` with its default per-element mean. That matters for the w-scale inference (section 6).

### `analyze_val.py`

- **c\* rule:** highest mean validation top-1 over the 6 cells, ties broken by lower mean CE; no switch rule.
- **Flags:** lr, wd and w edges; "budget binds" when the median best epoch is ≥ 19; the w ≤ 30 note.
- **Checks:** 108 runs, 20-epoch histories, digests, no test files, instability rule (training loss rising > 5%), and the `backbone_top1` check within 2 images.
- **Exploratory:** dense c\* − linear c\*.

All of these match the pre-registration.

### `analyze.py`

- **Primary family P1–P4:** paired by seed, t = 2.447 with df 6.
- **Holm:** step-down with a running maximum. Holm detection is computed but not used in the readings.
- **Reading function:** equivalent to the four pre-declared definitions. I checked it by case analysis: `ci_low ≥ tol` implies `mean ≥ tol`, so the if-order is sound.
- **Reading order:** 1.0 pp at level 80, then the headline, then 0.5 pp, then level 90 at 1.0 pp.
- **Headline:** the weaker of the two readings, by index in the stated order.
- **S1:** the per-seed mean of the per-level differences.
- **Phase-B checks:** configuration equals the lock; digests equal SEED-001's; median epoch, ≥ 19 and ≤ 2 counts; instability; `backbone_top1`.
- **S1 reading:** the script splits "meaningful" by tolerance ("beats linear (at 1.0 pp)" against "(at 0.5 pp only); described as measured"). This is a reasonable reading of an under-specified rule, and the report states it neutrally. See O-3.

## 4. Independent recomputation

I recomputed everything with `recompute.py` and `check_s1.py` in this folder. They import neither the task's analysis scripts nor `run_r50.py`. The t critical values come from my own incomplete-beta implementation: 2.44691 (df 6) and 2.57058 (df 5). Outputs are in `recompute.json`, `recompute_stdout.txt` and `check_s1_output.json`.

### Integrity

All 152 mirrored `done.json` files in `runs/R50-001` are byte-identical to the originals in `C:/Users/ericw/ai360_runs/R50-001`.

### Phase A (from the 108 `val/**/done.json`, grouped by the configuration fields inside each file)

| Head | c\* | Mean val top-1 | Mean CE | Median best epoch | Flags | Runner-up − c\* |
| --- | --- | --- | --- | --- | --- | --- |
| Linear | lr 1e-4, wd 1e-3 | 69.893% | 1.39039 | 17.5 | lr edge | lr1e-4_wd1e-4: −0.290 [−0.484, −0.096], 0/6 |
| Dense | lr 3e-5, w 30 | 70.627% | 1.25836 | 19 | lr edge, w edge, budget binds | lr1e-4_w30: −0.187 [−0.498, +0.125], 2/6 |

- **Selection:** all 9 settings per head were complete over the 6 cells. There was no tie at the top. `selected.json` agrees on both configurations and both flag lists.
- **Digests:** one per seed, equal to FAIR-001's phase-A `done.json` digests. I compared against FAIR-001 directly, not through `reference.json`.
- **Histories:** 108/108 have 20 epochs.
- **Instability:** 15 dense runs were unstable, all at lr 3e-4.
- **`backbone_top1`:** 1,080 source-level epoch records, maximum difference 0 images.
- **Exploratory:** dense − linear on validation was +0.733 [+0.533, +0.934], 6/6.

**All matched.**

### Phase B (from `runs/R50-001/results.csv`)

The file has 70 rows with unique keys: 21 runs per head; each source-trained run has 1 row and each L080/L090-trained run has 2.

| Quantity | My mean (pp) | My 95% CI | Signs | Holm p | Reading at 1.0 pp | Reading at 0.5 pp | Report |
| --- | --- | --- | --- | --- | --- | --- | --- |
| P1 linear, L080 | +0.727 | [+0.465, +0.989] | 7/7 | 0.0005 | holds | does not hold on average | match |
| P2 linear, L090 | +1.199 | [+0.958, +1.439] | 7/7 | 5.5e-5 | does not hold on average | — | match |
| P3 dense, L080 | +0.540 | [+0.416, +0.664] | 7/7 | 8.0e-5 | holds | does not hold on average | match |
| P4 dense, L090 | +1.326 | [+1.190, +1.462] | 7/7 | 1.4e-6 | shown not to hold | — | match |
| S1 dense − linear (pooled) | +0.699 | [+0.554, +0.843] | 7/7 | (p 2.2e-5) | detected; meaningful at 0.5 pp, not at 1.0 pp | | match |

- **Headline:** holds, and the heads agree.
- **Per-level dense − linear:**

  | Level | Mean (pp) | 95% CI |
  | --- | --- | --- |
  | source | +0.679 | [+0.567, +0.790] |
  | L080 | +0.866 | [+0.670, +1.062] |
  | L090 | +0.551 | [+0.271, +0.832] |

- **Mean top-1 (%):**

  | Head | source | L080 | L090 |
  | --- | --- | --- | --- |
  | Linear | 58.85 | 58.12 | 57.65 |
  | Dense | 59.53 | 58.99 | 58.20 |

- **Other exploratory figures:** top-5 at source 81.73 / 82.30; training-level evaluation linear 54.72 / 48.68 and dense 55.46 / 49.55.
- **Phase-B checks:**
  - configurations equal the lock;
  - all histories have 20 epochs;
  - digests equal SEED-001's;
  - median selected epoch 17 for both heads (≥ 19: 9/21 linear and 8/21 dense; ≤ 2: 0);
  - no unstable runs.

**All matched.**

### S3 and feature scale (recomputed from the cached features and the ResNet-50 fc weights on CPU, in float64)

- **Untouched classifier:**
  - pool source **76.144%** (equal to `reference.json`; 76.144 − 76.130 = +0.014 pp, within the 0.1 pp limit);
  - pool L080 70.90% and L090 64.08%;
  - ImageNetV2 source 63.14%, L080 57.13% and L090 49.77%.
  - Class order is the identity mapping onto the ImageNet rows.
- **Feature scale:** mean per-dimension variance is 0.2105 (ResNet-50) against 0.8575 (ResNet-18); mean squares are 0.4390 and 1.7313.

**All matched.**

### CPU re-scoring of 4 phase-B `best.pt` files

I rebuilt each head myself without `head_fn`, using top-k with ReLU; for k = M this is plain ReLU. The 6 rows checked were:

- linear source seed 45;
- linear L080 seed 51, at source and at L080;
- dense source seed 45;
- dense L090 seed 48, at source and at L090.

Top-1 and top-5 equal the CSV exactly, and CE differs by at most 4e-8.

### S1 sanity, re-checked directly

- The wrapper's ResNet-18 sanity runs and FAIR-001's seed-42 runs have identical histories in every shared field. That covers epoch, validation top-1 and CE, and the training loss, CE and MSE. The new `val_backbone_top1` field is absent from FAIR-001's records.
- Split digest, best epoch, validation top-1 and CE are identical.
- The stripped dense `best.pt` tensors equal FAIR-001's head tensors (FAIR-001's file also contains `backbone.*`), and the linear head tensors are equal.

### Exploratory R50 − R18 spot check (against `runs/FAIR-001/results.csv` directly)

- **ResNet-18 means:**

  | Head | source | L080 | L090 |
  | --- | --- | --- | --- |
  | Linear | 49.71 | 49.22 | 48.26 |
  | Dense | 50.14 | 49.38 | 48.24 |

- **Backbone effect:** linear +9.14 / +8.90 / +9.39; dense +9.39 / +9.61 / +9.97.
- **Cost difference:**
  - linear L080 +0.24 [−0.08, +0.57], L090 −0.25 [−0.47, −0.03];
  - dense L080 −0.22 [−0.47, +0.03], L090 −0.58 [−0.82, −0.33].
- **Retention:** all eight figures match.
- **ResNet-18 S1 analogue:** +0.19 [−0.14, +0.52].
- **ResNet-18 level-90 costs:** 1.45 and 1.90.

**All matched.**

### Other report figures

- **Phase-A GPU time** from summed `train_seconds`: linear 23.1 min, dense 125.2 min.
- **Phase-B GPU time:** linear 10.9 min, dense 47.7 min.
- **Run folder size:** 9.0 GB.
- **Deployed parameters:** dense M8192 has 2048·8192 + 8192 + 2048 + 8192·1000 + 1000 = 24.98 M; linear has 2.05 M; ResNet-18 dense M2048 has 3.10 M.
- **Run log:** the validation log lists 107 run headers, and the timing run is in `timing_log.txt`, giving 108.

## 5. No test data in phase A; user `src/` unchanged

- **No ImageNetV2 access in phase A:**
  - `cmd_val` never calls `rg.test_features`;
  - `val_log.txt` has no ImageNetV2 or test-feature mentions;
  - at the lock, `results.csv` and `runs/R50-001/test/` did not yet exist (both were created at 07:41:27);
  - `analysis_val.md` records both as absent.
- **Pre-registered ImageNetV2 use in phase 0:** phase 0 extracted ImageNetV2 features and scored the untouched classifier and the FAIR-001 ResNet-18 checkpoints on them. Task.json's acceptance criterion permits this ("only phase-0 references and checks"). None of it involves a ResNet-50 head, so it cannot inform the selection.
- **User `src/`:** `git status` shows only the untracked `src/run_r50.py` (and `src/run_r101.py`, which belongs to another agent). `git diff HEAD -- src/` is empty.
- **Harness check:** `harness.py check` returns `ok: true`.

## 6. Adequacy of readings and caveats

- **Linear "holds" with a CI upper end of +0.99.**
  - The reading follows the rule exactly: the upper end is 0.989, not a rounding artefact.
  - The report flags the fragility in sections 1 and 5. That is adequate.
  - Two further facts would help readers:
    - on ResNet-18 the same linear L080 cost was 0.48 pp, so the linear cost rose on ResNet-50 (+0.24, not detected);
    - the reading is a one-sided 2.5% statement from n = 7 seeds.
  - I suggest "holds, narrowly" in any one-line summary (O-1).
- **Grid-edge flags.**
  - Dense c\* sits in the grid corner (lowest lr, highest w), and its budget binds in phase A (median best epoch 19). Linear c\* is also at the lowest lr, with a median best epoch of 17.5.
  - The report states the pre-declared consequence (the results are conditional on w ≤ 30, lr ≥ 3e-5 and lr ≥ 1e-4 at 20 epochs) and did not extend the grid. That is adequate.
  - The phase-A runner-up gaps are small (dense −0.19, CI including 0), so the choice within the top settings is not sharply determined. This does not affect validity because the rule was followed.
  - The direction in which a better-tuned head would move the *cost* is unknown, and the report does not claim one. Good.
- **S1 dense − linear +0.70 against ResNet-18's +0.19.** The capacity and width caveat is stated, and so is "dense, k = M, says nothing about sparsity". Three refinements (O-2, O-3):
  1. **Capacity ratio.** The deployed-parameter ratio is about 12× on ResNet-50 (25.0 M against 2.05 M), against about 1.5× on ResNet-18 (3.1 M against 2.05 M). The capacity confound is therefore much stronger on ResNet-50. The jump from +0.19 to +0.70 cannot be attributed to the backbone.
  2. **Untested contrast.** The difference between the two S1 values is itself untested. The ResNet-18 side came from FAIR-001's different grids, w and lr.
  3. **Fair tuning on ResNet-50.** Here both heads had 9 settings on the same 6 cells, which is fairer than the ResNet-18 comparison. This is worth saying in the head's favour.
- **The w-scale inference.**
  - I verified the variances. `F.mse_loss` averages over elements, so for a given w the reconstruction term's magnitude scales with the per-element feature variance. The report's "about 4× less" (0.857 / 0.211 = 4.07) is right in that loss-magnitude sense, and it is labelled as inference.
  - Supporting arithmetic: w × per-element variance gives 30 × 0.211 = 6.3 for the ResNet-50 choice and 10 × 0.857 = 8.6 for ResNet-18's w 10, which are comparable effective weights.
  - It remains a magnitude argument, not a gradient analysis. Optional wording is in O-4.
- **cost(R50) − cost(R18) across different grids.**
  - This is labelled exploratory and "descriptive", and the grid difference is stated. That is adequate.
  - The report's inference ("the level-90 cost is somewhat smaller on ResNet-50 for both heads") rests on uncorrected CIs. My Holm adjustment over the four cost-difference comparisons:

    | Comparison | Raw p | Holm-adjusted p |
    | --- | --- | --- |
    | Dense L090 | 0.0011 | 0.0045 |
    | Linear L090 | 0.033 | 0.10 |
    | Dense L080 | 0.077 | 0.15 |
    | Linear L080 | 0.116 | 0.15 |

  - Under that adjustment only dense L090 survives, and dense also mixes in the width change (M 2048 → 8192). The linear L090 upper end is −0.03. I suggest softening this for linear (O-5).

## 7. Points

**Blocking:** none.

**Optional (non-blocking):**

- **O-1.** In the status page and draft, describe the linear level-80 result as "holds, narrowly (CI upper +0.99 pp, n = 7)". Also mention that the linear L080 cost on ResNet-18 was 0.48 pp, against 0.73 on ResNet-50.
- **O-2.** Add the capacity ratio (about 12× on ResNet-50 against about 1.5× on ResNet-18) to the S1 caveat. Also state that the change in S1 between backbones is not tested.
- **O-3.** In section 9 of the report ("the wider dense head beats linear by about 0.7 pp") and in the analysis.md reading, prefer "detected, +0.70 pp; meaningful at 0.5 pp but below the 1.0 pp working tolerance (described as measured)". Under the plan's working tolerance of 1.0 pp, "beats linear" is the reading reserved for "meaningful". The report's section 1 wording is already fine.
- **O-4.** For the w-scale note, consider adding the effective-weight arithmetic (w × variance: 6.3 against 8.6) and that `feature_mse` is a per-element mean.
- **O-5.** Soften "the level-90 cost is somewhat smaller on ResNet-50 for both heads". It is clear for dense, but dense includes the width change. For linear the evidence is weak: the upper end is −0.03 and the result does not survive Holm over the four comparisons.
- **O-6.** The REASON-003 plan's "4 re-scorings" is where the S2 row-count bug began. If the plan is reused for R101-001, correct it to 6.
- **O-7.** For future tasks, consider recording `analyze.py`'s hash in the ledger, as R50-001S did for `analyze_val.py`, before phase B rather than only at the final submit. Here its pre-result timing rests on file creation and write times.
- **O-8.** On provenance in the ledger: the "add" events for R50-001 and R50-001S are attributed to "coordinator" in the same second as the engineer's claim. That suggests the engineer added them under the coordinator label. This does not affect the results, but a note would help.

## 8. Files in this folder

- `recompute.py`: independent recomputation of phase A, phase B, the exploratory figures, S3 and the feature scale, plus CPU re-scoring.
- `recompute.json`, `recompute_stdout.txt`: its outputs.
- `check_s1.py`: direct S1 history and tensor check.
- `check_s1_output.json`: its output.
- `report.md`: this review.

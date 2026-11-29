<!-- Transcription note (coordinator claude-orient-20261122-a): reviewer-20261127-y returned this report as text (the reviewer writes no files in the project). It was saved verbatim below; the only change is removing the 2-space indentation the hand-back added to every line. check_numbers.py was copied byte-for-byte from the reviewer's scratchpad file (sha256 0f334c2f0bf62c84f7c0105425ae089f2bda18aaf9820bfe22dc8a97c4bf69d7, as the reviewer reported). The reviewer was then asked to verify both copies before submitting REVIEW-016. -->

# REVIEW-016: independent review of LOSSK-001 and its selection lock LOSSK-001S

Reviewer: `reviewer-20261127-y`. I did not author any of the reviewed work. Date: 2026-11-27 local (ledger times UTC 2026-11-28).

**Verdicts (recorded in the ledger):**
- **LOSSK-001S: accept**
- **LOSSK-001: accept**

No blocking findings. Non-blocking points are O-1 to O-8 (section 7).

## 1. What I checked

The checks follow the REVIEW-016 task.json items (1)–(6).

**Inputs read:**
- LOSSK-001: `task.json` (the pre-registration), `report.md`, `analyze_val.py`, `analyze.py`, `analysis_val.*`, `analysis.*`, `selected.json`, `val_log.txt`, `test_log.txt`
- all LOSSK-001S files
- `src/run_losskcheck.py`, plus the helpers it calls in `src/run_grid.py` (`pool_split`, `cache_for`, `test_run`, `append_results`)
- `runs/LOSSK-001/{settings_val.json, settings_test.json, results.csv}`
- 72 phase-A and 21 phase-B `done.json` files
- `runs/LR-002/{sparse-M2048,dense-M2048,linear}` `done.json` files
- `runs/RETEST-001/results.csv` and four RETEST-001 `done.json` configs
- `runs/SEED-001/results.csv`
- the ledger, via `harness.py show` and `harness.py check`

**How I checked:**
- I wrote my own standard-library script, `check_numbers.py`, outside the project. It does not import the task's analyze scripts.
- It uses its own t p-value code (regularized incomplete beta). The task uses Simpson integration.
- It reads the task's JSON outputs only to compare against them.

**Scope:** read-only outside this folder. No training, no GPU, no git commands that change anything.

## 2. Timing (item 1)

Times are file mtimes from `date -u -r` and ledger events, all UTC 2026-11-28.

| Event | Time | Evidence |
| --- | --- | --- |
| LOSSK-001 task.json written | 01:19:30 | mtime |
| Ledger add + claim | 01:19:34 | events 210–211 |
| src/run_losskcheck.py written | 01:20:00 | mtime |
| Phase A starts | 01:20:13 | settings_val.json mtime; first `.training.lock` 01:20:18 |
| analyze_val.py written (never modified since) | 01:20:47 | mtime; hash equals the LOSSK-001S copy |
| First phase-A result | 01:21:08 | first done.json (w0.1_k256/source/seed42) |
| Last phase-A result | 02:24:21 | last done.json, val_log.txt |
| selected.json, analysis_val.* written | 02:24:29 | mtime |
| LOSSK-001S files copied | 02:24:51 | mtime |
| LOSSK-001S add/claim/submit | 02:24:52 | events 212–214 |
| Phase B starts | 02:25:01 | settings_test.json mtime |
| First phase-B result (seed45 source) | 02:25:56 | done.json mtime; its results.csv row is appended right after |
| analyze.py written | 02:26:14 | mtime |
| `__pycache__/analyze.cpython-312.pyc` | 02:26:15 | see O-6 |
| Next phase-B result (seed45 L080) | 02:26:47 | done.json mtime |
| Phase B ends | 02:43:44 | results.csv, test_log.txt |
| analysis.* written | 02:43:49 | mtime |
| LOSSK-001 submit | 02:45:16 | event 215 |

**Results:**
- The pre-registration and ledger add predate the first run.
- analyze_val.py predates the first phase-A result by 21 s.
- The LOSSK-001S submit (02:24:52) precedes settings_test.json (02:25:01) and the first results.csv row (about 02:25:56). So results.csv did not exist at lock time.
- All report timeline entries match.

**The disclosed row (report section 7).**
- File times show that the seed-45 source row was already in results.csv about 18 s before analyze.py was saved. The second row could not exist before 02:26:47.
- So at most that one disclosed row (49.90%; I confirmed `top1 = 0.499`) could have been seen before analyze.py was written.
- File times cannot show whether it was read before or after 02:26:14.

**My judgement: this does not compromise the analysis.**
- analyze.py differs from WD-001/analyze.py only mechanically: head names, paths, the 2-test family, the lock assertions, and the exploratory lists.
- Every confirmatory choice (pairing, pooling, t 2.447, Holm, tolerances 1.0 and 0.5 pp) is fixed verbatim in task.json.
- My independent implementation of task.json gives identical numbers.
- One row out of 35 offers no lever on any of these choices.
- See O-5 for a wording suggestion.

## 3. LOSSK-001S byte identity (item 2)

- sha256 values are equal for all four files:
  - selected.json `a2b0e215…`
  - analysis_val.md `88b51e0e…`
  - analysis_val.json `3554d32a…`
  - analyze_val.py `b5b2caef…`
- They also equal the hashes recorded for both tasks in the ledger.
- analyze.py asserts that LOSSK-001S/selected.json equals LOSSK-001/selected.json.
- run_losskcheck.py `test` reads LOSSK-001/selected.json. That is byte-identical to the lock, so it makes no difference.

## 4. Do the scripts implement the pre-registered rules? (item 3)

### analyze_val.py

| Rule | Implementation | Matches |
| --- | --- | --- |
| Baseline b | w1_k512 | yes |
| c* | max mean val top-1 over the 6 cells; ties by lower mean val CE (key `(mean_top1, -mean_ce)`) | yes |
| Switch rule | c* ≠ b, mean gain ≥ 0.30 pp, ≥ 5/6 positive | yes |
| Trigger | adopted and gain ≥ 0.50 pp | yes |
| Flags | w edge if 0.1 or 3; k edge if 256 or 1024; budget binds if median best epoch ≥ 19, all on the adopted config | yes |
| Descriptive table | every config vs b with df-5 t 2.5706 CI and sign counts; marginal means over w and k | yes |
| Sanity | val_top1, best_epoch and split_digest identical to LR-002 sparse-M2048 lr1e-4 | yes |
| Instability | training loss rises > 5% between consecutive epochs | yes |
| Exploratory | dense-M2048 lr1e-4 and linear lr3e-4, best epoch ≤ 20 | yes |

### analyze.py

- Confirmatory pooling: per seed, the mean over source/L080/L090 of the per-level differences, using `eval_level == "source"` rows.
- n = 7, t 2.447, Holm over the two tests (step-down with running max).
- detected = unadjusted CI excludes 0, as pre-registered. Holm is reported separately; both tests survive it, so this distinction does not matter here.
- meaningful = detected and |mean| ≥ 0.010 or 0.005.
- Comparison runs are RETEST-001 phase `retest`. I confirmed from their done.json files that they use the stated configs:
  - sparse-M2048: w 1, k 512, lr 1e-4, 20 epochs
  - linear: lr 3e-4, wd 1e-4
  - dense-M2048: w 1
  - sparse-M4096: k 1024
- Additional checks: row counts (35 new, 140 comparison), duplicate guard, locked-config assertion per run, digests against SEED-001.

## 5. Independent recomputation (item 4)

### Phase A

From the 72 done.json files:
- 72/72 runs, each with a 20-epoch history.
- Configs match their directories.
- best_epoch and val_top1 equal the history argmax (top-1, then lower CE) in 72/72.
- One split digest per seed.
- 0 unstable runs.

Mean validation top-1 (%), 6 cells; identical to the report:

| w \ k | 256 | 512 | 1024 | mean |
| --- | --- | --- | --- | --- |
| 0.1 | 58.21 | 59.20 | 59.78 | 59.06 |
| 0.3 | 59.11 | 59.92 | 60.08 | 59.70 |
| 1 | 59.94 | 60.65 | 60.63 | 60.41 |
| 3 | 60.45 | 61.43 | 61.36 | 61.08 |
| mean | 59.43 | 60.30 | 60.46 | |

| Quantity | Mine | Task |
| --- | --- | --- |
| c* | w3_k512 (61.433) | w3_k512 |
| c* − b | +0.780 pp, sd 0.205, CI [+0.565, +0.995], 6/6 | +0.78, sd 0.20, [+0.57, +0.99], 6/6 |
| Switch rule / trigger | met / met | met / met |
| Flags | [w edge]; median best epoch 15 (budget does not bind) | [w edge], 15 |
| By level (adopted / base) | source 65.63 / 64.97; L090 57.24 / 56.34 | same |
| Runner-up | w3_k1024, +0.707 [+0.418, +0.996], 6/6; 0.073 pp behind c* | +0.71, 0.07 pp |
| All 11 configs vs b | max abs difference from analysis_val.json 2.2e-16 pp; sign counts equal | — |
| selected.json | fully consistent (adopted, w, k, switch, trigger, flags, gain 0.7800) | — |

- **LR-002 sanity:** 6/6 cells identical in val top-1, best epoch and split digest. I also checked that the full 20-epoch validation histories are identical in 6/6.
- **Exploratory phase A** (same cells as the selection):
  - adopted − dense-M2048 lr1e-4: +0.783 [+0.595, +0.972], 6/6
  - adopted − linear lr3e-4: +1.137 [+0.886, +1.387], 6/6
  - The task reports +0.78 and +1.14.

### Phase B

From results.csv files and done.json:
- 21/21 runs use the locked config (w 3, k 512, M 2048, lr 1e-4, 20 epochs, 20-epoch history).
- Split digests equal SEED-001's for every seed, and also equal RETEST-001's rows.
- Median best epoch 14; 2/21 at epoch ≥ 19; 0/21 at epoch ≤ 2; 0 unstable runs.
- 35 LOSSK rows and 140 RETEST rows.

| Test | Mine | Task |
| --- | --- | --- |
| K1 adopted − old sparse | +0.581 pp, sd 0.253, CI [+0.347, +0.816], 7/7, p 0.00091, Holm 0.00181 | +0.58 [+0.35, +0.82], p 0.0009, Holm 0.0018 |
| K2 adopted − linear | +0.599 pp, sd 0.319, CI [+0.304, +0.894], 7/7, p 0.00254, Holm 0.00254 | +0.60 [+0.30, +0.89], p 0.0025, Holm 0.0025 |

- Both tests are detected and survive Holm.
- Neither is meaningful at 1.0 pp; both are meaningful at 0.5 pp.
- The task's analysis.json agrees to all printed digits.

**Exploratory spot checks (all match the report):**
- Mean top-1 by head (source / L080 / L090):
  - w3_k512: 49.71 / 49.05 / 47.83
  - old sparse: 49.29 / 48.45 / 47.10
  - linear: 48.94 / 48.42 / 47.43
  - dense: 49.10 / 48.42 / 47.06
  - M4096: 49.90 / 49.11 / 47.72
- Pooled differences:
  - adopted − dense: +0.668 [+0.396, +0.939], 7/7
  - adopted − M4096: −0.050 [−0.298, +0.198], 4/7
- Per-level gains (source / L080 / L090):
  - vs old sparse: +0.42 / +0.60 / +0.73
  - vs linear: +0.77 / +0.63 / +0.40
- Compression costs (L080 / L090):
  - adopted: 0.66 / 1.88
  - old sparse: 0.85 / 2.19
  - linear: 0.53 / 1.51
- Cost differences, all CIs including 0:
  - vs old sparse: −0.18 and −0.31
  - vs linear: +0.14 and +0.37
- Top-5 by head (source / L080 / L090):
  - adopted: 74.77 / 74.13 / 73.48
  - old sparse: 74.30 / 73.46 / 72.76
  - linear: 73.91 / 73.30 / 72.84
- Training-level top-1 (L080 / L090):
  - adopted: 46.65 / 41.48
  - linear: 45.68 / 40.72

## 6. Data isolation, code and integrity (item 5)

- **No test data in phase A.**
  - `cmd_val` calls only `train_run`. That reads `cache_for`, which loads pool features only (`pool_<level>.pt`, digest-checked).
  - `test_features` and `test_run` are called only from `cmd_test`.
  - settings_val.json says "test_evaluation: none".
  - val_log.txt has no ImageNetV2 or test lines.
  - results.csv was first written after phase A ended. The task's own check also reported it absent at 02:24:29.
- **Phase B guard.** `cmd_test` refuses to run unless `retest_triggered` is true, and it reads w and k from selected.json.
- **User src/ unchanged.**
  - `git status --short src/` shows only `?? src/run_losskcheck.py`.
  - `git diff --stat HEAD -- src/` is empty.
  - The runner reuses run_grid, run_ablation and sparse_workflow unchanged. It resets `rg.OUT` to runs/LOSSK-001 and deletes last.pt.
- **The runner does what the report says:** 12 × 6 validation runs; 21 test runs; ImageNetV2 scored at source and at the training level. This matches the report's design section.
- **harness check:** `harness.py check` returns `ok: true`. The ledger hashes of all 13 LOSSK-001 artifacts and 5 LOSSK-001S artifacts match the files.
- **Unrelated uncommitted change.** WORK_SUMMARY.md has an uncommitted change (the proposal for this experiment). It is outside LOSSK-001's write paths and was not reviewed here.

## 7. Readings and caveats (item 6) and findings

**Pre-declared readings: correctly applied.**
- K1 is detected positive, so the reading is "re-tuning w/k improves the sparse head on ImageNetV2".
- K2 is detected positive but not meaningful at 1.0 pp, so "sparse ≈ linear" stands at the working tolerance.
  - This reading is in fact stronger than stated: the whole K2 CI (upper +0.894) lies below 1.0 pp.
- At 0.5 pp, K2 is meaningful by the pre-registered definition (point estimate ≥ tolerance), so "the re-tuned sparse head beats linear".
- Reporting both tolerances is the pre-registered behaviour, and the report does not pick one.

**Unequal-tuning-budget caveat: adequate and properly prominent.** It is in section 1, first in section 5, and repeated in section 6. The facts are right:
- linear's weight decay (1e-4) was chosen at lr 1e-3;
- dense's reconstruction weight was never re-tuned;
- the sparse head has had two searches.

**w-edge flag: correctly raised, and treated as unresolved.** The report says testing larger w would be post-hoc. This is appropriate.

### Blocking findings

None.

### Non-blocking findings

- **O-1. "Upper bound" wording** (report §1, §5.1; ledger summary). The report says the +0.6 pp gap "is an upper bound on what sparsity itself contributes".
  - This is an inference, not a bound:
    - Sampling error alone allows a true K2 gap up to about +0.89 pp.
    - Re-tuning linear's wd or dense's w might not shrink the gap.
    - The sparse − linear contrast also bundles the dictionary encoder, the reconstruction loss and extra parameters, not sparsity alone. The adopted − dense contrast (+0.67, exploratory) is the closer test of sparsity, and dense is also un-re-tuned.
  - Suggested wording: "likely overstates the advantage attributable to the sparse dictionary head under equal tuning; it is not an estimate of it."
- **O-2. "As selection optimism predicts"** (§1, §5.3). The comparison of 0.78 (validation) with 0.58 (ImageNetV2) mixes different things:
  - different metric bases (about 61% validation against about 49% ImageNetV2);
  - different cells (source/L090 against source/L080/L090);
  - different seeds.
  - Restricted to source and L090, the ImageNetV2 gain is still smaller: (0.42 + 0.73)/2 ≈ 0.58. So the direction holds.
  - Suggested wording: "consistent with selection optimism".
- **O-3. The budget binds for low-w, small-k configs** (descriptive, §3).
  - Median best epoch is 20 for w0.1_k256 and w0.3_k256, 19 for w0.1_k512 and w1_k256, and 18 for w0.3_k512. These configs were still improving at 20 epochs.
  - So for k ≤ 512, part of the "accuracy rises steadily with w" pattern may reflect slower convergence under the fixed 20-epoch budget.
  - At k = 1024 the budget does not bind (median best epoch 7.5–13.5), and the trend still holds: 59.78 → 60.08 → 60.63 → 61.36. The qualitative w trend is therefore robust.
  - The flag rule applies only to the adopted config, so this does not affect the selection. It is worth one sentence in the report.
- **O-4. Realized active atoms at k = 1024 are below 1024.**
  - Parsed from val_log.txt, the epoch-20 `active_per_image` for k = 1024 runs is:
    - w 3: 909–945
    - w 1: 982–999
    - w 0.3: 1014–1018
    - w 0.1: 1020–1023
  - The k = 256 and k = 512 runs are exactly 256 and 512, including the adopted config.
  - The confirmatory claims are unaffected. But the descriptive comparison of k 512 against k 1024 at w 3 is really 512 against about 930 active atoms. §5.5 ("k changes the active atoms only") could add "nominal; fewer atoms are realized at k = 1024 and large w".
- **O-5. Order of the disclosed row** (§7).
  - The row already existed in results.csv (about 02:25:56) before analyze.py was saved (02:26:14). File times cannot show when it was read.
  - Suggest stating both facts explicitly, and adding that analyze.py's diff from WD-001/analyze.py is mechanical.
  - My judgement (section 2): this is harmless.
- **O-6. Stray bytecode file.** `ai_harness/artifacts/LOSSK-001/__pycache__/analyze.cpython-312.pyc` dates from 02:26:15, which suggests a compile or import check of analyze.py without `-B`.
  - It is gitignored and is not a ledger artifact, so it is harmless.
  - It can be deleted for tidiness.
- **O-7. Small wording slip** (§3).
  - "k = 1024 is better at small w, where its runs also peak earlier (median best epoch 7.5–8.5)" is slightly off.
  - The small-w k = 1024 medians are 7.5 (w 0.1) and 8 (w 0.3). The 8.5 is w1_k1024.
- **O-8. Two evidence files are not on GitHub.**
  - `runs/LOSSK-001/settings_val.json` and `settings_test.json` are excluded by `.gitignore`, which only whitelists `settings.json`. The report's timeline cites settings_test.json as the phase-B start evidence.
  - Per-run done.json files are also not committed (as for earlier tasks). The per-cell phase-A values are preserved in analysis_val.json.
  - Consider mentioning this, or copying the two settings files into the artifact folder, in a later coordinator commit.

## 8. Verdicts

- **LOSSK-001S: accept.**
  - The files are byte copies.
  - It was submitted after phase A and before any phase-B run or test row.
  - selected.json follows exactly from the pre-declared rules applied to the 72 runs (independently recomputed).
- **LOSSK-001: accept.** Every acceptance criterion is met:
  - timing;
  - no test data in phase A;
  - 72/72 runs with 20-epoch histories, one digest per seed, 6/6 sanity cells;
  - rules, trigger and flags applied first;
  - exploratory results labeled and disclosures stated;
  - src/ unchanged and harness check passing.
  - All confirmatory and exploratory numbers reproduce. The readings follow the pre-registration. O-1 to O-8 are optional wording and housekeeping points for the coordinator's later integration.

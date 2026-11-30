> **Transcription note (coordinator `claude-orient-20261122-a`, 2026-11-30):** the reviewer's tool environment did not allow it to write this file, so it returned the text and the coordinator saved it verbatim below, as for earlier reviews. The reviewer wrote `check_numbers.py` itself and is asked to verify this copy before submitting.

# REVIEW-018: independent review of FAIR-001 and its selection lock FAIR-001S

Reviewer: `reviewer-20261130-a` (role reviewer). Date: 2026-11-30 UTC. Read-only outside this folder; no training, no GPU.

Recomputation is in `check_numbers.py`. It uses the standard library only and does not import or run FAIR-001's `analyze_val.py` or `analyze.py`. Run it from `Final Project` with `python -I -B ai_harness/artifacts/REVIEW-018/check_numbers.py`. Its t quantiles and p-values come from its own incomplete-beta code, not from the task's Simpson integration.

## Verdicts

| Task | Verdict | Blocking findings |
| --- | --- | --- |
| FAIR-001S (selection lock) | **accept** | none |
| FAIR-001 (fairness check) | **accept** | none; O-1 to O-8 are optional, and O-1, O-4 and O-5 should be folded in at integration |

- Every number I recomputed matches the report and analysis_val.md / analysis.md to the printed precision.
- Timing, the lock and the interruption all check out.
- The pre-registered rules are implemented exactly.
- The headline reading ("the sparse-over-linear gap does not survive comparable tuning") is justified.
- The F2 asymmetry caveat is correct and prominent enough.

## 1. Timing (check 1)

Sources: ledger events (read-only `ai_harness/state.sqlite3`, seq 236–241) and file mtime/creation times (`os.stat`; `date -u -r` agrees).

| Event | UTC | Note |
| --- | --- | --- |
| FAIR-001 task.json written / ledger add + claim | 2026-11-29 09:10:05.27 / 09:10:05 | pre-registration |
| `src/run_fairness.py` written (created = modified) | 09:10:40.94 | unchanged since; ledger hash matches |
| sanity runs done | 09:11:13, 09:11:51 | first run of any kind is after the add |
| `runs/FAIR-001/settings_val.json` created | 09:12:02 | rewritten 2026-11-30 00:24:34 on resume |
| first phase-A run done | 09:12:25.10 | `val/linear/lr1e-3_wd0/source/seed42` |
| `analyze_val.py` saved (created = modified) | 09:12:50.23 | 2 phase-A done.json existed (`linear lr1e-3_{wd0,wd1e-5}/source/seed42`) |
| `analyze.py` saved | 09:13:34.26 | 4 phase-A done.json existed (all `linear lr1e-3_*/source/seed42`) |
| last run before the interruption | 09:50:21.01 | 84 runs done |
| resume: retrained run's folder created / run done | 2026-11-30 00:24:40 / 00:25:05.76 | gap 14.58 h |
| last phase-A run done | 00:41:58.15 | `val/sparse/w10_k1024/L090/seed44` |
| selected.json and analysis_val.* written | 00:42:03.75 | |
| FAIR-001S files written / ledger add + claim + submit | 00:42:17.79–.89 / 00:42:18 | |
| `runs/FAIR-001/settings_test.json` | 00:42:26.69 | after the lock |
| first file under `runs/FAIR-001/test/` created | 00:42:32.06 | after the lock |
| first phase-B run done; results.csv created | 00:42:54.20; 00:42:54.27 | report says 00:44:54Z (O-1) |
| last phase-B run done / analysis.* written | 01:10:49 / 01:10:55 | |
| FAIR-001 submit | 01:12:31 | |

- **Pre-registration:** met. The ledger add and task.json come about 68 s before the first run.
- **Analysis scripts:**
  - Both were written while phase A ran.
  - For both, mtime equals creation time and the ledger hash matches, so neither changed after 09:12:50 / 09:13:34.
  - At those moments only 2 and 4 phase-A results existed. All were linear lr 1e-3 runs on one cell. That lr is the worst in the grid (−1.9 to −7.8 pp vs baseline), so none of them could be adopted.
  - analyze.py does not read phase A at all, and the rules themselves are fixed in task.json.
  - The report's "one or two" is right for analyze_val.py but too low for analyze.py (O-2). The claim that "none was read" cannot be verified, but it would not matter.
- **Lock before test:** met.
  - The FAIR-001S submit (00:42:18) is after the last phase-A run (00:41:58) and after the phase-A outputs (00:42:03).
  - It is before settings_test.json (00:42:26), the first test-folder file (00:42:32), results.csv creation and the first phase-B run (both 00:42:54).
- **No test data in phase A:** verified.
  - `test/` and results.csv were created only after the lock.
  - analysis_val.json records `results_csv_exists: false` and `test_dirs_exist: false`.
  - `cmd_val` never calls `rg.test_run`.

### Interruption and resume

- **Run count before the stop is as expected.** With the loop order seed / level / config, 84 = 76 runs for seeds 42–43 plus the first 8 linear configs at source seed 44. The 85th run is `linear lr1e-4_wd0 source seed44`, which is the run the report names as partial.
- **The partial run was removed and retrained.** That folder now holds only files created at 2026-11-30 00:24:40 or later (`.training.lock`, best.pt, history.json, done.json).
- **The log matches.** val_log.txt has 115 `[fair-val]` headers: 114 unique, plus a repeat of exactly that run after the `=== RESUMED` marker (line 1290).
- **No duplicate or missing runs.** There are 114 done.json files under `val/`, no best.pt without a done.json anywhere in runs/FAIR-001, and no leftover last.pt.
- **Determinism:**
  - The sanity runs reproduce LR-002 bit for bit, including all 20 validation epochs (top-1 and CE).
  - Each run reseeds itself (`manual_seed(seed)`, then `seed + epoch`), so run order cannot change results.
  - The original partial run's numbers are gone, so that one run cannot be compared bit for bit.
- **settings_val.json** was rewritten on resume. Its content is generated deterministically from the unchanged constants in run_fairness.py, and the evidence/ copy is byte-identical to it.
- **Date label:** the `RESUMED 2026-11-29` marker uses the local date. The resume was 2026-11-30 UTC (O-3).

## 2. Lock identity (check 2)

- The four locked files are byte-identical between FAIR-001S and FAIR-001: selected.json, analysis_val.md, analysis_val.json and analyze_val.py.
- All 5 FAIR-001S and 16 FAIR-001 ledger hashes match the current files.
- The three evidence/ files are byte-identical to `runs/FAIR-001/{sanity,settings_val,settings_test}.json`.
- `harness.py check` returns `ok: true`.

## 3. Implementation vs pre-registration (checks 3 and 5)

**analyze_val.py implements the pre-registration exactly:**
- Per-arm baselines lr3e-4_wd1e-4, w1 and w3_k512 (line 85).
- c* = max of (mean top-1, −mean CE) (line 135).
- Switch rule: `c* != b and mean >= 0.30 pp and positive >= 5` (line 138).
- Flags evaluated on the adopted config, as pre-registered (lines 88–102).
- Reuse of earlier runs:
  - LR-002 `linear/lr*` for wd 1e-4;
  - LR-002 `dense-M2048/lr1e-4` for w 1;
  - LOSSK-001 `val` for sparse w ≤ 3.
- Paired t with df 5: 2.5706 (my bisection also gives 2.5706).
- Also present: the sanity check, one split digest per seed, the instability count, and the exploratory contrasts.

**analyze.py:**
- Reads the adopted settings from the FAIR-001S lock and asserts they equal FAIR-001's copy.
- Uses `fair-test` rows for arms that switched. Arms that kept their setting use RETEST-001 (linear, dense) or LOSSK-001 (`w3_k512`).
- Checks each new phase-B run's config against selected.json.
- Pools as the per-seed mean of per-level differences (n 7, t 2.447; mine 2.4469), applies Holm as a running maximum, and calls a result detected when its CI excludes 0.
- Reports both tolerances (0.010 and 0.005 as fractions), and handles the case where no arm switches.

**run_fairness.py does what the report says:**
- **Linear head:** weight decay goes in through the `train_linear` cfg; run_grid.py line 151 passes it to `torch.optim.Adam` (coupled L2). `rg.LR` and `rg.EPOCHS` are set at call time and then restored.
- **Dictionary heads:** `reconstruction_weight`, plus dependency 0 and coherence 0, go in through `Settings`. Its defaults are 0.1 and 0.05 (sparse_workflow.py lines 41–44), so setting them to 0 matches LR-002's `MSE_ONLY` and LOSSK-001.
- **Output paths:** `rg.OUT` is reset after `import run_ablation`, so results go to `runs/FAIR-001/results.csv`.
- **Checked in my script:** the stored config in every done.json used, including reused runs (lr, wd, w, k, dependency 0, coherence 0, train level, seed). Each run's best_epoch is the argmax of its history under the (top-1, −CE) rule.

**User src/ files are unchanged:**
- `git diff --stat -- src/` is empty.
- `git status` shows only `?? src/run_fairness.py`.
- `runs/FAIR-001/**` is git-ignored except results.csv (.gitignore lines 7 and 10), as the report says.

## 4. Independent recomputation (check 4)

### Phase A (6 cells, validation top-1 of the selected epoch)

| Arm | Baseline mean | c* (runner-up) | c* − baseline | Switch rule | Adopted | Median best epoch |
| --- | --- | --- | --- | --- | --- | --- |
| linear | lr3e-4_wd1e-4 60.297 | lr3e-4_wd1e-3 61.143 (runner-up is the baseline, 60.297) | +0.847, sd 0.070, [+0.773, +0.920], 6/6 | met | lr3e-4_wd1e-3 | 17 |
| dense | w1 60.650 | w10 61.673 (w3 61.373) | +1.023, sd 0.213, [+0.799, +1.247], 6/6 | met | w10 | 15 |
| sparse | w3_k512 61.433 | w10_k512 61.693 (w10_k1024 61.673) | +0.260, sd 0.141, [+0.112, +0.408], 5/6 | not met | w3_k512 | 15 |

- **Matches FAIR-001S selected.json**, including the flags: linear none, dense w edge, sparse none.
- **Run checks:**
  - 114/114 new runs, each with a 20-epoch `fair-val` history.
  - One split digest per seed.
  - 0 dictionary-head runs where the training loss rose more than 5% between epochs.
  - Sanity 2/2 identical, including the full histories.

**Same-w table (sparse k 512 vs dense; paired difference, df 5).** All five of the report's rows are reproduced:

| w | sparse k512 (%) | dense (%) | sparse − dense (pp) |
| --- | --- | --- | --- |
| 0.1 | 59.20 | 59.84 | −0.64 [−1.37, +0.08] |
| 0.3 | 59.92 | 60.04 | −0.12 [−0.78, +0.55] |
| 1 | 60.65 | 60.65 | +0.00 [−0.33, +0.33] |
| 3 | 61.43 | 61.37 | +0.06 [−0.09, +0.21] |
| 10 | 61.69 | 61.67 | +0.02 [−0.08, +0.12] |

**Other phase-A numbers.** These match the report:
- Sparse marginal means by w: 59.06, 59.70, 60.41, 61.08, 61.38.
- Exploratory sparse w3_k512 − linear wd1e-3: +0.290 [+0.064, +0.516], 5/6.
- Exploratory sparse w3_k512 − dense w10: −0.240 [−0.380, −0.100], 0/6.

**Not in the report (validation, selection cells, so optimistic):**
- sparse w10_k512 − linear: +0.550 [+0.272, +0.828], 6/6.
- dense w10 − linear: +0.530 [+0.334, +0.726], 6/6.

### Phase B (ImageNetV2-source top-1; seeds 45–51 × source/L080/L090)

**Input checks:**
- runs/FAIR-001/results.csv has 70 rows (42 source-eval plus 28 training-level-eval), with no duplicates.
- New linear runs are lr 3e-4 / wd 1e-3. New dense runs are w 10, dependency 0, coherence 0.
- RETEST-001 linear runs use wd 1e-4 (lr 3e-4 per its settings.json). RETEST-001 dense-M2048 uses w 1. LOSSK-001 runs are `test/w3_k512`.
- All five heads' split digests equal SEED-001's for each seed.
- Head means match the report's section 4 table.

**Confirmatory family:**

| Test | Mean (pp) | sd | 95% CI | Seeds positive | p | Holm p | Detected | Meaningful @1.0 / @0.5 |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| F1 sparse w3_k512 − linear wd1e-3 | −0.202 | 0.300 | [−0.479, +0.075] | 2/7 | 0.1251 | 0.1251 | no | no / no |
| F2 sparse w3_k512 − dense w10 | −0.390 | 0.098 | [−0.481, −0.300] | 0/7 | 0.00004 | 0.00009 | yes | no / no |

Per-seed F1 and F2 values match the report's section 4 exactly.

**Context and exploratory numbers, all matching the report:**
- K2 re-derived (sparse − old linear): +0.599 [+0.304, +0.894], 7/7.
- Sparse − old dense: +0.668 [+0.396, +0.939].
- Linear new − old: +0.801 [+0.588, +1.014], 7/7.
- Dense new − old: +1.058 [+0.766, +1.350], 7/7.
- Per level, sparse − linear: +0.00, −0.18, −0.43 [−0.78, −0.07].
- Per level, sparse − dense: −0.43, −0.33, −0.41.
- Compression cost (L080 / L090): linear 0.48 / 1.45, dense 0.76 / 1.90, sparse 0.66 / 1.88.
- Top-5 (source-trained): 74.68 / 75.00 / 74.77.
- Phase-B median selected epoch: linear 17, dense 16; 4/21 and 2/21 runs selected epoch 19 or later.
- All 42 new runs have 20-epoch histories, and none is unstable.

**Not in the report:** dense w10 − linear wd1e-3 on ImageNetV2 = **+0.189 [−0.139, +0.516]**, 4/7, p 0.21. This is exploratory and not part of the family.

## 5. Judgement of readings and caveats (check 6)

**"Superseded" (section 6, line 116): justified.**
- The pre-declared reading for "F1 not detected" applies. The arithmetic is transparent: the linear head's own extra tuning gained +0.80 pp on ImageNetV2, more than the +0.60 K2 gap.
- F1's CI upper end is +0.08. So a sparse-over-linear advantage at either tolerance is excluded at 95%, not merely undetected (see O-5).
- "As REVIEW-016 suspected" is accurate. REVIEW-016 O-1 said the gap "likely overstates" the dictionary's contribution.
- What is superseded is the interpretation of K2 as a head comparison. The K2 measurement against the old linear (+0.599) and K1 remain valid (O-6).

**F2 asymmetry caveat (section 1, line 29; section 6, line 117): correct and prominent enough.**
- Sparse kept w 3 because its best config's gain (+0.26) was below the 0.30 bar.
- At w 10 the sparse and dense heads are equal on validation: +0.02 [−0.08, +0.12].
- So F2 compares settings, not sparsity. The caveat is labelled inference and repeated in section 6.
- A detected-negative F2 was not among the pre-declared readings. The report states it plainly with the caveat, which is appropriate (O-7).

**"Neither is detectably better than linear at our tolerances" (line 29): acceptable as labelled inference, but thinly supported (O-4).**
- For dense w 10 it is supported by an ImageNetV2 number the report does not show: +0.19 [−0.14, +0.52].
- For sparse w 10 there is no ImageNetV2 run. The claim rests on sparse w 10 ≈ dense w 10 on validation.
- On validation, both best-w dictionary heads are about +0.53 to +0.55 pp above the tuned linear head (selection-optimistic). The dense one shrank to +0.19 on ImageNetV2.

**w-edge flags: applied correctly; caveat incomplete (O-4).**
- Dense is flagged as the rule requires. Sparse is correctly not flagged, because its adopted w 3 is not at a grid edge. The report notes that sparse still improves at w 10 (lines 60 and 118).
- But section 6 frames the edge only as whether sparse and dense "would diverge". Both dictionary heads still rise from w 3 to w 10, while linear's wd optimum is interior.
- So the dictionary-head-vs-linear comparison is also conditional on w ≤ 10. A gap that opened at larger w would be shared by dense, so it would come from the reconstruction loss, not from sparsity.
- Sparse ≈ dense is robust to this; "≈ linear" is conditional on the grid.

**Comparable-not-identical budgets (lines 119–122): adequate.**
- The counts, the lr not being re-tuned jointly with w, and the different kinds of knob are all stated.
- Grid-size optimism is worth adding (O-8).

**Labels and test reuse:** measured / inference / exploratory / unresolved are used correctly, and test-set reuse is disclosed (line 123).

## 6. Optional points (non-blocking)

- **O-1 (factual typo; fix at integration).** Section 5, line 97 says the first phase-B run finished at 00:44:54Z. It was 00:42:54Z: `test/linear/lr3e-4_wd1e-3/source/seed45/done.json` at 00:42:54.20, and results.csv created at 00:42:54.27. The ordering is unaffected.
- **O-2.** Line 96, "one or two" phase-A done.json files: there were 2 when analyze_val.py was saved and 4 when analyze.py was saved. All are linear lr1e-3 seed-42 source runs that cannot be adopted, and analyze.py does not read phase A. No effect.
- **O-3.** The `RESUMED 2026-11-29` marker (val_log line 1290) uses the local date; in UTC it is 2026-11-30 00:24Z. Sanity-run console output is not in any log. sanity.json and the two sanity done.json files are sufficient evidence.
- **O-4 (most substantive; recommended before the result enters shared status or the draft).**
  - Add the exploratory ImageNetV2 dense w10 − linear wd1e-3 = +0.19 [−0.14, +0.52], 4/7.
  - Add the validation best-w contrasts (sparse w10 − linear +0.55, dense w10 − linear +0.53), labelled selection-optimistic.
  - In section 6 "Edges", state that the head-vs-linear comparison is also conditional on w ≤ 10. Suggested sentence: "Both dictionary heads still improve at w 10 while linear's wd optimum is interior, so a larger w could open a gap over linear; it would be shared by the dense head and so attributable to the reconstruction loss, not sparsity."
- **O-5.** The pre-registration asks to "state where the CI's lower end lies".
  - F1's CI [−0.48, +0.08] excludes any sparse advantage of 0.08 pp or more, so it rules out the 0.5 pp reading of K2.
  - F2's CI [−0.48, −0.30] lies entirely inside ±0.5 pp, though only just (−0.481).
- **O-6.** In shared files, keep K1 and the K2 measurement as valid; supersede only the "sparse beats linear at 0.5 pp" interpretation. +0.60 (K2) − 0.80 (linear new − old) = −0.20 (F1) holds exactly, because all three use the same seed pairing.
- **O-7.** Label the F2 "dense better" reading as a direct description of a detected-negative outcome that the pre-registration did not script.
- **O-8.** Mention that the grids differ in size: sparse 15 w/k configs, dense 5, linear 15. Validation contrasts, including "equal at w 10", are therefore unequally optimistic, with the sparse maximum taken over the most configs. This favours sparse on validation, so it strengthens the "not better than dense" conclusion.

## 7. Files

- **check_numbers.py:** the independent recomputation. It covers timing, ledger hashes, lock identity, the phase-A selection with config and argmax checks, the sanity histories, the phase-B family with Holm, and the exploratory contrasts.
- **Inputs read:**
  - `ai_harness/artifacts/FAIR-001/*` and `ai_harness/artifacts/FAIR-001S/*`
  - `runs/FAIR-001/**`
  - `runs/LR-002/{linear,dense-M2048}/**/done.json` and `runs/LOSSK-001/val/**/done.json`
  - `runs/{FAIR-001,RETEST-001,LOSSK-001,SEED-001}/results.csv` and `runs/RETEST-001/settings.json`
  - `src/run_fairness.py`, `src/run_grid.py`, `src/run_lrcheck2.py`, `src/sparse_workflow.py`
  - `ai_harness/state.sqlite3` (read-only)
  - the REVIEW-016 and LOSSK-001 reports

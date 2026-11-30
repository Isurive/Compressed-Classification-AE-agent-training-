> **Transcription note (coordinator `claude-orient-20261122-a`, 2026-11-30):** the reviewer's tool environment did not allow it to write this file, so it returned the text and the coordinator saved it verbatim below, as for earlier reviews. The reviewer wrote `check_numbers.py` itself and is asked to verify this copy before submitting.

# REVIEW-019: independent review of COORD-009 (FAIR-001 added to the shared files and the draft)

Reviewer: `reviewer-20261130-c` (role reviewer). Date: 2026-11-30 UTC. Read-only outside this folder; no training, no GPU.

## Verdict

**COORD-009: revise.** Every number checked is correct except one sign (B-1). The post-hoc computation reproduces exactly, and no earlier number was changed. Older sections of DECISIONS.md and RESEARCH_STATUS.md are marked as superseded. The blocking findings are one sign error, two contradictions inside the draft, and two overclaims (B-1 to B-5). All are one-line wording fixes, and none changes a conclusion.

## 1. What I checked and recomputed

### 1.1 Post-hoc comparisons (check 2)

- **Re-run.** `python -I -B ai_harness/artifacts/COORD-009/posthoc.py` regenerates `posthoc.md`, and the result is byte-identical to the submitted file (`git diff --no-index` is empty).
- **Independent recomputation:** [check_numbers.py](check_numbers.py), standard library only, run with `python -I -B ai_harness/artifacts/REVIEW-019/check_numbers.py`.
  - It does not import posthoc.py.
  - It picks heads by CSV columns (phase, model, atoms, k, weight_decay), not by `run_dir` path parts.
  - It requires the eval set to be `imagenetv2` with eval level `source`, and exactly 21 (level, seed) cells per head.
  - It computes t(0.975, 6) = 2.4469 with its own incomplete-beta code.

| Comparison (pooled; per-seed mean of per-level differences; n 7) | Mine | posthoc.md |
| --- | --- | --- |
| sparse M4096 − linear (wd 1e-3) | −0.15 [−0.41, +0.11], 2/7, p 0.20 | −0.15 [−0.41, +0.11], 2/7 |
| sparse M4096 − dense (w 10) | −0.34 [−0.64, −0.04], 2/7, p 0.033 | −0.34 [−0.64, −0.04], 2/7 |
| dense (w 10) − linear (wd 1e-3) | +0.19 [−0.14, +0.52], 4/7, p 0.21 | +0.19 [−0.14, +0.52], 4/7 (= REVIEW-018) |

**Supporting checks:**
- Head means match posthoc.md and FAIR-001 analysis.md, in source / L080 / L090 order:
  - M4096: 49.90 / 49.11 / 47.72
  - linear (wd 1e-3): 49.71 / 49.22 / 48.26
  - dense (w 10): 50.14 / 49.38 / 48.24
- For every (level, seed), the split digest is identical across all 7 heads used: M4096, sparse w1, linear old and new, dense old and new, sparse w3.
- The M4096 run config (`runs/RETEST-001/sparse-M4096/source/seed45/done.json`) has reconstruction_weight 1.0, k 1024, lr 1e-4, weight decay 0 and dependency/coherence 0. This confirms "never re-tuned".
- Context numbers reproduce:
  - M4096 − linear old: +0.65 [+0.45, +0.85], 7/7.
  - M4096 − sparse M2048 (w 1): +0.63.
  - F1: −0.20 [−0.48, +0.08].
  - F2: −0.39 [−0.48, −0.30].
  - K2: +0.60 [+0.30, +0.89].
  - linear new − old: +0.80.
  - dense new − old: +1.06.
  - The identity K2 − (linear new − old) = F1 holds seed by seed (O-6 of REVIEW-018).
- **Not in COORD-009 (for information).** Per level, M4096 − re-tuned linear is +0.19 at source, −0.11 at L080 and −0.54 [−0.96, −0.11] at L090.
- **Also computed:** M4096 − sparse w3_k512 = **+0.05** [−0.20, +0.30], 3/7. This is the sign-flipped form of B6's "sparse w3 − M4096 −0.05" (see B-1).

**Labelling and justification.**
- The post-hoc is labelled adequately where it is introduced (status B3; draft 7.3 and 7.6; DECISIONS; RESEARCH_STATUS; COORD-009/report.md). Each place says post-hoc, exploratory, and that M4096's reconstruction weight was never re-tuned.
- Using it to supersede "M4096 is ahead of linear / the most accurate head" is justified:
  - against the re-tuned linear head, the CI's upper end (+0.11) excludes the earlier +0.65 lead;
  - the re-tuned dense head is above M4096 (CI excludes 0, uncorrected).
- The supersession is correctly framed as a change of reading, not of RETEST-001's measured numbers.
- One place mislabels it: the 6.4 box says "comparable tuning" (B-4).

### 1.2 New and changed numbers (check 1)

I checked every number in the `git diff` of the four files against FAIR-001 `analysis.md` and `analysis_val.md`, REVIEW-018, posthoc.md and my own recomputation.

- **status.md B7:**
  - phase-A gains: +0.85 [+0.77, +0.92]; +1.02 [+0.80, +1.25]; +0.26 [+0.11, +0.41], 5/6;
  - same-w table: 59.20/59.84, 59.92/60.04, 60.65/60.65, 61.43/61.37, 61.69/61.67;
  - w-10 difference: +0.02 [−0.08, +0.12];
  - F1/F2 table, including Holm 0.125 and 0.0001;
  - head means;
  - validation contrasts: +0.55 [+0.27, +0.83] and +0.53 [+0.33, +0.73];
  - ImageNetV2 +0.19 [−0.14, +0.52];
  - +0.80 and +1.06 with their CIs;
  - per-level and compression-cost values;
  - top-5: 74.68 / 75.00 / 74.77.
- **status.md B3, B6, C, D and E2d:** −0.15 and −0.34 with their CIs; K2 − 0.80 = F1 = −0.20; the SEED-001 and compression rows; the D tolerance item (+0.08, −0.39); and E2d's 00:42:54Z, 2/4 and +0.55. All correct **except** the MSWEEP row of C (B-1).
- **Draft:**
  - 6.2: the grids and the adopted settings;
  - 6.3: the lists;
  - 6.4: −0.15, +0.58 (CI down to +0.35), −0.20, +0.08 and −0.39;
  - 7.3: −0.15 [−0.41, +0.11];
  - 7.6: all numbers, including 61.69/61.67, +0.19, −0.34 and the costs;
  - 8: −0.20;
  - 10: −0.20, −0.39, +1.06 and +0.19.
  All correct.
- **DECISIONS.md and RESEARCH_STATUS.md:** +0.80, +1.06, +0.26/0.30, −0.20 [−0.48, +0.08], −0.39, +0.65 and −0.15 [−0.41, +0.11]. All correct.

### 1.3 Reviewer points (check 3)

| Point | Applied? | Where |
| --- | --- | --- |
| O-1 (00:42:54Z) | yes | status E2d |
| O-2, O-3 | yes | E2d |
| O-4 / F-1 | mostly | status B7 has all three parts (+0.19; +0.55/+0.53, selection-optimistic; w ≤ 10). D, DECISIONS, RESEARCH_STATUS, draft 7.6, 9 and 10 carry "w ≤ 10" and/or +0.19. The **draft does not give the validation contrasts** (+0.55/+0.53), and section 10's sentence also covers the untested sparse w 10 head (O-1 below). |
| O-5 | yes | B7 F1 (+0.08) and F2 (inside ±0.5, lower end −0.48); D; draft 6.4 and 7.6; DECISIONS |
| O-6 / F-2 | yes | B6 note; B7 "is an inference"; draft 7.6 "Our inference ... stay valid as measured"; DECISIONS "K1 and K2 measurements stay valid"; RESEARCH_STATUS "(inference)". "Tuning artifact" appears nowhere as a fact. |
| O-7 | yes | B7 F2; draft 7.6 "not one of the readings declared in advance" |
| O-8 | yes | B7 caveats; draft 7.6 and 9. B7's "(most for sparse)" is slightly off; see O-3. |

### 1.4 Earlier numbers and superseded readings (check 5)

- Every number on a removed (`-`) line of the four diffs still occurs in the file (scripted check). No number was changed.
- **DECISIONS.md:** the 2026-11-28 heading now says "superseded only where the 2026-11-30 update says so".
- **RESEARCH_STATUS.md:** the 2026-11-28 update is marked "(historical; see the 2026-11-30 update)".
- **status.md:**
  - B3 and B6 keep the old readings and add "Revision 6" notes.
  - D's LOSSK-001 item is struck through and marked answered.
  - The C rows are appended to, not rewritten.
- **Draft:** sections 6.4, 9 and 10 replace the old "+0.60 beats linear at 0.5 pp" text instead of keeping it. Each replacement says what superseded it, which is reasonable for a draft's conclusion. Section 7.5, however, keeps the old reading unmarked (B-2).
- `harness.py check` returns `ok: true`, with the earlier COORD copies of the four files listed as superseded.

## 2. Blocking findings

- **B-1 (wrong sign).** File: `ai_harness/artifacts/COORD-004/status.md`, section C, MSWEEP-001 row.
  - Current text: "At tuned rates 4096 vs 2048 is +0.63 pp; against the re-tuned w-3 sparse M2048 head it is **−0.05** (LOSSK-001, exploratory)".
  - The quantity in this row is M4096 minus the other head. Here M4096 − sparse w3_k512 = **+0.05** [−0.20, +0.30], 3/7. B6's "−0.05" is sparse w3 − M4096.
  - As written, the row implies the bigger dictionary is now behind the re-tuned M2048 head, and it puts the sign opposite to the "−0.15 against the re-tuned linear head" that follows.
  - Fix: "…it is +0.05 [−0.20, +0.30] (no detected difference; LOSSK-001, exploratory)".
- **B-2 (contradiction inside the draft; superseded reading not marked).** File: `ai_harness/artifacts/WRITE-001/report_draft.md`, section 7.5, the "Against linear" bullet.
  - Current text: "At a 0.5 pp tolerance it would count as better, though only on the point estimate (section 6.4)."
  - Section 6.4, which this bullet cites, now says that the +0.60 "no longer counts as beating linear". The old 6.4 line that told the reader to "Rewrite section 7.5 too" was dropped, but 7.5 was not marked.
  - Fix: append "This reading is superseded by section 7.6: against the comparably tuned linear head, sparse − linear is −0.20 pp [−0.48, +0.08]."
  - Also label the 7.5 table row "Sparse, w 3 − linear (weight decay 1e-4)".
- **B-3 (contradiction inside one bullet, plus a factual error).** File: draft, section 9, the bullet "Settings not re-tuned at the final learning rate".
  - The lead still lists "weight decay for **the linear head** and the reconstruction-loss heads" as not re-tuned. The same bullet, and section 7.6, then say the linear head's weight decay was re-tuned in FAIR-001.
  - "With the learning rate held fixed" is wrong for linear: FAIR-001 searched lr {1e-3, 3e-4, 1e-4} × weight decay.
  - Fix: drop "the linear head and" from the lead. Say the learning rate was held fixed for the dictionary heads, and that the linear head's lr and weight decay were searched jointly.
- **B-4 (mislabel / overclaim).** File: draft, the section 6.4 box, the 4096-atom line.
  - Current text: "…so its lead over linear **does not survive comparable tuning**".
  - The M4096 head received no extra tuning. COORD-009's own report calls this "again an unequal comparison (now against M4096)".
  - Fix: "…against the re-tuned linear head of section 7.6 the 4096-atom head is −0.15 pp [−0.41, +0.11] (post-hoc, exploratory; its own reconstruction weight was never re-tuned), so it no longer counts as a lead over linear."
- **B-5 (validation-only or absence-of-evidence statements written as facts).**
  - Draft 7.6 has the bold heading "**Sparse and dense are the same once the reconstruction weight is tuned.**" The equality is a validation-only, descriptive, selection-cell result. The only ImageNetV2 sparse–dense test (F2) is detected-negative. Fix: "Sparse and dense match on validation once the reconstruction weight is tuned."
  - `RESEARCH_STATUS.md` says "sparsity adds nothing over dense at equal reconstruction weight". Fix: add "(validation, w 1–10)".
  - `DECISIONS.md` (sparse-head row) and draft section 10 both state "top-k sparsity does not improve accuracy". Elsewhere the project says "no detected difference; not an equivalence test", and this was measured only at M = 2048, k 512 vs dense M2048. Fix: "no detected accuracy benefit from top-k sparsity (M 2048; on validation equal to dense at each w ≥ 1)".

## 3. Optional points

- **O-1 (F-1 completeness).** Draft 7.6's "Conditional on w ≤ 10" bullet omits the validation contrasts that status B7 gives: sparse w10_k512 − linear +0.55 [+0.27, +0.83] and dense w10 − linear +0.53 [+0.33, +0.73], selection-optimistic.
  - Section 10's "no 2048-wide head is detectably better than a comparably tuned linear classifier on ImageNetV2 … for weights up to 10" also covers sparse w 10, which was never tested on ImageNetV2.
  - Suggest adding "(sparse w 10 not tested on ImageNetV2)" in section 10, and the two validation contrasts in 7.6. This is what the cross-review's F-1 asked for.
- **O-2.** Draft 6.1 (line 104) still reads "Final settings: … 3e-4 for the linear head (weight decay 1e-4)". Suggest "Main-experiment settings" or a pointer: "(weight decay 1e-3 after section 7.6)".
- **O-3.** status.md B7 says "validation maxima are unequally optimistic (most for sparse)". Sparse and linear each take their maximum over 15 settings; only dense (5) is smaller. Suggest "(least for dense)". This was carried over from REVIEW-018 O-8.
- **O-4.** Draft 6.4 box still opens "six Holm-detected results become meaningful findings", including the M4096 − linear +0.65. Revision log 7 says the box "no longer counts … the M4096 leads over linear as findings at 0.5 pp". After B-4, consider "five, plus the M4096 − linear lead, which no longer holds against the re-tuned linear head".
- **O-5.** Draft 10 "Sparse dictionary": "The 4096-atom head's lead also disappears against the re-tuned linear head (post-hoc)". Suggest adding "; its own weight was never re-tuned".
- **O-6.** Draft 7.3 ("so the dictionary heads' advantage shrinks toward level 90") and status B3 ("their small edge over linear shrinks toward level 90") refer to the old linear head. A parenthetical "(over the old linear setting)" would avoid a clash with 7.6, where the re-tuned linear head is ahead of the sparse head at L090 (−0.43 [−0.78, −0.07]).
- **O-7.** In status B3 the parent bullet still opens in bold "The M4096/k1024 head is the most accurate". The Revision-6 sub-bullet marks it, but "(among the RETEST-001 heads)" in the parent would make it read correctly on its own.

## 4. Contradiction sweep (check 4): summary

I read sections 2, 6.1–6.4, 7.3–7.6, 8, 9 and 10 of the draft, status.md A–F, and the new sections of DECISIONS.md and RESEARCH_STATUS.md for statements about sparse vs linear, sparse vs dense, M4096, the reconstruction weight and the tolerance.

- **Sparse vs linear:** consistent across the four files (−0.20, not detected; conditional on w ≤ 10), except draft 7.5 (B-2).
- **M4096:** consistent, except the status C sign (B-1) and the 6.4 wording (B-4).
- **Reconstruction weight:** consistent: dense +1.06, sparse +0.58, w edge unresolved.
- **Tolerance readings:** consistent between status D and draft 6.4, apart from B-4 and O-4.
- **Not-re-tuned list:** status D (revision 6) is correct; draft 9 is not (B-3).
- **Overclaims:** B-5 and O-1. There is no claim about sparsity beyond w ≤ 10 except the unqualified "does not improve" (B-5), and "tuning artifact" is never stated as fact.

## 5. Files

- [check_numbers.py](check_numbers.py): the independent recomputation (standard library only).
- **Inputs read:**
  - `runs/RETEST-001/results.csv`, `runs/FAIR-001/results.csv` and `runs/LOSSK-001/results.csv`;
  - `runs/RETEST-001/sparse-M4096/source/seed45/done.json`;
  - COORD-009's task.json, report.md, posthoc.py and posthoc.md;
  - FAIR-001's report and analysis files;
  - REVIEW-018's report;
  - the ledger events 236–252 (read-only);
  - the four shared files and their `git diff`.

<!-- Transcription note (coordinator claude-orient-20261122-a): reviewer-20261128-a returned this report as text (the reviewer writes no files in the project). It was saved verbatim below; the only change is removing the 2-space indentation the hand-back added to every line. check_numbers.py was copied byte-for-byte from the reviewer's scratchpad file (sha256 767c1df0a240857549512a38dc8704f927da68f29465a4e9565e75c5dee8f65e, as the reviewer reported). The reviewer was then asked to verify both copies before submitting REVIEW-017. -->

# REVIEW-017: independent review of COORD-007 (LOSSK-001 added to the shared files and the draft)

Reviewer: `reviewer-20261128-a`. I did not write COORD-007, LOSSK-001 or REVIEW-016. Date: 2026-11-28.

**Verdict (recorded in the ledger): COORD-007 — revise.**
- Every number checks out against LOSSK-001's analysis files and my own recompute from the raw runs.
- No earlier number or verdict was changed.
- The evidence files are byte copies.
- There are two blocking findings (B-1, B-2). Both are wording fixes of a sentence or less: places where a qualifier misdescribes the data, or where the conclusion contradicts itself.
- O-1 to O-8 are optional.

## 1. What I checked

The checks follow the REVIEW-017 task.json items (1)–(6).

**Inputs read:**
- COORD-007 `task.json`, `report.md` and `evidence/`.
- `git diff HEAD` of the four files. All four were last committed in e84b138, before COORD-007.
- LOSSK-001 `report.md`, `analysis.md`, `analysis_val.md`, `analysis.json` and `val_log.txt`.
- REVIEW-016 `report.md`.
- The cross-review note on REVIEW-016 by `reviewer-20261127-z` (`harness.py show REVIEW-016`, event 221).
- `runs/LOSSK-001/val/**/done.json` (72 files), `runs/LOSSK-001/results.csv` and `runs/RETEST-001/results.csv`.
- `harness.py check` and `harness.py status`.

**How I checked:**
- I wrote my own standard-library script, `check_numbers.py`, outside the project and ran it with `-B -I`. It does not import any project script.
- I also ran sha256 hashes, byte comparisons and a line-ending/BOM check in Python, and searched the four files for stale head-comparison wording.

**Scope:** read-only outside REVIEW-017. No training, no GPU, read-only git only.

## 2. Number checks (item 1)

Values were recomputed from the raw run files. "Quoted" means the value appears in the four files.

### Phase A (from 72 done.json files)

| Quantity | Recomputed | Quoted | Match |
| --- | --- | --- | --- |
| c* | w3_k512, 61.43% | w 3, k 512 | yes |
| c* − w1_k512 | +0.780 pp, sd 0.205, CI [+0.565, +0.995], 6/6 | +0.78 [+0.57, +0.99], 6/6 | yes |
| Means over k, w = 0.1 / 0.3 / 1 / 3 | 59.06 / 59.70 / 60.41 / 61.08 | same | yes |
| Runner-up w3_k1024 | 0.073 pp behind | 0.07 pp | yes |
| Median best epoch, w ∈ {0.1, 0.3} and k ≤ 512 | 20 / 19 / 20 / 18 | "18–20" | yes |

On the median-epoch row: w1_k256 (19) also binds, but w1_k512 (15.5) does not, so "small w" has to mean w ≤ 0.3. Read that way the range is correct.

### Active atoms (val_log.txt)

All 72 logged histories align with done.json, with 0 mismatches.

| Config | Selected epoch | Epoch 20 | Quoted (E2c, B6) |
| --- | --- | --- | --- |
| w3_k1024 | 843.9–898.8 | 909.5–944.8 | 844–899 / 909–945 |
| w0.3_k1024 | — | 1013.5–1018.1 | 1013.5–1018.1 |

All k = 256 and k = 512 runs are exact (256.0 and 512.0). So the E2c row correcting REVIEW-016 is right.

### Phase B (ImageNetV2-source top-1, seeds 45–51)

The data are 105 rows (5 heads × 3 levels × 7 seeds), with one split digest per seed across all heads.

**Mean top-1 by head (source / L080 / L090), all match:**
- w3_k512: 49.71 / 49.05 / 47.83
- old sparse: 49.29 / 48.45 / 47.10
- linear: 48.94 / 48.42 / 47.43
- dense: 49.10 / 48.42 / 47.06
- M4096: 49.90 / 49.11 / 47.72

**Confirmatory tests, pooled over levels:**

| Test | Mean (pp) | sd | 95% CI | Seeds positive | p | Holm p | Smallest seed |
| --- | --- | --- | --- | --- | --- | --- | --- |
| K1 (re-tuned − old sparse) | +0.581 | 0.253 | [+0.347, +0.816] | 7/7 | 0.00091 | 0.00181 | +0.31 |
| K2 (re-tuned − linear) | +0.599 | 0.319 | [+0.304, +0.894] | 7/7 | 0.00254 | 0.00254 | +0.06 |

- Both are identical to `analysis.json`.
- Neither is meaningful at 1.0 pp; both CIs lie wholly below 1.0.
- Both are meaningful at 0.5 pp, but both CI lower ends are below 0.5. K1 clears 0.5 by 0.081 pp and K2 by 0.099 pp (see B-1).

**Exploratory comparisons, all match:**
- Against dense: +0.668 [+0.396, +0.939], 7/7.
- Against M4096: −0.050 [−0.298, +0.198], 4/7.
- Gain per level (source / L080 / L090):
  - over old sparse: +0.42 / +0.60 / +0.73
  - over linear: +0.77 / +0.63 / +0.40
- Compression cost of the re-tuned head: 0.663 [0.418, 0.908] at L080 and 1.876 [1.576, 2.175] at L090.
- Cost differences, every CI including 0:
  - against old sparse: −0.18 and −0.31
  - against linear: +0.14 and +0.37
- Top-5 (source evaluation):
  - re-tuned: 74.77 / 74.13 / 73.48
  - old sparse: 74.30 / 73.46 / 72.76
  - linear: 73.91 / 73.30 / 72.84

**Result:** every LOSSK-001 number quoted in status.md B3/B6/C/D/E2c, the draft (6.2, 6.3, 6.4, 7.5, 8, 9, 10), DECISIONS.md and RESEARCH_STATUS.md matches, rounded consistently. I found no wrong number.

## 3. Reviewer wording (item 2)

| Point | Where it appears | Status |
| --- | --- | --- |
| O-1 "likely overstates", not "upper bound" | B6, draft 7.5, DECISIONS, RESEARCH_STATUS, E2c. "Upper bound" appears only as the quoted old wording in E2c. | Reflected |
| O-2 "consistent with selection optimism" | B6, draft 7.5, E2c. "As selection optimism predicts" appears only in E2c as the old wording. | Reflected |
| O-3 budget binds at small w and k ≤ 512 | B6 and E2c | Reflected (not in the draft; see O-3 below) |
| O-4 / F-1 k is nominal at k = 1024 | B6 and E2c, with the selected-epoch figures | Reflected; numbers verified |
| O-5 order of the disclosed row | E2c | Reflected accurately |
| O-6 / F-2 stray `__pycache__` | E2c | Reflected. The folder is absent now. I cannot verify who deleted it. |
| O-7 "7.5–8.5" slip | E2c | Reflected; medians verified (7.5, 8, 8.5) |
| O-8 settings files | Copied to evidence/, noted in E2c | Reflected |
| F-3 point estimate at 0.5 pp | B3 note, B6 readings, D, DECISIONS, RESEARCH_STATUS, draft 6.4 and 7.5 | Reflected for K2, but its contrast wording misstates K1 (B-1) |

The coordinator's F-1 / F-2 / F-3 labels correspond to the cross-review's (a) / (b) / (c). The 1013.5 correction is part of (a) and gets its own E2c row; that is acceptable.

## 4. Unequal-tuning caveat and both tolerance readings wherever +0.60 appears (item 3)

| Location | Unequal tuning | 1.0 pp reading | 0.5 pp reading |
| --- | --- | --- | --- |
| status B3 note | yes ("read B6") | yes | yes |
| status B6 | yes ("main caveat") | yes | yes |
| status C, SEED-001 row | yes | no | no |
| status D | yes (fairness item) | implied | yes |
| draft 6.4 box | n/a | n/a | yes |
| draft 7.5 | yes | yes | yes |
| draft 8 (closing paragraph) | yes | no | no |
| draft 9 | yes | n/a | n/a |
| draft 10 | partly ("after more tuning") | yes | **no** |
| DECISIONS update row | yes | yes | yes |
| DECISIONS change log | by reference | yes | no |
| RESEARCH_STATUS headline | yes | yes | yes |

- Section 10, the conclusion, is the one place where a missing qualifier matters. It is part of B-2.
- The section C row and the section 8 paragraph both point to B6 or 7.5, so those gaps are non-blocking (O-1).

## 5. Diff against HEAD (item 4)

- `git diff --stat HEAD`:
  - status.md +64/−7
  - draft +38/−6
  - DECISIONS +15/−2
  - RESEARCH_STATUS +23/−2
- `--word-diff=porcelain` removals are only:
  - dates and revision headers;
  - the DECISIONS "Update, 2026-11-27" heading (renamed, as stated);
  - the RESEARCH_STATUS "Updated" line (condensed);
  - the seed/pre-registration lists in draft 6.3 (extended);
  - the 6.2 "not re-tuned" header (scoped to sections 7.2–7.3);
  - "k," and "the reconstruction weight," moved out of the draft 9 list into a new sentence;
  - the Appendix B runner list (extended).
- Every removed line in status.md is re-added with text appended:
  - the title date;
  - the revision header;
  - the SEED-001 row;
  - the compression-tolerance row;
  - the D tolerance and "not re-tuned" items;
  - the F "Settled choices" line.
- The +0.02 pp RETEST-001 result is kept unchanged in B3, draft 7.3 and the historical DECISIONS and RESEARCH_STATUS sections.
- **Result:** no earlier number or verdict was changed. All edits are additions or the edits COORD-007 lists.

## 6. Evidence and integrity (item 5)

- `COORD-007/evidence/settings_val.json` and `settings_test.json` are byte-identical to `runs/LOSSK-001/settings_*.json` (`cmp`; sha256 `90a109ac…` and `a857ff58…`). They match the ledger hashes.
- All four shared files match their COORD-007 ledger hashes.
- All four are valid UTF-8 with LF line endings (0 CRLF) and no BOM, as COORD-007's report states.
- `harness.py check` returns `ok: true`, with COORD-006's copies listed as superseded.

## 7. Findings (item 6)

### Blocking

**B-1. The 0.5 pp point-estimate caveat is applied to K2 only and phrased so that K1 looks sturdier.**

Three places contrast the two tests:
- status.md D: "at 0.5 pp the re-tuned sparse head's leads over linear (+0.60) and over its w-1 version (+0.58) also become meaningful (B6), **the first only on the point estimate**";
- draft 6.4 box: "**The first rests on the point estimate only**: its CI goes down to +0.30";
- RESEARCH_STATUS.md: "meaningful at 0.5 pp, **the linear comparison only on the point estimate**".

That implies K1's 0.5 pp reading is supported by its CI, and it is not:
- K1's CI lower end is +0.347 (< 0.5);
- K1 clears 0.5 by only 0.081 pp, less than K2's 0.099;
- K1's smallest seed is +0.31.

Both readings rest on the point estimate only. The cross-review's F-3 named K2 because the "beats linear" reading was the one at issue. The same reasoning applies to K1.

**Fix:** for example, "both only on the point estimate (CIs down to +0.35 and +0.30)", in those three places. Optionally add the same caveat to the K1 verdict cell in B6.

**B-2. Draft section 10 ("Sparse dictionary") now contradicts itself and drops the 0.5 pp reading.**

The bullet keeps:
- "At properly tuned learning rates it does not beat a linear classifier (no detected difference)";
- "**Only** the M4096/k1024 head is slightly more accurate".

It then adds that the re-tuned 2048-atom head is "+0.6 pp better than linear (all 7 seeds, below our tolerance)". That difference is detected (Holm p 0.0025), so the first sentence and "Only" are now wrong for the head the bullet describes.

The new sentence also omits:
- the 0.5 pp reading;
- the "likely overstates" qualifier, which is acceptance item (3) and REVIEW-016 O-1.

Section 10 is the most-read part of the draft.

**Fix:** for example,
- restrict the first clause to the original reconstruction weight: "With its original reconstruction weight, at properly tuned learning rates it does not beat …";
- drop "Only";
- end the new sentence with "(detected in all 7 seeds; below our 1 pp tolerance, meaningful at 0.5 pp only on the point estimate), but after more tuning than the linear and dense heads received, so it likely overstates the dictionary's contribution".

### Non-blocking

- **O-1. Two places give +0.60 without its tolerance qualifier.**
  - The status.md section C SEED-001 row gives +0.60 and +0.67 (the latter exploratory) without "detected, below 1.0 pp".
  - The draft section 8 closing paragraph ("brought back a smaller advantage over linear, +0.60 pp") has the same gap.
  - Both point to B6 or 7.5, but a three-word qualifier would satisfy acceptance item (3) strictly.
- **O-2. RESEARCH_STATUS.md lists COORD-007 too early.** It appears under "Accepted since 2026-11-27" with review "see ledger", but it is still under review. Suggest "under review (REVIEW-017)" until accepted.
- **O-3. Draft 7.5 lacks the budget-binds qualifier.** Its validation bullet ("accuracy rose with the reconstruction weight at every k") does not carry REVIEW-016 O-3. The statement is true as a description, and the trend also holds at k = 1024, so a half-sentence is optional.
- **O-4. No forward pointer from draft 7.3 to 7.5.** Draft 7.3 still states "no better than a linear classifier" for the w-1 head. It is correct as measured. Status.md B3 got a revision-4 note, but 7.3 has no pointer to 7.5; a parenthetical "(with the reconstruction weight of 1; see section 7.5)" would help.
- **O-5. Draft 6.2 scope note omits 7.4.** The "not re-tuned" list is now scoped "for the experiments of sections 7.2 and 7.3". The 7.4 sparse CE-only head also kept k = 512 and the same initialization. The following WD-001 bullet covers what 7.4 did tune, so this is a precision point only.
- **O-6. "Their k" in draft 9 is slightly off.** It says "the dense and M4096 heads keep weight 1 and their k". The dense head has no k (all atoms active), so "M4096 keeps its k" is more precise.
- **O-7. E2c is a little unfair to REVIEW-016.** Its F-3 row says REVIEW-016 gave "the 0.5 pp reading of K2 without a caveat". REVIEW-016 did note that the rule is "point estimate ≥ tolerance"; what it lacked was the CI observation. The same point also applies to LOSSK-001 §1 itself, and to K1 (see B-1).
- **O-8. Housekeeping.**
  - The RESEARCH_STATUS "Updated" line condenses COORD-006's wording-fix description; that history is still in the 2026-11-27 section.
  - The task states in RESEARCH_STATUS's "Not yet started" list (REPRO-001, REVIEW-001, SYNTH-001, LIT-002 pending; WD-001A pending) match `harness.py status`.

## 8. Verdict

**COORD-007: revise.**
- Items (1), (4) and (5) pass completely:
  - every number is correct;
  - there are no unannounced edits and no changed earlier verdict;
  - the evidence files are byte copies.
- Item (2) passes except for the K1/K2 asymmetry (B-1).
- Item (3) fails in section 10 (B-2), and loosely in two places that point to B6 or 7.5 (O-1).
- B-1 and B-2 are each a one-sentence fix. After them, I would expect to accept on re-review without re-running any number check.

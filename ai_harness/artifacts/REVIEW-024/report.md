> **Transcription note (coordinator `claude-orient-20261122-a`, 2026-11-30):** the reviewer's tool environment did not allow it to write this file, so it returned the text and the coordinator saved it verbatim below, as for earlier reviews. The reviewer is asked to verify this copy before submitting.

# REVIEW-024: review of COORD-011, with a cross-review of REVIEW-023

Reviewer: `reviewer-20261130-j` (role reviewer). Date: 2026-11-30. Read-only outside this folder. No training, no GPU. R101 / FLEET / REVIEW-022 were out of scope.

## Verdicts

- **REVIEW-023 (cross-review): accept.** No substantive error found.
- **COORD-011: accept.** O-1 to O-7 were applied as described. The only added numbers are 98.8% and 99.1%, which match R50-001 `analysis.md` (98.76 and 99.09). Nothing else changed, and this was checked byte for byte (section 2).

## 1. Cross-review of REVIEW-023

| Check | Result |
| --- | --- |
| Status B8 P1–P4 (mean, 95% CI, 7/7, Holm p, readings at 1.0 and 0.5 pp) vs `R50-001/analysis.md` | match. Holm p for P4 is "0.0000" in analysis.md and "< 0.0001" in B8 |
| B8 S1 +0.70 [+0.55, +0.84], 7/7; per level +0.68 / +0.87 / +0.55 | match |
| B8 means 58.85 / 58.12 / 57.65 and 59.53 / 58.99 / 58.20; untouched classifier 63.14 / 57.13 / 49.77 | match |
| Draft §7.7 table (0.73 [0.46, 0.99], 1.20 [0.96, 1.44], 0.54 [0.42, 0.66], 1.33 [1.19, 1.46]; 58.85%, 59.53%) | match |
| Draft §7.7 ResNet-18 level-90 costs 1.45 and 1.90 | match: the readings line in analysis.md; also 49.71 − 48.26 and 50.14 − 48.24 |
| Phase A 69.89% / 70.63%, flags, dense median best epoch 19, 15 unstable runs | match: `analysis_val.md` and R50-001 report line 72 |
| 76.144%; feature variance 0.2105 / 0.8575 (shown as 0.211 / 0.857) | match: `runs/R50-001/reference.json` |
| Parameter ratios 12.19× and 6.04×; w × variance 6.33 and 8.57; w equivalent 7.39 | arithmetic correct (REVIEW-023 `check_coord010_output.json`) |
| Evidence copies: `COORD-010/evidence/*` vs `runs/R50-001/*` | 4 of 4 SHA-256 recomputed and identical (5bb83113…, 5df26220…, f6144c4e…, 7a2c5138…) |
| REVIEW-023 artifacts vs its ledger hashes | identical. The coordinator's transcription note is line 1 of report.md, inside the hashed file |
| "Diff only extends earlier lines" | right in substance. In each pair, the removed line's text and numbers survive in its replacement (word-level difflib check). Strictly, three edits are rewordings rather than appends: the DECISIONS old 2026-11-30 heading lost its "read this first" pointer; in draft §6.3 the "and" moved when R50-001 was added to the lists; the RESEARCH_STATUS "Updated" line was reordered. REVIEW-023's own §3 bullets and its script's `removed_not_prefix` list record this. Wording looseness only; no number or verdict was altered |

## 2. Review of COORD-011

**Separating the COORD-011 edits from the COORD-010 edits.** The current `status.md`, `report_draft.md` and `DECISIONS.md` match COORD-011's ledger hashes. `RESEARCH_STATUS.md` still has COORD-010's hash, so COORD-011 did not touch it. I reversed exactly the edits listed in COORD-011/report.md, plus its revision-log lines and header clauses, in a scratch copy. Each result reproduces the COORD-010 SHA-256 byte for byte:

- status: `5fa5de10…`
- draft: `2282d043…`
- DECISIONS: `e0741c1b…`

So COORD-011 changed nothing beyond the items listed below.

| Point | Old (recovered via hash) → new | Check |
| --- | --- | --- |
| O-1 draft §7.7 | "features are about 4 times smaller per element" → "have about 4 times smaller per-element variance" | correct: the variance ratio is 4.06 and the RMS ratio about 2 |
| O-2 draft §9 | "gives 98.3–98.9% at level 80." → "… at level 80 on ResNet-18 (98.8% and 99.1% on ResNet-50)." | matches 98.76 / 99.09 |
| O-3 draft §8 | "0.73 and 0.54 pp" → "0.73 pp (linear, narrowly) and 0.54 pp (dense)" | ok |
| O-4 draft §5 | "(150 on ResNet-50 plus 2 ResNet-18 checks; …)" inserted | 150 = 108 phase-A runs (9 settings × 2 heads × 6 cells) + 42 phase-B runs; the 2 checks are sanity18 |
| O-5 DECISIONS row | "the change from ResNet-18's +0.19 pp (not detected) is untested;" inserted | +0.19 from FAIR-001 / B7 |
| O-6 DECISIONS row | "(chosen over V2 to keep the training recipe and preprocessing equal to ResNet-18's)" → "(the plan's recommendation, chosen by the user after the trade-off was explained: …)" | supported by WORK_SUMMARY §7 (Step 18 decisions; item 7) |
| O-7 status E2e | "the capacity caveat for S1 without the ratio" → "… gives 25.0 M against 2.0 M, but not the ResNet-18 comparison ratio" | ok |
| Logs | status revision 8 (header and log), draft revision 9 (header and log), DECISIONS change-log line | present |

`harness.py check`: ok.

## 3. Optional points (non-blocking)

- **O-a (DECISIONS, "Accepted results" row).** It still says status.md is "now at revision 7". It is now revision 8 (wording only).
- **O-b (draft revision-9 log).** It says "wording only, no number changed" and also lists that ResNet-50's retention was added. The COORD-011 report and ledger summary state the exception correctly. Consider "no earlier number changed".

## Files

None in the project folder besides this report. Scratch scripts (`diffcheck.py`, `reconstruct.py`, `recon_dec.py`) are in the session scratchpad, outside the project.

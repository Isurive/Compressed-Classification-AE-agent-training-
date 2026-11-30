> **Transcription note (coordinator `claude-orient-20261122-a`, 2026-11-30):** the reviewer's tool environment did not allow it to write this file, so it returned the text and the coordinator saved it verbatim below, as for earlier reviews. The reviewer wrote the check files in this folder itself and is asked to verify this copy before submitting.

# REVIEW-023: independent review of COORD-010

Reviewer: `reviewer-20261130-i` (role reviewer). Date: 2026-11-30.
Scope: COORD-010, which adds R50-001 to `COORD-004/status.md` (revision 7), `WRITE-001/report_draft.md` (revision 8), `DECISIONS.md` and `RESEARCH_STATUS.md`. Read-only outside this folder. No training, no GPU. R101 / FLEET / REVIEW-022 work is out of scope.

## Verdict: accept

There are no blocking points. Every number in the new text traces to R50-001 (`report.md`, `analysis.md`, `analysis_val.md`), `runs/R50-001/reference.json`, REVIEW-021 (report and the cross-review note), FAIR-001, or the REASON-003 plan. REVIEW-021 O-1 to O-5 are applied, and O-2 uses the cross-review's corrected ratio (about 12× against about 6×). "Beats linear" is not used for dense − linear in any of the four files. No earlier number or verdict changed. The evidence copies are byte-identical. The optional points below are wording refinements.

## 1. Number tracing (check 1)

I read every added line of `git diff HEAD` for the four files and traced each figure by hand. I also ran `check_coord010.py`, which looks up every number in the added lines in the source corpus. Its only unmatched token is "8,192", which is 8192 with a thousands separator. The substring check is weak on its own, so the manual trace below is the main evidence.

| Figure(s) in the new text | Where | Source | Result |
| --- | --- | --- | --- |
| P1–P4 means, CIs, 7/7, Holm p (0.0005 / 0.0001 / 0.0001 / < 0.0001), readings at 1.0 and 0.5 pp | status B8 table; draft §7.7 table; DECISIONS; RESEARCH_STATUS; draft §10 | `analysis.md` primary family and readings; REVIEW-021 §4 (Holm p 5.5e-5, 8.0e-5, 1.4e-6 round as shown) | match |
| Means 58.85 / 58.12 / 57.65 and 59.53 / 58.99 / 58.20; untouched 63.14 / 57.13 / 49.77 | B8; draft §7.7, §9 ("58.1–59.0%") | `analysis.md`; `reference.json` | match |
| S1 +0.70 [+0.55, +0.84], 7/7; per level +0.68 / +0.87 / +0.55 | B8, D, DECISIONS, RESEARCH_STATUS, draft §6.4, §7.7, §10 | `analysis.md` S1 and per-level line | match |
| Phase-A choices 69.89% and 70.63%, flags, 15 unstable runs at lr 3e-4 | B8, draft §6.2, §7.7 | `analysis_val.md`; R50-001 §4 | match |
| 76.144% (published 76.13%) | B8, draft §7.7 | `reference.json` `S3_pool_source_top1`; R50-001 §3 | match |
| ResNet-18 costs 0.48 / 1.45 and 1.90; ResNet-18 S1 +0.19 [−0.14, +0.52] | B8, draft §7.7 | `analysis.md` readings line and FAIR-001 (status B7) | match |
| Backbone effects (+9.14 / +8.90 / +9.39; +9.39 / +9.61 / +9.97), cost differences and CIs, retention, top-5 | B8 exploratory; draft §7.7 ("+8.9 to +9.4") | `analysis.md` exploratory section | match |
| Holm p 0.0045 (dense L090) and 0.10 (linear L090) over the four cost differences | B8, E2e | REVIEW-021 §6 table | match |
| Parameters 24.98 M, 2.05 M, 3.10 M, 0.51 M, decoder 16.8 M; ratios about 12× and about 6× | B8, D, DECISIONS, draft §6.1, §7.7, §9, §10 | recomputed: 24,980,456; 2,049,000; 3,100,136; 513,000; decoder 16,777,216; ratios 12.19 and 6.04 (REASON-003 plan §2 table; REVIEW-021 §4; cross-review note) | match |
| Feature variance 0.211 / 0.857; "about 4×"; w × variance 6.3 / 8.6; "about w 7" | B8, E2e, draft §7.7 | `reference.json` `feature_scale`; REVIEW-021 §6; recomputed 4.06, 6.33, 8.57, 7.39 | match (see optional O-1 on the draft's wording) |
| Timing: 3.6 GPU-hours, 11 min extraction, 25–30 s linear, 2.3 min dense | draft §5 | R50-001 §2 (23 + 125 + 11 + 48 = 207 min of training, plus 11 min of extraction; "actual about 3.6 h" in §3 S5); `analysis_val.md` mean s/run (linear 23–30 s, dense c* 141 s) | match |
| Times 05:00:17Z and 05:13:07Z (O-7 row) | E2e | REVIEW-021 §1 | match |
| Grids (linear lr × wd; dense lr × w {3, 10, 30}), batch 128, constant Adam lr, 20 epochs, V1 = same recipe and preprocessing | B8, draft §6.1, §6.2, §7.7, DECISIONS | REASON-003 plan §2–§3 (lines on preprocessing, weights and training) | match |
| User quotes "ok lets get started on ResNet-50 then", "V1"; V2 optional extra (2026-11-29) | DECISIONS, status D | WORK_SUMMARY Step 18 and §7 item 7 | match |

## 2. Review wording (check 2)

- **O-1 ("holds, narrowly"; ResNet-18 0.48 pp):** applied in B8 (table and headline), D, E2e, draft §7.7 and §10, DECISIONS and RESEARCH_STATUS. Draft §8's new sentence gives 0.73 and 0.54 without "narrowly" (optional O-3).
- **O-2 with the cross-review correction:** about 12× on ResNet-50 against about 6× on ResNet-18 in B8, E2e, DECISIONS, draft §7.7 and WORK_SUMMARY Step 18. "Untested change between backbones" is in B8, D, E2e and draft §7.7. The 1.5× figure appears only in E2e, as the corrected wrong value. Draft §9 and §10 give 12× alone, which is fine.
- **O-3:** dense − linear is "detected; meaningful at 0.5 pp but below the 1.0 pp working tolerance" or equivalent everywhere new. I searched all four files for "beats linear". It appears only in E2e line 300, quoted as the wrong wording, and in pre-existing text about other heads (status 88, 119, 121; draft 150, 409; RESEARCH_STATUS 87). None is about dense − linear on ResNet-50.
- **O-4:** the per-element-mean MSE and 6.3 vs 8.6 are in B8 and E2e and labelled inference. The draft gives "about w 7".
- **O-5:** the level-90 comparison is "clear only for the dense head", with the width caveat, in B8, E2e and draft §7.7. RESEARCH_STATUS and DECISIONS do not make the level-90 comparison.
- **O-6 to O-8:** recorded in E2e.

## 3. No earlier number or verdict changed (check 3)

`check_coord010.py` lists every removed line in `git diff -U0 HEAD` for the four files. Each one is a line that was extended, not rewritten. I compared each pair by eye:

- **status.md:** the header, the F "Settled choices" line, the A model line, and the D tolerance and claim-scope items. Each has a "Revision 7" sentence appended, and the old text is intact.
- **draft:** the header, §2 scope, the §6.3 lists, the §6.4 "Rewrite sections" line (7.7 added), §9 absolute accuracy (one sentence inserted; 48.4–49.1, 57.28 and 98.3–98.9 unchanged) and the Appendix B list.
- **DECISIONS:** the "Updated" line, and the old 2026-11-30 heading, now marked "superseded only where…". The rows are unchanged.
- **RESEARCH_STATUS:** the "Updated" line, and the old 2026-11-30 heading, now marked historical.

B1–B7 and draft §7.1–7.6 are untouched.

## 4. Internal consistency (check 4)

- The four files agree with each other and with WORK_SUMMARY Step 18 on every number: P1–P4, S1, the readings, 12×/6×, 3.6 h, 9.0 GB and the V1 decision.
- The status D open item, DECISIONS and RESEARCH_STATUS agree on R101-001 ("being prepared") and V2 ("optional extra").
- RESEARCH_STATUS's "Not yet started" list (REPRO-001, REVIEW-001, SYNTH-001, LIT-002, WD-001A) matches the ledger (`harness.py status`).
- `harness.py check` returns `ok: true`, and COORD-010's recorded artifact hashes are current.
- The E2e note that REVIEW-021 was "confirmed by the reviewer before submitting" is consistent with the ledger: the submit, event 287, is by `reviewer-20261130-g` itself. The ledger carries no separate confirmation note.

## 5. Evidence copies (check 5)

All four files in `COORD-010/evidence/` (`sanity18.json`, `reference.json`, `settings_val.json`, `settings_test.json`) have the same SHA-256 as `runs/R50-001/`: 5bb83113…, 5df26220…, f6144c4e… and 7a2c5138… respectively. See `check_coord010_output.json`.

## 6. Wording and overstatement (check 6)

- **General law:** status D says "still not a general law for CNNs", and draft §7.7 says "not a general law for CNNs". Draft §9 limits it to two backbones with V1 weights.
- **Sparsity:** every mention of dense − linear says that k = M says nothing about sparsity and that the sparse arm was not run.
- **Level-90 backbone comparison:** handled as in O-5. Draft §7.7's "a little less than on ResNet-18" is immediately qualified by "clearly smaller … only for the dense head".
- **Narrow linear reading:** see section 2.

No overstatement found.

## Points

**Blocking:** none.

**Optional:**

- **O-1 (draft §7.7 "Tuning caveats"; same in WORK_SUMMARY Step 18).** "ResNet-50's features are about 4 times smaller per element" overstates the size: the per-element *variance* (and mean square) is about 4× smaller, so the feature magnitude is about 2× smaller (√3.94 = 1.99). Suggested: "ResNet-50's features have about 4 times smaller per-element variance, so…". Status B8 already words it correctly.
- **O-2 (draft §9, "Absolute accuracy and the 98% target").** The new ResNet-50 sentence now sits just before "retention … gives 98.3–98.9% at level 80", which is a ResNet-18 range. ResNet-50's level-80 retention is 98.76% (linear) and 99.09% (dense), outside it. Suggested: "On ResNet-18, a different criterion … gives 98.3–98.9% at level 80 (ResNet-50: 98.8 and 99.1%)", or move the ResNet-50 sentence after it.
- **O-3 (draft §8, new closing sentence).** For consistency with O-1, add "narrowly for the linear head", for example "0.73 (linear, narrowly) and 0.54 pp (dense)".
- **O-4 (draft §5).** "152 head-training runs" includes the 2 ResNet-18 sanity runs. Suggested: "152 head-training runs (150 on ResNet-50)".
- **O-5 (DECISIONS, "Wide dense head vs linear on ResNet-50" row).** Consider adding "the change from ResNet-18's +0.19 is untested", as in status B8 and D.
- **O-6 (DECISIONS, "Roadmap step 4" row).** "V1 (chosen over V2 to keep the training recipe and preprocessing equal…)" gives the plan's D3 rationale. WORK_SUMMARY §7 records the user's own concern as not lowering accuracy. Consider "V1 (the plan's recommendation: same recipe and preprocessing as ResNet-18's)".
- **O-7 (status E2e, row "R50-001 §1, §7").** "the capacity caveat for S1 without the ratio" is slightly loose, because R50-001 §1 and §7 give 25.0 M against 2.0 M. Precisely, what is missing is the ResNet-18 comparison ratio. Trivial.
- **O-8 (WORK_SUMMARY.md, not a COORD-010 file; for the coordinator):**
  - The top summary bullet says "Unlike ResNet-18, the dense head now beats linear by +0.70 points". Use REVIEW-021 O-3's wording instead.
  - §7 "Next: with your OK, add it to the status page and the draft … Not yet committed or pushed" is stale after COORD-010.
  - Step 18's "its best epoch is usually the last" should be "median best epoch 19 of 20".

## Files in this folder

- `check_coord010.py`: diff-preservation check, number lookup, evidence hashes and the derived arithmetic.
- `check_coord010_output.json`: its output.
- `report.md`: this review.

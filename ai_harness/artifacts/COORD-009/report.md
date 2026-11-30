# COORD-009: FAIR-001 added to the shared files and the draft

Coordinator: `claude-orient-20261122-a`. Date: 2026-11-30. User approval: "Yes, update them" (2026-11-30).

## What changed

| File | Change |
| --- | --- |
| `ai_harness/artifacts/COORD-004/status.md` | **Revision 6.** Title date. New **B7** (design, phase-A selections, F1/F2, readings, the w ≤ 10 and comparable-tuning caveats, exploratory results). Notes in **B3** (the LOSSK-001 reading superseded; post-hoc M4096 comparisons) and **B6** (K1/K2 stay valid as measured). Section C: the SEED-001, MSWEEP-001 and compression-tolerance rows. Section D: the tolerance and "not re-tuned" items; the LOSSK-001 fairness item struck through as answered; new FAIR-001 items. New **E2d** (REVIEW-018 points). E3 shutdown note. F links. Revision log. |
| `ai_harness/artifacts/WRITE-001/report_draft.md` | **Revision 7.** New **section 7.6**. Sections 6.2 (fairness-check bullet), 6.3 (FAIR-001 in the pre-registered and confirmatory lists), the 6.4 tolerance box, 7.3 (pointer to 7.6; post-hoc M4096 comparison), 7.5 (points to 7.6), 8 (closing sentence), 9 (two limitations), 10 ("Sparse dictionary" and "Reconstruction loss" bullets) and Appendix B. Revision log. |
| `ai_harness/DECISIONS.md` | New "Update, 2026-11-30" section at the top. The 2026-11-28 heading now says it is superseded only where the new update says so. "Updated" line; change-log entry. |
| `ai_harness/RESEARCH_STATUS.md` | New "Update 2026-11-30" at the top; the 2026-11-28 update marked historical; "Updated" line. |
| `ai_harness/artifacts/COORD-009/posthoc.py`, `posthoc.md` | A post-hoc, exploratory computation made at integration (below). |

## Sources and wording

- **Numbers.** From FAIR-001's `analysis.md` and `analysis_val.md`; the validation best-w contrasts (+0.55, +0.53), the same-w difference at w 10 (+0.02 [−0.08, +0.12]) and the ImageNetV2 dense w 10 − linear (+0.19 [−0.14, +0.52]) from REVIEW-018's recomputation; the M4096 comparisons from `posthoc.md`.
- **Reviewer points applied.**
  - REVIEW-018 **O-1** (00:42:54Z, in E2d);
  - **O-2, O-3** (E2d);
  - **O-4**, required by the cross-review's **F-1**: the dense − linear ImageNetV2 number, the validation best-w contrasts labeled selection-optimistic, and "holds for w ≤ 10" wherever a dictionary-head-vs-linear statement is made (status B7, D; DECISIONS; RESEARCH_STATUS; draft 7.6, 9, 10);
  - **O-5** (F1's CI upper end +0.08 excludes an advantage at either tolerance; F2's CI inside ±0.5 pp);
  - **O-6** and **F-2** ("unequal tuning" as an inference; K1 and the K2 measurement stay valid; only the "beats linear" reading is superseded);
  - **O-7** (F2 "dense better" described as an outcome the pre-registration did not script);
  - **O-8** (grid sizes differ; in B7 caveats and draft 7.6).
- **Unchanged.** No earlier number changed. Two readings are superseded as head comparisons: LOSSK-001's "re-tuned sparse beats linear at 0.5 pp", and RETEST-001's "M4096 is ahead of linear" (B3, draft 7.3, the 6.4 box).

## Post-hoc computation (coordinator, at integration; not pre-registered)

- **Why.** The status page and the draft called RETEST-001's sparse M4096 head (w 1, k 1024) "the most accurate head", +0.65 pp over linear. That comparison used the old linear setting (wd 1e-4). FAIR-001's re-tuned linear and dense heads were trained on the same seeds, levels and splits, so the comparison could be redone without new runs.
- **Method.** [posthoc.py](posthoc.py): ImageNetV2-source top-1 from `runs/RETEST-001/results.csv` and `runs/FAIR-001/results.csv`, pooled over source/L080/L090 as the per-seed mean of per-level differences, paired by seeds 45–51 (n 7, t 2.447), the same statistic as the confirmatory families.
- **Result** ([posthoc.md](posthoc.md)): M4096 − linear (wd 1e-3) −0.15 pp [−0.41, +0.11], 2/7; M4096 − dense (w 10) −0.34 [−0.64, −0.04], 2/7; dense (w 10) − linear +0.19 [−0.14, +0.52], 4/7 (matches REVIEW-018).
- **Labels.** Exploratory: not pre-registered, chosen after FAIR-001's results were known, and M4096's own reconstruction weight was never re-tuned, so this is again an unequal comparison (now against M4096). It is used only to stop the shared files calling M4096 ahead of linear.

## Checks

- Each edit was applied by a script that asserts its anchor text occurs exactly once; files are UTF-8 with LF line endings.
- `harness.py check` must pass after submission, with COORD-007's and COORD-008's copies of the four files superseded.

## Revision 1 (after REVIEW-019, verdict revise)

All changes are wording, except one sign. No number changed. They were made after the revise verdict was recorded.

**Blocking points:**
- **B-1.** In status.md section C's MSWEEP-001 row, M4096 − the re-tuned w-3 sparse M2048 head now reads +0.05 [−0.20, +0.30] (no detected difference), not −0.05. B6's −0.05 is the same contrast in the other direction.
- **B-2.** In draft section 7.5, the 0.5 pp reading is marked "superseded by section 7.6", with sparse − linear −0.20 [−0.48, +0.08]. The table row is now labeled "linear (weight decay 1e-4)".
- **B-3.** Draft section 9 no longer lists the linear head's weight decay as not re-tuned. It now says the dictionary heads' learning rate was held fixed, and that the linear head's learning rate and weight decay were searched jointly.
- **B-4.** The draft 6.4 box now describes the M4096 comparison as post-hoc and exploratory, against an M4096 head whose weight was never re-tuned. It no longer says "comparable tuning".
- **B-5.** Wording changes:
  - Draft 7.6 says "match on validation".
  - DECISIONS.md and draft 10 say "no detected accuracy benefit from top-k sparsity (M 2048; on validation equal to dense at each w ≥ 1)".
  - RESEARCH_STATUS.md says "adds nothing detectable … (validation, w 1–10)".

**Optional points:**
- **O-1.** Draft 7.6 gives the validation contrasts (+0.55, +0.53; optimistic). Draft 10 notes that sparse w 10 was not tested on ImageNetV2.
- **O-2.** Draft 6.2 labels its settings "main-experiment settings (sections 7.2–7.3)".
- **O-3.** status.md B7 says grid optimism is least for dense.
- **O-4.** The draft 6.4 box says five findings remain.
- **O-5.** Draft 10 notes that M4096's weight was never re-tuned.
- **O-6.** Draft 7.3 and status B3 refer to the linear head's old setting.
- **O-7.** status B3 says "most accurate among the RETEST-001 heads".

The changes are recorded in the revision logs of status.md and the draft, and in the DECISIONS.md change log. RESEARCH_STATUS.md's COORD-009 row names REVIEW-019.

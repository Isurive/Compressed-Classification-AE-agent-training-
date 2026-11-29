# COORD-007: LOSSK-001 added to the shared files and the draft

Coordinator: `claude-orient-20261122-a`. Date: 2026-11-28. User approval: "Yes, update them" (2026-11-28).

## What changed

| File | Change |
| --- | --- |
| `ai_harness/artifacts/COORD-004/status.md` | **Revision 4.** Title date. New **B6** with the design, K1/K2, both tolerance readings, the unequal-tuning caveat, other caveats and exploratory results. A note in **B3**. Section C: the SEED-001 row and the compression-tolerance row. Section D: the tolerance item, the "not re-tuned" item and new open items. New **E2c** with REVIEW-016 O-1 to O-8 and cross-review F-1 to F-3. F links. Revision log. |
| `ai_harness/artifacts/WRITE-001/report_draft.md` | **Revision 5.** New **section 7.5**. Sections 6.2 (the "not re-tuned" list is limited to sections 7.2–7.3; a follow-up re-tune bullet), 6.3 (LOSSK-001 in the pre-registered and confirmatory lists; the seeds sentence), the 6.4 tolerance box, 8 (closing paragraph), 9 (not re-tuned; new unequal-tuning limitation), 10 (sparse-dictionary bullet) and Appendix B. Revision log. |
| `ai_harness/DECISIONS.md` | New "Update, 2026-11-28" section at the top (accepted results, the re-tune, the revised sparse-head reading, the write-up, still open). The 2026-11-27 heading is renamed. Change-log entry. |
| `ai_harness/RESEARCH_STATUS.md` | New "Update 2026-11-28" at the top. The 2026-11-27 update is marked historical. "Updated" line. |
| `ai_harness/artifacts/COORD-007/evidence/settings_val.json`, `settings_test.json` | Byte copies of `runs/LOSSK-001/settings_*.json`, which `.gitignore` keeps off GitHub (REVIEW-016 O-8). |

## Sources and wording

- **Numbers.** Every number comes from LOSSK-001's `analysis.md`, `analysis_val.md` and `analysis_val.json`, plus the cross-review's F-1 active-atom figures (844–899 at the selected epoch for w3_k1024).
- **Reviewer wording.**
  - "likely overstates", not "upper bound" (REVIEW-016 O-1);
  - "consistent with selection optimism" (O-2);
  - the budget-binds qualifier (O-3);
  - nominal k at k = 1024 (O-4/F-1);
  - at 0.5 pp the linear comparison is meaningful only on the point estimate (F-3).
- **Unchanged.** No earlier number or verdict changed. The +0.02 pp sparse − linear result stays correct for the w-1 head and is kept.

## Checks

- Each edit was applied by a script that asserts its anchor text occurs exactly once.
- Files are UTF-8 with LF line endings.
- `harness.py check` must pass after submission, with COORD-006's copies of the four files superseded.

## Revision 1 (after REVIEW-017, verdict revise)

These are wording changes only; no number changed. They were made after the revise verdict was recorded.

**Blocking points:**
- **B-1.** The 0.5 pp point-estimate caveat now applies to both K1 and K2. The CIs go down to +0.35 and +0.30. Changed in:
  - status.md D, the B6 table and the K1 reading;
  - draft 6.4;
  - RESEARCH_STATUS.md.
- **B-2.** Draft section 10's "Sparse dictionary" bullet now:
  - restricts "does not beat linear" to the original reconstruction weight;
  - drops "Only";
  - gives both tolerance readings and the "likely overstates" qualifier.

**Optional points:**
- **O-1.** +0.60 is qualified in the status.md C SEED-001 row and in draft section 8.
- **O-2.** RESEARCH_STATUS.md's COORD-007 row names REVIEW-017.
- **O-3.** Draft 7.5 has the budget qualifier.
- **O-4.** Draft 7.3 points to 7.5.
- **O-5.** The draft 6.2 scope note covers 7.4.
- **O-6.** Draft 9 now says "M4096 keeps its k".
- **O-7.** The E2c F-3 row is reworded and extended to K1.
- **O-8.** Housekeeping only; no change needed.

The change is recorded in the revision logs of status.md and the draft, and in the DECISIONS.md change log.

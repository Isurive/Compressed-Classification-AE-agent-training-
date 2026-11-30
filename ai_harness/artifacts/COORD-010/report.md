# COORD-010: R50-001 (frozen ResNet-50 storage check) added to the shared files and the draft

Coordinator: `claude-orient-20261122-a`. Date: 2026-11-30. User request: "Yes, update them" (answering "Add R50-001 to the status page and draft write-up?").
Inputs (all accepted):
- [R50-001](../R50-001/report.md) with its `analysis.md` and `analysis_val.md`;
- [R50-001S](../R50-001S/selected.json);
- [REVIEW-021](../REVIEW-021/report.md) (`reviewer-20261130-g`), cross-reviewed by `reviewer-20261130-h`;
- `runs/R50-001/reference.json`.

No new computation was done. Every number is copied from those files; the four Holm p values over the cost differences come from REVIEW-021.

## 1. What changed

| File | Change |
| --- | --- |
| [COORD-004/status.md](../COORD-004/status.md), **revision 7** | header line; note in **A** (Model); new **B8** (design, phase A, P1–P4 table with readings at 1.0 and 0.5 pp, headline, S1 with the capacity and sparsity caveats, w-scale note, exploratory results); **D**: tolerance item, new R50-001 open items, claim scope; new **E2e** (REVIEW-021's points and housekeeping); **F** links; revision log |
| [WRITE-001/report_draft.md](../WRITE-001/report_draft.md), **revision 8** | header; §2 scope; §5 ResNet-50 compute; §6.1 the ResNet-50 heads; §6.2 its grids and adopted settings; §6.3 R50-001 in the pre-registered/confirmatory lists; §6.4 tolerance box; new **§7.7**; §8 closing sentence; §9 new "Two backbones" limitation and ResNet-50 absolute accuracy; §10 storage bullet and a new "Bigger backbone" bullet; Appendix B `run_r50.py`; revision log |
| [DECISIONS.md](../../DECISIONS.md) | new "Update, 2026-11-30 (ResNet-50)" at the top: the user's decisions D0–D4 (V1 over V2), the storage result on ResNet-50, dense − linear, V2 as an optional extra, R101-001 in preparation; the earlier 2026-11-30 heading now says it is superseded only where the new update says so; change log |
| [RESEARCH_STATUS.md](../../RESEARCH_STATUS.md) | new "Update 2026-11-30 (later)" section at the top; the earlier 2026-11-30 section marked historical |
| `COORD-010/evidence/` | byte copies of the git-ignored `runs/R50-001/sanity18.json`, `reference.json`, `settings_val.json` and `settings_test.json` |

## 2. Review wording applied

- **REVIEW-021 O-1:** the linear level-80 reading is "holds, narrowly" (CI upper end +0.99, n = 7), with the ResNet-18 figure 0.48 pp. Applied in status B8 and E2e, draft §7.7 and §10, DECISIONS and RESEARCH_STATUS.
- **O-2, with the cross-review's correction:** the capacity ratio is about 12× on ResNet-50 against about 6× on ResNet-18 (not 1.5×). The change in dense − linear between backbones is untested. Applied in B8, E2e, D, draft §7.7, §9, §10 and DECISIONS.
- **O-3:** dense − linear is described as "detected, +0.70 pp; meaningful at 0.5 pp but below the 1.0 pp working tolerance". "Beats linear" is not used anywhere new. Applied in B8, E2e (as a correction to R50-001 §9 and `analysis.md`), draft §7.7 and §10, DECISIONS and RESEARCH_STATUS.
- **O-4:** the w-scale note gives the per-element-mean MSE and w × variance (6.3 vs 8.6), labelled inference. Applied in B8 and E2e; draft §7.7 gives "about w 7 on ResNet-18" (30 × 0.211 / 0.857 = 7.4).
- **O-5:** the level-90 backbone comparison is "clear only for the dense head" (Holm p 0.0045; linear 0.10), and the dense difference includes the width change. Applied in B8, E2e and draft §7.7.
- **O-6, O-7, O-8:** recorded in E2e. The plan's "4 re-scorings" should read 6 for R101-001; `analyze.py` was hash-locked only at submit; the ledger "coordinator" label is benign.

## 3. Checks

- No earlier number or verdict changed. B1–B7 and draft §7.1–7.6 are ResNet-18 results and are untouched, apart from the scope and pointer sentences listed above.
- Number provenance for the new text:

  | Figure(s) | Source |
  | --- | --- |
  | P1–P4 means, CIs, Holm p and readings; S1 and its per-level values | R50-001 `analysis.md` |
  | Mean accuracies (58.85 / 58.12 / 57.65 and 59.53 / 58.99 / 58.20) | R50-001 `analysis.md` |
  | Phase-A selections and flags; 15 unstable runs | `analysis_val.md` |
  | 76.144%; untouched classifier 63.14 / 57.13 / 49.77; feature variances 0.211 / 0.857 | `reference.json` (and the R50-001 report) |
  | Exploratory backbone effects, cost differences, retention, top-5 | R50-001 `analysis.md` |
  | Holm p over the four cost differences | REVIEW-021 §6 |
  | ResNet-18 comparisons (0.48, 1.45, 1.90, +0.19) | FAIR-001, as already in status B7 |
  | Parameter counts (24.98 M, 2.05 M, 3.10 M, 0.51 M) | REVIEW-021 §4 and the cross-review |
  | Draft §5 run times (about 25–30 s linear, 2.3 min dense, 11 min extraction, 3.6 GPU-hours) | R50-001 report §2 and the `done.json` `train_seconds` medians (linear 26.7 s phase A, 30.9 s phase B; dense 140.7 / 136.5 s) |

- `harness.py check` passes after these edits (see the submit).

> **Transcription note (coordinator `claude-orient-20261122-a`, 2026-11-30):** the reviewer returned this addendum as text; the coordinator saved it verbatim. It is kept in a separate file so the submitted `report.md` keeps its recorded hash. In `report.md`, the last "Next steps" bullet is the coordinator's paraphrase of the reviewer's wording (the reviewer said "needs to decide how REVIEW-025 gets submitted… either save this text as report.md and submit… or tell me to proceed some other way"); the reviewer agreed to keep it and have it noted here.

## Addendum: re-review of REASON-004 revision 1 (reviewer-20261130-l, 2026-11-30)

**Verdict: accept.** I read the revised plan.md (sha256 48bee358…) in full against the original review.

**Blocking items, both fixed:**
- **B1 (detection rule in family H):** Line 40 now says that for H1–H4, "detected" means Holm-adjusted p < 0.05 over the four tests (two-sided paired t, df 6). The unadjusted CI is reported beside it, and the "not detected after Holm (unadjusted CI excludes 0)" label is defined. "Meaningful" now uses the Holm rule. Line 49 says a negative mean that is not detected counts as "not detected". Family P still states that its readings use the unadjusted CIs and that Holm does not enter them, so the two families now have explicit, different rules. That is what I asked for.
- **B2 (sparse-path check S6):** Section 4, item 5 now specifies:
  - **Training path:** the exact training run and folder, comparison of the summary keys and the 20-epoch history, and equality of the head tensors (`encoder.weight`, `encoder.bias`, `center`, `fc.weight`, `fc.bias`) with k = 512, all against LOSSK-001 `val/w3_k512/source/seed42`.
  - **Scorer path:** re-scoring LOSSK-001 `test/w3_k512/source/seed45` at source, with top-1 and top-5 exact and CE within 1e-6.
  - **Gate:** the `S6_sparse_pass` flag in `sanity18.json`, required by `check_phase0()` only for tasks with a sparse head.
  - **Stop rule:** any mismatch stops the task, with no tolerance.
  - **Code timing:** the change is made after R34-001 finishes, guarded by `"sparse" in X.heads`, with the file hash recorded.

  The tensor keys match what the code stores (`LatentClassifier` holds `center` as a parameter).

**Optional points:** all applied correctly:
- the fuller recipe description (train crop 176, repeated augmentation, SGD with cosine lr, weight decay 2e-5);
- the transform assertion (item 6). The `resize_size=[232]` text matches how torchvision prints `ImageClassification`, as seen in check_meta_out.txt;
- linear named as the primary head, and k = 2048 stated as fixed;
- the H1 capacity wording and the H2 wording ("top-k vs ReLU-only codes"), with `active_per_image` reported;
- the H3/H4 power note, and S5 now also timing a sparse run;
- the revised resource estimate. The arithmetic checks: phase A about 4.9 h, total about 7.1–7.5 h;
- the V1 vs V2 limits (resize shrinking JPEG artifacts, head re-selection, no sparse arm on V1);
- the transfer-of-V2-features inference, edges only flagged, and the resize control as user decision E4.

**Non-blocking nits:** none of these changes a reading.
1. Section 5's total says "225 + 4", but phase 0 lists 3 ResNet-18 runs. It should be "225 + 3".
2. For H3/H4, "positive → described" should read "detected positive → described", to match H1/H2. A positive mean that is not detected already falls under "not detected" by the line-40 rule.
3. E2 says "H2 is what separates 'dictionary learning' from 'a wide head'". Line 50's wording is more accurate: "top-k sparsity vs ReLU-only codes at equal width and loss".
4. For R50V2-001, the engineer must implement S6 and the transform assertion in `src/run_backbone.py` before phase 0, after R34-001 has finished. The task.json should copy section 3 word for word.

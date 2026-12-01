# REASON-004: plan for a frozen ResNet-50 **V2** check with and without a dictionary head

Agent: `claude-orient-20261122-a` (reasoning role). Date: 2026-11-30.
User request (2026-11-30): "try ResNet-50 with the new training formula to see if it works better for the compressed image vs uncompressed image using dictionary learning vs not using it".
Status: **plan only, revision 1** (after [REVIEW-025](../REVIEW-025/report.md); changes in section 8). Nothing has been run or downloaded for it.
Labels follow AGENTS.md: proposal, inference, unresolved, user decision. pp = percentage points.

## 1. Questions

"New training formula" means torchvision's **V2 recipe** for ResNet-50 (`IMAGENET1K_V2`, published top-1 80.858% vs 76.130% for V1). V2 was trained for 600 epochs with SGD and a cosine learning rate, weight decay 2e-5, TrivialAugment, random erasing, mixup, cutmix, label smoothing, repeated augmentation, weight averaging and a smaller training crop (176, FixRes); it is evaluated at resize 232 (V1: 256). The backbone stays frozen, and only the head is trained on compressed images, as in every earlier experiment.

- **Q1 (storage):** on the V2 backbone, what does training the head on JPEG level 80 / 90 cost, for each head?
- **Q2 (dictionary learning vs not):** does a sparse dictionary head beat a plain linear head on V2 features, and does sparsity add anything over a dense head of the same width?
- **Q3 (compressed vs uncompressed):** does the dictionary head lose *less* accuracy under compression than the linear head?
- **Exploratory:** does the V2 recipe itself change the compression cost compared with V1 (R50-001), for the same head types?

**Claim scope:** a downstream-head training-storage claim on one more frozen backbone. A V1 vs V2 difference mixes the training recipe and the evaluation resize. Since the architecture is the same, it isolates "recipe + resize", not model size.

## 2. Design (proposal)

| Item | Choice | Why |
| --- | --- | --- |
| Backbone | ResNet-50 `IMAGENET1K_V2`, frozen, 2048-d pooled features | the user's request |
| Preprocessing | the V2 weights' own transform: resize 232, centre crop 224, same mean and std, bilinear with antialias. `ImageView`'s ResNet-18 V1 transform is replaced during feature extraction only; the JPEG compression of the training images is unchanged | V2's published accuracy uses 232; using 256 would handicap V2 (the plan for R50-001 noted this) |
| Data, splits, levels, test, seeds, batch, optimizer, epochs | exactly as R50-001 | isolate the backbone |
| Heads | **linear** (2048 → 1000; 2.05 M; the **primary head** for family P, as in R50-001); **dense** M = k = 8192 (24.98 M + 16.8 M decoder); **sparse dictionary** M = 8192, k = 2048 (= M/4, the rule used for ResNet-18's M2048/k512 and M4096/k1024; same parameters as dense; k is fixed, not tuned) | Q2 needs all three: sparse − linear is "dictionary learning vs not", sparse − dense is "sparsity vs not" |
| Phase A grids (validation, seeds 42–44 × source/L090, 6 cells) | linear lr {1e-3, 3e-4, 1e-4} × wd {1e-4, 1e-3, 1e-2}; dense and sparse each lr {3e-4, 1e-4, 3e-5} × w {3, 10, 30}: 9 settings each, **equal budgets** (the FAIR-001 lesson) | as R50-001 for linear and dense; the sparse grid equals dense's |
| Selection | c* per head = highest mean validation top-1 (ties: lower CE); flags for grid edges and budget binds; locked in R50V2-001S before any ImageNetV2 run | as R50-001 |
| Phase B | each head's c* on seeds 45–51 × source/L080/L090 (63 runs), ImageNetV2 at source (primary) and the training level | |
| Code | `src/run_backbone.py` task `R50V2-001` (already written for R34-001: it supports the V2 transform and the sparse head through the same `sparse_workflow` path as dense) | one wrapper for both tasks |

## 3. Pre-declared analysis (to copy into R50V2-001's task.json)

Metric: ImageNetV2-source top-1, paired by seed 45–51 (n = 7, t = 2.447). Detected = 95% CI excludes 0; meaningful = detected and |mean| ≥ tolerance, at 1.0 pp (working) and 0.5 pp.

- **Family P (storage cost, Q1).** P1–P6 = source − L080 and source − L090 for linear, dense and sparse.
  - Readings per head at level 80, as R50-001: "holds", "holds on average, not shown", "does not hold on average", "shown not to hold".
  - Order: 1.0 pp per head, then the headline (the weakest of the three heads), then 0.5 pp, then level 90.
  - Holm over the six is reported and does not enter the readings (each head's reading uses its unadjusted 95% CI, as in R50-001).
- **Family H (heads, Q2 and Q3), Holm over 4.** For H1–H4, **detected means Holm-adjusted p < 0.05 over the four** (two-sided paired t, df 6). The unadjusted 95% CI and the tolerance readings are reported beside it; a test whose unadjusted CI excludes 0 but which fails after Holm is reported as "not detected after Holm (unadjusted CI excludes 0)". "Meaningful" = detected (Holm) and |mean| ≥ tolerance.
  - **H1 sparse − linear** (pooled over the 3 levels as the per-seed mean of per-level differences): "dictionary learning vs not".
  - **H2 sparse − dense** (pooled): "sparsity vs not, at equal width and loss".
  - **H3 cost(sparse) − cost(linear) at L080** (per seed: (source − L080) of sparse minus that of linear): does the dictionary head lose less at 50:1? Negative = sparse loses less.
  - **H4 the same at L090.**
  - Readings:
    - H1 detected positive and ≥ 1.0 pp → "on ResNet-50 V2 the sparse dictionary head beats linear (25 M vs 2 M deployed parameters; capacity not separated)";
    - detected positive below 1.0 → "detected, below the working tolerance" (with the 0.5 pp status);
    - not detected → "no detected difference (not an equivalence result)";
    - detected negative → described as measured; a negative mean that is not detected counts as "not detected".
    - H2 the same with "top-k sparsity (k = M/4) vs ReLU-only codes at equal width and loss"; `active_per_image` is reported for both heads. Neither H1 nor H2 isolates the reconstruction loss.
    - H3 and H4 have limited power: cost-difference CIs are expected to be about ±0.2–0.4 pp, so "not detected" is the likely outcome unless the effect is larger.
    - H3/H4 detected negative → "the dictionary head loses less under compression"; not detected → "no detected difference in compression cost"; positive → described.
- **Exploratory (labeled):**
  - dense − linear (pooled);
  - V2 − V1 accuracy per head and level, and cost(V2) − cost(V1), for linear and dense against R50-001's locked heads (same seeds, levels and splits);
  - retention; gap to the untouched V2 classifier; top-5; per-level head differences; active atoms per image for sparse.
- **Checks** as R50-001: split digests, 20-epoch histories, instability, selected epochs, per-run backbone_top1 vs the untouched V2 classifier within 2 images.

## 4. Phase 0 (before any V2 training)

1. **S1/S2 on ResNet-18 with `run_backbone.py`:** must reproduce FAIR-001 exactly (as for R34-001).
2. **S3:** the untouched V2 classifier on the pool source features, extracted with the V2 transform, must give 80.858% ± 0.1 pp (torchvision's published figure on the same 50k images).
   - This also checks that the transform replacement worked: with the V1 transform it would score lower.
   - Each feature file records the transform it used.
3. **S4:** all split and image digests equal the earlier runs'.
4. **S5:** timing from the first phase-A run (dense), and also from the first sparse run.
5. **S6, sparse-head path check (new; code change specified below).** The sparse head uses `sparse_workflow` with k < M, which no earlier wrapper check covered (the dense check has k = M, so top-k selection and `head_fn`'s `k` were never exercised).
   - **Training path:** `cmd_sanity18` trains `dict_cfg("sparse", 1e-4, 3.0, 2048, 512)` on ResNet-18, source, seed 42, in `sanity18/sparse/lr1e-4_w3_k512/source/seed42`. It must reproduce `runs/LOSSK-001/val/w3_k512/source/seed42` **exactly**: `split_digest`, `best_epoch`, `val_top1`, `val_ce` and the 20-epoch (epoch, val_top1, val_ce) history. The stripped `best.pt`'s `encoder.weight`, `encoder.bias`, `center`, `fc.weight` and `fc.bias` must equal LOSSK-001's non-backbone tensors, and `k` must be 512.
   - **Scorer path:** `head_fn(..., "sparse")` re-scores `runs/LOSSK-001/test/w3_k512/source/seed45/best.pt` at source and must match LOSSK-001's `results.csv` row: top-1 and top-5 exactly, CE within 1e-6.
   - **Gate:** the result is a separate flag `S6_sparse_pass` in `sanity18.json`; `check_phase0()` requires it only when the task's heads include sparse, so R34-001's code paths are unchanged. A mismatch stops the task and goes back to the coordinator, with no tolerance.
   - **Code timing:** the change is made in `src/run_backbone.py` under R50V2-001, after R34-001 has finished and been submitted (R34-001 is using the file now). It is guarded by `"sparse" in X.heads`. The R50V2-001 report records the file's hash.
6. **Transform assertion (new):** `cmd_reference` checks that the stored transform string of every V2 feature file contains `resize_size=[232]`. S3's ±0.1 pp limit alone would catch a wrong transform with only about a 2× margin (the 256 → 232 difference was about 0.2 pp in torchvision's measurement).

## 5. Resources (estimates; S5 measures)

| Phase | Runs | Estimate |
| --- | --- | --- |
| Download | ResNet-50 V2 weights (97.8 MB) | — |
| Features: pool + test × 3 levels | — | about 11 min |
| Phase 0 | 3 ResNet-18 runs, re-scoring, reference | about 5 min |
| Phase A | 162 (54 per head) | linear about 25 min; dense about 125 min; sparse about 140–145 min (ResNet-18 sparse runs were 10–15% slower than dense): **about 5 h** |
| Phase B | 63 | about 1.9 h |
| **Total** | 225 + 4 | **about 7–7.5 h of GPU**; about 18 GB of disk outside OneDrive. Not run alongside another task on the same GPU |

- **Where to run (user decision E1).** The laptop can run it overnight, with the same proven pipeline as R50-001 (recommended). The school GPU server (lin05) is also possible once its fleet tooling has been reviewed. But a different GPU breaks the exact-reproduction checks S1/S2, which would need the tolerance rules prepared for R101-001.
- **Optional reduction (user decision E2).** Drop the dense head to save about 3 h. H2 (sparsity vs not) would then be lost. Not recommended, because H2 is what separates "dictionary learning" from "a wide head".

## 6. Risks

- **The V2 features may need a different w scale.** The feature variance is reported, the grid is the same as R50-001's, and edges are flagged.
- **The resize change:** the V2 transform affects only feature extraction (resize and crop), not the stored JPEG bytes, so the storage figures are unchanged. The V1 vs V2 contrast includes the resize and is labelled. For compression in particular, resizing to 232 instead of 256 shrinks the 8×8 JPEG block artifacts a little more before the crop, so cost(V2) − cost(V1) mixes "the recipe makes features more robust to JPEG" with "the evaluation scale hides artifacts slightly more". The contrast also mixes in the per-backbone head re-selection, and it exists only for linear and dense (R50-001 had no sparse arm).
- **Transfer of V2 features (inference):** recipes with label smoothing, mixup and cutmix are reported to transfer less well to a linear head on frozen penultimate features (Kornblith et al., NeurIPS 2021; not re-checked here), so the frozen V2 heads may fall further below the untouched V2 classifier than V1's did. The "gap to the untouched classifier" item reports this.
- **Grid corners and edges:** R50-001's dense head selected the corner (lr 3e-5, w 30). The same may happen here. Any edge (including w 30) is only flagged, and the grid is not extended (pre-declared).
- **Multiplicity and test reuse:** as before, disclosed.

## 7. Decisions for the user

- **E1, where to run:** the laptop overnight (recommended), or lin05 after the fleet review.
- **E2, heads:** all three (recommended), or drop dense.
- **E3, go:** 97.8 MB download and about 7–7.5 h of GPU.
- **E4, optional resize control:** also extract V2 features with resize 256 (about 11 min) and re-run the locked V2 linear head on them in phase B (21 runs, about 11 min). This separates the resize from the recipe for the linear head's compression cost. It would be labelled exploratory. Not included unless the user asks.

## 8. Revision 1 (after REVIEW-025, verdict revise)

- **B1:** family H now states its detection rule (Holm-adjusted p < 0.05 over the four; unadjusted CI reported beside it) and that a non-detected negative mean counts as "not detected".
- **B2:** phase 0 item 5 is now S6, with the exact training-path and scorer-path checks, the `S6_sparse_pass` gate in `check_phase0()` for sparse tasks only, the stop rule, and when the code change happens (after R34-001, guarded, hash recorded).
- **Optional points applied:** the recipe description; the transform assertion (item 6); the primary head; k fixed; H1 capacity wording; H2 wording and `active_per_image`; H3/H4 power; S5 also times a sparse run; resource estimates (sparse 10–15% slower; 7–7.5 h); not alongside another GPU task; the resize mechanism and other limits of the V1 vs V2 contrast; the transfer-of-V2-features inference; edges only flagged; the optional resize control as user decision E4.

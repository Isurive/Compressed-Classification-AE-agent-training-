# Accepted experiment results, as of 2026-11-30 (successor to COORD-002/status.md)

**Coordinator:** `claude-orient-20261122-a`. **Requested by the user:** "Yes, refresh status" (2026-11-26). **Revision 2 (2026-11-27, task COORD-005, user: "Yes, update them")** adds the weight-decay check WD-001: section B5, the ABL-001 and compression-tolerance rows of C, D, E2b, E3 and F. Revisions 3 (COORD-006) and 5 (COORD-008) are wording only. **Revision 4 (2026-11-28, task COORD-007, user: "Yes, update them")** adds the loss-weight and k re-tune LOSSK-001: section B6, a note in B3, rows in C, items in D, E2c and F. **Revision 6 (2026-11-30, task COORD-009, user: "Yes, update them")** adds the fairness check FAIR-001: section B7, notes in B3 and B6, rows in C, items in D, E2d and F. **Revision 7 (2026-11-30, task COORD-010, user: "Yes, update them")** adds the frozen ResNet-50 storage check R50-001: a note in A, section B8, items in D, E2e and F; revision 8 (COORD-011) is wording only.
**Replaces:** [COORD-002/status.md](../COORD-002/status.md) (2026-11-25) as the authoritative one-page list. That file is hash-locked and stays unchanged as history; its errata A–C are carried forward below.
**Source of truth:** the accepted `report.md` of each task cited. Where this page and a report differ, the report wins, **except** for the errata in section E, which apply to the reports.

## A. Setting (all results)

- **Model:** frozen ImageNet-pretrained ResNet-18; only a new head is trained on 512-d pooled features (cached once per compression level, GRID-001). **Revision 7:** B8 repeats the storage test on a frozen ResNet-50 (torchvision V1 weights, 2048-d features); everything else in this section is unchanged there.
- **Training data:** 45k images of the 50k ImageNet-1K validation pool, all JPEG-compressed at one level; 5k matched-compression validation images pick `best.pt` (top-1, then CE). The seed sets the split, init and batch order.
- **Test:** original ImageNetV2 matched-frequency (10,000 images), scored once per run after training; never used for tuning or checkpoint choice.
- **Heads:** sparse dictionary (M atoms, top-k active, CE + feature MSE), dense (k = M), linear.
- **Tolerance:** only differences ≥ 1.0 pp count as meaningful (working tolerance from the user-approved REASON-002 plan; not finalized).
- **Scope:** a downstream-head training-storage claim, not learning from compressed data alone.

## B. Headline results (use these in the write-up)

### B1. Storage (GRID-001 §4; COORD-002 item 1, unchanged)

The full-file bytes of the 45k training set at level 80 (JPEG quality 20), headers counted:
- 0.47 bpp;
- **50.3:1 against uncompressed pixels**, at each image's actual channel count (50.8 if all were RGB);
- **9.8:1 against the stored ImageNet files**, an 89.8% saving that includes stripped metadata.

The stored files decode to exactly the training pixels (3,500 of 3,500 checked). Level 90 (q10) is 86:1 against raw pixels (94.0% smaller than the stored files).

### B2. Accuracy cost of compressed training data

At tuned learning rates ([RETEST-001](../RETEST-001/report.md), pre-registered, seeds 45–51, accepted after [REVIEW-010](../REVIEW-010/report.md)). Paired drop against the same head trained on original images, ImageNetV2-source top-1:

| Head | Level 80 cost (95% CI) | Level 90 cost (95% CI) |
| --- | --- | --- |
| sparse M2048 k512 | 0.85 [0.52, 1.17] | 2.19 [1.91, 2.46] |
| sparse M4096 k1024 | 0.79 [0.50, 1.08] | 2.18 [1.81, 2.54] |
| dense M2048 | 0.69 [0.41, 0.96] | 2.04 [1.60, 2.48] |
| linear | 0.53 [0.16, 0.89] | 1.51 [1.06, 1.95] |

- **Level 80:** every cost is detected and its mean is under 1 pp. This is not an equivalence result: the CIs stay under 1 pp for linear and dense but reach 1.08–1.17 pp for the sparse heads.
- **Level 90:** a meaningful (≥ 1 pp) cost for every head.
- **Levels 95 and 100** were measured only at lr 1e-3 (GRID-001, GRID-002, ABL-001): 2.7–5.0 pp and 7.7–18.7 pp. Not re-tested at tuned rates.
- **The 98%-at-50:1 target:** relative to each head's own uncompressed accuracy, level 80 retains 98.3–98.9% (RETEST-001 means). In absolute terms the heads reach about 48.4–49.1% at level 80 (48.9–49.9% on uncompressed data) against 57.28% for the untouched original classifier, so the target is not met in absolute terms.

### B3. Head comparisons at tuned learning rates (RETEST-001; supersedes all lr-1e-3 head comparisons)

Every head at a validation-chosen lr (dictionary heads 1e-4, linear 3e-4) and 20 epochs; for sparse M2048 this is a disclosed post-hoc departure from LR-002's adopted 3e-4 at 10 epochs, never worse on validation (+0.28 pp; RETEST-001 caveat 2); ImageNetV2-source top-1, pooled over levels source/80/90, paired by seed (n = 7):

| Comparison | Mean (pp) | 95% CI | Seeds positive | Holm-adjusted | Verdict |
| --- | --- | --- | --- | --- | --- |
| sparse M2048 − linear | +0.02 | [−0.25, +0.29] | 4/7 | not detected | **no detected difference** |
| sparse M2048 − dense M2048 | +0.09 | [+0.002, +0.17] | 5/7 | not detected (p 0.094) | small, below 1 pp, not robust to multiplicity |
| sparse M4096 − sparse M2048 | +0.63 | [+0.47, +0.80] | 7/7 | detected | robust, below 1 pp |
| sparse M4096 − linear | +0.65 | [+0.45, +0.85] | 7/7 | detected | robust, below 1 pp |

- **Mean accuracy (source / L080 / L090, %):** sparse M2048 49.29 / 48.45 / 47.10; sparse M4096 49.90 / 49.11 / 47.72; dense 49.10 / 48.42 / 47.06; linear 48.94 / 48.42 / 47.43.
- **The sparse-dictionary head (M2048/k512) is no better than a tuned linear head** (no detected difference; not an equivalence test), and top-k sparsity has no practically relevant effect at equal width (k = 512 of M = 2048, with MSE).
- **Revision 4:** with its reconstruction weight re-tuned (w 3 instead of 1, k still 512; LOSSK-001, B6), the sparse M2048 head is **+0.60 pp above linear** (detected, below 1.0 pp, meaningful at 0.5 pp only on the point estimate) and +0.58 pp above its w-1 version. The sparse head had more tuning than linear or dense; read B6 before quoting this.
- **Revision 6: that reading is superseded.** With linear and dense given a comparable extra tuning round (FAIR-001, B7), sparse w3_k512 − linear is **−0.20 pp [−0.48, +0.08]** (not detected). The head conclusion is again: the sparse dictionary head is no better than a tuned linear head.
- **The M4096/k1024 head is the most accurate among the RETEST-001 heads**, but below the 1 pp tolerance, and M, k and the parameter count double together (no dense-M4096 or parameter-matched control), so the cause is not identified. Capacity is the simplest explanation (inference).
  - **Revision 6 (post-hoc, exploratory; computed at integration in [COORD-009/posthoc.md](../COORD-009/posthoc.md)):** against B7's re-tuned heads on the same seeds, levels and splits, M4096 (reconstruction weight 1 and k 1024, never re-tuned) is −0.15 pp [−0.41, +0.11] against linear (wd 1e-3) and −0.34 pp [−0.64, −0.04] against dense (w 10), 2/7 seeds positive each. So it is no longer the most accurate head; whether re-tuning its own weight would restore a lead is untested.
- **Compression tolerance (exploratory):** no head reduces the compression cost. At level 90 the dictionary heads lose 0.5–0.7 pp more than linear (uncorrected), as already seen at lr 1e-3 (SEED-001 §3 / REVIEW-006), so their small edge over linear (its old setting) shrinks toward level 90.

### B4. Learning rate ([LR-001](../LR-001/report.md), [LR-002](../LR-002/report.md), validation only; confirmed on test by RETEST-001)

- Adam lr 1e-3, used by GRID-001 through MSWEEP-001, was poor for every Xavier-initialized head tested (sparse M2048, sparse M4096, dense M2048, linear); GRID-001's inherited-fc heads were never lr-checked. The dictionary heads diverge late in training at 1e-3 (unstable in 4/6–6/6 cells; 0 at the lower rates).
- The linear head was under-tuned by about 2 pp: 3e-4 for 20 epochs beat 1e-3 for 10 by +2.14 pp on validation.
- On ImageNetV2 the lr-and-budget change raised every head: sparse M2048 +1.01, sparse M4096 +1.18, dense +1.33, linear **+1.95** pp (RETEST-001, exploratory, same seeds).

### B5. Can tuned weight decay replace the reconstruction loss? ([WD-001](../WD-001/report.md); added in revision 2)

Pre-registered; phase-A selection on validation only, locked in WD-001S before any ImageNetV2 run; accepted after [REVIEW-013](../REVIEW-013/report.md) (selection lock) and [REVIEW-014](../REVIEW-014/report.md) (results), both cross-reviewed.

- **Design.** The two 2048-wide heads trained with cross-entropy only (reconstruction weight 1e-6, effectively off, as in ABL-001's CE-only setting), with coupled L2 weight decay through Adam on the encoder and classifier weights and biases (not the centre or decoder atoms):
  - dense-CE (M2048, k2048) and sparse-CE (M2048, k512);
  - each chose lr, weight decay and budget from 3 lr × 4 wd × {10, 20} epochs on validation (seeds 42–44, source and L090): dense-CE lr 1e-4, wd 1e-3, 20 ep; sparse-CE lr 3e-5, wd 1e-3, 20 ep;
  - tested on ImageNetV2 (seeds 45–51; source, L080, L090) against RETEST-001's runs of the MSE-trained heads and the linear head on the same seeds, levels and splits.
- **Result** (ImageNetV2-source top-1, pooled over levels as the per-seed mean of the per-level differences, paired by seed, n = 7, Holm over 4 tests):

| Test | Mean (pp) | 95% CI | Seeds positive | Holm p | Verdict |
| --- | --- | --- | --- | --- | --- |
| W1 dense-CE+wd − dense-MSE | −0.29 | [−0.41, −0.17] | 0/7 | 0.0023 | detected; below 1.0 and 0.5 pp |
| W2 sparse-CE+wd − sparse-MSE | −1.36 | [−1.52, −1.20] | 0/7 | < 0.0001 | **meaningful** (1.0 and 0.5 pp) |
| W3 dense-CE+wd − linear | −0.35 | [−0.57, −0.14] | 0/7 | 0.0063 | detected; below 1.0 and 0.5 pp |
| W4 sparse-CE+wd − linear | −1.34 | [−1.63, −1.05] | 0/7 | < 0.0001 | **meaningful** (1.0 and 0.5 pp) |

- **Mean accuracy (source / L080 / L090, %):** dense-CE+wd 48.90 / 48.17 / 46.66; sparse-CE+wd 47.95 / 47.10 / 45.70 (compare B3).
- **Dense head:** tuned weight decay comes close to the reconstruction loss but not all the way: a detected gap below both tolerances. This outcome was **not one of the two pre-declared readings** ("not detected or positive"; "negative and meaningful"), so "close, but not all the way" is a post-hoc description.
- **Sparse head:** within the pre-registered grid and 20-epoch budget, the reconstruction loss gives a meaningful benefit that tuned weight decay does not (the pre-declared reading). The gap is about the same at every level (−1.34, −1.34, −1.40 pp; descriptive, not an equivalence test).
- **Neither weight-decay head beats linear.** Per level, sparse-CE+wd − linear is −0.99 / −1.31 / −1.73 and dense-CE+wd − linear −0.04 / −0.25 / −0.78 pp (descriptive, uncorrected; dense CIs include 0 at source and L080).
- **Caveats:**
  - **sparse-CE may be under-trained:** it was selected at the grid's smallest lr with the 20-epoch budget binding, and 16/21 test runs picked epoch 19 or 20 (dense-CE: median 11, 0/21). A longer budget or an lr between 3e-5 and 1e-4 might narrow W2 and W4; that would be a new, post-hoc experiment.
  - **dense-CE's setting came from an exact validation tie** (lr 1e-4 vs 3e-5, 18100/30000 each), broken by the pre-registered lower-CE rule.
  - **Tuning effort favours the CE heads** (24 candidates each, against an lr-only check for the MSE heads and a linear weight decay set at lr 1e-3), so it does not explain why they fall short.
  - **Form and scope:** coupled L2, not AdamW; M = 2048 only; one frozen backbone.
- **Exploratory (uncorrected):** compression costs of the CE heads are 0.73 / 2.24 pp (dense, L080 / L090) and 0.85 / 2.25 pp (sparse). Against the MSE heads the cost differences are within ±0.21 pp with every CI including 0: **no detected change** (not an equivalence result; e.g. dense at L090 [−0.51, +0.92]). Against linear both CE heads lose +0.74 pp more at L090 (sparse CI [+0.33, +1.16]; dense [−0.01, +1.48]). On top-5, dense-CE+wd is 0.05–0.16 pp below dense-MSE and sparse-CE+wd 0.72–0.84 pp below sparse-MSE; on top-1 at the training level the gaps are 0.12–0.30 pp (dense) and 1.47–1.70 pp (sparse).

### B6. Re-tuning the sparse head's reconstruction weight and k ([LOSSK-001](../LOSSK-001/report.md); added in revision 4)

Pre-registered; phase-A selection on validation only, locked in LOSSK-001S before any ImageNetV2 run; both accepted after [REVIEW-016](../REVIEW-016/report.md), cross-reviewed by `reviewer-20261127-z`.

- **Design.** Sparse M2048 head at its tuned setting (lr 1e-4, 20 epochs, Xavier fc, He encoder; dependency and coherence 0). Only the reconstruction (feature-MSE) weight w and the active-atom budget k vary:
  - phase A (validation only): w ∈ {0.1, 0.3, 1, 3} × k ∈ {256, 512, 1024} on seeds 42–44, levels source and L090 (72 runs);
  - pre-declared rules: adopt the best setting only if it beats w1_k512 by ≥ 0.30 pp in ≥ 5/6 cells; re-test on ImageNetV2 only if the gain is ≥ 0.50 pp;
  - phase B: the adopted setting on seeds 45–51 × source/L080/L090 (21 runs), against RETEST-001's runs on the same seeds, levels and splits.
- **Phase A (validation):** **w 3, k 512** adopted, +0.78 pp over w1_k512 (CI [+0.57, +0.99], 6/6 cells); switch rule and re-test trigger met.
  - Flag **w edge:** w = 3 is the largest weight tried, and accuracy rises with w at every k (means over k 59.06 / 59.70 / 60.41 / 61.08%), so the best weight is not located.
  - The runner-up, w3_k1024, is 0.07 pp behind; k = 256 is worst at every w.
  - The w1_k512 cells reproduce LR-002's runs exactly (6/6).
- **Result** (ImageNetV2-source top-1, pooled over levels as the per-seed mean of the per-level differences, paired by seed, n = 7, Holm over 2 tests):

| Test | Mean (pp) | 95% CI | Seeds positive | Holm p | Verdict |
| --- | --- | --- | --- | --- | --- |
| K1 sparse w3_k512 − sparse w1_k512 | +0.58 | [+0.35, +0.82] | 7/7 | 0.0018 | detected; below 1.0 pp; meaningful at 0.5 pp (point estimate only) |
| K2 sparse w3_k512 − linear | +0.60 | [+0.30, +0.89] | 7/7 | 0.0025 | detected; below 1.0 pp; meaningful at 0.5 pp (point estimate only) |

- **Mean accuracy (source / L080 / L090, %):** sparse w3_k512 49.71 / 49.05 / 47.83 (compare B3).
- **Readings (pre-declared):**
  - K1: re-tuning w improves the sparse head on ImageNetV2. The gain is smaller than on validation (0.58 against 0.78), **consistent with** selection optimism (the two use different cells and seeds). At 0.5 pp it is meaningful, also only on the point estimate (CI down to +0.35; smallest seed +0.31; REVIEW-017 B-1).
  - K2 at **1.0 pp:** not meaningful, and the whole CI lies below 1.0 pp, so "sparse is no better than linear within tolerance" stands.
  - K2 at **0.5 pp:** meaningful by the pre-registered rule (detected, mean ≥ tolerance), so the re-tuned sparse head beats linear. This rests on the point estimate only: +0.60 clears 0.5 by 0.10, the CI goes down to +0.30, and one seed is +0.06 (cross-review F-3).
- **Unequal tuning (main caveat).** The sparse head has now had two validation searches at the tuned lr (LR-002 for lr, LOSSK-001 for w × k). Linear's weight decay (1e-4) and init were chosen at lr 1e-3, and only its lr was re-tuned; the dense head's reconstruction weight was never re-tuned. The +0.60 pp gap therefore **likely overstates** the advantage attributable to the sparse dictionary head under equal tuning; it is not an estimate of it (REVIEW-016 O-1). The sparse − linear contrast also bundles the encoder, the reconstruction loss and extra parameters, not sparsity alone.
- **Revision 6:** the fairness check (B7) confirmed this caveat. K1 and the K2 measurement (+0.60 against the old linear setting) stay valid as measured; only the reading "the re-tuned sparse head beats linear (at 0.5 pp)" is superseded, because the re-tuned linear head is +0.80 pp above the old one (K2 − 0.80 = F1 = −0.20, same seed pairing).
- **Other caveats:** lr was not re-tuned jointly with w; for small w and k ≤ 512 the 20-epoch budget binds (median best epoch 18–20), so part of the w trend there may be slower convergence, though it also holds at k = 1024 where the budget does not bind (REVIEW-016 O-3); k = 1024 is nominal at large w (about 844–899 atoms active at the selected epoch for w 3; O-4 and F-1). The adopted head has the same parameters as the old one: only the loss weight differs.
- **Exploratory (uncorrected):**
  - against dense M2048 +0.67 pp [+0.40, +0.94] (7/7); against sparse M4096 −0.05 [−0.30, +0.20] (no detected difference);
  - per level, the gain over w1_k512 is +0.42 / +0.60 / +0.73 and over linear +0.77 / +0.63 / +0.40 pp (source / L080 / L090);
  - compression cost 0.66 [0.42, 0.91] (L080) and 1.88 [1.58, 2.18] pp (L090): **no detected change** against w1_k512 (−0.18, −0.31) or linear (+0.14, +0.37), every CI including 0 (not an equivalence result);
  - top-5 (source evaluation) 74.77 / 74.13 / 73.48% against 74.30 / 73.46 / 72.76 (w1_k512) and 73.91 / 73.30 / 72.84 (linear).

### B7. Fairness check: comparable extra tuning for linear and dense ([FAIR-001](../FAIR-001/report.md); added in revision 6)

Pre-registered; phase-A selection on validation only, locked in FAIR-001S before any ImageNetV2 run; both accepted after [REVIEW-018](../REVIEW-018/report.md), cross-reviewed by `reviewer-20261130-b`.

- **Design.** Each head got an extra validation tuning round on seeds 42–44 × source/L090, 20 epochs; settings already run in LR-002 or LOSSK-001 were reused:
  - linear: lr {1e-3, 3e-4, 1e-4} × coupled weight decay {0, 1e-5, 1e-4, 1e-3, 1e-2} (15 settings);
  - dense M2048 (lr 1e-4): reconstruction weight w {0.1, 0.3, 1, 3, 10} (5);
  - sparse M2048 (lr 1e-4): w 10 × k {256, 512, 1024}, added to LOSSK-001's 12 (15);
  - per head: adopt the best setting only if it beats the current one by ≥ 0.30 pp in ≥ 5/6 cells; re-train on seeds 45–51 × source/L080/L090 and test on ImageNetV2 only the heads that switch; the others reuse their existing test runs (RETEST-001, LOSSK-001).
- **Phase A (validation):**
  - linear → **lr 3e-4, wd 1e-3**: +0.85 pp [+0.77, +0.92] over wd 1e-4, 6/6 cells; no flag;
  - dense → **w 10**: +1.02 pp [+0.80, +1.25] over w 1, 6/6; flag **w edge** (accuracy still rising at w 10);
  - sparse keeps **w 3, k 512**: its best, w10_k512, is only +0.26 pp [+0.11, +0.41] (5/6), below the 0.30 bar.
  - **Same w, sparse k 512 vs dense (%):** 59.20 / 59.84 (w 0.1), 59.92 / 60.04, 60.65 / 60.65, 61.43 / 61.37, 61.69 / 61.67 (w 10). From w = 1 on the two heads are equal (at w 10: +0.02 [−0.08, +0.12], REVIEW-018).
  - Two sanity runs reproduce LR-002 exactly; one split digest per seed; no unstable run.
- **Result** (ImageNetV2-source top-1, pooled over levels as the per-seed mean of the per-level differences, paired by seed, n = 7, Holm over 2 tests):

| Test | Mean (pp) | 95% CI | Seeds positive | Holm p | Verdict |
| --- | --- | --- | --- | --- | --- |
| F1 sparse w3_k512 − linear wd 1e-3 | −0.20 | [−0.48, +0.08] | 2/7 | 0.125 | not detected |
| F2 sparse w3_k512 − dense w 10 | −0.39 | [−0.48, −0.30] | 0/7 | 0.0001 | detected (dense better); below 1.0 and 0.5 pp |

- **Mean accuracy (source / L080 / L090, %):** linear wd 1e-3 49.71 / 49.22 / 48.26; dense w 10 50.14 / 49.38 / 48.24; sparse w3_k512 49.71 / 49.05 / 47.83 (compare B3 and B6).
- **Readings:**
  - **F1 (pre-declared):** "the sparse-over-linear gap does not survive comparable tuning; the head conclusion returns to sparse ≈ linear". The CI's upper end (+0.08) excludes a sparse advantage of 0.08 pp or more, so neither the 1.0 nor the 0.5 pp reading of B6 applies. That the gap came from unequal tuning is an inference: the re-tuned linear head is +0.80 pp [+0.59, +1.01] above the old one.
  - **F2:** a detected negative outcome the pre-registration did not script; "dense is slightly better" is a direct description. The CI lies inside ±0.5 pp, only just (lower end −0.48).
  - **F2 is lopsided:** dense moved to w 10, sparse stayed at w 3 because its gain fell short of the bar, while at w 10 the two are equal on validation. F2 shows that sparsity does not rescue the head, not that it hurts.
- **Caveats:**
  - **Conditional on w ≤ 10.** Both dictionary heads still improve at w 10, while linear's weight-decay optimum is interior. On validation, sparse w10_k512 − linear wd 1e-3 is +0.55 pp [+0.27, +0.83] and dense w 10 − linear +0.53 [+0.33, +0.73] (6/6 each; selection-optimistic, the selection cells). On ImageNetV2, dense w 10 − linear is **+0.19 pp [−0.14, +0.52]**, 4/7 (exploratory, not detected); sparse w 10 was never tested on ImageNetV2. A larger w might open a gap over linear; it would be shared by the dense head, so it would come from the reconstruction loss, not sparsity.
  - **Comparable, not identical, tuning:** sparse 3 lrs + 15 w/k settings, linear 4 lrs + 15 lr × wd, dense 3 lrs + 5 w; the grids differ in size, so validation maxima are unequally optimistic (least for dense, the smallest grid); the dictionary heads' lr was not re-tuned jointly with w; the linear knob (weight decay) differs in kind.
- **Exploratory (uncorrected):**
  - extra tuning on ImageNetV2: linear +0.80 pp [+0.59, +1.01], dense +1.06 [+0.77, +1.35] over their old settings (7/7 each);
  - per level, sparse − linear +0.00 / −0.18 / −0.43 [−0.78, −0.07] and sparse − dense −0.43 / −0.33 / −0.41 pp (source / L080 / L090);
  - compression cost (L080 / L090): linear 0.48 / 1.45, dense 0.76 / 1.90, sparse 0.66 / 1.88 pp: no head reduces the drop;
  - top-5 (source evaluation, source-trained): linear 74.68, dense 75.00, sparse 74.77%.

### B8. Bigger backbone: frozen ResNet-50 ([R50-001](../R50-001/report.md); added in revision 7)

Pre-registered (plan [REASON-003](../REASON-003/plan.md), reviewed); phase-A selection on validation only, locked in R50-001S before any ImageNetV2 run; both accepted after [REVIEW-021](../REVIEW-021/report.md), cross-reviewed by `reviewer-20261130-h`. User decisions: go, M = 8192, no sparse arm, V1 weights, run folders outside OneDrive.

- **Design.** Frozen torchvision ResNet-50 `IMAGENET1K_V1` (same training recipe and image pipeline as the ResNet-18 weights; 2048-d pooled features). Everything else as in A: the same 45k/5k pool splits, ImageNetV2 test, levels, batch 128, constant Adam lr, 20 epochs.
  - Heads: linear 2048 → 1000 (2.05 M parameters; the primary head) and a dense dictionary head with M = k = 8192 (24.98 M deployed, +16.8 M training-only decoder; loss w × feature MSE + CE).
  - Phase A (validation only, seeds 42–44 × source/L090): 9 settings per head; linear lr {1e-3, 3e-4, 1e-4} × weight decay {1e-4, 1e-3, 1e-2}; dense lr {3e-4, 1e-4, 3e-5} × w {3, 10, 30}. Best mean validation top-1 wins (no switch rule: no incumbent).
  - Phase B: the locked settings on seeds 45–51 × source/L080/L090 (42 runs).
  - Phase 0 checks, all passed: the new wrapper (`src/run_r50.py`) reproduced FAIR-001's ResNet-18 runs and test scores exactly; the untouched ResNet-50 scores 76.144% on our pool (published 76.13%); every split and image digest equals the earlier runs'.
- **Phase A:** linear → **lr 1e-4, wd 1e-3** (69.89%; flag lr edge); dense → **lr 3e-5, w 30** (70.63%; flags lr edge, w edge, budget binds). Both selected settings sit on a grid edge, the dense one in the corner, so the results are **conditional on the grids** (w ≤ 30; lr ≥ 3e-5 for dense and ≥ 1e-4 for linear; 20 epochs). The grids were not extended. 15 dense runs were unstable, all at lr 3e-4, none selected.
- **Result** (ImageNetV2-source top-1, cost = source − level, paired by seed, n = 7; each reading uses the head's unadjusted 95% CI; Holm over the four is reported but does not enter the readings):

| Cost | Mean (pp) | 95% CI | Seeds positive | Holm p | Reading at 1.0 pp | Reading at 0.5 pp |
| --- | --- | --- | --- | --- | --- | --- |
| P1 linear, level 80 | +0.73 | [+0.46, +0.99] | 7/7 | 0.0005 | **holds, narrowly** | does not hold on average |
| P2 linear, level 90 | +1.20 | [+0.96, +1.44] | 7/7 | 0.0001 | does not hold on average | — |
| P3 dense, level 80 | +0.54 | [+0.42, +0.66] | 7/7 | 0.0001 | **holds** | does not hold on average |
| P4 dense, level 90 | +1.33 | [+1.19, +1.46] | 7/7 | < 0.0001 | shown not to hold | — |

- **Mean accuracy (source / L080 / L090, %):** linear 58.85 / 58.12 / 57.65; dense M8192 59.53 / 58.99 / 58.20; the untouched ResNet-50 classifier 63.14 (source images; 57.13 and 49.77 on L080 and L090 images).
- **Readings (pre-declared; "holds" = mean and CI upper end below the tolerance):**
  - **Headline: the level-80 result holds on ResNet-50** for both heads, so the storage conclusion now rests on two frozen ResNets (18 and 50). The linear head passes **narrowly**: its CI upper end is +0.99 pp, from n = 7 seeds (a one-sided 2.5% statement). Its level-80 cost on ResNet-18 was 0.48 pp (FAIR-001), against 0.73 here.
  - At 0.5 pp neither head's level-80 cost holds on average. Level 90 costs more than 1 pp for both heads (ResNet-18: 1.45 linear, 1.90 dense).
- **Secondary S1, dense − linear** (pooled over the three levels): **+0.70 pp [+0.55, +0.84]**, 7/7, detected; **meaningful at 0.5 pp but below the 1.0 pp working tolerance** (described as measured). Per level +0.68 / +0.87 / +0.55 pp.
  - On ResNet-18 the corresponding comparison (dense w 10 − linear wd 1e-3) was +0.19 [−0.14, +0.52], exploratory and not detected (B7). The change between backbones is **not tested**, and the ResNet-18 side came from different grids.
  - **Capacity:** the dense head has about **12×** the deployed parameters of linear on ResNet-50 (24.98 M against 2.05 M), against about **6×** on ResNet-18 (3.10 M against 0.51 M). A capacity effect cannot be separated from the dictionary design (no parameter-matched control).
  - The dense head keeps every atom active (k = M), so S1 says nothing about sparsity; the sparse arm was not run (user decision).
  - In the head's favour: on ResNet-50 both heads had the same 9-setting budget on the same validation cells.
- **Reconstruction-weight scale:** the per-element variance of the pooled features is 0.211 (ResNet-50) against 0.857 (ResNet-18), and the feature MSE is a per-element mean, so the same w weighs the reconstruction term about 4× less on ResNet-50. In loss size, w × variance is 30 × 0.211 = 6.3 for the ResNet-50 choice against 10 × 0.857 = 8.6 for ResNet-18's w 10. This is a magnitude argument (inference), not a gradient analysis; w values are not comparable across backbones.
- **Exploratory (uncorrected):**
  - backbone effect (ResNet-50 − ResNet-18, same seeds, levels and splits, against B7's heads): linear +9.14 / +8.90 / +9.39, dense +9.39 / +9.61 / +9.97 pp (source / L080 / L090); for dense this mixes the backbone with the width change (M 2048 → 8192) and a different lr and w;
  - cost difference, cost(R50) − cost(R18): linear L080 +0.24 [−0.08, +0.57], L090 −0.25 [−0.47, −0.03]; dense L080 −0.22 [−0.47, +0.03], L090 −0.58 [−0.82, −0.33]. The level-80 cost shows no detected change with the backbone. At level 90 only the dense difference survives a Holm correction over these four (REVIEW-021: Holm p 0.0045; linear 0.10), and the dense difference also includes the width change, so "level 90 is cheaper on ResNet-50" is clear only for the dense head;
  - retention (level / source): linear 98.76% (L080) and 97.96% (L090); dense 99.09% and 97.77%;
  - top-5 (source evaluation): linear 81.73, dense 82.30% at source.

## C. Earlier results: status after RETEST-001

The lr-1e-3 measurements below remain correct **as measured**. What changes is the head-architecture generalization drawn from them.

| Result (task) | Status |
| --- | --- |
| Inherited classifier: linear head best when heads start from the original ImageNet fc (GRID-001) | Holds as measured at lr 1e-3; not re-tested at tuned rates. |
| Xavier init: sparse ahead of linear at every level from source to 95, ≥ 1 pp only at source and 20 (GRID-002) | **Superseded:** lr-conditional; +0.02 pp at tuned rates (RETEST-001). |
| Inherited fc worth 3.3–6.8 pp up to level 90 (GRID-002) | Holds as measured at lr 1e-3; not re-tested. lr-conditional on the Xavier side: probably smaller at tuned rates, where the Xavier heads gained 1.0–2.0 pp (inference; different seeds, inherited-fc heads not re-tuned). |
| A 2048-wide head with CE only is 1.0 pp worse than linear; the feature-MSE loss adds +1.4 (dense) / +2.0 (sparse) pp; dependency/coherence regularizers ≈ 0 (ABL-001) | Holds as measured at lr 1e-3, but the comparison with linear used the under-tuned linear head. "MSE is what lets a wide head beat linear" is **superseded**: at tuned rates the MSE-trained sparse M2048 head shows no detected difference from linear (+0.02 pp; RETEST-001). **Revision 2:** the CE-only wide heads were re-tested at tuned rates with tuned weight decay (WD-001, B5). With weight decay, dense CE-only is 0.29 pp below its MSE version and 0.35 pp below linear (both detected, below tolerance); sparse CE-only stays 1.36 pp below its MSE version and 1.34 pp below linear (meaningful, within the grid and 20-epoch budget). So for the sparse head the MSE loss still matters; for neither head does it make the wide head beat linear. |
| Sparse − dense +0.41 pp [0.29, 0.53], sparse − linear +0.97 pp [0.78, 1.15] (SEED-001, pre-registered, seeds 45–51) | **Superseded:** lr-conditional; +0.09 and +0.02 pp on the same seeds at tuned rates (RETEST-001). **Revision 4:** with its reconstruction weight re-tuned (w 3), sparse M2048 − linear is +0.60 pp (detected, below 1.0 pp) and − dense +0.67 pp (exploratory) on the same seeds (LOSSK-001, B6), after more tuning than linear or dense received. **Revision 6:** with comparable tuning (FAIR-001, B7), sparse − linear is −0.20 pp (not detected) and sparse − dense −0.39 pp (detected, below tolerance; dense moved to w 10, sparse kept w 3). |
| Bigger dictionary at k = M/4 helps: +1.14 pp per doubling of M (512 → 4096), +0.46 pp for 4096 vs 2048 (MSWEEP-001, pre-registered) | **Holds in direction** for the w-1 heads. At tuned rates 4096 vs 2048 is +0.63 pp; against the re-tuned w-3 sparse M2048 head it is +0.05 [−0.20, +0.30] (no detected difference; LOSSK-001, exploratory), and against the re-tuned linear head −0.15 (post-hoc, B3). M = 512 and 1024 were not re-run at tuned rates; the lr-1e-3 sweep was unstable for M ≥ 2048. M, k and parameters are confounded throughout. |
| No head type or loss term meaningfully reduced the compression drop (GRID-001, GRID-002, ABL-001, SEED-001) | **Still holds for the four heads re-tested at tuned rates** (exploratory, uncorrected; RETEST-001; see B3). Loss-term variants (ABL-001) not re-tested. **Revision 2:** replacing the MSE loss with tuned weight decay shows no detected change in the compression cost of either 2048-wide head (WD-001, exploratory; all CIs include 0; not an equivalence result). The dependency/coherence variants remain untested at tuned rates. **Revision 4:** re-tuning the sparse head's reconstruction weight (w 3) also shows no detected change in its compression cost (LOSSK-001, exploratory). **Revision 6:** the re-tuned linear (wd 1e-3) and dense (w 10) heads lose 0.48 / 1.45 and 0.76 / 1.90 pp at L080 / L090 (FAIR-001, exploratory): still no head reduces the drop. |

## D. Unresolved

- **Image-sampling error.** All test CIs cover seed variation on one fixed set of 10,000 images; per-image correctness was not saved, so the image-sampling component is not quantified (REVIEW-010 S-4). Rough estimate (inference): 0.2–0.3 pp per model pair. The most fragile result is sparse − dense.
- **M vs k vs parameter count** in the M4096 result: no fixed-k arm or dense-M4096 control.
- **Final accuracy tolerance:** 1.0 pp is the working tolerance of the approved REASON-002 plan; it has not been finalized. **Revision 4:** at 0.5 pp the re-tuned sparse head's leads over linear (+0.60) and over its w-1 version (+0.58) also become meaningful (B6), both only on the point estimate (CIs down to +0.30 and +0.35 respectively). **Revision 6:** with comparable tuning (B7) there is no sparse advantage at either tolerance (F1 CI upper end +0.08), and M4096's lead over linear is gone against the re-tuned linear head (post-hoc, B3). At 0.5 pp, F2 (−0.39) is still not meaningful. **Revision 7:** on ResNet-50 (B8), at 0.5 pp neither head's level-80 cost holds on average, and dense − linear (+0.70, CI lower end +0.55) becomes meaningful.
- **Settings chosen at lr 1e-3 and not re-tuned:** k = 512 (tuned) / 1024 (set by MSWEEP-001's k = M/4 rule), initialization, the MSE weight and the linear weight decay. **Revision 4:** for sparse M2048, k and the MSE weight were re-tuned at lr 1e-4 (LOSSK-001: w 3, k 512). Still not re-tuned: initialization, linear's weight decay, the dense head's MSE weight, and M4096's k and MSE weight. **Revision 6:** linear's weight decay (lr × wd) and the dense head's MSE weight were re-tuned in FAIR-001 (wd 1e-3; w 10). Still not re-tuned: initialization, M4096's k and MSE weight, and lr jointly with w.
- ~~**New from LOSSK-001:** a fairness check (linear's weight decay at lr 3e-4; dense's MSE weight, e.g. w ∈ {1, 3, 10}) is needed before attributing the +0.60 pp to the sparse dictionary; the best sparse weight may be above 3 (w edge); lr was not re-tuned jointly with w.~~ **Answered in revision 6** by FAIR-001 (B7): with comparable tuning the gap is gone (−0.20 pp, not detected); sparse w 10 was tried (+0.26 pp on validation, below the switch bar).
- **New from FAIR-001:** both dictionary heads still improve at w 10 (best w not located; w edge), and sparse w 10 was never tested on ImageNetV2, so any dictionary-head-vs-linear statement holds for w ≤ 10; dense w 10 − linear is +0.19 pp on ImageNetV2 (not detected); M4096 was not re-tuned; lr was not re-tuned jointly with w.
- **New from R50-001 (revision 7):** both selected ResNet-50 settings sit on grid edges (dense in the corner; budget binds in phase A), so better-tuned heads might differ, in an unknown direction for the cost; the linear level-80 "holds" rests on a CI upper end of +0.99; the dense − linear gain of +0.70 pp is confounded with capacity (about 12× the parameters) and the sparse arm was not run on ResNet-50; the change in dense − linear between backbones is untested. A ResNet-101 run of the same design (R101-001) is being prepared for a separate GPU server; ResNet-50 with the V2 weights is an optional extra if time allows (user, 2026-11-29).
- **Test reuse.** ImageNetV2 has been scored many times, and its results informed which experiment was designed next; no setting was tuned on it.
- **Claim scope.** No result shows learning from compressed data alone (frozen pretrained backbone). **Revision 7:** the storage result now holds on two frozen ResNets (18 and 50, both torchvision V1); that is still not a general law for CNNs.
- ~~**Whether a weight-decay-tuned wide head would match the MSE head** (not run).~~ **Answered in revision 2** by WD-001 (B5): close but not all the way for the dense head (−0.29 pp, detected, below tolerance; post-hoc description); not for the sparse head within the grid and 20-epoch budget (−1.36 pp, meaningful; possibly under-trained).
- **New from WD-001:** whether sparse-CE+wd is under-trained (lr edge, budget binds; a longer budget or an lr between 3e-5 and 1e-4 would be a new, post-hoc experiment); decoupled weight decay (AdamW) or decay on all parameters; M other than 2048. The MSE heads (weight decay 0) and the linear head (1e-4, chosen at lr 1e-3) were not weight-decay tuned.
- **Citation check** of "Diverse Dictionary Learning" in `src/` (LIT-002, never claimed).

## E. Errata

### E1. Carried forward from COORD-002 (sections A–C there)

- **Stale ledger summaries:** the `summary` fields of ABL-001 and GRID-002 carry withdrawn wording. Do not quote ledger summaries in synthesis. This now also applies to GRID-002, ABL-001, SEED-001 and MSWEEP-001 summaries that state lr-1e-3 head comparisons as findings.
- **Corrections to accepted reports** (REVIEW-005 R-1, R-3): GRID-002 per-seed sparse − linear means are 0.95 / 0.90 / 0.89 (not 0.76 / 0.80 / 0.79); the GRID-001 ranking explanation is an untested inference; inherited fc worth 3.3–6.8 pp (not 3.5); "50.3:1 against raw pixels at native channel count" (not "raw RGB"); GRID-001 best-epoch ranges 5–10 (sparse) and 1–10 (dense); ABL-001 dense-mse peaks 5–8 and dense CE-only 5–9; GRID-002's reviewer confirmed only that the regularizers were active, not their weights.
- **ENG-004 pilot** scores are selection-biased (probably at most 1–2 pp). **"50:1 impossible at 32/64 px"** holds firmly at 32×32; at 64×64 only for Pillow's standard headers.

Full wording: [COORD-002/status.md](../COORD-002/status.md) sections A–C.

### E2. New, found on 2026-11-26 (in reviews, or disclosed by the author; none changes a decision)

| Report | Says | Correct | Found by |
| --- | --- | --- | --- |
| SEED-001 | 8 pre-registered tests survive correction | True; if all 12 printed tests are corrected together, sparse − dense at L80 only just passes (0.0235 vs 0.025) | `reviewer-20261126-e` (event 115), cross-review of REVIEW-006 |
| MSWEEP-001 task.json | a 10-test family | Its own rule defines 13; the analysis used 13, and the same tests are significant either way | the author's own disclosure in the MSWEEP-001 report, confirmed by REVIEW-007 |
| LR-001 (8.22; copied from REVIEW-008) and REVIEW-008 §3 / S-2 | dense source − L090 at lr 1e-3 is 8.22 pp; ties keep the earlier epoch; sparse M2048 plateaus | 8.21 pp; 2 of 4 tied maxima kept the later epoch (all follow "top-1 then CE"); the sparse M2048 plateau holds only within the 10-epoch budget | `reviewer-20261126-h` |
| LR-002 | switching dictionary heads to 20 epochs has a validation "cost of −0.02 to +0.30 pp" | A **gain** of +0.02 (M4096), +0.11 (dense), +0.28 (sparse M2048) pp (exact values stated in RETEST-001 revision 1) | `reviewer-20261126-i` |
| REVIEW-009 | the linear lr fix "removes about 1.2–1.5 pp"; 4 exact-tie windows | The sparse head's lr also changed, so the fix is not the linear head's alone; there are 2 more tie windows in the LR-001 histories | `reviewer-20261126-j` |
| REVIEW-010 | the lr-1e-3 cost differences +0.53 and +0.37 are new | They were already in SEED-001's report (from REVIEW-006); only sparse M4096 − linear (+0.23) is new | `reviewer-20261126-l` |

### E2b. New, found on 2026-11-27 (revision 2; wording only, none changes a number or a decision)

| Report | Says | Correct | Found by |
| --- | --- | --- | --- |
| WD-001 §5, last bullet | top-5 and training-level evaluation "show the same ordering: the CE heads are at or slightly below the MSE heads" | Fits dense only: dense-CE+wd is 0.05–0.16 pp below on top-5 and 0.12–0.30 pp on training-level top-1; sparse-CE+wd is 0.72–0.84 and 1.47–1.70 pp below | `reviewer-20261127-t` (REVIEW-014 O-1) |
| WD-001 §3 / §5 | sparse-CE − linear per-level gaps not listed, though §5 relies on them | −0.99 (source), −1.31 (L080), −1.73 (L090); all CIs exclude 0 | REVIEW-014 O-2 |
| WD-001 §3 | "the sparse gap is the same at every level" | "about the same (−1.34 to −1.40 pp; descriptive, not an equivalence test)" | REVIEW-014 O-3 |
| WD-001 §9 | the sparse conclusion without its qualifier | "within the pre-registered grid and 20-epoch budget" (see §4) | REVIEW-014 O-4 |
| WD-001 §7 | "Bit-identity of that specific run was not separately verified" | Also: the interrupted attempt's 8 logged epochs are identical to the rerun's epochs 1–8 (partial evidence of determinism) | REVIEW-014 O-5; confirmed by `reviewer-20261127-u` |
| WD-001 §5 | "Swapping MSE for weight decay does not change how much compression costs" | "no detected change" (the cost differences are not significant, e.g. dense at L090 [−0.51, +0.92]; not an equivalence result) | `reviewer-20261127-u`, cross-review of REVIEW-014 (event 197) |
| WD-001S | the selection script was written "before any phase-A result was read" | Last saved 07:53Z, after 1 of 144 runs had finished (not a selected setting); the rule was fixed by task.json at 07:50Z, so it could not steer the selection. WD-001 §7 already states this | `reviewer-20261127-r` (REVIEW-013 O-1), confirmed by `reviewer-20261127-s` |
| REVIEW-013 | "I have not submitted REVIEW-013" | True when written; the reviewer submitted afterwards at the coordinator's request, after checking the saved transcription | `reviewer-20261127-s`, cross-review of REVIEW-013 |
| REVIEW-014, REVIEW-015 | "Not submitted (left for the coordinator)"; "I claimed REVIEW-015 and have not submitted it" | The same pattern: true when written; ledger submits by `reviewer-20261127-t` (20:49:50Z) and `reviewer-20261127-v` (22:45:13Z) after each checked the saved transcription | the coordinator's own note (revision 3; REVIEW-015 O-3) |

B5 above already uses the corrected wording. The WD-001 report itself is hash-locked and unchanged.

### E2c. New, found on 2026-11-28 (revision 4; wording and housekeeping only, none changes a number or a decision)

| Report | Says | Correct | Found by |
| --- | --- | --- | --- |
| LOSSK-001 §1, §5.1 (and its ledger summary) | the +0.6 pp gap "is an upper bound on what sparsity itself contributes" | An inference, not a bound: it "likely overstates the advantage attributable to the sparse dictionary head under equal tuning; it is not an estimate of it". The contrast also bundles encoder, reconstruction loss and parameters | `reviewer-20261127-y` (REVIEW-016 O-1) |
| LOSSK-001 §1, §5.3 | the validation-to-test shrinkage is "as selection optimism predicts" | "consistent with selection optimism" (validation and test differ in cells, seeds and accuracy level) | REVIEW-016 O-2 |
| LOSSK-001 §3 | "accuracy rises steadily with w" without qualifier | For small w and k ≤ 512 the 20-epoch budget binds (median best epoch 18–20); the trend also holds at k = 1024, where it does not bind | REVIEW-016 O-3 |
| LOSSK-001 §5.5 | "k changes the active atoms only" | k is nominal at k = 1024 and large w: at w 3, about 844–899 atoms are active at the selected epoch (909–945 at epoch 20); k = 256 and 512 are exact | REVIEW-016 O-4, refined by `reviewer-20261127-z` (F-1) |
| LOSSK-001 §7 | one test row was seen "after" analyze.py was written | The row existed in results.csv about 18 s before analyze.py was saved; file times cannot show when it was read. Judged harmless: the analysis is fixed by task.json, and analyze.py's diff from WD-001's is mechanical | REVIEW-016 O-5, confirmed by `reviewer-20261127-z` |
| LOSSK-001 §3 | small-w k = 1024 runs peak at median epoch "7.5–8.5" | 7.5 (w 0.1) and 8 (w 0.3); 8.5 is w1_k1024 | REVIEW-016 O-7 |
| LOSSK-001 folder, `runs/LOSSK-001` | (housekeeping) | A stray `__pycache__` was deleted by the coordinator after REVIEW-016 (O-6; its timestamp could then no longer be checked, F-2). `settings_val.json` / `settings_test.json` are git-ignored; copies are in [COORD-007/evidence](../COORD-007/evidence/) (O-8) | REVIEW-016 O-6, O-8; cross-review F-2 |
| REVIEW-016 (and LOSSK-001 §1) | the 0.5 pp readings as the rule states them (point estimate ≥ tolerance), without noting where the CIs lie | Both K1 and K2 rest on the point estimate only (CI lower ends +0.35 and +0.30; smallest seeds +0.31 and +0.06) | `reviewer-20261127-z` (F-3), extended to K1 by `reviewer-20261128-a` (REVIEW-017 B-1) |
| REVIEW-016 O-4 | w 0.3 k1024 active atoms "1014–1018" | 1013.5–1018.1 | `reviewer-20261127-z` |

B6 above already uses the corrected wording. The LOSSK-001 report itself is hash-locked and unchanged.

### E2d. New, found on 2026-11-30 (revision 6; wording and housekeeping only, none changes a number or a decision)

| Report | Says | Correct | Found by |
| --- | --- | --- | --- |
| FAIR-001 §5 | the first phase-B run finished at 00:44:54Z | 00:42:54Z (still after the FAIR-001S lock at 00:42:18Z) | `reviewer-20261130-a` (REVIEW-018 O-1) |
| FAIR-001 §5 | "one or two" phase-A results existed when the analysis scripts were saved | 2 when `analyze_val.py` was saved, 4 when `analyze.py` was saved; all unadoptable lr-1e-3 linear runs, and `analyze.py` does not read phase A | REVIEW-018 O-2 |
| FAIR-001 `val_log.txt` | resume marker "2026-11-29" | local date; the resume was 2026-11-30 00:24Z | REVIEW-018 O-3 |
| FAIR-001 §1 | "neither is detectably better than linear at our tolerances" (sparse and dense at their best weights), without the supporting numbers | Holds for dense w 10 on ImageNetV2 (+0.19 [−0.14, +0.52], not detected); sparse w 10 was not tested on ImageNetV2; on validation both w-10 heads are about +0.55 pp above linear (selection-optimistic); conditional on w ≤ 10 | REVIEW-018 O-4; required by `reviewer-20261130-b` (F-1) |
| FAIR-001 §1, §6 | F2 "dense better" stated as a reading | A direct description of a detected negative outcome the pre-registration did not script | REVIEW-018 O-7 |
| FAIR-001 §6 | "tuning-budget artifact" | An inference (the re-tuned linear head gained +0.80 pp); K1 and the K2 measurement stay valid | REVIEW-018 O-6; `reviewer-20261130-b` (F-2) |
| FAIR-001 folders | (housekeeping) | `runs/FAIR-001/sanity.json`, `settings_val.json` and `settings_test.json` are git-ignored; byte copies are in [FAIR-001/evidence](../FAIR-001/evidence/). REVIEW-018's report was transcribed by the coordinator (the reviewer's tools could not write it) and confirmed by the reviewer before submitting | the coordinator |

B7 above already uses the corrected wording. The FAIR-001 report itself is hash-locked and unchanged.

### E2e. New, found on 2026-11-30 (revision 7; wording and housekeeping only, none changes a number or a decision)

| Report | Says | Correct | Found by |
| --- | --- | --- | --- |
| R50-001 §9 and `analysis.md` (S1 reading) | the wider dense head "beats linear by about 0.7 pp" / "beats linear (at 0.5 pp only)" | "detected, +0.70 pp; meaningful at 0.5 pp but below the 1.0 pp working tolerance (described as measured)" | `reviewer-20261130-g` (REVIEW-021 O-3) |
| R50-001 §1, §5 | the linear level-80 reading "holds" | "holds, narrowly" (CI upper end +0.99 pp, n = 7); the ResNet-18 linear level-80 cost was 0.48 pp | REVIEW-021 O-1 |
| R50-001 §1, §7 | the capacity caveat for S1 gives 25.0 M against 2.0 M, but not the ResNet-18 comparison ratio | about 12× the deployed parameters on ResNet-50 against about 6× on ResNet-18; the change in S1 between backbones is not tested | REVIEW-021 O-2, as corrected by `reviewer-20261130-h` (the review first said 1.5×, using the ResNet-50 linear head's 2.05 M for ResNet-18, whose linear head is 0.51 M) |
| R50-001 §6 | "the level-90 cost is somewhat smaller on ResNet-50 for both heads" | clear only for dense (Holm p 0.0045 over the four cost differences), which also changed width; for linear the CI upper end is −0.03 and Holm p 0.10 | REVIEW-021 O-5 |
| R50-001 §3 | the w-scale note | add that the feature MSE is a per-element mean and that w × variance is 6.3 (ResNet-50, w 30) against 8.6 (ResNet-18, w 10) | REVIEW-021 O-4 |
| REASON-003 plan §6 | phase 0 has "4 re-scorings" | 6 rows (2 source-trained checkpoints × 1 level + 2 L080-trained × 2 levels); this mismatch caused R50-001's disclosed S2 row-count bug, fixed before any ResNet-50 run. Use 6 if the plan is reused (R101-001) | REVIEW-021 O-6 |
| R50-001 (process) | `analyze.py`'s hash entered the ledger only at the final submit | its pre-result timing rests on file creation and write times (05:00:17Z, before the first ResNet-50 result at 05:13:07Z); future tasks should lock it before phase B too | REVIEW-021 O-7 |
| Ledger (process) | R50-001 and R50-001S "add" events are labelled "coordinator" | benign: the coordinator `claude-orient-20261122-a` was also the R50-001 engineer | REVIEW-021 O-8; `reviewer-20261130-h` |
| R50-001 folders | (housekeeping) | `runs/R50-001/sanity18.json`, `reference.json`, `settings_val.json` and `settings_test.json` are git-ignored; byte copies are in [COORD-010/evidence](../COORD-010/evidence/). Checkpoints and features (9.0 GB) are in a local folder outside OneDrive. REVIEW-021's report was transcribed by the coordinator and confirmed by the reviewer before submitting | the coordinator |

B8 above already uses the corrected wording. The R50-001 report itself is hash-locked and unchanged.

### E3. Process notes

- `reviewer-20261126-i` accepted LR-002's revision 46 s after resubmission, after verifying hashes and post-hoc numbers against its own earlier recompute. The revised text was not independently re-checked, but `reviewer-20261126-j`'s cross-review of REVIEW-009 (event 143) recomputed the same post-hoc numbers two minutes later.
- **RETEST-001:** the coordinator edited `analyze.py` (04:55:12Z) before REVIEW-010 was even submitted (04:56:39Z; found by `reviewer-20261126-l`), and finished `report.md` revision 1 (04:57:44Z) before the reviewer's `revise` verdict could be recorded, so the verdict was refused as a ledger event. RETEST-001 was recovered (event 150, whose reason records the revise), reclaimed (151), resubmitted (152) and accepted (153). `analysis.md` and `analysis.json` are byte-identical across the revision.
- **WD-001A (revision 2):** the first attempt at WD-001's selection lock was added to the ledger but refused at claim, because its write paths overlapped the active WD-001. It stays `pending`, with no owner, work or folder, and should be ignored; the harness cannot block or close a pending task. WD-001S replaced it. Lesson: a new task's write paths may not overlap an active task's.
- **FAIR-001 shutdown (revision 6):** phase A was stopped by a PC shutdown after 84 of 114 runs. The one partial run (linear lr1e-4_wd0 source seed 44) was deleted and re-run; REVIEW-018 verified 114 unique runs and no duplicates.
- **WD-001 overnight stop (revision 2):** the user stopped phase B overnight after 29 of 42 runs. The one partial run (sparse-CE L090 seed 49) was deleted and re-run from scratch; the resume is logged, and REVIEW-014 verified the 29 completed runs and the rerun.

## F. Where to look

- **Plain-language account:** [WORK_SUMMARY.md](../../../WORK_SUMMARY.md).
- **Confirmatory head and cost results:** [RETEST-001 report](../RETEST-001/report.md) and [analysis.md](../RETEST-001/analysis.md).
- **Weight decay instead of the reconstruction loss:** [WD-001 report](../WD-001/report.md) and [analysis.md](../WD-001/analysis.md), read with E2b.
- **Re-tuned reconstruction weight and k:** [LOSSK-001 report](../LOSSK-001/report.md) and [analysis.md](../LOSSK-001/analysis.md), read with E2c.
- **Fairness check:** [FAIR-001 report](../FAIR-001/report.md), [analysis.md](../FAIR-001/analysis.md) and [analysis_val.md](../FAIR-001/analysis_val.md), read with E2d; post-hoc M4096 comparisons in [COORD-009/posthoc.md](../COORD-009/posthoc.md).
- **Frozen ResNet-50 check:** [R50-001 report](../R50-001/report.md), [analysis.md](../R50-001/analysis.md) and [analysis_val.md](../R50-001/analysis_val.md), read with E2e; review [REVIEW-021](../REVIEW-021/report.md); plan [REASON-003](../REASON-003/plan.md).
- **Draft write-up:** [WRITE-001/report_draft.md](../WRITE-001/report_draft.md).
- **Settled choices:** [DECISIONS.md](../../DECISIONS.md), "Update, 2026-11-30 (ResNet-50)", "Update, 2026-11-30", "Update, 2026-11-28", "Update, 2026-11-27" and "Current state, 2026-11-26".

## Revision log

- **Revision 1 (2026-11-26), for [REVIEW-011](../REVIEW-011/report.md)** (verdict revise, wording only; no number changed):
  - **S-1:** E3 now separates the `analyze.py` edit (before REVIEW-010 was submitted, found by `reviewer-20261126-l`) from the `report.md` revision (before the verdict).
  - **S-2:** "ties" replaced by "no detected difference" in section C (ABL-001 row) and in RESEARCH_STATUS.md.
  - **S-3:** the compression-tolerance row is limited to the four re-tested heads, labeled exploratory; loss-term variants not re-tested.
  - **S-4:** the tolerance is marked as the working tolerance, not finalized, in A and D, and in DECISIONS.md "Still open".
  - **O-1** absolute accuracy at level 80; **O-2** sparse M2048's post-hoc lr; **O-3** sparsity scope (k = 512 of M = 2048, with MSE); **O-4** inherited-fc row and "every Xavier-initialized head"; **O-5** "chosen" not "tuned"; **O-6** E2 attributions; **O-7** LR-002 post-hoc numbers re-checked by `reviewer-20261126-j`; **O-8** DECISIONS "unchanged" list and RESEARCH_STATUS COORD-002 row. WORK_SUMMARY.md (outside this task) is updated separately.
- **Revision 2 (2026-11-27, task [COORD-005](../COORD-005/task.json); user: "Yes, update them")**, after WD-001 was accepted (REVIEW-013, REVIEW-014, both cross-reviewed):
  - title date; new **B5** (W1–W4, readings, caveats, exploratory results with the corrected wording);
  - section C: the ABL-001 row (CE-only wide heads re-tested with tuned weight decay) and the compression-tolerance row;
  - section D: the weight-decay question marked answered; new open items from WD-001;
  - new **E2b** (wording slips found in REVIEW-013, REVIEW-014 and their cross-reviews); E3 notes on WD-001A and the overnight stop; F links.
  - Sections A, B1–B4, E1, E2 and the rest of C and D are unchanged.
  - Accepted after [REVIEW-015](../REVIEW-015/report.md), cross-reviewed by `reviewer-20261127-w`.
- **Revision 3 (2026-11-27, task [COORD-006](../COORD-006/task.json))**, wording only, no number changed, for REVIEW-015 and its cross-review:
  - **O-1:** the D "answered" line keeps its qualifiers;
  - **O-3:** the REVIEW-014 parenthetical in E2b's REVIEW-013 row moved to its own row, credited to the coordinator, with REVIEW-015's same line added;
  - **O-7:** B5 "Design" gives the CE-only reconstruction weight (1e-6, effectively off);
  - **cross-review (b):** the C ABL-001 row says the dense gaps are "detected, below tolerance".
- **Revision 4 (2026-11-28, task [COORD-007](../COORD-007/task.json); user: "Yes, update them")**, after LOSSK-001 and LOSSK-001S were accepted (REVIEW-016, cross-reviewed by `reviewer-20261127-z`). Numbers from LOSSK-001's `analysis.md` and `analysis_val.md`; wording follows REVIEW-016 and its cross-review:
  - title date; new **B6** (design, K1/K2, both tolerance readings, the unequal-tuning caveat, exploratory results); a note in **B3**;
  - section C: the SEED-001 row and the compression-tolerance row;
  - section D: the tolerance item, the "not re-tuned" item, and new open items from LOSSK-001;
  - new **E2c** (wording and housekeeping points from REVIEW-016 and its cross-review); F links.
  - No earlier number or verdict changed.
  - **Revised once after [REVIEW-017](../REVIEW-017/report.md)** (verdict revise, wording only, no number changed): B-1 (the 0.5 pp point-estimate caveat applies to K1 as well as K2: D, B6 table and K1 reading); O-1 (the C SEED-001 row qualifies +0.60); O-7 (the E2c F-3 row).
- **Revision 5 (2026-11-28, task [COORD-008](../COORD-008/task.json))**, wording only, no number changed, for the cross-review of REVIEW-017 by `reviewer-20261128-b` (m-1): section D now gives the two CI lower ends in the same order as the two comparisons (+0.30 for linear, +0.35 for the w-1 head).
- **Revision 6 (2026-11-30, task [COORD-009](../COORD-009/task.json); user: "Yes, update them")**, after FAIR-001 and FAIR-001S were accepted (REVIEW-018, cross-reviewed by `reviewer-20261130-b`). Numbers from FAIR-001's `analysis.md` and `analysis_val.md`, REVIEW-018, and COORD-009's labeled post-hoc script:
  - title date; new **B7**; notes in **B3** (the LOSSK-001 reading superseded; post-hoc M4096 comparisons) and **B6**;
  - section C: the SEED-001, MSWEEP-001 and compression-tolerance rows;
  - section D: the tolerance and "not re-tuned" items; the LOSSK-001 fairness item marked answered; new open items from FAIR-001;
  - new **E2d**; E3 note on the shutdown; F links.
  - No earlier number changed. The B3 M4096 and B6 K2 readings are superseded as head comparisons.
  - **Revised once after [REVIEW-019](../REVIEW-019/report.md)** (verdict revise, wording only; one sign corrected): B-1 (section C MSWEEP-001 row: M4096 − sparse w3_k512 is +0.05 [−0.20, +0.30], not −0.05); O-3 (B7: grid optimism least for dense); O-6 (B3: edge over linear's old setting); O-7 (B3: "among the RETEST-001 heads").
- **Revision 7 (2026-11-30, task [COORD-010](../COORD-010/task.json); user: "Yes, update them")**, after R50-001 and R50-001S were accepted (REVIEW-021, cross-reviewed by `reviewer-20261130-h`). Numbers from R50-001's `analysis.md`, `analysis_val.md` and report, `runs/R50-001/reference.json`, and REVIEW-021 (the Holm p values over the four cost differences); wording follows REVIEW-021 O-1 to O-5, with O-2 as corrected by the cross-review:
  - a note in **A**; new **B8**;
  - section D: the tolerance and claim-scope items; new open items from R50-001;
  - new **E2e**; F links.
  - No earlier number or verdict changed. B1–B7 remain ResNet-18 results.
- **Revision 8 (2026-11-30, task [COORD-011](../COORD-011/task.json))**, wording only, no number changed, for [REVIEW-023](../REVIEW-023/report.md) O-7: the E2e capacity row says what R50-001 gives (25.0 M against 2.0 M) and what is missing (the ResNet-18 ratio). REVIEW-023 accepted revision 7 with no blocking points.

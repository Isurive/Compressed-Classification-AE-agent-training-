> **Transcription note (coordinator `claude-orient-20261122-a`, 2026-11-30):** the reviewer's tool environment did not allow it to write this file, so it returned the text and the coordinator saved it verbatim below, as for earlier reviews. The reviewer wrote the check files in this folder itself and is asked to verify this copy before submitting.

# REVIEW-025: independent review of REASON-004

Reviewer: reviewer-20261130-l. Date: 2026-11-30.

**What I compared:**
- **The plan:** REASON-004/plan.md (sha256 b4f9e415...).
- **Against the earlier work:** the REASON-003 plan, and R50-001's report, task.json and timing.
- **Against the code:** `src/run_backbone.py` with the R50V2-001 config, plus the user's files `src/image_data.py`, `src/sparse_workflow.py`, `src/resnet18_sparse_ae.py`, `src/run_grid.py` and `src/compress_jpeg.py`.

**Verdict: revise.** The design itself is sound; two small blocking items need fixing first.

## Blocking points

### B1. Family H does not say whether its readings use Holm or the unadjusted CI
- Section 3 defines "detected" as "the 95% CI excludes 0" for everything. Family P says explicitly that Holm does not enter the readings. Family H only says "Holm over 4", then gives its readings in terms of "detected".
- With four tests the two rules can disagree. For example, H1 with unadjusted p = 0.03 is detected by its CI but not after Holm, where the smallest p is compared with 0.0125. The answer to the headline question ("dictionary learning vs not") would then rest on a choice made after seeing the data.
- FAIR-001 and LOSSK-001 used the same wording with Holm over 2, where it mattered less.
- **Fix:** add one sentence to family H, for example: "For H1–H4, *detected* means Holm-adjusted p < 0.05 over the four (two-sided paired t, df 6). The unadjusted 95% CI and the tolerance readings are reported beside it. A test whose unadjusted CI excludes 0 but which fails after Holm is reported as 'not detected after Holm (unadjusted CI excludes 0)'."
  - The opposite choice (unadjusted CI, with Holm reported only) is also fine, as long as one rule is written down.
  - Also state that "negative" in the H1/H2 readings means "detected negative". A negative mean that is not detected counts as "not detected".

### B2. The sparse-path check (phase 0, item 5) is not in the code, and nothing waits for it
- In `run_backbone.py`, `cmd_sanity18` trains and compares only two FAIR-001 runs: linear `lr3e-4_wd1e-3` and dense `lr1e-4_w10` (M = k = 2048).
- `check_phase0()` requires only S1–S4. `check_meta.py` confirms the sanity step has no sparse check.
- As written, `run_backbone.py R50V2-001 val` would start phase A without the check the plan relies on.
- The dense S1 check does not cover k < M. With k = M, `sparse_codes` keeps every unit, so neither the top-k selection nor the `state["k"]` used by `head_fn` is ever tested with k < M.
- **Fix:** the plan must specify these changes before R50V2-001's phase 0:
  1. **Add the check.** In `cmd_sanity18`, when `"sparse" in X.heads`:
     - train `dict_cfg("sparse", 1e-4, 3.0, 2048, 512)` on ResNet-18, source, seed 42, in `sanity18/sparse/lr1e-4_w3_k512/source/seed42`;
     - compare it with `runs/LOSSK-001/val/w3_k512/source/seed42/done.json`. These must be identical: `split_digest`, `best_epoch`, `val_top1`, `val_ce` and the 20-epoch (epoch, val_top1, val_ce) history;
     - the head tensors of the new stripped `best.pt` (`encoder.weight`, `encoder.bias`, `center`, `fc.weight`, `fc.bias`) must equal the non-backbone tensors of LOSSK-001's `best.pt`, and `k` must be 512.
  2. **Add a gate.** Record the result as a separate flag (for example `S6_sparse_pass`) in `sanity18.json`. Make `check_phase0()` require it only when the task's heads include sparse, so R34-001 is unaffected.
  3. **Pre-declare the failure rule.** As for S1, a mismatch stops the task and goes back to the coordinator, with no tolerance.
  4. **Recommended, cheap:** add one sparse scorer check to S2. Re-score `runs/LOSSK-001/test/w3_k512/source/seed45/best.pt` with `head_fn(..., "sparse")` at source and compare with LOSSK-001's `results.csv` row (top-1 0.499, top-5 0.7428, CE 2.26968...). Top-1 and top-5 must be exact and CE within 1e-6. This is the only test of the scorer's sparse branch, which will produce every sparse ImageNetV2 number.
- **R34-001 is using `run_backbone.py` right now**, in separate per-phase invocations, so an edit would apply to its later phases. The edit must:
  - be guarded by `"sparse" in X.heads`;
  - leave every R34-001 code path unchanged;
  - be made with the R34-001 owner's knowledge, or after R34-001 finishes.

  The R50V2-001 report should record the file hash it ran with.

## What I checked (fine apart from B2)

1. **V2 facts are correct.**
   - torchvision 0.26.0 metadata, read without downloading: IMAGENET1K_V2 top-1 is 80.858 (top-5 95.434); V1 is 76.130.
   - `transforms()` for V2 is crop 224, resize 232, bilinear, ImageNet mean and std. V1 and ResNet-18 V1 use resize 256.
   - Antialias defaults to True (`_presets.py` line 48).
   - The V2 file (`resnet50-11ad3fa6.pth`, 97.79 MB) is not in the local cache, so the E3 download is real.
   - The recipe line is correct but incomplete. The torchvision blog (full text read) also lists train crop 176 (FixRes), repeated augmentation ×4, SGD with cosine lr, and weight decay 2e-5. Optional: add these, since they are part of what "recipe" bundles.
2. **The transform claim is correct.**
   - `ImageView.transform` is an instance attribute, applied in `__getitem__` after the JPEG round trip (`model_image`, at the original resolution), so stored bytes do not change.
   - `run_backbone.extract` is the only place it is replaced.
   - Training never builds an `ImageView`: `cache_for` sets `fold_cache.data`, so `_fit` uses the cached features, and `train_linear` uses the same cache.
   - Feature files record the transform string.
   - The blog puts the 256→232 gain at +0.224 pp (measured on an earlier checkpoint), so S3's ±0.1 pp limit would likely catch a wrong transform, but with only about a 2× margin. Optional: assert in `cmd_reference` that the stored transform string contains `resize_size=[232]`.
3. **The code matches the plan.**
   - 27 phase-A configs: linear 9; dense 9 (M = k = 8192); sparse 9 (M 8192, k 2048, the same lr × w grid as dense).
   - Sparse uses the same patched `sw.train` path as dense. `Settings` and the sparse-dictionary module accept k < M. `head_fn` takes k from `best.pt`.
   - Tags are unique per arm folder (`lr3e-4_w10` for dense, `lr3e-4_w10_k2048` for sparse). The lock is `ai_harness/artifacts/R50V2-001S/selected.json`, and it must contain linear, dense and sparse entries, each with a full config.
   - Phase order: the timing run first, then seed → level → configs. Phase B covers 7 seeds × 3 levels × 3 heads. Total runs: 162 + 63 + 3 = 228.
   - Parameter counts are right: linear 2.05 M; dense and sparse 24.98 M, plus a 16.8 M decoder.
   - The k = M/4 precedent holds: LOSSK-001 used M2048/k512 and RETEST-001 used M4096/k1024.
   - The `backbone_top1` checks use the V2 classifier on V2 features in both the training and the reference code.
4. **The analysis answers the user's question,** apart from B1. Optional points:
   - **H1 capacity:** H1 compares a 25 M-parameter head with a 2 M linear head. On V1, dense − linear was +0.70 pp and was disclosed as possibly capacity. Copy that disclosure, and word H1's positive reading as "the sparse dictionary head beats linear (25 M vs 2 M parameters; capacity not separated)".
   - **H2 wording:** H2 compares top-k sparsity (k = M/4) with ReLU-only codes at equal width and loss. Report `active_per_image` for both heads. Neither H1 nor H2 isolates the reconstruction loss.
   - **H3/H4 power:** cost-difference CIs will be roughly ±0.2–0.4 pp (V1 cost CIs had half-widths of 0.12–0.27), so expect "not detected" unless the effect is larger.
   - Name the primary head (linear in R50-001), and list k = 2048 (fixed, no k grid) as a conditioning disclosure.
5. **The LOSSK-001 check is feasible, and exact reproduction is expected.**
   - The reference folder has `done.json` (digest 2bbb411f..., best epoch 13, val top-1 0.6582, val CE 1.44268, 20-epoch history) and the full 57.2 MB `best.pt`, which includes the backbone.
   - LOSSK-001's settings match what `run_backbone` would build: atoms 2048, k 512, lr 1e-4, w 3, dependency and coherence 0, He encoder init, Xavier fc, memory cache, GRID-001 features.
   - The patched training path was exact for dense in R50-001's S1.
   - Exactness is expected but not guaranteed if the torch or CUDA versions changed since 2026-11-27.
   - LOSSK-001's history has no `val_backbone_top1`, so compare (epoch, val_top1, val_ce) and the summary keys.
6. **Resources are consistent with R50-001.**
   - R50-001 measured: features 11 min; phase A linear 23 and dense 125 min; phase B linear 11 and dense 48 min.
   - On ResNet-18, LOSSK-001 sparse runs took 49–64 s against FAIR-001 dense's 43–48 s, about 10–15% slower. So sparse phase A is about 140–145 min rather than 130, and the total about 7–7.5 h. Optional: have S5 also time the first sparse run.
   - Disk: R50-001 uses 9.61 GB (dense `best.pt` 99.9 MB, linear 8.2 MB, features 1.48 GB). Adding 75 sparse runs gives about 17 GB, which matches "about 18 GB". C: has 234 GB free.
   - Do not run alongside R34-001 on the same GPU; it would distort the S5 timing.
7. **What the V1 vs V2 comparison can claim.**
   - **It can claim** an exploratory, descriptive "V2 weights + V2 transform vs V1 weights + V1 transform" difference for linear and dense only, since R50-001 had no sparse arm.
   - **It cannot** attribute the difference to any one recipe ingredient, and it cannot separate the recipe from the per-backbone head re-selection (dense picked a grid corner on V1; w scale may differ).
   - **For compression in particular:** resizing to 232 instead of 256 shrinks the 8×8 JPEG block artifacts a little more before the crop. So cost(V2) − cost(V1) mixes "the recipe makes features more robust to JPEG" with "the evaluation scale hides artifacts slightly more". The plan's label "recipe + resize" is correct, but the write-up should name this mechanism.
   - **Optional cheap control (user decision):** extract V2 features with resize 256 (about 11 min) and run the locked V2 linear head in phase B (21 runs, about 11 min). That separates resize from recipe for the linear head's cost.
   - **Related risk (inference):** label smoothing, mixup and cutmix are reported to reduce how well penultimate features transfer to a linear head (Kornblith et al., NeurIPS 2021; cited from memory, not re-checked). The frozen V2 head may therefore fall further below its untouched classifier than V1's did (−4.3 pp for linear). The plan's existing "gap to untouched classifier" item covers this.
8. **Minor:**
   - Keep the E1 note that a different GPU breaks the exact-reproduction checks.
   - The 97.8 MB size is fine.
   - Say that a w-30 edge is only flagged and the grid is not extended; section 6 already does this for corners.

## Next steps
- **The plan owner** (claude-orient-20261122-a) should revise plan.md for B1 and B2. Adding the H1 capacity disclosure and the H2 wording at the same time is recommended.
- **The engineer for R50V2-001** must add the guarded sparse check, its gate and the sparse scorer check to `run_backbone.py` before phase 0, coordinating with R34-001.
- **The coordinator** decides how REVIEW-025 gets submitted, since report.md could not be written by the reviewer.

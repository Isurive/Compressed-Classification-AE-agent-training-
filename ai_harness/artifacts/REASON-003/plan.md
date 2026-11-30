# REASON-003: plan for roadmap step 4, a frozen ResNet-50 backbone

Agent: `claude-orient-20261122-a` (reasoning role). Date: 2026-11-30. User request: "yes draft the plan for the ResNet-50".
Status: **plan only, revision 1** (after [REVIEW-020](../REVIEW-020/report.md); changes listed in section 10). Nothing here has been run, downloaded or approved. Labels follow AGENTS.md: **proposal**, **inference**, **unresolved**, **user decision**. pp = percentage points.

## 1. Question and the claim it can support

- **Main question.** Does the project's storage result hold on a stronger frozen backbone? The result to test is "training the head on JPEG level 80 (q20, 50:1 against raw pixels) costs under 1 pp of ImageNetV2 top-1".
  - Today it rests on one backbone, ResNet-18 (RETEST-001; FAIR-001 for the re-tuned heads: linear 0.48 / 1.45 pp and dense 0.76 / 1.90 pp at level 80 / 90).
  - ResNet-50 has 4× wider features (2048-d) and higher accuracy (76.13% vs 69.76% ImageNet top-1 for torchvision's V1 weights).
- **Secondary question.** Is a wider dictionary-style head detectably better than a tuned linear head on ResNet-50? On ResNet-18 the answer was no (FAIR-001; dense w 10 − linear +0.19 pp [−0.14, +0.52], exploratory).
- **Claim scope** (unchanged from the project):
  - Only the head is trained on compressed images; the backbone stays frozen and pretrained on original ImageNet.
  - This is a downstream-head training-storage claim, not learning from compressed data alone.
  - Two backbones are more evidence than one, but still not a general law.
- **Not in scope:**
  - end-to-end fine-tuning;
  - other codecs;
  - more than one additional backbone;
  - unless the user chooses the optional sparse arm (D2), the project's second question (does a *sparse* dictionary help?). A dense head with k = M is not a sparse dictionary.

## 2. What stays the same (to isolate the backbone)

These are identical to RETEST-001 and FAIR-001:
- **Data:** the 50k ImageNet-1K validation pool, split per seed into 45k train / 5k validation (`run_grid.pool_split`, which does not depend on the backbone).
  - Split digests must equal the existing ones: SEED-001's for seeds 45–51, and the GRID-001 / LR-002 / FAIR-001 runs' for seeds 42–44.
- **Test set:** ImageNetV2 matched-frequency (10k images), scored once per run after training.
- **Compression:** levels source, 80 (q20) and 90 (q10). The validation images use the training level, and the test images are the original files.
- **Seeds:** 42–44 for validation choices and 45–51 for the confirmatory test.
- **Training:** batch 128, constant Adam lr, 20 epochs, per-epoch reseeding. The best epoch is chosen by validation top-1, then lower CE.
- **Preprocessing:** `image_data.ImageView` applies the ResNet-18 V1 transform. Its parameters are identical to ResNet-50 V1's (resize 256, centre crop 224, bilinear, antialias, same mean and std; checked by REVIEW-020), and so are the category lists. So the same image pipeline serves both backbones.

The byte figures (50.3:1, 89.8%) are a property of the stored training images, not the backbone, so they carry over unchanged.

## 3. Design (proposal)

### 3.1 Backbone

- **ResNet-50, torchvision `IMAGENET1K_V1`** weights: 76.13% ImageNet top-1, 25.6 M parameters, `resnet50-0676ba61.pth` (97.8 MiB) from `download.pytorch.org`.
  - torchvision checks the hash prefix on download and stores the file in the torch hub cache, outside the project.
  - V1 uses the same training recipe as the ResNet-18 V1 weights.
  - V2 (80.86%) would change the training recipe *and* the evaluation resize (232 instead of 256), which our image pipeline does not support.
- **Pretraining data:** ImageNet-1K train only, so our pool (ImageNet val) and ImageNetV2 are outside its training data, as for ResNet-18.
- **Frozen.** Pooled 2048-d features are extracted once per level and cached, as in GRID-001.

### 3.2 Heads

| Head | Deployed architecture | Deployed parameters | Why |
| --- | --- | --- | --- |
| **Linear** (primary) | 2048 → 1000 | 2.05 M | The conventional baseline; carries the headline (section 4) |
| **Dense dictionary head**, M = 8192 (k = M) | centre, encoder 2048 → 8192, ReLU, classifier 8192 → 1000; loss w × feature MSE + CE | 24.98 M (+16.8 M training-only decoder) | The best ResNet-18 head after FAIR-001 (dense, w 10); M = 4 × feature width keeps ResNet-18's 512 → 2048 expansion ratio |
| *(optional, D2)* **Sparse dictionary head**, M = 8192, k = 2048 | as dense, top-k = M/4 | 24.98 M | Would answer the sparse question on ResNet-50 |

**Width alternative (user decision D1).** M = 2048 (no expansion; 6.2 M deployed parameters) is cheaper and keeps M the same as on ResNet-18. It changes the expansion ratio from 4× to 1×. The plan recommends M = 8192.

### 3.3 Phase A: validation-only tuning (seeds 42–44 × source/L090 = 6 cells, 20 epochs)

Each head gets **the same tuning budget: 9 settings, joint over two knobs** (the lesson from FAIR-001):
- **Linear:** lr {1e-3, 3e-4, 1e-4} × coupled weight decay {1e-4, 1e-3, 1e-2}. ResNet-18's best (3e-4, 1e-3) is the centre of the grid.
- **Dense M8192:** lr {3e-4, 1e-4, 3e-5} × reconstruction weight w {3, 10, 30}.
  - ResNet-18's best (1e-4, w 10) is the centre.
  - w 30 is included because w 10 was still at the grid edge on ResNet-18.
  - Dependency and coherence weights are 0; weight decay is 0.
  - **The w scale differs across backbones.** The MSE is averaged over feature elements, whose scale differs between ResNet-18 and ResNet-50. So phase 0 reports the per-element variance of the pooled training features for both backbones. If the dense head's best w is 30 ("w edge"), the dense result is stated as conditional on w ≤ 30.
- **Selection:** c* is the setting with the highest mean validation top-1 over the 6 cells (ties go to lower mean CE). There is no switch rule, because there is no incumbent setting on ResNet-50.
- **Flags** (reported; they do not change the selection):
  - "lr edge" / "wd edge" / "w edge" if c* sits on a grid edge;
  - "budget binds" if c*'s median best epoch is ≥ 19.
- **Lock:** the selection is written to `selected.json` and locked in a separate submitted task (R50-001S) before any ImageNetV2 run, as for WD-001, LOSSK-001 and FAIR-001.

### 3.4 Optional sparse arm (user decision D2)

- **Design:** sparse M8192, k 2048, the same 9 settings as dense. It would add a confirmatory test S2 (sparse − dense), with Holm over family S.
- **Recommendation: leave it out.** The step-4 question is about storage. On ResNet-18, sparse and dense matched on validation at every w ≥ 1, and sparse showed no detected benefit.
- **The cost of leaving it out:** the ResNet-50 check then says **nothing** about the project's second question, whether a sparse dictionary helps. The write-up would keep that answer ResNet-18-only.
- **Price of including it:** about +1.5–2 h of GPU.

### 3.5 Phase B: confirmatory ImageNetV2 test

- **Runs:** the locked settings, trained on seeds 45–51 × source/L080/L090. That is 21 runs per head, so 42 for linear + dense.
- **Scoring:** each `best.pt` is scored once on ImageNetV2 at source (primary). It is also scored at the training level (recorded, exploratory).
- **Reference:** the untouched ResNet-50 classifier on ImageNetV2 at each level, a ceiling reference like the 57.28% for ResNet-18.

## 4. Pre-declared analysis (to copy into R50-001's task.json)

- **Metric:** ImageNetV2-source top-1. Comparisons are paired by seed 45–51 (n = 7, df 6, t = 2.447).
  - **Detected** = the 95% CI excludes 0.
  - **Meaningful** = detected and |mean| ≥ tolerance, reported at 1.0 pp (working) and 0.5 pp.
- **Primary quantities** (one per head and level), the storage cost on ResNet-50:
  - P1: linear, source − L080
  - P2: linear, source − L090
  - P3: dense, source − L080
  - P4: dense, source − L090
  - P1–P4 are reported with mean, sd, the unadjusted two-sided 95% CI, sign count, p and Holm-adjusted p over the four, as in RETEST-001. **Holm detection is reported for completeness and does not enter the readings below.**
- **Readings for the main claim** (pre-declared; level 80; each uses the head's **unadjusted two-sided 95% CI**, so each head's verdict is a one-sided 2.5% statement):

  | Reading | Rule |
  | --- | --- |
  | **Holds** | mean < 1.0 pp and CI upper end < 1.0 pp |
  | **Holds on average, not shown** | mean < 1.0 pp, CI upper end ≥ 1.0 pp |
  | **Does not hold on average** | mean ≥ 1.0 pp, CI lower end < 1.0 pp |
  | **Shown not to hold** | CI lower end ≥ 1.0 pp |

  - The same four readings are also reported at 0.5 pp.
  - **Headline rule.** The headline states the linear head's reading (the primary head), with the dense reading beside it. If the two heads' readings differ, the write-up states the result per head and the one-line headline uses the weaker of the two. Taking the weaker reading means the headline needs both heads to pass, so no multiplicity correction is needed for it.
  - **Level 90** is described against the *same heads* on ResNet-18 (FAIR-001: linear 1.45, dense 1.90 pp), with the same four readings at 1.0 pp, for information.
- **Secondary family S** (1 test; 2 with the sparse arm, then Holm):
  - S1: dense − linear, pooled over the three levels as the per-seed mean of per-level differences.
  - Readings:
    - not detected → "no detected difference, as in the exploratory ResNet-18 comparison (dense w 10 − linear +0.19 [−0.14, +0.52]); not an equivalence result";
    - detected positive and meaningful → "on ResNet-50 the wider dictionary head beats linear";
    - any other outcome is described as measured.
  - S1 compares a 25 M-parameter head with a 2 M-parameter one, so a positive result could reflect capacity rather than the dictionary design (disclosed).
- **Checks reported** (as in earlier pre-registrations):
  - split digests;
  - 20-epoch histories;
  - instability count (dense: training loss rising more than 5% between consecutive epochs);
  - per head in phase B: median selected epoch and the number of runs selecting epoch ≥ 19 or ≤ 2, with the "budget binds" flag;
  - per source-level run: the recorded validation `backbone_top1` must equal the untouched ResNet-50 classifier's accuracy on that seed's 5k validation split (computed separately from the cached features).
- **Exploratory** (labeled; uncorrected):
  - **Backbone effect:** ResNet-50 − ResNet-18 accuracy per head and level, against FAIR-001's linear (wd 1e-3) and dense (w 10) runs on the same seeds, levels and splits.
  - **Cost difference**, cost(R50) − cost(R18) per head and level, paired by seed. This is the most direct "does the cost change with the backbone" number. Its ResNet-18 side is already known, so it stays exploratory.
  - Retention (level-80 accuracy / source accuracy); the gap to the untouched ResNet-50 classifier; top-5; training-level evaluation; per-level head differences.
- **Phase A report:** every setting's mean, sd, sign count against c*, marginal means, and the flags.
- **Disclosures** for R50-001:
  - For the dense head, the backbone and the width change together (M 2048 → 8192; deployed head 3.1 M → 25.0 M parameters). The dense backbone and cost differences are therefore backbone-plus-width effects.
  - The ResNet-18 comparison heads came from FAIR-001's different grids (linear 15 settings including wd 0 and 1e-5; dense w at a fixed lr 1e-4).
  - The tuning knobs differ in kind: weight decay for linear, the reconstruction weight for dense.
  - The w scale is not comparable across backbones.
  - Seeds 45–51 and ImageNetV2 have been used many times, and the design was chosen knowing the ResNet-18 results.
  - Checkpoint I/O is reduced by patching the save function (section 5).

## 5. Code approach (checked against `src/` by REVIEW-020)

The user's files hard-code ResNet-18 and 512-d features in several places. Per AGENTS.md they are not edited. A **new wrapper `src/run_r50.py`** has a `backbone` switch (`resnet18` | `resnet50`) and handles each place:

| Hard-coded place | What breaks on 2048-d ResNet-50 features | Wrapper approach |
| --- | --- | --- |
| `run_grid.FEATURES` (`runs/GRID-001/features`), read at call time by `cache_for` → `pool_features` and by `test_features` | training and scoring would read the ResNet-18 features | Set `rg.FEATURES` per backbone: GRID-001's folder for `resnet18`, `runs/R50-001/features` for `resnet50`. `cache_for`'s key-digest and label checks then validate the new cache, provided it stores the same fields (`features`, `labels`, `level`, `keys_digest`, `classes`) |
| `run_grid.cmd_features` / `baseline_head.FrozenFeatures` (ResNet-18 backbone); `run_grid.extract` calls `model.features()` | wrong backbone; a bare torchvision model has no `features()` method and starts in train mode | Own `FrozenFeatures50` module: `resnet50(weights=IMAGENET1K_V1)` with `fc = Identity`, `requires_grad_(False)`, `.eval()`, a `features()` method and a `train()` override that keeps the backbone in eval mode. Reuses `run_grid.extract`, `pool_split`, `keys_digest` and `evaluation_split` unchanged |
| `run_grid.cmd_reference` (ResNet-18 teacher) | wrong ceiling reference | Own reference code: the untouched ResNet-50 fc on the cached pool and ImageNetV2 features, using `reference_ids` and `run_grid.score` |
| `sparse_workflow.new_parts` (`resnet18(...)`, `SparseDictionaryAE(512, ...)`; its teacher fc feeds `evaluate`'s backbone top-1) | shape errors | Temporarily replace `sparse_workflow.new_parts` during each call, as WD-001 did, restored in a `finally` block. The replacement builds the selected backbone with its weights **before** the SAE (same RNG order as the original), then `SparseDictionaryAE(width, M, k, ...)`, with the backbone's fc as teacher |
| `run_grid.train_linear` (`nn.Linear(512, ...)`, ResNet-18 teacher, reads `LR` / `EPOCHS` globals) | shape errors | A copy in the wrapper, with the input width read from the features and the selected backbone's teacher; otherwise line-for-line the same |
| `run_grid.predictor` / `sparse_workflow.restore_predictor` (`resnet18(weights=None)`, strict load; linear branch `nn.Linear(512, ...)`) | `best.pt` would not load | Own head-only scorer: rebuild only the head from `best.pt` (`encoder.*`, `center`, `fc.*`, and `k`; or the linear weights), compute codes with `resnet18_sparse_ae.sparse_codes(f, center, encoder, k)` (not re-implemented), and score with `run_grid.score`; rows go to `runs/R50-001/results.csv` in the usual format |
| Checkpoint I/O in `sparse_workflow._fit` (`last.pt` written every epoch; `best.pt` holds the frozen backbone) | at M8192 about 604 MB per epoch, about 12 GB written per run | Temporarily replace `sparse_workflow.atomic_torch_save` during each call: skip writes to `last.pt` (never read in a fresh run; already deleted after each run in earlier tasks), and drop the `backbone.*` keys from `best.pt` (the scorer never reads them). Restored in a `finally` block. Each `done.json` records `"backbone"` and the feature width, because the inherited format strings say `resnet18` and `main.py` / `load_predictor` cannot load these files |

**Sanity checks (phase 0, before any ResNet-50 training):**
1. **Training-path equivalence on ResNet-18.** In `resnet18` mode, with every patch active, the wrapper's linear trainer and dictionary path must reproduce FAIR-001's `val/linear/lr3e-4_wd1e-3/source/seed42` and `val/dense/w10/source/seed42` runs **exactly**: val top-1, best epoch, val CE, split digest and the full 20-epoch validation history. This covers the copied trainer, the replaced `new_parts` and the save patch.
2. **Scorer equivalence on ResNet-18.** In `resnet18` mode, the head-only scorer must re-score existing FAIR-001 test checkpoints and reproduce their `runs/FAIR-001/results.csv` rows exactly: top-1, top-5 and CE. The checkpoints are linear `lr3e-4_wd1e-3` and dense `w10`, seed 45, trained at source and at L080, each scored at its evaluation levels.
3. **Feature sanity.** On ResNet-18, the project pipeline reproduces torchvision's published 69.758% exactly on the 50k pool (REVIEW-020). So the untouched ResNet-50 classifier on the cached pool source features must give 76.13% **within 0.1 pp**, or the run stops and the pipeline is investigated. Also reported:
   - the untouched classifier at L080 and L090 and on ImageNetV2 (the ceiling reference);
   - the per-element feature variance of both backbones (section 3.3).
4. **Splits.** One split digest per seed, equal to the existing ones (section 2). The pool and test key digests must equal those stored with the ResNet-18 features.
5. **Timing.** Measure the per-run time of one dense M8192 run (from check 1's setup, on ResNet-50 features) and report it, with the revised total, before phase A starts.

## 6. Resources

**Download (needs your OK):**
- torchvision ResNet-50 V1 weights, `resnet50-0676ba61.pth`, 97.8 MiB (102.5 MB), from `https://download.pytorch.org/models/`, into the torch hub cache.
- No new Python packages; everything is already in the `ai360` environment.

**GPU time (estimates; check 5 measures it):**

| Phase | Runs | Estimate |
| --- | --- | --- |
| Feature extraction: pool 50k + test 10k at 3 levels | — | about 11–15 min (ResNet-18 took 11 min for these 3 levels; CPU-bound JPEG work) |
| Phase 0 sanity | 2 training runs, 4 re-scorings, reference | about 5 min |
| Phase A linear | 9 × 6 = 54 | about 18–22 min (ResNet-18 linear: median 19 s per run) |
| Phase A dense M8192 | 9 × 6 = 54 | about 70–90 min (REVIEW-020's estimate: 80–100 s per run; less with the save patch) |
| Phase B | 42 (21 linear, 21 dense) | about 40–50 min |
| **Total** | 150 training runs + 2 sanity runs | **about 3–3.5 h** (plus about 1.5–2 h with the optional sparse arm) |

- Phase A can run unattended or overnight. Runs are resumable at run granularity: completed runs are skipped, and a partial run is deleted and redone, as before.

**Disk and I/O:**
- **Run folders outside OneDrive (user decision D4).** `runs/` is inside the project folder under OneDrive. Git ignores it, but unless it is excluded or sync is paused, OneDrive would sync it (not verified; for you to confirm).
  - Proposal: write the ResNet-50 run folders (checkpoints) to a local, non-synced folder, `C:\Users\ericw\ai360_runs\R50-001\`.
  - The cached features, `done.json` files, `results.csv`, settings and logs are copied into the project's `runs/R50-001/` and `ai_harness/artifacts/R50-001/` as usual.
  - Alternative: keep everything in `runs/` and pause OneDrive sync during the runs.
- **Sizes with the save patch:**
  - cached features about 1.5 GB;
  - each dense `best.pt` about 100 MB (head only), about 7.5 GB for 75 dense runs;
  - linear `best.pt` about 8 MB.
  - Writes: about 1 GB per dense run (`best.pt` rewritten when validation improves) instead of about 12 GB.
  - The drive has 227 GB free.

## 7. Risks and how the plan handles them

- **The wrapper or the save patch differs subtly from the user's code.** Sanity check 1 catches it on training; check 2 catches it on scoring.
- **Feature pipeline error** (wrong transform, weights or eval mode). Sanity check 3 (within 0.1 pp of 76.13%) and the per-run `backbone_top1` check catch it.
- **Grid edges** (the dense w may still rise at 30, or lr at an edge). These are reported as flags, and the result is stated as conditional on the grid. Extending the grid after seeing results would be post-hoc and labeled so.
- **Budget binding at 20 epochs.** It is flagged; the budget is not extended, to keep ResNet-18 and ResNet-50 comparable.
- **Test reuse.** Seeds 45–51 and ImageNetV2 have been used many times. The ResNet-50 numbers themselves are new, but the design was chosen knowing the ResNet-18 results. This is disclosed.
- **Two backbones are still a small sample.** The write-up should say "on two frozen ResNets (18 and 50)", not "for CNNs".

## 8. Decisions for you

- **D0 (go / no go):** approve the 97.8 MiB weight download and about 3–3.5 h of GPU.
- **D1 (dictionary width):** M = 8192 (recommended; keeps the 4× expansion) or M = 2048 (cheaper; same M as ResNet-18).
- **D2 (sparse arm):** leave it out (recommended; then the ResNet-50 check says nothing about sparsity) or add sparse M8192 k2048 (+about 1.5–2 h; adds a ResNet-50 sparse − dense test).
- **D3 (weights):** V1 (recommended; same recipe and image pipeline as the ResNet-18 weights) or V2 (stronger, but a different recipe and resize).
- **D4 (where checkpoints go):** a local non-synced folder `C:\Users\ericw\ai360_runs\R50-001\` (recommended) or `runs/` with OneDrive sync paused.

## 9. After approval (what happens next)

1. Pre-register R50-001 (`task.json` with sections 3–5 verbatim and your D0–D4 choices) and add it to the ledger before any run.
2. Write `src/run_r50.py`, download the weights, extract the features, run the sanity checks and report the timing.
3. Run phase A (validation only), apply the rules, and lock the selection in R50-001S.
4. Run phase B, analyze with a script written before the results are read, then do the independent review and cross-review.
5. With your OK, add the result to the status page and the draft. The draft would get a new section on the backbone check, and the storage conclusion would name both backbones.

## 10. Revision 1 (after REVIEW-020, verdict revise)

**Blocking points:**
- **B-1.** Section 4:
  - adds the headline rule (the linear head is primary; the headline uses the weaker reading if the heads differ);
  - says the readings use each head's unadjusted two-sided 95% CI, and that family P's Holm detection is reported but does not enter the readings;
  - rewords S1's "not detected" reading (no longer "replicates");
  - splits "does not hold" into "does not hold on average" and "shown not to hold".
- **B-2.** Section 5's table adds `rg.FEATURES`, the `FrozenFeatures50` extractor with eval mode and `features()`, and own reference code. New sanity check 2 re-scores FAIR-001 checkpoints exactly. The scorer uses `sparse_codes` with `k` from `best.pt`.

**Optional points:**
- **O-1:** sanity check 3 tolerance is 0.1 pp.
- **O-2:** w-scale caveat, feature variance in phase 0, "conditional on w ≤ 30".
- **O-3:** timing raised to 3–3.5 h; measured before phase A (check 5).
- **O-4:** checkpoint I/O patch and run folders outside OneDrive (D4).
- **O-5:** level 90 compared with FAIR-001's same heads.
- **O-6:** disclosures (width, grids, capacity).
- **O-7:** instability and selected-epoch checks.
- **O-8:** V2's resize.
- **O-9:** backbone recorded in `done.json`.
- **O-10:** what leaving out the sparse arm costs.
- **O-11:** run count (150 + 2).
- **O-12:** sources of the seed 42–44 digests; per-run `backbone_top1` check.
- **Also:** M2048 parameter count rounds to 6.2 M.

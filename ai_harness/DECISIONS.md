# Current decisions and unresolved choices

Updated: 2026-11-30 (COORD-010, ResNet-50); before that 2026-11-30 (COORD-009); earlier text from 2026-11-28 (COORD-007), 2026-11-27 (COORD-005, COORD-006), 2026-11-26 (COORD-004), 2026-11-25 (COORD-003) and 2026-11-22 (COORD-001) is kept below as history. Coordinator-owned integration file. Cite the user, a task report, or a measured run when changing a status. A reviewed report is evidence, not automatic user approval of its suggested design.

## Update, 2026-11-30 (ResNet-50) (read this first, then "Update, 2026-11-30" and the sections below it)

This section adds to the sections below and supersedes them only for the rows here.

| Item | Status | Provenance |
| --- | --- | --- |
| Accepted results | Still [COORD-004/status.md](artifacts/COORD-004/status.md), now at revision 7 (new B8 and E2e for R50-001). | COORD-010 (this update) |
| Roadmap step 4 (bigger backbone) | **Done for ResNet-50.** Framed as "does the storage result hold on a bigger backbone?" (plan [REASON-003](artifacts/REASON-003/plan.md), reviewed). User decisions (2026-11-29): go; dense head width M = 8192; no sparse arm; torchvision **V1** weights (the plan's recommendation, chosen by the user after the trade-off was explained: the same training recipe and preprocessing as ResNet-18's, a cleaner comparison than V2's higher accuracy); checkpoints and features in a local folder outside OneDrive. | User: "ok lets get started on ResNet-50 then", "V1"; [R50-001](artifacts/R50-001/report.md) |
| Storage result on ResNet-50 | **Holds** at level 80 for both heads: linear +0.73 pp [+0.46, +0.99] (narrowly), dense M8192 +0.54 [+0.42, +0.66]. Level 90: 1.20 and 1.33 pp. At 0.5 pp neither level-80 cost holds on average. The storage claim is now "on two frozen ResNets (18 and 50)". Conditional on the grids (both selected settings on a grid edge). | R50-001, pre-registered; [REVIEW-021](artifacts/REVIEW-021/report.md), cross-reviewed; status.md B8 |
| Wide dense head vs linear on ResNet-50 | +0.70 pp [+0.55, +0.84], detected; meaningful at 0.5 pp, below the 1.0 pp working tolerance. About 12× the parameters (6× on ResNet-18); the change from ResNet-18's +0.19 pp (not detected) is untested; not evidence for sparsity (k = M; sparse arm not run). The ResNet-18 head conclusion (sparse ≈ linear) is unchanged. | R50-001 S1; status.md B8 |
| ResNet-50 V2 weights | Optional extra, only if the core project finishes early (user, 2026-11-29). Not planned. | WORK_SUMMARY.md section 7 |
| ResNet-101 | Being prepared as R101-001 (same design) for a separate GPU server; not run or reviewed yet. | ledger R101-001 |
| Write-up | Draft revision 8 adds section 7.7 (R50-001). Team decisions unchanged. | COORD-010 |

## Update, 2026-11-30 (superseded only where "Update, 2026-11-30 (ResNet-50)" says so; then read "Update, 2026-11-28", "Update, 2026-11-27" and "Current state, 2026-11-26")

This section adds to the sections below and supersedes them only for the rows here.

| Item | Status | Provenance |
| --- | --- | --- |
| Accepted results | Still [COORD-004/status.md](artifacts/COORD-004/status.md), now at revision 6 (new B7 and E2d for FAIR-001). | COORD-009 (this update) |
| Linear head's weight decay; dense head's reconstruction weight | **Re-tuned on validation** (FAIR-001): linear lr 3e-4 with weight decay 1e-3 (+0.80 pp on ImageNetV2 over wd 1e-4); dense w 10 (+1.06 pp over w 1; best w may be above 10). The sparse head keeps w 3, k 512 (w 10 was +0.26 pp on validation, below the 0.30 pp switch bar). | [FAIR-001](artifacts/FAIR-001/report.md), pre-registered, user approved "Yes, run it" (2026-11-29); [REVIEW-018](artifacts/REVIEW-018/report.md), cross-reviewed |
| Sparse-dictionary head vs alternatives | **Supersedes the 2026-11-28 reading.** With comparable tuning, sparse M2048 − linear is **−0.20 pp** [−0.48, +0.08] (not detected; the CI excludes a sparse advantage at either tolerance), and sparse − dense −0.39 pp (detected, below tolerance; dense allowed w 10, sparse kept w 3; equal on validation at each w ≥ 1). The head conclusion is again "the sparse dictionary head is no better than a tuned linear head"; no detected accuracy benefit from top-k sparsity (M 2048; on validation equal to dense at each w ≥ 1). Holds for reconstruction weights up to 10. LOSSK-001's K1 and K2 measurements stay valid as measured. | FAIR-001; COORD-004/status.md B7 |
| Sparse M4096 head | Its +0.65 pp lead over the old linear setting does not hold against the re-tuned linear head: −0.15 pp [−0.41, +0.11] (post-hoc, exploratory; M4096's own weight never re-tuned). | [COORD-009/posthoc.md](artifacts/COORD-009/posthoc.md); status.md B3 |
| Write-up | Draft revision 7 adds section 7.6 (FAIR-001) and rewrites the sparse-dictionary conclusion. Team decisions unchanged. | COORD-009 |
| Still open | Replaces the 2026-11-28 additions: the fairness check is done. New: the best reconstruction weight for both dictionary heads (above 10 untested; sparse w 10 not tested on ImageNetV2); M4096 re-tuning; joint lr/w tuning. The final tolerance no longer changes the sparse-head reading. Other items as on 2026-11-27. | COORD-004/status.md D (revision 6) |

## Update, 2026-11-28 (superseded only where the 2026-11-30 update says so)

This section adds to the two below and supersedes them only for the rows here.

| Item | Status | Provenance |
| --- | --- | --- |
| Accepted results | Still [COORD-004/status.md](artifacts/COORD-004/status.md), now at revision 4 (new B6 and E2c for LOSSK-001). | COORD-007 (this update) |
| Sparse head's reconstruction weight and k | **Re-tuned at lr 1e-4** (validation only): w 3, k 512 adopted (+0.78 pp on validation; the best w may be above 3). On ImageNetV2 it is +0.58 pp above the w-1 head (detected, below 1.0 pp). | [LOSSK-001](artifacts/LOSSK-001/report.md), pre-registered, user approved "Yes, run it" (2026-11-27); [REVIEW-016](artifacts/REVIEW-016/report.md), cross-reviewed |
| Sparse-dictionary head vs alternatives | **Revised reading.** With w re-tuned, sparse M2048 − linear is **+0.60 pp** [+0.30, +0.89], 7/7 seeds, Holm-detected: below the 1.0 pp working tolerance, so "no better than linear within tolerance" stands at 1.0 pp; at 0.5 pp it would be meaningful, on the point estimate only. The sparse head had more tuning than linear (weight decay chosen at lr 1e-3) or dense (reconstruction weight never re-tuned), so the gap likely overstates the sparse dictionary's contribution. The 2026-11-26 row's +0.02 pp stays correct for the w-1 head. | LOSSK-001; COORD-004/status.md B6 |
| Write-up | Draft revision 5 adds section 7.5 (LOSSK-001). Team decisions unchanged. | COORD-007 |
| Still open | Adds to the 2026-11-27 list: a fairness check before any sparse-head claim (linear's weight decay at lr 3e-4; the dense head's reconstruction weight, e.g. w ∈ {1, 3, 10}; sparse w above 3); joint lr/w tuning. The final tolerance now also decides how LOSSK-001 reads. | COORD-004/status.md D (revision 4) |

## Update, 2026-11-27 (superseded only where the 2026-11-28 update says so)

This section adds to the 2026-11-26 "Current state" and supersedes it only for the rows below. Every other 2026-11-26 row stands.

| Item | Status | Provenance |
| --- | --- | --- |
| Accepted results | Still [COORD-004/status.md](artifacts/COORD-004/status.md), now at revision 2 (new B5 and E2b for WD-001). | COORD-005 (this update) |
| Reconstruction loss vs tuned weight decay | **Answered:** with cross-entropy only and tuned weight decay (coupled L2, wd 1e-3), the dense 2048-wide head is 0.29 pp below its reconstruction-loss version (detected, below tolerance; a post-hoc reading) and the sparse head 1.36 pp below (meaningful, within the pre-registered grid and 20-epoch budget; it may be under-trained). Neither beats linear (−0.35, −1.34 pp). The head conclusion of 2026-11-26 is unchanged. | [WD-001](artifacts/WD-001/report.md), pre-registered, user approved "ok lets do the weight decay" (2026-11-27); [REVIEW-013](artifacts/REVIEW-013/report.md), [REVIEW-014](artifacts/REVIEW-014/report.md), both cross-reviewed |
| Write-up | Draft accepted ([WRITE-001](artifacts/WRITE-001/report_draft.md), revised by WRITE-002; revision 3 adds WD-001 as section 7.4). The team decisions it marks (tolerance, names, references, the course `.tex`) are open. | WRITE-001, REVIEW-012, WRITE-002, COORD-005 |
| Still open | Replaces the 2026-11-26 list: final write-up and proposal wording (team decisions in the draft); final accuracy tolerance (1.0 pp is the working tolerance); the final write-up task SYNTH-001 (not started); optional: paired bootstrap over test images, fixed-k / dense-M4096 controls, a longer budget or intermediate lr for the sparse weight-decay head (post-hoc), AdamW or decay on all parameters, M other than 2048 (COORD-004 D), a storage-vs-accuracy plot (needs matplotlib; ask first); end-to-end fine-tuning is a team decision; citation check (LIT-002). The weight-decay question is no longer open. | COORD-004/status.md D (revision 2) |

## Current state, 2026-11-26 (superseded only where the 2026-11-27 update says so)

This section supersedes the 2026-11-25 "Current state" below wherever they conflict. Rows not listed here (entry point, data, environment, baseline, byte measurement, experiment plan, claim scope, initialization, repository) are unchanged from 2026-11-25.

| Item | Status | Provenance |
| --- | --- | --- |
| Accepted results | **See [COORD-004/status.md](artifacts/COORD-004/status.md)**, which replaces COORD-002/status.md as the authoritative list. It marks which lr-1e-3 results are superseded and carries all errata forward. | COORD-004 (this update); RETEST-001 accepted on re-review (ledger event 153) |
| Training settings for head comparisons | **Validation-chosen learning rates and a common 20-epoch budget:** dictionary heads Adam lr 1e-4, linear 3e-4 (weight decay 1e-4). For sparse M2048, 1e-4 at 20 epochs is a disclosed post-hoc departure from LR-002's adopted 3e-4 at 10 epochs (never worse on validation). Adam lr 1e-3, used from GRID-001 to MSWEEP-001, was poor for every Xavier-initialized head tested; GRID-001's inherited-fc heads were never lr-checked. | Validation-only LR-001 and LR-002 (user approved "Yes, run lr check" and "Yes, run it", 2026-11-26); confirmed on ImageNetV2 by RETEST-001 |
| Sparse-dictionary head vs alternatives | **Settled at the project's level of evidence:** at tuned rates, sparse M2048 − linear +0.02 pp (no detected difference); sparse − dense +0.09 pp (below 1 pp, not robust to multiplicity); M4096/k1024 is best by +0.6 pp (robust, below 1 pp; M, k and parameters confounded). The earlier "sparse beats linear by about 1 pp" and "sparsity adds about 0.4 pp" are superseded (lr-conditional). | [RETEST-001](artifacts/RETEST-001/report.md), pre-registered, user approved "Yes, run re-test" (2026-11-26); [REVIEW-010](artifacts/REVIEW-010/report.md) |
| Storage result (main finding) | Level 80 (q20; 50.3:1 vs raw pixels; 89.8% smaller than the stored files incl. metadata) costs a mean of 0.53–0.85 pp of ImageNetV2 top-1 at tuned rates (CIs reach 1.08–1.17 pp for the sparse heads); level 90 (q10; 86:1) costs 1.5–2.2 pp. | GRID-001 §4 (bytes); RETEST-001 (accuracy) |
| 98%-at-50:1 target | Not met in absolute terms (heads about 48.4–49.1% at level 80, 48.9–49.9% on uncompressed data, vs 57.28% for the original classifier). Relative to each head's own uncompressed accuracy, level 80 retains 98.3–98.9% at tuned rates. | COORD-004/status.md B2 |
| Test data | Unchanged, plus: all test CIs are conditional on the fixed 10,000 ImageNetV2 images (image-sampling error not quantified), and ImageNetV2 has been scored many times. | REVIEW-010 S-4 |
| Still open | Write-up (SYNTH-001); optional: paired bootstrap over test images, fixed-k / dense-M4096 controls, a weight-decay-tuned wide head, a storage-vs-accuracy plot (needs matplotlib; ask first); end-to-end fine-tuning is a team decision; citation check (LIT-002); final accuracy tolerance (1.0 pp is the working tolerance of the approved REASON-002 plan); final proposal wording. | COORD-004/status.md D |

## Previous state, 2026-11-25 (historical; superseded where the 2026-11-26 section differs)

This section supersedes the 2026-11-22 "Adopted implementation" and "Open choices" sections wherever they conflict.

| Item | Status | Provenance |
| --- | --- | --- |
| Entry point | `src/main.py` with `sparse_workflow.py`, `image_data.py`, `compress_jpeg.py` and `resnet18_sparse_ae.py`. Frozen ImageNet ResNet-18 → top-k sparse code (M atoms, k active) → a **new** fc on the code. Loss: CE + feature MSE + dependency + coherence. `best.pt` is chosen by validation top-1, then CE. | User expanded `src/` on 2026-11-23; audit in [ORIENT-002](artifacts/ORIENT-002/report.md), which supersedes parts of [ORIENT-001](artifacts/ORIENT-001/report.md) §4 |
| Training/validation data | ImageNet-1K **val** (50k images) as the pool: 45k train / 5k validation (`--holdout 0.10`); the seed sets the split | The agent downloaded the data on 2026-11-24 with the user's approval and Hugging Face login, into `Final Project/Datasets`, the location the user chose ([ENG-003](artifacts/ENG-003/report.md), accepted) |
| Test data | ImageNetV2 matched-frequency (10k images), **test only**; never used for tuning or checkpoint selection. **Caveat:** its results did inform which follow-up experiment was designed next (GRID-001 → GRID-002 → ABL-001 → SEED-001). Confirm effects under 1 pp with fresh seeds before final claims (COORD-002 "Unresolved"). | `src/README.md`; ENG-003; GRID-001 protocol |
| Environment | conda env `ai360` (Python 3.12, torch 2.11.0+cu128); one RTX 3080 Ti Laptop GPU is sufficient | User approved the install ([ENG-002](artifacts/ENG-002/report.md), accepted) |
| Conventional baseline | `src/baseline_head.py`: a linear head on the same frozen features | [ENG-005](artifacts/ENG-005/report.md), accepted |
| Byte measurement | `src/build_jpeg_dataset.py`: full-file bytes, headers counted, manifest per image | [ENG-001](artifacts/ENG-001/report.md), accepted; full pool measured in GRID-001 §4 |
| Experiment plan | Tune on validation only, then a grid of 8 levels × 3 heads × 3 seeds, an M sweep, and a 1.0 pp tolerance | User approved [REASON-002](artifacts/REASON-002/plan.md) on 2026-11-24 ("tune first", outputs in `Final Project/runs`, include the M sweep) |
| Claim scope | A **head** trained on compressed images over a frozen pretrained backbone. Not learning from compressed data alone. `--fc-init auto`/`original` also inherits the original ImageNet classifier and must be disclosed. | GRID-001 §1, GRID-002 §1 |
| Accepted results | See [COORD-002/status.md](artifacts/COORD-002/status.md). It includes an erratum for stale ledger summaries and corrected numbers in the done reports. | GRID-001, GRID-002 and ABL-001 were accepted in REVIEW-002. COORD-002 revision 2 was accepted on re-review. As of this edit, REVIEW-002 to REVIEW-005 are themselves under cross-review; check `harness.py status` for current states. |
| 98%-at-50:1 target | **Tested; not met in absolute terms.** Level 80 is 50.3:1 against raw pixels, but heads reach about 46–54% top-1 against the original classifier's 57%. Relative to each head's own uncompressed accuracy, retention is about 97.7–98.9%, within seed noise of 98%. | COORD-002 item 6 |
| Pretrained vs random initialization | **Decided for the current experiments:** the backbone is pretrained and frozen. The head is Xavier-initialized in GRID-002, ABL-001 and SEED-001, and initialized from the original classifier in GRID-001 (disclosed). End-to-end or from-scratch training is not done; it would be a separate decision for the user. | GRID-001 §1; GRID-002 §1 |
| Still open | Effect of sparsity (SEED-001 running); effect of M; a weight-decay-tuned wide head; final accuracy tolerance and proposal wording; the citation check (LIT-002) | — |
| Repository | Public GitHub repo created by the user, `Isurive/Compressed-Classification-AE-agent-training-`. Data, checkpoints and features are git-ignored; commits use the GitHub noreply email. | User, 2026-11-25 |

## Confirmed user direction

| Item | Status and provenance |
| --- | --- |
| Course project with three people, approximately one month | User requirement; see projectIdea.md |
| Neural-network component | User requirement |
| Interest in learned dictionaries and number of available atoms | User's chosen research direction |
| Smaller stored training datasets using heavily compressed images | Latest user clarification; preserve this emphasis |
| Incremental contribution acceptable | User explicitly permits similarity to existing work |
| Multi-agent coordination harness in Final Project | User request, 2026-11-05 |
| `src/compress_jpeg.py` and `src/resnet18_sparse_ae.py` are the project's adopted starting implementation | User decision, 2026-11-22: the user wrote both files and said "adopt it". Recorded by COORD-001. See "Adopted implementation" below. |

## Targets and recommendations, not finalized commitments

- *(Superseded 2026-11-25: tested, see "Current state".)* 98% accuracy above 50:1 compression is a user-proposed target whose feasibility is untested.
- JPEG is the current proposed codec. Multiple codecs are not necessary for the initial month-sized scope.
- A common original held-out test set is the recommended main evaluation for compressed-training replacement.
- Available atoms M and active atoms k should be controlled separately.
- Reusing an existing architecture and framework losses/optimizers is recommended and is accommodated by the course template.
- *(Superseded 2026-11-25 for the current experiments: see "Current state".)* Random initialization versus pretrained weights remains unresolved; the supported claim must match the choice. The adopted `src/resnet18_sparse_ae.py` uses a frozen ImageNet-pretrained ResNet-18, so results from it support a downstream/fine-tuning-data claim unless a from-scratch variant is added (2026-11-22).
- The exact originality claim remains provisional. Broad compressed-training/storage ideas already have prior work.

## Open choices

Dataset, native/standardized image resolution, available GPU and compute budget, compression-rate targets that can actually be encoded, dictionary implementation, loss/objective, M/k values, accuracy tolerance, seed count, and final proposal wording.

"Dictionary implementation" now has an adopted starting point (below); its M/k values, losses, and training dataset are still open.

Resolve through a small feasibility pilot after the design and resource needs are concrete. Continue independent literature and reasoning work while missing details remain open. Do not turn every routine implementation choice into an approval gate.

## Adopted implementation (user decision, 2026-11-22). Historical: see "Current state" above for what has since changed

The user authored and adopted `src/`. Code audit: [ORIENT-001](artifacts/ORIENT-001/report.md) section 4. That report was written before authorship was known; its "author unknown" note is superseded by this entry.

**What adoption settles**

- `src/compress_jpeg.py` is the starting JPEG encoder. It is Pillow-based, sets compression by quality factor, and handles one image per call.
- `src/resnet18_sparse_ae.py` is the starting neural dictionary component: a top-k sparse autoencoder with unit-norm atoms on frozen torchvision ResNet-18 pooled features. M (`n_atoms`) and k are set separately, and the frozen original `fc` classifies the reconstruction.
- Agents build on these files instead of proposing a replacement architecture from scratch. REPRO-001 should treat them as the primary route and survey alternatives only as fallbacks or baselines.

**What adoption does not settle (still open)**

- Training dataset and resolution. The script's ImageNet-1K default is a large download and needs a resource plan and the user's OK. A smaller dataset may be chosen.
- Claim scope. The backbone is pretrained and frozen, so the storage claim covers the data used to train the sparse head or fine-tune, unless a from-scratch variant is added.
- Conventional baseline, evaluation protocol, M/k grid, loss weights (cross-entropy is off by default), and checkpoint criterion (currently validation feature MSE).
- The dataset-level compression pipeline and byte manifest. The current tool encodes single images by quality factor.
- The docstring citation "Zheng et al., Diverse Dictionary Learning, arXiv 2604.17568" is unverified. Verify it before it enters the proposal or `references.bib`.

**Editing rule:** the user edits `src/` directly. Agents edit `src/` only under a claimed task whose `write_paths` cover the specific files. Keep a new script in a new file rather than restructuring the user's files without asking.

## Harness decisions

- Local Python standard-library CLI with a SQLite event/task ledger; no paid model API dependency.
- Current agent host handles actual LLM execution and parallel delegation. The CLI handles coordination and durable evidence.
- One ledger writer location on one computer, even though the directory is synced with OneDrive.
- The original proposal files, bibliography, and projectIdea.md are preserved during harness creation.
- Bootstrap literature and reasoning agents used exclusive task directories. Their claims, submissions, and independent coordinator acceptance are recorded in the ledger.

## Reviewed findings, not finalized design choices

- LIT-001 documents prior work on compressed training, ordinary model capacity, and disk storage. Those broad ideas alone are not a sufficient novelty claim. The explicit dictionary-capacity extension remains provisional, with a close sparse-coding paper unresolved.
- Whole-file bytes are essential to this project's storage claim: inspected studies sometimes use a quality-factor proxy or omit JPEG overhead. See the evidence and primary-source links in RESEARCH_STATUS.md.
- REASON-001 supplies a proposed four-condition pilot and controls for M/k, pretraining, clean targets, and comparable evaluation. Acceptance confirms the memo is a useful research handoff; it does not finalize its suggested architecture, dataset, or thresholds.

## Change log

- 2026-11-05: Initialized from the user conversation and current files. No dataset/model/hardware choice finalized; no training results exist.
- 2026-11-05: Literature and reasoning reports completed by separate agents and accepted by the coordinator after artifact/source inspection. Engineering feasibility and further cross-report review are next; final synthesis waits for those tasks.
- 2026-11-27 (COORD-005): added "Update, 2026-11-27" at the top, recording the accepted weight-decay check WD-001, the accepted write-up draft, COORD-004/status.md revision 2 and a new "Still open" list. The 2026-11-26 section is kept; its heading now says it is superseded only where the update says so. Accepted after REVIEW-015 (cross-reviewed).
- 2026-11-27 (COORD-006): wording only, for REVIEW-015 O-6: the 2026-11-27 "Still open" list adds SYNTH-001 (not started) and WD-001's open items (intermediate lr, AdamW or decay on all parameters, M other than 2048).
- 2026-11-28 (COORD-007): added "Update, 2026-11-28" at the top, recording the accepted loss-weight and k re-tune LOSSK-001 (w 3, k 512; +0.58 pp over w 1 and +0.60 pp over linear on ImageNetV2, below 1.0 pp), the revised reading of the sparse-head row with its unequal-tuning caveat, COORD-004/status.md revision 4, draft revision 5 and additions to "Still open". The 2026-11-27 heading now says it is superseded only where the new update says so. Revised once after REVIEW-017 (wording only): no change to this file's rows was needed beyond the review-state note in RESEARCH_STATUS.md.
- 2026-11-30 (COORD-009): added "Update, 2026-11-30" at the top, recording the accepted fairness check FAIR-001 (linear wd 1e-3, dense w 10; sparse − linear −0.20 pp, not detected; sparse − dense −0.39 pp), the superseded 2026-11-28 sparse-head reading, the post-hoc M4096 comparison, COORD-004/status.md revision 6, draft revision 7 and the new open items. The 2026-11-28 heading now says it is superseded only where the new update says so. Revised once after REVIEW-019 (wording only): the sparse-head row says "no detected accuracy benefit from top-k sparsity" instead of "does not improve accuracy".
- 2026-11-30 (COORD-010): added "Update, 2026-11-30 (ResNet-50)" at the top, recording roadmap step 4 for ResNet-50 (the user's decisions D0–D4, V1 over V2), the accepted R50-001 result (storage holds at level 80 for both heads, the linear one narrowly; dense − linear +0.70 pp with the capacity caveat), V2 as an optional extra, R101-001 in preparation, COORD-004/status.md revision 7 and draft revision 8. The earlier 2026-11-30 heading now says it is superseded only where the new update says so.
- 2026-11-30 (COORD-011): wording only, for REVIEW-023 O-5 and O-6: the ResNet-50 dense-vs-linear row says the change from ResNet-18 is untested; the V1 row describes the choice as the plan's recommendation, chosen by the user.
- 2026-11-26 (COORD-004): added "Current state, 2026-11-26" at the top and renamed the 2026-11-25 section "Previous state" (kept as history).
  - **Recorded:** the tuned learning rates and common 20-epoch budget (LR-001, LR-002), the confirmatory RETEST-001 head comparisons and compression costs, and the new authoritative status page COORD-004/status.md.
  - **Marked superseded:** the lr-1e-3 head comparisons (sparse > linear about 1 pp; sparsity about 0.4 pp), the 2026-11-25 "Accepted results" pointer to COORD-002/status.md, and the "Still open" list.
  - **Revised after review (REVIEW-011):** the tolerance is listed as still open; lr wording limited to the Xavier-initialized heads tested, with sparse M2048's post-hoc lr disclosed; absolute accuracy at level 80 given.
- 2026-11-25 (COORD-003): added "Current state" at the top.
  - **Recorded:** the expanded `src/` entry point, the datasets, the environment, the baseline, the approved plan, the claim scope (including the inherited classifier), the repository, and a pointer to the accepted results.
  - **Marked superseded:** the 2026-11-22 notes on the dataset, torch, the CE default, the checkpoint criterion, and the single-image encoder.
  - **Revised after review (REVIEW-003 reviewer):**
    - The old 98%-target and initialization lines are marked superseded.
    - The test-reuse caveat is added.
    - ENG-003 is attributed correctly: an agent download, approved by the user.
    - The review states are flagged.
- 2026-11-22: User wrote `src/compress_jpeg.py` and `src/resnet18_sparse_ae.py` and adopted them as the starting implementation (COORD-001). Observed local hardware: one RTX 3080 Ti Laptop GPU with 16 GB; torch is not installed (ORIENT-001 section 3; one member's machine only). Dataset, baseline, and claim scope remain open. Follow-ups queued: ENG-001 (dataset JPEG pipeline and byte manifest) and LIT-002 (verify the arXiv 2604.17568 citation).

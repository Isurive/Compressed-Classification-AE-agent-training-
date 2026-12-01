# DRAFT: Backbone comparison: ResNet-18, ResNet-34 and ResNet-50 (frozen, torchvision V1)

> **Draft for the team.** Written by `claude-orient-20261122-a` (task WRITE-003, 2026-11-30), at the user's request: "start formulating the report for the backbone of 18, 34, 50? And how their performance are vs their cost in computation power/resource needed? and their accuracy?".
> - **Status:**
>   - The ResNet-18 and ResNet-50 results are accepted after independent review (FAIR-001, R50-001).
>   - The ResNet-34 result (R34-001) is accepted after independent review (REVIEW-026, which recomputed its results independently).
>   - The compute benchmark (BENCH-001) is accepted after three wording fixes (REVIEW-026 B1–B3, re-checked); no number changed.
> - **Sources:** [FAIR-001](../FAIR-001/report.md), [R34-001](../R34-001/report.md), [R50-001](../R50-001/report.md), [BENCH-001](../BENCH-001/report.md) and [GRID-001](../GRID-001/report.md) (storage).
>   - Where a ResNet-18 number was recomputed here on the same footing as ResNet-34 and ResNet-50 (cost CIs and readings for FAIR-001's heads), it is marked *recomputed*.
>   - The ResNet-18 readings use the R50-001 reading rules after the fact (*post hoc*); FAIR-001 itself pre-declared a different test.
> - pp = percentage points. ImageNetV2 = the 10,000-image test set, never used for tuning.

## 1. Setup in one paragraph

For each backbone:
- The pretrained network is **frozen**. Its pooled features are computed once per JPEG level, for the 50k ImageNet-val pool and the ImageNetV2 test set.
- Two heads are trained on 45k images compressed to one level:
  - a **linear** head;
  - a **dense dictionary head**, 4× wider than the features, with a reconstruction loss.
- Each head's settings were chosen on a 5k validation split (seeds 42–44), then locked. The test runs used 7 seeds (45–51) × 3 levels: **source** (the original files), **L080** (JPEG quality 20, 50:1 against raw pixels, 89.8% smaller than the original files) and **L090** (quality 10, 86:1).
- Accuracy is ImageNetV2 top-1 on the original test images.

The storage figures belong to the training images, not the backbone: 45k images at L080 take **0.616 GB instead of 6.04 GB**, whichever backbone is used (seed-42 training split; seeds 43–44 are within 0.1%; the seed 45–51 splits were not byte-measured).

## 2. Accuracy

Mean ImageNetV2 top-1 (%), 7 seeds, head trained on the given level:

| Backbone | Head (locked setting) | Source | L080 | L090 | Untouched original classifier, source images |
| --- | --- | --- | --- | --- | --- |
| ResNet-18 | linear (lr 3e-4, wd 1e-3) | 49.71 | 49.22 | 48.26 | 57.28 |
| ResNet-18 | dense M2048 (lr 1e-4, w 10) | 50.14 | 49.38 | 48.24 | |
| ResNet-34 | linear (lr 3e-4, wd 1e-3) | 54.64 | 54.00 | 53.22 | 60.96 |
| ResNet-34 | dense M2048 (lr 1e-4, w 10) | 55.24 | 54.47 | 53.77 | |
| ResNet-50 | linear (lr 1e-4, wd 1e-3) | 58.85 | 58.12 | 57.65 | 63.14 |
| ResNet-50 | dense M8192 (lr 3e-5, w 30) | 59.53 | 58.99 | 58.20 | |

- **Gains from a bigger backbone** (exploratory, same seeds, levels and splits):
  - ResNet-18 → 34: about **+5 pp**.
  - ResNet-34 → 50: **+4.1 to +4.5 pp**, at every level, for both heads.
- **Heads against the original classifier:** the heads, trained on 45 images per class, stay 3.6–7.6 pp below each backbone's original classifier, which was trained on 1.28 M images. The gap is 7.6 / 6.3 / 4.3 pp for linear at source on ResNet-18 / 34 / 50.
- **Accuracy on 50:1 training data:** a ResNet-50 head trained on L080 images (58.1–59.0%) beats a ResNet-18 head of the same type trained on the original files (49.7–50.1%) by 8.4–8.9 pp.

## 3. Storage cost of compressed training data (the project's main question)

Cost = accuracy trained on source − accuracy trained on the level (pp, mean [95% CI], paired by seed, n = 7):

| Backbone | Head | Level-80 cost | Reading at 1.0 pp | Level-90 cost |
| --- | --- | --- | --- | --- |
| ResNet-18 | linear | 0.48 [0.20, 0.77] *recomputed* | holds (*post hoc*) | 1.45 [1.17, 1.73] |
| ResNet-18 | dense M2048 | 0.76 [0.49, 1.03] *recomputed* | holds on average, not shown (*post hoc*) | 1.90 [1.65, 2.16] |
| ResNet-34 | linear | 0.64 [0.40, 0.87] | **holds** | 1.42 [1.28, 1.56] |
| ResNet-34 | dense M2048 | 0.78 [0.50, 1.05] | holds on average, not shown | 1.47 [1.19, 1.75] |
| ResNet-50 | linear | 0.73 [0.46, 0.99] | **holds** (narrowly) | 1.20 [0.96, 1.44] |
| ResNet-50 | dense M8192 | 0.54 [0.42, 0.66] | **holds** | 1.33 [1.19, 1.46] |

- **Level 80 costs 0.5–0.8 pp on average for every head on every backbone.**
  - The whole 95% CI is under 1 pp for the linear head on all three backbones (ResNet-18 *post hoc*), and for the dense head on ResNet-50.
  - The ResNet-18 and ResNet-34 dense heads' CIs reach 1.03–1.05 pp, so "under 1 pp" holds on average there but is not shown.
  - Headline readings (the weaker head): ResNet-18 *post hoc* and ResNet-34 "holds on average, not shown"; ResNet-50 "holds".
- **The cost does not change detectably with the backbone at level 80.** Every pairwise cost difference has a CI including 0 (R34-001 and R50-001 exploratory tables; not an equivalence result).
- **Level 90 costs more than 1 pp on average** (1.2–1.9 pp). It is somewhat lower on ResNet-50 than on ResNet-18 for both heads: linear −0.25 [−0.47, −0.03], dense −0.58 [−0.82, −0.33] (exploratory, unadjusted CIs; R50-001). Only the dense difference survives a Holm correction over the four ResNet-50 vs ResNet-18 cost differences (Holm p 0.0045, linear 0.10; REVIEW-021), and it also includes the width change. No ResNet-34 difference at L090 is detected.
- **Relative retention at L080** is 98.5–99.1% of each head's source accuracy on every backbone.

## 4. Does the dictionary-style head help? (dense − linear, pooled over levels)

| Backbone | Dense − linear | Detected | Dense head's parameters relative to linear's |
| --- | --- | --- | --- |
| ResNet-18 | +0.19 [−0.14, +0.52] *recomputed* | no | about 6× (3.10 M vs 0.51 M) |
| ResNet-34 | +0.54 [+0.30, +0.78] | yes; meaningful at 0.5 pp, below 1.0 pp | about 6× (3.10 M vs 0.51 M) |
| ResNet-50 | +0.70 [+0.55, +0.84] | yes; meaningful at 0.5 pp, below 1.0 pp | about 12× (24.98 M vs 2.05 M) |

- **Pattern:** the wider head's lead is larger on the larger backbones (+0.19 / +0.54 / +0.70; descriptive; differences between backbones not tested), and stays under the 1 pp working tolerance.
- **Not tested:** whether the lead differs between backbones. The ResNet-18 heads also came from a different tuning grid.
- **Capacity:** the dense head always has many more parameters, so this may be capacity rather than the dictionary design.
- **Not about sparsity:** these heads keep every unit active (k = M). The sparse SAE head was run only on ResNet-18 (section 5). The planned ResNet-50 V2 run (REASON-004) tests sparse vs dense vs linear directly.

## 5. Feature-side sparse SAE: ResNet-18 results, and the open input-side question

### 5.1 What "feature-side" means here

Every SAE in this project sits on the **feature side**. The user's sparse autoencoder head (`src/resnet18_sparse_ae.py`, used through `src/sparse_workflow.py`) takes the frozen backbone's pooled 512-d feature of a compressed training image. It then:
1. subtracts a learned centre;
2. encodes the result into M atoms;
3. keeps the k largest activations (then ReLU);
4. classifies from that sparse code.

Training uses cross-entropy plus a weighted reconstruction loss: a training-only decoder rebuilds the same compressed image's feature, weighted by w. The SAE never sees pixels. (The user's script also has a `finetune_layer4` option, a trainable layer4 on frozen layer3 activations, with the SAE still on the pooled feature; no harness run used it.) **No input-side SAE was implemented or run**: none on the image, and none on early-layer activations before the backbone's final stage. So there are no input-side scores in this report or anywhere else in the project.

### 5.2 Feature-side sparse SAE results (ResNet-18 only; all accepted after independent review)

ImageNetV2-source top-1, seeds 45–51, pooled over source / L080 / L090 as the per-seed mean of the per-level differences (pp, mean [95% CI]):

| Comparison | Settings | Difference | Verdict | Source |
| --- | --- | --- | --- | --- |
| sparse M2048 (k 512) − linear | w 1; linear wd 1e-4 | +0.02 [−0.25, +0.29] | no detected difference | RETEST-001 |
| sparse M2048 − dense M2048 (k = M) | w 1 for both | +0.09 [+0.002, +0.17] | not robust after Holm | RETEST-001 |
| sparse M4096 (k 1024) − sparse M2048 | w 1 | +0.63 [+0.47, +0.80] | detected, below 1 pp (M, k and parameters double together) | RETEST-001 |
| sparse M2048, w 3 − same head, w 1 | re-tuned reconstruction weight | +0.58 [+0.35, +0.82] | detected, below 1 pp | LOSSK-001 |
| sparse M2048, w 3 − linear, wd 1e-4 | sparse head tuned more than linear | +0.60 [+0.30, +0.89] | detected, below 1 pp; **superseded** by the next row | LOSSK-001 |
| **sparse M2048, w 3 − linear, wd 1e-3** | **comparable tuning** | **−0.20 [−0.48, +0.08]** | **no detected difference** | FAIR-001 (F1) |
| sparse M2048, w 3 − dense M2048, w 10 | dense allowed a larger w | −0.39 [−0.48, −0.30] | detected, below 0.5 pp | FAIR-001 (F2) |
| sparse M2048 with weight decay instead of the reconstruction loss − with the loss (w 1; RETEST-001 head) | cross-entropy only, tuned weight decay | −1.36 [−1.52, −1.20] | meaningful (the weight-decay head may be under-trained, see below) | WD-001 (W2) |
| sparse M4096 (w 1, never re-tuned) − linear, wd 1e-3 | post hoc | −0.15 [−0.41, +0.11] | no detected difference (exploratory) | COORD-009 |

Storage cost of the sparse heads (source − level, pp):

| Head | L080 | L090 | Source |
| --- | --- | --- | --- |
| sparse M2048, w 1 | 0.85 [0.52, 1.17] | 2.19 [1.91, 2.46] | RETEST-001 |
| sparse M4096, w 1 | 0.79 [0.50, 1.08] | 2.18 [1.81, 2.54] | RETEST-001 |
| sparse M2048, w 3 | 0.66 [0.42, 0.91] | 1.88 [1.58, 2.18] | LOSSK-001 |
| for comparison: linear, wd 1e-3 / dense M2048, w 10 | 0.48 [0.20, 0.77] / 0.76 [0.49, 1.03] | 1.45 [1.17, 1.73] / 1.90 [1.65, 2.16] | FAIR-001 (*recomputed* CIs) |

**What this shows (ResNet-18, feature side):**
- **No accuracy benefit from the sparse SAE once the baseline is tuned as carefully.**
  - With comparable tuning, the sparse head is −0.20 pp against linear (not detected; the CI excludes an advantage of 0.08 pp or more).
  - Earlier apparent leads (about +1 pp at the old learning rate, and +0.60 pp after re-tuning only the sparse head) came from unequal tuning.
- **No detected accuracy benefit from top-k sparsity** over a dense head of the same width and loss (M 2048). On ImageNetV2 at w 1, sparse − dense is +0.09 pp [+0.002, +0.17], not robust after Holm (RETEST-001). On validation the two match within 0.06 pp at w 1, 3 and 10 (61.69% vs 61.67% at w 10; FAIR-001, descriptive, selection cells).
- **What does help a wide head is the reconstruction loss and its weight.** Removing it costs the sparse head 1.36 pp against the w-1 head, within WD-001's grid and 20-epoch budget (the weight-decay head was selected at the lowest lr with the budget binding, 16/21 runs at epoch ≥ 19, so it may be under-trained); raising w from 1 to 3 adds 0.58 pp.
- **The SAE does not make compressed training data cheaper.** Its level-80 and level-90 costs are as large as linear's or larger. At L090, sparse w 3 − linear is −0.43 pp [−0.78, −0.07] per level (exploratory).
- **Conditional on** reconstruction weights up to 10, M = 2048 (k = 512) and M = 4096 (k = 1024), 20 epochs, one frozen ResNet-18.
- **No sparse head was run on ResNet-34 or ResNet-50.** On ResNet-50 the user chose to leave the sparse arm out, and ResNet-34 copied that design. The planned ResNet-50 V2 run adds it.

### 5.3 Why the input-side vs feature-side comparison is still open

Nothing in this project measures an input-side SAE, so **no claim either way is possible**. The comparison is not a one-line change of where the SAE sits. *Inference*, on what a fair test would need:

1. **It needs a new pipeline and much more compute.**
   - If the SAE is trained through the classifier (the cleaning and early-layer variants), its output changes as it trains, so features can no longer be extracted once and cached: every training epoch needs a full backbone pass over 45k images. Even a separately trained codec SAE needs a pixel-level pass per epoch for its own training, which here is limited by CPU decoding.
   - In this pipeline one pass over the 50k pool takes about 2 minutes, limited by CPU decoding (BENCH-001: 118 s on ResNet-18).
   - So 20 epochs would take roughly 40 minutes per run, against about 45 seconds per run for the cached feature-side heads: tens of times more per run (estimate).
2. **"Input-side" must first be defined, because each variant answers a different question:**
   - an SAE used as a **learned image codec** in place of JPEG: storage = the code's bytes, which needs entropy coding and byte accounting comparable to complete JPEG files;
   - an SAE that **cleans JPEG images** before the backbone: storage unchanged; the question becomes robustness to JPEG artifacts;
   - an SAE on **early-layer activations**: part of the backbone becomes trainable, so it is no longer a frozen-backbone claim.
3. **A fair comparison needs the project's usual controls:**
   - the same splits, seeds and test set;
   - equal tuning budgets for both sides and for a linear baseline (the FAIR-001 lesson);
   - a pre-registered decision rule.
4. **The literature is only partly covered.** LIT-001, a bounded first pass, inspected one close prior work that trains CNNs on JPEG- and learned-codec-compressed images and tests on originals (Maudgalya 2021, §3.2–3.3; its rate excludes JPEG headers and tables). It also listed Wei et al. (convolutional sparse coding under lossy compression) as an unresolved overlap, seen only as a third-party abstract. A dedicated search on learned codecs and image-side sparse coding is needed before the codec variant is designed.

So the honest summary is: **on ResNet-18 the feature-side sparse SAE does not beat a comparably tuned linear head and does not reduce the storage cost. Whether an input-side SAE would behave differently is untested.**

## 6. Compute and resource cost

From BENCH-001 (RTX 3080 Ti Laptop GPU, batch 128, fp32 tensors with PyTorch's default TF32 convolutions, one run) and the three experiments:

| | ResNet-18 | ResNet-34 | ResNet-50 |
| --- | --- | --- | --- |
| Backbone parameters (without fc) | 11.2 M | 21.3 M | 23.5 M |
| GFLOPs per image (published) | 1.81 | 3.66 | 4.09 |
| Weight file | 44.7 MB | 83.3 MB | 97.8 MB |
| GPU forward throughput (measured) | 2,656 img/s | 1,510 img/s | 843 img/s |
| Peak GPU memory, batch 128 forward | 0.9 GB | 0.9 GB | 1.4 GB |
| Feature width; cached features per level (50k pool) | 512; 98 MiB | 512; 98 MiB | 2048; 391 MiB |
| End-to-end feature extraction, 50k pool, source (measured; CPU-bound) | 118 s | 140 s | 152 s |
| Median head-training run, linear / dense (20 epochs, cached features) | 19.5 / 46.9 s | 25.2 / 48.2 s | 27.4 / 138.8 s |
| Whole experiment: 152 training runs; with feature extraction | 1.4 h; 1.6 h (estimate) | 1.5 h; 1.7 h (measured) | 3.5 h; 3.6 h (measured) |

- **The backbone's own cost grows fast.** Its forward pass is 1.8× slower for ResNet-34 and 3.2× slower for ResNet-50 than for ResNet-18.
- **In this pipeline that matters little:**
  - **Features are computed once and cached.** Extraction is limited by CPU JPEG decoding and resizing, so at source it grows only about 1.3× from ResNet-18 to ResNet-50.
  - **Head training depends on the feature width and head size**, not on depth. ResNet-18 and ResNet-34 cost the same. ResNet-50's 4× wider features make its dense head about 3× slower per run, and the feature cache 4× larger (391 MiB per level, about 2/3 the size of the 0.62 GB level-80 training set; a derived training-time cache, not part of the stored dataset).
- **Accuracy per unit of compute** (descriptive, linear head at L080):
  - ResNet-18 → 34: +4.8 pp for 1.8× the GPU time.
  - ResNet-34 → 50: +4.1 pp for another 1.8×.
  - That is about 5–6 pp per doubling of backbone compute, slightly diminishing.
- For a deployed classifier that runs the backbone on every image, the forward cost (row 4) is what matters. For training heads on stored data, the one-off extraction and the head width matter more.

## 7. Conclusions (draft)

1. **The storage result holds on average on all three backbones.** Training the head on JPEG quality-20 copies (50:1, about 90% smaller files) costs about 0.5–0.8 pp of ImageNetV2 accuracy on average. The whole CI is below 1 pp for the linear head on each backbone (ResNet-18 *post hoc*) and for the dense head on ResNet-50. Pre-declared headlines (weaker head): ResNet-50 holds; ResNet-34 holds on average, not shown; ResNet-18 holds on average, not shown (*post hoc*).

   The cost shows no detected trend with backbone size. Quality 10 (86:1) costs 1.2–1.9 pp.
2. **A bigger backbone helps far more than any head choice.** ResNet-18 → 34 → 50 adds about 5 and then 4 pp, while the best head choice adds at most 0.7 pp. A ResNet-50 head trained on 50:1 data beats a ResNet-18 head trained on the original files by 8.4–8.9 pp.
3. **Cost:** the stronger backbones need 1.8–3.2× more GPU time per image. Because features are cached once, though, the whole experiment costs only about 1.1–2.3× more (1.6 / 1.7 / 3.6 h including extraction), driven mainly by the wider head on ResNet-50.
4. **SAE (feature side, ResNet-18 only):** with comparable tuning the sparse SAE head is no better than linear (−0.20 pp, not detected), top-k sparsity gives no detected accuracy benefit over a dense head of the same width (M 2048), and it does not lower the storage cost. No input-side SAE was run, so input-side vs feature-side remains open (section 5.3).
5. **Not shown:** whether the trend continues beyond ResNet-50 (ResNet-101 is being prepared on a separate GPU server), other architectures, other pretrained weights (the ResNet-50 V2 run is planned), or learning from compressed data alone (frozen backbones only).

## 8. Open items before this goes into the write-up

- R34-001 and BENCH-001 are accepted (REVIEW-026). REVIEW-026 itself still needs a cross-review, and this draft needs its own review.
- Decide whether the comparison becomes a new section of the draft write-up (`WRITE-001/report_draft.md`) or replaces section 7.7 there.
- Input-side SAE: untested. Decide whether to define and pre-register it (section 5.3) or state it as a limitation.
- A storage-vs-accuracy figure would help (needs matplotlib, not installed; ask first).

## Revision log

- **Revision 1 (2026-12-01), after [REVIEW-029](../REVIEW-029/report.md) (verdict revise, wording only; no number changed):**
  - **B1:** section 5.3 item 4 now matches LIT-001 (Maudgalya 2021 inspected; Wei et al. unresolved).
  - **B2:** section 3's level-90 bullet gives both unadjusted CIs (somewhat lower on ResNet-50 for both heads). It also keeps REVIEW-021 O-5's finding that only the dense difference survives Holm.
  - **B3:** section 7 item 1 and section 3 say "holds on average", give each backbone's pre-declared headline, and label ResNet-18 *post hoc*.
  - **B4:** "no detected accuracy benefit from top-k sparsity" with the RETEST-001 +0.09 and the descriptive validation match.
  - **Optional points applied:** O-1 to O-9 (O-8 through B2).

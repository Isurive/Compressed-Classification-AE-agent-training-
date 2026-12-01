> **Transcription note (coordinator `claude-orient-20261122-a`, 2026-12-01):** the reviewer's tool environment did not allow it to write this file, so it returned the text and the coordinator saved it verbatim below, as for earlier reviews. The reviewer wrote the check files in this folder itself and is asked to verify this copy before submitting.

# REVIEW-029: independent review of WRITE-003 (backbone report draft); cross-review of REVIEW-026

Reviewer: `reviewer-20261201-n`. Date: 2026-12-01.
- Everything outside this folder was only read. All checks ran on the CPU; no training, no GPU.
- **Files reviewed:** `WRITE-003/backbone_report.md` (sha256 ec681c93…, equal to the ledger), `REVIEW-026/report.md` (b43de0e3…, equal to the ledger) and `REVIEW-026/rereview_bench.md`.
- **Check files:** `recompute.py` and its output `recompute_out.txt`. The script checks t(0.975, 6) = 2.446912 by its own incomplete-beta bisection.

## Verdicts

| Task | Verdict |
| --- | --- |
| WRITE-003 | **revise** (four blocking items, all wording; no number is wrong) |
| REVIEW-026 | **accept** |

## 1. WRITE-003: numbers

All of these were recomputed from `runs/{FAIR-001,R34-001,R50-001}/results.csv` (ImageNetV2-source rows, seeds 45–51, n = 7, paired by seed). Everything matches the draft to the printed precision.

| Item | Draft | Recomputed |
| --- | --- | --- |
| Means, 6 heads × 3 levels (§2) | e.g. R18 linear 49.71 / 49.22 / 48.26 | all 18 equal |
| R18 linear cost L080 / L090 (*recomputed*) | 0.48 [0.20, 0.77] / 1.45 [1.17, 1.73] | +0.484 [+0.199, +0.770] / +1.449 [+1.170, +1.727] |
| R18 dense cost L080 / L090 (*recomputed*) | 0.76 [0.49, 1.03] / 1.90 [1.65, 2.16] | +0.760 [+0.490, +1.030] / +1.901 [+1.646, +2.157] |
| R18 post hoc readings at 1.0 pp | linear holds; dense holds on average, not shown | same (upper ends 0.770 / 1.030) |
| R34 and R50 costs and readings | as in R34-001 / R50-001 | equal (e.g. R50 linear L080 +0.727 [+0.465, +0.989]) |
| Dense − linear, pooled, R18 / R34 / R50 | +0.19 [−0.14, +0.52] / +0.54 [+0.30, +0.78] / +0.70 [+0.55, +0.84] | +0.189 [−0.139, +0.516] (4/7) / +0.537 [+0.298, +0.776] / +0.699 [+0.554, +0.843] |
| 12 cost differences between backbones | "every L080 CI includes 0" | true for all 6 L080 pairs |
| Backbone gains | R18→34 about +5; R34→50 +4.1 to +4.5 | +4.78 to +5.53; +4.12 to +4.52 |
| Gap to the untouched classifier (linear, source) | 7.6 / 6.3 / 4.3 | 7.57 / 6.32 / 4.29 (57.28 from GRID-001; 60.96 / 63.14 from reference.json) |
| R50 trained at L080 − R18 trained at source | 8.4–8.9 | linear 8.42, dense 8.85 (same head type) |
| Retention at L080 | 98.5–99.1% | 98.48–99.09% |
| Head parameters | 3.10 M vs 0.51 M; 24.98 M vs 2.05 M | 3,100,136 / 513,000; 24,980,456 / 2,049,000 |

- **Where the R18 recomputations already exist:**
  - The FAIR-001 cost CIs are already in FAIR-001 `analysis.md` (exploratory table).
  - R18 dense − linear is in COORD-009 `posthoc.md` and in R50-001 §1.
  - So the *recomputed* label is correct, and these values are also in accepted artifacts.
- **§1 storage (GRID-001 `analysis.md`, seed-42 train45k):** 615,578,103 B against 6,040,232,194 B is an 89.8% saving, 50.3:1, and 86:1 at L090.
- **§5.2 sparse rows:** every row traces, and all source tasks are `done`.
  - RETEST-001: A1, A2 (ci_low in analysis.json = +0.002 pp), A3, and B1/B2/B5/B6.
  - LOSSK-001: K1, K2 and the costs.
  - FAIR-001: F1, F2, the validation table (61.69 / 61.67 at w 10) and the per-level L090 −0.43 [−0.78, −0.07].
  - WD-001: W2 −1.36 [−1.52, −1.20].
  - COORD-009: −0.15 [−0.41, +0.11].
- **§6 and §5.3 compute (BENCH-001 revision 1, accepted):**
  - Throughput ratios: 1.759 (R18→34), 1.791 (R34→50), 3.150 (R18→50).
  - "5–6 pp per doubling": the two steps give 5.87 and 4.90.
  - `done.json` medians: FAIR-001 linear 19.5 s (93 runs) and dense 46.9 s (45 runs); R34 25.2 / 48.2 s; R50 27.4 / 138.8 s.
  - Sums of the 152 runs: R34 1.54 h, R50 3.46 h; the R18 estimate is 1.38 h.
  - Extraction (bench.json): 659 / 628 / 656 s. That gives 1.6 / 1.7 / 3.6 h, and §7's "1.1–2.3×" (1.09 and 2.32) is correct.
  - Cache sizes: 97.7 / 390.6 MiB, i.e. 0.166× and 0.665× of the L080 set.
  - §5.3: 20 × 118 s = 39 min (35 min for the 45k share), about 45× the 46.9 s dense median. Both are fair, labeled estimates.

## 2. WRITE-003: input-side claim (verified correct)

**Code read:**
- `src/resnet18_sparse_ae.py`:
  - `SparseDictionaryAE` takes a `feature_dim` vector.
  - `ResNet18SparseAE` feeds it the pooled 512-d output, `avgpool(layer4(...))`.
  - `layer1`–`layer3` appear only in the frozen `_reference_features` forward pass.
- `src/sparse_workflow.py`: `training_pass` encodes cached or computed backbone features and reconstructs that same feature.
- No module takes images or `layer1`–`layer3` activations as SAE input.

**Nuance (O-5):**
- `ResNet18SparseAE` has a `finetune_layer4` option: a trainable copy of layer4 on frozen layer3 activations, with the SAE still on the pooled output.
- It is reachable only through the user's standalone script or `main.py train --init-sae`, and no harness task used it:
  - `run_r50.py` and `run_backbone.py` refuse `init_sae`;
  - FAIR-001, LOSSK-001, RETEST-001 and WD-001 used cached frozen features.

**Searches:**
- Case-insensitive search of `src/` and `ai_harness/` (`*.py`, `*.md`, `*.json`, `*.txt`) for: input-side, pixel space, early-layer, learned codec, convolutional autoencoder, ConvTranspose, register_forward_hook, layer1|2|3, and finetune_layer4|init_sae|tuned_layer4.
- No input-side code or results were found. Only WRITE-003, REVIEW-029's task.json and LIT-001 mention the topic (see B1).

## 3. WRITE-003: blocking points

**B1. §5.3 item 4 contradicts LIT-001.**
- **Problem:** the draft says "learned image codecs, the natural baseline for the codec variant, were outside LIT-001's audit."
- **What LIT-001 (done) says:**
  - It inspected the full text of Maudgalya 2021, §3.2–3.3. That work trains CNNs on JPEG- **and learned-codec**-compressed images and tests on originals.
  - It lists Wei et al. (convolutional sparse coding under lossy compression) as an **unresolved high-priority overlap**, seen only as a third-party abstract.
  - The WRITE-001 draft cites both (§3, lines 43–45).
- **Fix:** replace item 4 with:

  > "4. **The literature is only partly covered.** LIT-001, a bounded first pass, inspected one close prior work that trains CNNs on JPEG- and learned-codec-compressed images and tests on originals (Maudgalya 2021, §3.2–3.3; its rate excludes JPEG headers and tables). It also listed Wei et al. (convolutional sparse coding under lossy compression) as an unresolved overlap, seen only as a third-party abstract. A dedicated search on learned codecs and image-side sparse coding is needed before the codec variant is designed."

**B2. §3, fourth bullet, contradicts R50-001 on level 90.**
- **Problem:** the draft says "The ResNet-50 vs ResNet-18 difference at L090 is clear only for the dense head, whose width also changed."
- **What R50-001 shows (§6 and `analysis.md`), cost(R50) − cost(R18) at L090:**
  - linear −0.25 [−0.47, −0.03], 0/7 seeds;
  - dense −0.58 [−0.82, −0.33].
  - Both CIs exclude 0, and R50-001 reads them as somewhat smaller on ResNet-50 "for both heads".
  - Recomputed: −0.250 [−0.473, −0.027] and −0.576 [−0.817, −0.334].
- **Fix:**

  > "**Level 90 costs more than 1 pp on average** (1.2–1.9 pp). It is somewhat lower on ResNet-50 than on ResNet-18 for both heads: linear −0.25 [−0.47, −0.03], dense −0.58 [−0.82, −0.33] (exploratory, R50-001; the dense difference also includes the width change). No ResNet-34 difference at L090 is detected."

**B3. §7 item 1 (and a §3 sub-bullet) overstate the headline and drop the ResNet-18 post hoc label.**
- **Problem 1:** "**The storage result holds on all three backbones**" contradicts the pre-declared headline rule (the weaker head decides):
  - R34-001 reads "holds on average, not shown";
  - ResNet-18, read post hoc, is also "holds on average, not shown";
  - §3 of the draft itself states these correctly.
- **Problem 2:** "the whole CI below 1 pp" for the linear head "on each backbone" (§7.1, and §3's "for the linear head on all three backbones") includes ResNet-18 without the *post hoc* label that the draft's own header requires.
- **Fix, §7 item 1:**

  > "**The storage result holds on average on all three backbones.** Training the head on JPEG quality-20 copies (50:1, about 90% smaller files) costs about 0.5–0.8 pp of ImageNetV2 accuracy on average. The whole CI is below 1 pp for the linear head on each backbone (ResNet-18 *post hoc*) and for the dense head on ResNet-50. Pre-declared headlines (weaker head): ResNet-50 holds; ResNet-34 holds on average, not shown; ResNet-18 holds on average, not shown (*post hoc*)."

- **Fix, §3 first sub-bullet:** append "(ResNet-18 *post hoc*)".

**B4. §5.2 "What this shows" (second bullet) and §7 item 4 overstate "sparsity adds nothing".**
- **Problem:** the draft says "Sparsity itself adds nothing detectable over a dense head … On validation, the two are **equal** at every reconstruction weight from 1 to 10."
- **Why this is wrong in the project's terms:**
  - RETEST-001 A2 is +0.09 [+0.002, +0.17], which counts as detected by the project's definition (unadjusted p 0.047), though not robust after Holm.
  - The validation comparison is descriptive, on the selection cells, with no CI.
  - REVIEW-019 B-5 made the same wording blocking for COORD-009.
- **Fix, §5.2 bullet:**

  > "**No detected accuracy benefit from top-k sparsity** over a dense head of the same width and loss (M 2048). On ImageNetV2 at w 1, sparse − dense is +0.09 pp [+0.002, +0.17], not robust after Holm (RETEST-001). On validation the two match within 0.06 pp at w 1, 3 and 10 (61.69% vs 61.67% at w 10; FAIR-001, descriptive, selection cells)."

- **Fix, §7 item 4:** replace "sparsity adds nothing detectable over a dense head of the same width" with "top-k sparsity gives no detected accuracy benefit over a dense head of the same width (M 2048)".

## 4. WRITE-003: optional points

- **O-1 (§2):** "stay 4–8 pp below" leaves out ResNet-50 dense (3.61). Say "3.6–7.6 pp".
- **O-2 (§5.3 item 1):** "Every training epoch needs a full backbone pass" holds only for SAEs trained through the classifier (the cleaning and early-layer variants).
  - A codec SAE trained with its own pixel loss can be frozen, and features then extracted once.
  - The compute conclusion still roughly holds, because pixel-level training is CPU-decode-bound at about 2 min per epoch.
  - Suggested wording: "If the SAE is trained through the classifier…; even a separately trained codec SAE needs a pixel-level pass per epoch, which here is limited by CPU decoding."
- **O-3 (§5.2, WD-001 row and the "Removing it costs 1.36 pp" sentence):**
  - Name the comparator: "with the loss (w 1; RETEST-001 head)".
  - Add the WD-001 caveat that status page B5 carries: the CE-only sparse head was selected at the lowest lr with the budget binding (16/21 runs at epoch ≥ 19).
- **O-4 (§4 "Pattern"):** say "is larger on the larger backbones (+0.19 / +0.54 / +0.70; descriptive; differences between backbones not tested)".
- **O-5 (§5.1):** add one sentence on `finetune_layer4` (trainable layer4 on frozen layer3; SAE still on the pooled feature; never used in any harness run).
- **O-6 (header):** change "which recomputed every number" to "which recomputed its results independently".
- **O-7 (§1):** note that 0.616 GB is the seed-42 train45k split. Seeds 43–44 are within 0.1%, and the seed 45–51 splits were not byte-measured.
- **O-8 (§3):** "Level 90 always costs more than 1 pp" should add "on average". R50 linear's CI is [0.96, 1.44]. The B2 fix covers this.
- **O-9 (§2, last bullet):** add "same head type". The cross-head pairs give 7.98 and 9.28.

## 5. Cross-review of REVIEW-026: accept

**Matches from my own code:**
- R34 results:
  - P1 +0.637 [+0.404, +0.871];
  - P3 +0.776 [+0.499, +1.053];
  - P2 and P4;
  - S1 +0.537 [+0.298, +0.776];
  - the readings and headline;
  - all 8 cost-difference CIs, the gains, retention and gaps.
- 3,100,136 parameters for the dense M2048 head.
- BENCH medians from `done.json`: 19.5 s (93 runs) / 46.9 s (45) / 25.2 / 48.2 / 27.4 / 138.8 s.
- Cache sizes 97.7 / 390.6 MiB and extraction 659 / 628 / 656 s.
- B2 totals: 1.38 / 1.54 h for training runs; 1.57 / 1.71 / 3.65 h with extraction.

**Consistent with the report:** `check_meta_out.txt` and `rescore_stdout.txt` (7 rows, CE within 2e-7).

**BENCH-001:** REVIEW-026's B1–B3 were correct, and they are fixed in BENCH-001 revision 1, which I read.

**Nits (not blocking):**
- R50's 152-run sum is 3.4648 h, which rounds to 3.46, not 3.47. It is still 3.5 h.
- `rereview_bench.md` is not a ledger artifact. The BENCH-001 accept event is the record.
- The transcribed `report.md` hash equals the ledger.

## 6. What I did not check

- I did not re-score checkpoints or re-run `bench_backbones.py` (REVIEW-026 did that).
- I did not re-read the Maudgalya PDF; I relied on LIT-001 and the WRITE-001 draft.

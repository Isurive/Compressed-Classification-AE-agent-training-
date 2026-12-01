# BENCH-001: compute cost of the frozen backbones on this laptop

Agent: `claude-orient-20261122-a` (engineer). Date: 2026-11-30.
- **Task:** [task.json](task.json). **Script:** `src/bench_backbones.py`. **Raw output:** `runs/BENCH-001/bench.json` (git-ignored; byte copy in [evidence/bench.json](evidence/bench.json)) and [bench_log.txt](bench_log.txt).
- **Machine:** NVIDIA GeForce RTX 3080 Ti Laptop GPU (16 GB), torch 2.11.0+cu128.
- **Run conditions:** no other project job was running. R34-001's last phase-B result was at 00:10:03Z and `bench.json` at 00:11:15Z, and no other run folder on this machine was written in that window (REVIEW-026). GPU utilization was checked by hand just before the run but not saved to a file.

## 1. Backbone cost (measured GPU forward pass; published figures from torchvision metadata)

GPU forward pass: batch 128, fp32 tensors with PyTorch's default TF32 convolutions (`cudnn.benchmark` off, as in the project's own extraction), eval, no_grad, synthetic 224×224 inputs, median of 40 timed batches after 10 warm-up batches; one run, no repeat. The networks were built with `weights=None`, since speed does not depend on the weights.

| Backbone | Feature width | Parameters (without fc) | GFLOPs per image (published) | Weight file (MB) | ImageNet top-1 (published) | GPU images/s (measured) | Peak GPU memory, batch 128 (MiB) |
| --- | --- | --- | --- | --- | --- | --- | --- |
| ResNet-18 | 512 | 11.2 M | 1.81 | 44.7 | 69.76% | **2,656** | 901 |
| ResNet-34 | 512 | 21.3 M | 3.66 | 83.3 | 73.31% | **1,510** | 940 |
| ResNet-50 (V1) | 2048 | 23.5 M | 4.09 | 97.8 | 76.13% | **843** | 1,438 |
| ResNet-50 (V2 weights) | 2048 | same as V1 | 4.09 | 97.8 | 80.86% | same as V1 | same as V1 |
| ResNet-101 | 2048 | 42.5 M | 7.80 | 170.5 | 77.37% | **461** | 1,511 |
| ResNet-152 | 2048 | 58.1 M | 11.51 | 230.4 | 78.31% | **317** | 1,570 |

- Relative to ResNet-18, GPU throughput is 1.8× lower for ResNet-34, 3.2× lower for ResNet-50, 5.8× lower for ResNet-101 and 8.4× lower for ResNet-152.
- ResNet-50 has only 12% more FLOPs than ResNet-34 but runs 1.8× slower. *Inference:* its bottleneck blocks and 4× wider feature maps cost more memory traffic than the FLOP count suggests.

## 2. Cost in this project's pipeline (measured in the project's own runs, not re-run here)

| Backbone | Feature extraction, 50k pool at source (s) | Pool at L080 / L090 (s) | Test 10k at source (s) | Cached features per level (pool + test) | Median head-training time (20 epochs) |
| --- | --- | --- | --- | --- | --- |
| ResNet-18 (GRID-001 cache) | 118 | 167 / 218 | 41 | 98 + 20 MiB | linear 19.5 s; dense M2048 46.9 s (FAIR-001) |
| ResNet-34 (R34-001) | 140 | 177 / 169 | 44 | 98 + 20 MiB | linear 25.2 s; dense M2048 48.2 s |
| ResNet-50 (R50-001) | 152 | 187 / 169 | 53 | 391 + 78 MiB | linear 27.4 s; dense M8192 138.8 s |

- **The pipeline's extraction is CPU-bound.** Each image is decoded, JPEG re-compressed at the training level, decoded again and resized on the CPU. So end-to-end extraction time at source grows only about 1.3× from ResNet-18 to ResNet-50 (pool and test both 1.29×), although the GPU forward pass is 3.2× slower. At L080 and L090 the measured ratios (1.12× and 0.78×) are dominated by load differences between runs.
  - The L080 / L090 times vary with disk and CPU load (e.g. ResNet-18 L090 218 s), so treat them as ±20%.
- **Head training dominates once features are cached.** With features cached, head training depends on the feature width and the head size, not on the backbone's depth:
  - ResNet-18 and ResNet-34 both have 512-d features, and their heads cost about the same (dense M2048 47–48 s).
  - ResNet-50's 2048-d features with a 4×-wider dense head (M8192) take about 3× longer per run (139 s).
  - Linear heads cost 20–27 s on every backbone.
  - The ResNet-18 medians pool FAIR-001's validation and test phases (dense: 43.7 s and 52.0 s), measured on another day; laptop clocks can vary between days.
- **Storage for cached features** scales with the feature width. 512-d pool features take 98 MiB per level, about 1/6 of the 0.62 GB level-80 training set; 2048-d features take 391 MiB, about 2/3 of it. Cached features are a derived training-time cache, not part of the stored dataset.
- **The whole experiment** (152 training runs), on one basis (REVIEW-026 B2): **1.4 / 1.5 / 3.5 h** of training runs for ResNet-18 / 34 / 50, and **1.6 / 1.7 / 3.6 h** including the roughly 11 minutes of feature extraction. ResNet-18 is estimated from the median run times above (75 linear and 75 dense runs); it was not run as one experiment. ResNet-34 and ResNet-50 are measured (R34-001, R50-001).

## 3. Caveats

- One machine, one run, fp32 tensors with default TF32 convolutions, and batch 128. Mixed precision or channels-last would change the absolute numbers, and probably not the ordering.
- The GPU throughput uses synthetic inputs, so it measures the backbone alone. The pipeline numbers in section 2 include CPU work and disk, and were measured at different times under different loads.
- Published GFLOPs and accuracies are torchvision's figures (ImageNet-1K validation, single crop), not re-measured. This project re-measured top-1 on its 50k pool only for ResNet-18 (69.758%), ResNet-34 (73.284%) and ResNet-50 V1 (76.144%).
- ResNet-101 and ResNet-152 were timed but not used in any experiment here.

## Revision 1 (after REVIEW-026, verdict revise; wording only, no number re-measured)

- **B1:** the run conditions now state what is evidenced (no other job; timestamps) and that the utilization check was not saved.
- **B2:** experiment totals on one basis: 1.4 / 1.5 / 3.5 h of training runs, 1.6 / 1.7 / 3.6 h with extraction.
- **B3:** feature-cache size relative to the training set for both widths.
- **Optional points:** O-5 (TF32 convolutions); O-6 (the 1.3× holds at source); O-7 (the ResNet-18 medians pool phases from another day; one run).

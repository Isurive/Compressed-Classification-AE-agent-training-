"""BENCH-001: compute cost of the frozen backbones (ResNet-18/34/50/101/152) on this machine.

    python -B -u bench_backbones.py            (from src/, ai360 env; run while the GPU is otherwise idle)

Speed and memory do not depend on the weights, so the networks are built with weights=None (no download).
Per architecture:
  - parameters (backbone without fc) and pooled feature width;
  - torchvision's published GFLOPs, weight-file size and ImageNet top-1 (from the weights' metadata, no download);
  - GPU forward throughput (images/s) at batch 128, fp32, eval mode, no_grad, 224x224 inputs, after warm-up;
  - peak GPU memory of that forward pass.
Also collected from this project's own runs (not re-measured): feature-extraction seconds stored in each cached
feature file (end-to-end, including CPU JPEG decode and resize), and the median head-training seconds per head
from the done.json files of FAIR-001 / R34-001 / R50-001. Writes runs/BENCH-001/bench.json and prints it.
"""
from __future__ import annotations

import json
import statistics
import time
from pathlib import Path

import torch
from torchvision import models

ROOT = Path(__file__).resolve().parent.parent
OUT = ROOT / "runs" / "BENCH-001"
ARCHS = {
    "resnet18": (models.resnet18, models.ResNet18_Weights.IMAGENET1K_V1),
    "resnet34": (models.resnet34, models.ResNet34_Weights.IMAGENET1K_V1),
    "resnet50": (models.resnet50, models.ResNet50_Weights.IMAGENET1K_V1),
    "resnet50_v2_weights": (models.resnet50, models.ResNet50_Weights.IMAGENET1K_V2),
    "resnet101": (models.resnet101, models.ResNet101_Weights.IMAGENET1K_V1),
    "resnet152": (models.resnet152, models.ResNet152_Weights.IMAGENET1K_V1),
}
BATCH, WARMUP, TIMED = 128, 10, 40
FEATURE_DIRS = {"resnet18": ROOT / "runs/GRID-001/features", "resnet34": Path("C:/Users/ericw/ai360_runs/R34-001/features"),
                "resnet50": Path("C:/Users/ericw/ai360_runs/R50-001/features")}
RUN_DIRS = {"resnet18": [ROOT / "runs/FAIR-001"], "resnet34": [ROOT / "runs/R34-001"], "resnet50": [ROOT / "runs/R50-001"]}


@torch.no_grad()
def gpu_forward(build, device):
    net = build(weights=None)
    net.fc = torch.nn.Identity()
    net = net.to(device).eval()
    x = torch.randn(BATCH, 3, 224, 224, device=device)
    for _ in range(WARMUP):
        net(x)
    torch.cuda.synchronize()
    torch.cuda.reset_peak_memory_stats()
    times = []
    for _ in range(TIMED):
        start = time.perf_counter()
        net(x)
        torch.cuda.synchronize()
        times.append(time.perf_counter() - start)
    width = net(x[:2]).shape[1]
    peak = torch.cuda.max_memory_allocated() / 2**20
    params = sum(p.numel() for p in net.parameters())
    del net, x
    torch.cuda.empty_cache()
    med = statistics.median(times)
    return {"feature_width": width, "backbone_params_without_fc": params, "batch": BATCH,
            "median_batch_seconds": med, "images_per_second": BATCH / med, "peak_gpu_mib": peak}


def extraction_seconds(arch):
    folder = FEATURE_DIRS.get(arch)
    if folder is None or not folder.exists():
        return None
    out = {}
    for name in ("pool_source", "pool_L080", "pool_L090", "test_source", "test_L080", "test_L090"):
        p = folder / f"{name}.pt"
        if p.exists():
            d = torch.load(p, map_location="cpu", weights_only=True)
            out[name] = {"seconds": round(float(d["seconds"]), 1), "images": len(d["labels"]),
                         "file_mib": round(p.stat().st_size / 2**20, 1)}
    return out


def head_seconds(arch):
    out = {}
    for run_root in RUN_DIRS.get(arch, []):
        for phase in ("val", "test"):
            for p in (run_root / phase).glob("*/*/*/seed*/done.json"):
                d = json.loads(p.read_text())
                out.setdefault(d["model"], []).append(d["train_seconds"])
    return {m: {"runs": len(v), "median_seconds": statistics.median(v)} for m, v in out.items()} or None


def main():
    device = torch.device("cuda")
    OUT.mkdir(parents=True, exist_ok=True)
    result = {"device": torch.cuda.get_device_name(0), "torch": torch.__version__, "archs": {}}
    for arch, (build, weights) in ARCHS.items():
        meta = weights.meta
        row = {"weights": str(weights), "published_top1": meta["_metrics"]["ImageNet-1K"]["acc@1"],
               "published_gflops": meta.get("_ops"), "weight_file_mb": meta.get("_file_size"),
               "num_params_with_fc": meta["num_params"]}
        if arch != "resnet50_v2_weights":  # same architecture as resnet50: speed is identical
            row.update(gpu_forward(build, device))
        row["extraction_seconds"] = extraction_seconds(arch)
        row["head_training_seconds"] = head_seconds(arch)
        result["archs"][arch] = row
        print(arch, json.dumps({k: v for k, v in row.items() if k not in ("extraction_seconds", "head_training_seconds")}),
              flush=True)
    (OUT / "bench.json").write_text(json.dumps(result, indent=2))
    print(json.dumps(result, indent=2), flush=True)


if __name__ == "__main__":
    main()

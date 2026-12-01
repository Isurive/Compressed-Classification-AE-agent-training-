"""REVIEW-025 read-only checks: torchvision weight metadata (no download), the LOSSK-001 reference run, and
run_backbone's R50V2-001 configs. No GPU, no training, no weights downloaded. Run from the project root:
    C:/Users/ericw/miniconda3/envs/ai360/python.exe -B ai_harness/artifacts/REVIEW-025/check_meta.py
"""
import json
import sys
from pathlib import Path

import torchvision
from torchvision.models import ResNet18_Weights, ResNet50_Weights

ROOT = Path(__file__).resolve().parents[3]
print("torchvision", torchvision.__version__)
for w in (ResNet50_Weights.IMAGENET1K_V1, ResNet50_Weights.IMAGENET1K_V2, ResNet18_Weights.IMAGENET1K_V1):
    m = w.meta
    print(f"\n{w}: url={w.url}")
    print("  metrics:", m["_metrics"], "num_params:", m["num_params"], "file_size MB:", m.get("_file_size"))
    print("  recipe:", m.get("recipe"))
    print("  docs:", " ".join(str(m.get("_docs", "")).split()))
    print("  transforms:", w.transforms())

# LOSSK-001 reference run for the proposed sparse-path check
ref = ROOT / "runs/LOSSK-001/val/w3_k512/source/seed42"
d = json.loads((ref / "done.json").read_text())
print("\nLOSSK-001 reference:", {k: v for k, v in d.items() if k != "history"})
print("  history epochs:", len(d["history"]), "keys:", sorted(d["history"][0]))
print("  files:", sorted(p.name for p in ref.iterdir()))

# run_backbone R50V2-001 configuration (import only; nothing runs)
sys.path.insert(0, str(ROOT / "src"))
import run_backbone as rb  # noqa: E402

rb.configure("R50V2-001")
cfgs = rb.val_configs()
print(f"\nR50V2-001: {len(cfgs)} phase-A configs; heads {rb.X.heads}; atoms {rb.X.atoms}; sparse_k {rb.X.sparse_k}")
for arm in rb.X.heads:
    sel = [c for c in cfgs if c["arm"] == arm]
    print(f"  {arm}: {len(sel)} configs; tags {[rb.tag(c) for c in sel]}; M/k {sorted({(c['atoms'], c['k']) for c in sel})}")
print("  lock:", rb.LOCK.relative_to(ROOT))
print("  EXT:", rb.EXT, " OUT:", rb.OUT.relative_to(ROOT))
print("  timing cfg:", rb.tag(rb.timing_cfg()), rb.timing_cfg()["arm"])
# what tag would a LOSSK-equivalent R18 sparse run get under run_backbone
c = rb.dict_cfg("sparse", 1e-4, 3.0, 2048, 512)
print("  R18 sparse check cfg tag:", rb.tag(c))
print("  sanity18 checks only linear+dense?", "sparse" not in Path(rb.__file__).read_text().split("def cmd_sanity18")[1].split("def task_transform")[0])

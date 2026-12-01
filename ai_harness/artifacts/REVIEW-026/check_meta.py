"""REVIEW-026: torchvision metadata (BENCH-001, R34-001 task.json, REVIEW-025) and ImageView/cache spot checks.
No download, no GPU. Run from Final Project: python -B ai_harness/artifacts/REVIEW-026/check_meta.py
"""
import csv
import inspect
import os
import sys

import torchvision
from torchvision import models

print("torchvision", torchvision.__version__)
for name in ("ResNet18_Weights.IMAGENET1K_V1", "ResNet34_Weights.IMAGENET1K_V1", "ResNet50_Weights.IMAGENET1K_V1",
             "ResNet50_Weights.IMAGENET1K_V2", "ResNet101_Weights.IMAGENET1K_V1", "ResNet152_Weights.IMAGENET1K_V1"):
    cls, member = name.split(".")
    w = getattr(getattr(models, cls), member)
    m = w.meta
    t = w.transforms()
    fc_params = (2048 if "50" in cls or "101" in cls or "152" in cls else 512) * 1000 + 1000
    print(f"{name}: url={w.url.rsplit('/', 1)[-1]} acc@1={m['_metrics']['ImageNet-1K']['acc@1']} "
          f"GFLOPs={m.get('_ops')} file_MB={m.get('_file_size')} params={m['num_params']} "
          f"params_without_fc={m['num_params'] - fc_params} resize={t.resize_size} crop={t.crop_size} "
          f"antialias={t.antialias}")

sys.path.insert(0, os.path.join(os.getcwd(), "src"))
import image_data  # noqa: E402  (read-only inspection of the user's file)

src = inspect.getsource(image_data.ImageView)
print("\nImageView source lines mentioning transform:")
for line in src.splitlines():
    if "transform" in line or "def __getitem__" in line or "model_image" in line:
        print("   ", line.rstrip())

rows = [r for r in csv.DictReader(open("runs/LOSSK-001/results.csv", encoding="utf-8"))
        if "w3_k512/source/seed45" in r["run_dir"].replace("\\", "/") and r["eval_level"] == "source"]
print("\nLOSSK-001 w3_k512 source seed45 rows:", [(r["eval_set"], r["top1"], r["top5"], r["ce"]) for r in rows])

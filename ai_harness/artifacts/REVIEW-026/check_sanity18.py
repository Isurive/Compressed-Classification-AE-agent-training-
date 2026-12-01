"""REVIEW-026: independent check of R34-001 phase-0 S1 (run_backbone.py on ResNet-18 vs FAIR-001). CPU, read-only.
Run from Final Project: python -B ai_harness/artifacts/REVIEW-026/check_sanity18.py
"""
import json

import torch

EXT = "C:/Users/ericw/ai360_runs/R34-001/sanity18"
PAIRS = [("linear/lr3e-4_wd1e-3", "runs/FAIR-001/val/linear/lr3e-4_wd1e-3/source/seed42"),
         ("dense/lr1e-4_w10", "runs/FAIR-001/val/dense/w10/source/seed42")]
for new_tag, ref_dir in PAIRS:
    new = json.load(open(f"runs/R34-001/sanity18/{new_tag}/source/seed42/done.json"))
    ref = json.load(open(f"{ref_dir}/done.json"))
    keys = ("split_digest", "best_epoch", "val_top1", "val_ce")
    h = lambda d: [(e["epoch"], e["val_top1"], e["val_ce"]) for e in d["history"]]  # noqa: E731
    print(new_tag, "summary equal:", all(new[k] == ref[k] for k in keys), "history equal:", h(new) == h(ref),
          "epochs:", len(new["history"]), {k: new[k] for k in keys})
    a = torch.load(f"{EXT}/{new_tag}/source/seed42/best.pt", map_location="cpu", weights_only=True)
    b = torch.load(f"{ref_dir}/best.pt", map_location="cpu", weights_only=True)
    if "head" in a:
        same = sorted(a["head"]) == sorted(b["head"]) and all(torch.equal(a["head"][k], b["head"][k]) for k in a["head"])
        print("   linear head tensors equal:", same, "epoch", a.get("epoch"), b.get("epoch"))
    else:
        hk = sorted(k for k in b["model"] if not k.startswith("backbone."))
        same = sorted(a["model"]) == hk and all(torch.equal(a["model"][k], b["model"][k]) for k in hk)
        print("   dense head tensors equal (stripped vs FAIR non-backbone):", same, "keys", hk, "k", a["k"], b["k"],
              "epoch", a["epoch"], b["epoch"])

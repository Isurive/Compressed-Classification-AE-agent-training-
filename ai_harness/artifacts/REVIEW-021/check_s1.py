"""REVIEW-021: independent re-check of R50-001 phase-0 S1 (ResNet-18 training-path equivalence vs FAIR-001).
Compares done.json histories and the stripped dense best.pt tensors directly (CPU). Prints JSON.
    python -B ai_harness/artifacts/REVIEW-021/check_s1.py   (from Final Project)
"""
import json
from pathlib import Path

import torch

ROOT = Path(__file__).resolve().parents[3]
EXT = Path("C:/Users/ericw/ai360_runs/R50-001/sanity18")
FAIR = ROOT / "runs/FAIR-001/val"
out = {}
for arm, new_tag, fair_tag in (("linear", "lr3e-4_wd1e-3", "lr3e-4_wd1e-3"), ("dense", "lr1e-4_w10", "w10")):
    n = json.loads((EXT / arm / new_tag / "source/seed42/done.json").read_text())
    f = json.loads((FAIR / arm / fair_tag / "source/seed42/done.json").read_text())
    # FAIR-001 histories have no val_backbone_top1 field; compare every field both records share.
    shared = sorted(set(n["history"][0]) & set(f["history"][0]))
    hn = [tuple(h[k] for k in shared) for h in n["history"]]
    hf = [tuple(h[k] for k in shared) for h in f["history"]]
    extra_fields = sorted(set(n["history"][0]) - set(f["history"][0]))
    extra = {}
    if arm == "dense":
        tn = [(h["train_loss"], h["train_ce"]) for h in n["history"]]
        tf = [(h.get("train_loss"), h.get("train_ce")) for h in f["history"]]
        extra["train_loss_ce_identical"] = tn == tf
    out[arm] = {"history_identical": hn == hf, "fields_compared": shared, "new_only_fields": extra_fields,
                "epochs": len(hn),
                **{k: [n[k], f[k]] for k in ("split_digest", "best_epoch", "val_top1", "val_ce")}, **extra}
new = torch.load(EXT / "dense/lr1e-4_w10/source/seed42/best.pt", map_location="cpu", weights_only=True)
old = torch.load(FAIR / "dense/w10/source/seed42/best.pt", map_location="cpu", weights_only=True)
hk = sorted(k for k in old["model"] if not k.startswith("backbone."))
out["stripped_ckpt"] = {"new_keys": sorted(new["model"]), "old_head_keys": hk,
                        "tensors_equal": all(torch.equal(new["model"][k], old["model"][k]) for k in hk),
                        "old_has_backbone": any(k.startswith("backbone.") for k in old["model"])}
lin_new = torch.load(EXT / "linear/lr3e-4_wd1e-3/source/seed42/best.pt", map_location="cpu", weights_only=True)
lin_old = torch.load(FAIR / "linear/lr3e-4_wd1e-3/source/seed42/best.pt", map_location="cpu", weights_only=True)
out["linear_ckpt_equal"] = all(torch.equal(lin_new["head"][k], lin_old["head"][k]) for k in lin_old["head"])
print(json.dumps(out, indent=1))

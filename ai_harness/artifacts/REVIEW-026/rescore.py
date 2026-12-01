"""REVIEW-026: CPU re-scoring of a few R34-001 phase-B best.pt files on the ResNet-34 ImageNetV2 feature caches.

Own head code (no imports from src/): linear = x W^T + b; dense = fc(relu(top-k(encoder(x - center)))) with k = M.
Compares top-1 / top-5 / CE with runs/R34-001/results.csv. Read-only; CPU only. Run from Final Project.
"""
import csv
import json
import os

import torch
import torch.nn.functional as F

EXT = "C:/Users/ericw/ai360_runs/R34-001"
ROWS = list(csv.DictReader(open("runs/R34-001/results.csv", encoding="utf-8")))
PICK = [("linear", "lr3e-4_wd1e-3", "source", 45), ("linear", "lr3e-4_wd1e-3", "L080", 49),
        ("dense", "lr1e-4_w10", "L080", 48), ("dense", "lr1e-4_w10", "L090", 51)]
feats = {}
out = []


def logits_fn(state, model, x):
    if model == "linear":
        return x @ state["head"]["weight"].T + state["head"]["bias"]
    m = state["model"]
    s = (x - m["center"]) @ m["encoder.weight"].T + m["encoder.bias"]
    v, i = s.topk(state["k"], dim=-1)
    z = torch.zeros_like(s).scatter(-1, i, v.clamp_min(0))
    return z @ m["fc.weight"].T + m["fc.bias"]


for model, tag, lv, seed in PICK:
    run_dir = f"R34-001/test/{model}/{tag}/{lv}/seed{seed}"
    state = torch.load(f"{EXT}/test/{model}/{tag}/{lv}/seed{seed}/best.pt", map_location="cpu", weights_only=True)
    for ev in dict.fromkeys(["source", lv]):
        if ev not in feats:
            feats[ev] = torch.load(f"{EXT}/features/test_{ev}.pt", weights_only=True)
        x, y = feats[ev]["features"].float(), feats[ev]["labels"]
        with torch.no_grad():
            lg = logits_fn(state, model, x)
        top5 = lg.topk(5, dim=1).indices
        got = {"top1": (top5[:, 0] == y).sum().item() / len(y), "top5": (top5 == y[:, None]).any(1).sum().item() / len(y),
               "ce": F.cross_entropy(lg, y).item()}
        ref = [r for r in ROWS if r["run_dir"] == run_dir and r["eval_level"] == ev]
        assert len(ref) == 1
        ref = {k: float(ref[0][k]) for k in ("top1", "top5", "ce")}
        out.append({"run_dir": run_dir, "eval_level": ev, "recomputed": got, "results_csv": ref,
                    "top1_equal": abs(got["top1"] - ref["top1"]) < 1e-9, "top5_equal": abs(got["top5"] - ref["top5"]) < 1e-9,
                    "ce_abs_diff": abs(got["ce"] - ref["ce"])})
        print(out[-1])
json.dump(out, open(os.path.join(os.path.dirname(os.path.abspath(__file__)), "rescore.json"), "w"), indent=2)

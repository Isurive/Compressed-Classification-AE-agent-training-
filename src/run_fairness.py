"""FAIR-001: fairness check. Comparable extra tuning for the linear and dense heads, and w 10 for the sparse head.

    python -B -u run_fairness.py sanity   # 2 runs: must reproduce LR-002 linear lr3e-4 and dense lr1e-4, source seed 42
    python -B -u run_fairness.py val      # phase A: validation only, 114 new runs (no test data)
    python -B -u run_fairness.py test     # phase B (only for arms whose setting changed): seeds 45-51 x 3 levels,
                                          # ImageNetV2 test after each run

(run from src/, ai360 env). Design and analysis are pre-registered in ai_harness/artifacts/FAIR-001/task.json.

Arms (20 epochs, batch 128, constant Adam lr, per-epoch reseeding, Xavier fc; dictionary heads He encoder,
loss w * feature MSE + CE with dependency 0 and coherence 0):
  linear  lr {1e-3, 3e-4, 1e-4} x weight decay {0, 1e-5, 1e-3, 1e-2} (wd 1e-4 already in runs/LR-002)
  dense   M = k = 2048, lr 1e-4, w {0.1, 0.3, 3, 10}            (w 1 already in runs/LR-002)
  sparse  M = 2048, lr 1e-4, w 10 x k {256, 512, 1024}           (w <= 3 already in runs/LOSSK-001)
Reuses run_grid.py / run_ablation.py / sparse_workflow.py unchanged. Writes runs/FAIR-001.
"""
from __future__ import annotations

import argparse
import json
import time

import torch

import run_grid as rg
import run_ablation as ra  # importing sets rg.OUT to ABL-001; it is reset below before any use.
from sparse_workflow import Settings, train as train_dictionary

rg.OUT = rg.ROOT / "runs" / "FAIR-001"  # FEATURES stays runs/GRID-001/features (read only).
ART = rg.ROOT / "ai_harness" / "artifacts" / "FAIR-001"
EPOCHS, DICT_LR, ATOMS = 20, 1e-4, 2048
LINEAR_LRS = [1e-3, 3e-4, 1e-4]
LINEAR_WDS_NEW = [0.0, 1e-5, 1e-3, 1e-2]
DENSE_WS_NEW = [0.1, 0.3, 3.0, 10.0]
SPARSE_W_NEW, SPARSE_KS = 10.0, [256, 512, 1024]
VAL_LEVELS, VAL_SEEDS = [None, 90], [42, 43, 44]
TEST_LEVELS, TEST_SEEDS = [None, 80, 90], [45, 46, 47, 48, 49, 50, 51]
assert ra.VARIANTS["abl-mse"] == {"reconstruction_weight": 1.0, "dependency_weight": 0.0, "coherence_weight": 0.0}


def num(x):
    return "0" if x == 0 else f"{x:.0e}".replace("e-0", "e-").replace("e+0", "e")


def tag(cfg):
    if cfg["model"] == "linear":
        return f"lr{num(cfg['lr'])}_wd{num(cfg['weight_decay'])}"
    if cfg["model"] == "dense":
        return f"w{cfg['reconstruction_weight']:g}"
    return f"w{cfg['reconstruction_weight']:g}_k{cfg['k']}"


def linear_cfg(lr, wd):
    return {"arm": "linear", "model": "linear", "atoms": 0, "k": 0, "fc_init": "xavier", "weight_decay": wd, "lr": lr}


def dense_cfg(w):
    return {"arm": "dense", "model": "dense", "atoms": ATOMS, "k": ATOMS, "fc_init": "xavier", "weight_decay": 0.0,
            "lr": DICT_LR, "reconstruction_weight": w, "dependency_weight": 0.0, "coherence_weight": 0.0}


def sparse_cfg(w, k):
    return {"arm": "sparse", "model": "sparse", "atoms": ATOMS, "k": k, "fc_init": "xavier", "weight_decay": 0.0,
            "lr": DICT_LR, "reconstruction_weight": w, "dependency_weight": 0.0, "coherence_weight": 0.0}


def val_configs():
    return ([linear_cfg(lr, wd) for lr in LINEAR_LRS for wd in LINEAR_WDS_NEW]
            + [dense_cfg(w) for w in DENSE_WS_NEW]
            + [sparse_cfg(SPARSE_W_NEW, k) for k in SPARSE_KS])


def train_run(cfg, level, seed, device, run_dir, phase):
    """One 20-epoch run; done.json stores the summary and the per-epoch history."""
    done = run_dir / "done.json"
    if done.exists():
        return json.loads(done.read_text())
    if (run_dir / "best.pt").exists():
        raise ValueError(f"{run_dir} has a partial run (best.pt without done.json). Remove it and rerun.")
    part = rg.pool_split(seed)
    cache = rg.cache_for(part, level)
    print(f"[{phase}] {cfg['arm']} {tag(cfg)} M={cfg['atoms']} k={cfg['k']} lr={cfg['lr']:g} epochs={EPOCHS} "
          f"{rg.level_name(level)} seed {seed}", flush=True)
    start = time.time()
    if cfg["model"] == "linear":
        ids = rg.reference_ids(part[0].classes, "auto")
        lin = {k: cfg[k] for k in ("model", "atoms", "k", "fc_init", "weight_decay")}
        saved = rg.LR, rg.EPOCHS
        rg.LR, rg.EPOCHS = cfg["lr"], EPOCHS  # train_linear reads these module globals at call time
        try:
            rg.train_linear(part, cache, ids, level, seed, lin, run_dir, device)
        finally:
            rg.LR, rg.EPOCHS = saved
        raw = json.loads((run_dir / "history.json").read_text())
        history = [{"epoch": r["epoch"], "train_loss": None, "train_ce": None,
                    "val_top1": r["validation"]["top1"], "val_ce": r["validation"]["ce"]} for r in raw]
    else:
        weights = {k: cfg[k] for k in ("reconstruction_weight", "dependency_weight", "coherence_weight")}
        settings = Settings(data=str(rg.POOL.resolve()), train_limit=0, val_limit=0, holdout=rg.HOLDOUT, seed=seed,
                            atoms=cfg["atoms"], k=cfg["k"], compression_level=level, batch_size=rg.BATCH,
                            lr=cfg["lr"], encoder_init="he", fc_init=cfg["fc_init"], cache="memory", **weights)
        raw = train_dictionary(settings, run_dir, EPOCHS, 0, device, partitions=part, fold_cache=cache)
        history = [{"epoch": r["epoch"], "train_loss": r["train"]["loss"], "train_ce": r["train"]["ce"],
                    "train_mse": r["train"].get("feature_mse"), "val_top1": r["validation"]["top1"],
                    "val_ce": r["validation"]["ce"]} for r in raw]
    best = torch.load(run_dir / "best.pt", map_location="cpu", weights_only=True)
    summary = {"head": f"{cfg['arm']}-{tag(cfg)}", **cfg, "epochs": EPOCHS, "train_level": rg.level_name(level),
               "seed": seed, "phase": phase, "split_digest": best["protocol"]["digest"], "best_epoch": best["epoch"],
               "val_top1": best["validation"]["top1"], "val_ce": best["validation"]["ce"],
               "run_dir": run_dir.relative_to(rg.ROOT).as_posix(), "train_seconds": round(time.time() - start, 1),
               "history": history}
    done.write_text(json.dumps(summary, indent=2))
    last = run_dir / "last.pt"
    if last.exists():
        last.unlink()
    return summary


def cmd_sanity(args, device):
    checks = [(linear_cfg(3e-4, 1e-4), rg.ROOT / "runs/LR-002/linear/lr3e-4/source/seed42/done.json"),
              (dense_cfg(1.0), rg.ROOT / "runs/LR-002/dense-M2048/lr1e-4/source/seed42/done.json")]
    out = []
    for cfg, ref_path in checks:
        s = train_run(cfg, None, 42, device, rg.OUT / "sanity" / cfg["arm"] / tag(cfg) / "source" / "seed42",
                      "fair-sanity")
        ref = json.loads(ref_path.read_text())
        keys = ("split_digest", "best_epoch", "val_top1", "val_ce")
        out.append({"arm": cfg["arm"], "config": tag(cfg), "new": {k: s[k] for k in keys},
                    "lr002": {k: ref[k] for k in keys}, "identical": all(s[k] == ref[k] for k in keys)})
    (rg.OUT / "sanity.json").write_text(json.dumps(out, indent=2))
    print(json.dumps(out, indent=2), flush=True)


def cmd_val(args, device):
    configs = [c for c in val_configs() if c["arm"] in args.arms]
    (rg.OUT / "settings_val.json").write_text(json.dumps(
        {"configs": configs, "epochs": EPOCHS, "batch": rg.BATCH, "levels": [rg.level_name(x) for x in VAL_LEVELS],
         "seeds": VAL_SEEDS, "test_evaluation": "none (validation only)"}, indent=2))
    for seed in args.seeds or VAL_SEEDS:
        for level in VAL_LEVELS:
            for cfg in configs:
                run_dir = rg.OUT / "val" / cfg["arm"] / tag(cfg) / rg.level_name(level) / f"seed{seed}"
                train_run(cfg, level, seed, device, run_dir, "fair-val")
    print("phase A finished", flush=True)


def cmd_test(args, device):
    selected = json.loads((ART / "selected.json").read_text())
    switched = [a for a in ("linear", "dense", "sparse") if selected[a]["switched"]]
    if not switched:
        raise SystemExit("selected.json says no arm switched; phase B must not run.")
    (rg.OUT / "settings_test.json").write_text(json.dumps(
        {"selected": selected, "switched_arms": switched, "levels": [rg.level_name(x) for x in TEST_LEVELS],
         "seeds": TEST_SEEDS, "test": "ImageNetV2 matched-frequency, eval at source and at the training level"},
        indent=2))
    done_rows = rg.recorded()
    for seed in args.seeds or TEST_SEEDS:
        for level in TEST_LEVELS:
            for arm in switched:
                cfg = selected[arm]["config"]
                run_dir = rg.OUT / "test" / arm / tag(cfg) / rg.level_name(level) / f"seed{seed}"
                summary = train_run(cfg, level, seed, device, run_dir, "fair-test")
                rg.test_run(summary, level, device, done_rows)
    print("phase B finished", flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("phase", choices=("sanity", "val", "test"))
    parser.add_argument("--arms", nargs="+", default=["linear", "dense", "sparse"],
                        choices=["linear", "dense", "sparse"])
    parser.add_argument("--seeds", type=int, nargs="+", default=None)
    parser.add_argument("--device", default="cuda")
    args = parser.parse_args()
    device = torch.device(args.device)
    rg.OUT.mkdir(parents=True, exist_ok=True)
    {"sanity": cmd_sanity, "val": cmd_val, "test": cmd_test}[args.phase](args, device)


if __name__ == "__main__":
    main()

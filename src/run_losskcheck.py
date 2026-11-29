"""LOSSK-001: re-tune the sparse head's reconstruction-loss weight w and active-atom budget k at the tuned lr.

    python -B -u run_losskcheck.py val     # phase A: validation only, 12 configs x seeds 42-44 x source/L090 = 72 runs
    python -B -u run_losskcheck.py test    # phase B (only if the pre-declared trigger is met): selected config,
                                           # seeds 45-51 x source/L080/L090, ImageNetV2 test after each run

(run from src/, ai360 env). Design and analysis are pre-registered in ai_harness/artifacts/LOSSK-001/task.json.

Head: sparse, M = 2048 available atoms, k active, Xavier fc, He encoder, batch 128, Adam lr 1e-4 constant, per-epoch
reseeding, 20 epochs, loss = w * feature MSE + CE (dependency 0, coherence 0). Only w and k vary. Reuses
run_grid.py / run_ablation.py / sparse_workflow.py unchanged. Writes runs/LOSSK-001.
"""
from __future__ import annotations

import argparse
import json
import time

import torch

import run_grid as rg
import run_ablation as ra  # importing sets rg.OUT to ABL-001; it is reset below before any use.
from sparse_workflow import Settings, train as train_dictionary

rg.OUT = rg.ROOT / "runs" / "LOSSK-001"  # FEATURES stays runs/GRID-001/features (read only).
ART = rg.ROOT / "ai_harness" / "artifacts" / "LOSSK-001"
ATOMS, LR, EPOCHS = 2048, 1e-4, 20
WEIGHTS = [0.1, 0.3, 1.0, 3.0]
KS = [256, 512, 1024]
VAL_LEVELS, VAL_SEEDS = [None, 90], [42, 43, 44]
TEST_LEVELS, TEST_SEEDS = [None, 80, 90], [45, 46, 47, 48, 49, 50, 51]
assert ra.VARIANTS["abl-mse"] == {"reconstruction_weight": 1.0, "dependency_weight": 0.0, "coherence_weight": 0.0}


def tag(w, k):
    return f"w{w:g}_k{k}"


def train_run(w, k, level, seed, device, run_dir, phase):
    """One 20-epoch sparse-head run; done.json stores the summary and the per-epoch history."""
    done = run_dir / "done.json"
    if done.exists():
        return json.loads(done.read_text())
    if (run_dir / "best.pt").exists():
        raise ValueError(f"{run_dir} has a partial run (best.pt without done.json). Remove it and rerun.")
    part = rg.pool_split(seed)
    cache = rg.cache_for(part, level)
    weights = {"reconstruction_weight": w, "dependency_weight": 0.0, "coherence_weight": 0.0}
    print(f"[{phase}] sparse M={ATOMS} k={k} w={w:g} lr={LR:g} epochs={EPOCHS} {rg.level_name(level)} seed {seed}",
          flush=True)
    start = time.time()
    settings = Settings(data=str(rg.POOL.resolve()), train_limit=0, val_limit=0, holdout=rg.HOLDOUT, seed=seed,
                        atoms=ATOMS, k=k, compression_level=level, batch_size=rg.BATCH, lr=LR,
                        encoder_init="he", fc_init="xavier", cache="memory", **weights)
    raw = train_dictionary(settings, run_dir, EPOCHS, 0, device, partitions=part, fold_cache=cache)
    history = [{"epoch": r["epoch"], "train_loss": r["train"]["loss"], "train_ce": r["train"]["ce"],
                "train_mse": r["train"].get("feature_mse"), "train_top1": r["train"]["top1"],
                "val_top1": r["validation"]["top1"], "val_ce": r["validation"]["ce"]} for r in raw]
    best = torch.load(run_dir / "best.pt", map_location="cpu", weights_only=True)
    summary = {"head": f"sparse-M{ATOMS}-{tag(w, k)}", "model": "sparse", "atoms": ATOMS, "k": k,
               "fc_init": "xavier", "weight_decay": 0.0, "lr": LR, **weights, "epochs": EPOCHS,
               "train_level": rg.level_name(level), "seed": seed, "phase": phase,
               "split_digest": best["protocol"]["digest"], "best_epoch": best["epoch"],
               "val_top1": best["validation"]["top1"], "val_ce": best["validation"]["ce"],
               "run_dir": run_dir.relative_to(rg.ROOT).as_posix(), "train_seconds": round(time.time() - start, 1),
               "history": history}
    done.write_text(json.dumps(summary, indent=2))
    last = run_dir / "last.pt"
    if last.exists():
        last.unlink()
    return summary


def cmd_val(args, device):
    (rg.OUT / "settings_val.json").write_text(json.dumps(
        {"atoms": ATOMS, "lr": LR, "epochs": EPOCHS, "weights": WEIGHTS, "ks": KS, "batch": rg.BATCH,
         "levels": [rg.level_name(x) for x in VAL_LEVELS], "seeds": VAL_SEEDS,
         "test_evaluation": "none (validation only)"}, indent=2))
    for seed in args.seeds or VAL_SEEDS:
        for level in VAL_LEVELS:
            for w in WEIGHTS:
                for k in KS:
                    run_dir = rg.OUT / "val" / tag(w, k) / rg.level_name(level) / f"seed{seed}"
                    train_run(w, k, level, seed, device, run_dir, "lossk-val")
    print("phase A finished", flush=True)


def cmd_test(args, device):
    selected = json.loads((ART / "selected.json").read_text())
    if not selected.get("retest_triggered"):
        raise SystemExit("selected.json says the re-test trigger was not met; phase B must not run.")
    w, k = selected["reconstruction_weight"], selected["k"]
    (rg.OUT / "settings_test.json").write_text(json.dumps(
        {"selected": selected, "levels": [rg.level_name(x) for x in TEST_LEVELS], "seeds": TEST_SEEDS,
         "test": "ImageNetV2 matched-frequency, eval at source and at the training level"}, indent=2))
    done_rows = rg.recorded()
    for seed in args.seeds or TEST_SEEDS:
        for level in TEST_LEVELS:
            run_dir = rg.OUT / "test" / tag(w, k) / rg.level_name(level) / f"seed{seed}"
            summary = train_run(w, k, level, seed, device, run_dir, "lossk-test")
            rg.test_run(summary, level, device, done_rows)
    print("phase B finished", flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("phase", choices=("val", "test"))
    parser.add_argument("--seeds", type=int, nargs="+", default=None)
    parser.add_argument("--device", default="cuda")
    args = parser.parse_args()
    device = torch.device(args.device)
    rg.OUT.mkdir(parents=True, exist_ok=True)
    {"val": cmd_val, "test": cmd_test}[args.phase](args, device)


if __name__ == "__main__":
    main()

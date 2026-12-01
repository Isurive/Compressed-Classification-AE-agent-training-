"""Backbone storage checks after R50-001: same design, other frozen backbones.

    python -B -u run_backbone.py <TASK> sanity18            # phase 0, S1 + S2 on ResNet-18 (must reproduce FAIR-001 exactly)
    python -B -u run_backbone.py <TASK> features            # pooled features, pool + ImageNetV2, source/L080/L090
    python -B -u run_backbone.py <TASK> reference           # phase 0, S3 + S4: untouched classifier, digests, variances
    python -B -u run_backbone.py <TASK> val --timing-only   # phase 0, S5: the first phase-A run (dense lr1e-4_w10 source seed 42)
    python -B -u run_backbone.py <TASK> val                 # phase A: validation only (no test data)
    python -B -u run_backbone.py <TASK> test                # phase B: locked settings, seeds 45-51 x 3 levels, ImageNetV2

<TASK> is a key of EXPERIMENTS (R34-001: ResNet-34 V1; R50V2-001: ResNet-50 V2 with a sparse arm). Run from src/ with
the ai360 env. Each task's design and analysis are pre-registered in ai_harness/artifacts/<TASK>/task.json.

This is src/run_r50.py (reviewed in REVIEW-021) generalized to a configurable backbone, image transform and head set.
The user's src/ files are imported unchanged; the same seven workarounds apply (run_grid.FEATURES per backbone, own
frozen extractor, own reference code, patched sparse_workflow.new_parts, a copy of run_grid.train_linear, a head-only
scorer, and a save patch that skips last.pt and strips the backbone from best.pt). Differences from run_r50.py:
the backbone builder, the feature width and dictionary width come from the task; the optional "sparse" head
(M atoms, top-k) uses the same sparse_workflow path as the dense head; and a task may replace ImageView's ResNet-18
V1 transform with its weights' own transform (ResNet-50 V2 resizes to 232, not 256) during feature extraction.
Run folders and features go to C:/Users/ericw/ai360_runs/<TASK> (outside OneDrive); small outputs to runs/<TASK>.
"""
from __future__ import annotations

import argparse
import csv
import json
import time
from contextlib import contextmanager
from pathlib import Path
from types import SimpleNamespace

import torch
import torch.nn.functional as F
from torch import nn
from torchvision.models import ResNet34_Weights, ResNet50_Weights, resnet18, resnet34, resnet50

import resnet18_sparse_ae as ae
import run_grid as rg
import sparse_workflow as sw
from baseline_head import FORMAT as LINEAR_FORMAT, evaluate as evaluate_linear
from image_data import ImageView, evaluation_split, reference_ids
from sparse_workflow import Settings, loader, run_writer

RUN_ROOT = Path("C:/Users/ericw/ai360_runs")
ARTIFACTS = rg.ROOT / "ai_harness" / "artifacts"
FAIR = rg.ROOT / "runs" / "FAIR-001"
R18_FEATURES = rg.ROOT / "runs" / "GRID-001" / "features"

EPOCHS = 20
LINEAR_LRS, LINEAR_WDS = [1e-3, 3e-4, 1e-4], [1e-4, 1e-3, 1e-2]
DICT_LRS, DICT_WS = [3e-4, 1e-4, 3e-5], [3.0, 10.0, 30.0]
VAL_LEVELS, VAL_SEEDS = [None, 90], [42, 43, 44]
TEST_LEVELS, TEST_SEEDS = [None, 80, 90], [45, 46, 47, 48, 49, 50, 51]
FEATURE_LEVELS = [None, 80, 90]

_original_save = ae.atomic_torch_save

EXPERIMENTS = {
    "R34-001": dict(backbone="resnet34", label="resnet34 IMAGENET1K_V1", width=512, atoms=2048, sparse_k=None,
                    heads=("linear", "dense"), build=lambda: resnet34(weights=ResNet34_Weights.IMAGENET1K_V1),
                    weights=ResNet34_Weights.IMAGENET1K_V1, own_transform=False),
    "R50V2-001": dict(backbone="resnet50v2", label="resnet50 IMAGENET1K_V2", width=2048, atoms=8192, sparse_k=2048,
                      heads=("linear", "dense", "sparse"), build=lambda: resnet50(weights=ResNet50_Weights.IMAGENET1K_V2),
                      weights=ResNet50_Weights.IMAGENET1K_V2, own_transform=True),
}
R18 = SimpleNamespace(name="resnet18", width=512, features=R18_FEATURES, build=lambda: resnet18(weights=sw.WEIGHTS))

# Set by configure(task).
X = None          # experiment config
BB = None         # backbone namespace for the task
EXT = OUT = ART = LOCK = None


def configure(task):
    global X, BB, EXT, OUT, ART, LOCK
    X = SimpleNamespace(**EXPERIMENTS[task], task=task)
    EXT, OUT, ART = RUN_ROOT / task, rg.ROOT / "runs" / task, ARTIFACTS / task
    LOCK = ARTIFACTS / f"{task}S" / "selected.json"
    BB = SimpleNamespace(name=X.backbone, width=X.width, features=EXT / "features", build=X.build)
    rg.OUT = OUT  # rg.append_results / rg.recorded use runs/<TASK>/results.csv


def use_backbone(bb):
    rg.FEATURES = bb.features


def published_top1():
    return X.weights.meta["_metrics"]["ImageNet-1K"]["acc@1"] / 100


class FrozenFeatures(nn.Module):
    """Frozen backbone ending at the pooled feature (mirrors baseline_head.FrozenFeatures)."""
    def __init__(self, build):
        super().__init__()
        backbone = build()
        self.teacher = backbone.fc.requires_grad_(False)
        backbone.fc = nn.Identity()
        self.backbone = backbone.requires_grad_(False).eval()

    def train(self, mode=True):
        super().train(mode)
        self.backbone.eval()
        return self

    @torch.no_grad()
    def features(self, images):
        return self.backbone(images)


@torch.no_grad()
def extract(model, source, indices, level, workers, device, transform=None):
    """run_grid.extract, with an optional replacement of ImageView's ResNet-18 V1 transform."""
    features, labels = [], []
    view = ImageView(source, indices, level)
    if transform is not None:
        view.transform = transform
    for step, (images, target) in enumerate(loader(view, rg.BATCH, workers, device), start=1):
        features.append(model.features(images.to(device, non_blocking=True)).float().cpu())
        labels.append(target)
        if step % 50 == 0:
            print(f"    {min(step * rg.BATCH, len(view)):,}/{len(view):,}", flush=True)
    return torch.cat(features), torch.cat(labels)


# ---------------------------------------------------------------- patches for sparse_workflow (as run_r50.py)
def make_new_parts(bb):
    def new_parts(cfg, n_classes):
        if cfg.init_sae or cfg.backbone_state or cfg.random_backbone:
            raise ValueError("run_backbone only supports fresh runs on a pretrained backbone.")
        backbone = bb.build()
        sae = ae.SparseDictionaryAE(bb.width, cfg.atoms, cfg.k, cfg.decoder_hidden, cfg.encoder_init)
        teacher_fc = backbone.fc.requires_grad_(False).eval()
        model = sw.LatentClassifier(backbone, sae.encoder, sae.center, sae.k, n_classes)
        return model, sae, teacher_fc
    return new_parts


def lean_save(checkpoint, path):
    path = Path(path)
    if path.name == "last.pt":
        return
    if path.name == "best.pt" and isinstance(checkpoint.get("model"), dict):
        checkpoint = dict(checkpoint, model={k: v for k, v in checkpoint["model"].items()
                                             if not k.startswith("backbone.")})
    _original_save(checkpoint, path)


@contextmanager
def patched(bb):
    saved = sw.new_parts, sw.atomic_torch_save
    sw.new_parts, sw.atomic_torch_save = make_new_parts(bb), lean_save
    try:
        yield
    finally:
        sw.new_parts, sw.atomic_torch_save = saved


# ---------------------------------------------------------------- linear trainer (copy of run_grid.train_linear)
def train_linear(part, cache, ids, level, seed, cfg, out, device, bb, lr, epochs):
    tr, ti, va, vi, split, digest = part
    train_data, val_data = cache.select(ti), cache.select(vi)
    torch.manual_seed(seed)
    teacher = bb.build().fc.requires_grad_(False).to(device)
    head = nn.Linear(bb.width, len(tr.classes)).to(device)
    with torch.no_grad():
        if cfg["fc_init"] == "original":
            rows = torch.as_tensor(ids, device=device)
            head.weight.copy_(teacher.weight[rows])
            head.bias.copy_(teacher.bias[rows])
        else:
            nn.init.xavier_uniform_(head.weight, gain=1.0)
            nn.init.zeros_(head.bias)
    optimizer = torch.optim.Adam(head.parameters(), lr=lr, weight_decay=cfg["weight_decay"])
    holder = SimpleNamespace(teacher=teacher, features=None)
    val_batches = loader(val_data, rg.BATCH, 0, device)
    protocol = {"kind": split, "holdout": rg.HOLDOUT, "seed": seed, "val_limit": 0, "digest": digest}
    history, best_score = [], (-1.0, float("-inf"))
    with run_writer(out):
        for epoch in range(1, epochs + 1):
            torch.manual_seed(seed + epoch)
            head.train()
            for features, labels in loader(train_data, rg.BATCH, 0, device, shuffle=True, seed=seed + epoch):
                features, labels = features.to(device), labels.to(device)
                optimizer.zero_grad(set_to_none=True)
                F.cross_entropy(head(features), labels).backward()
                optimizer.step()
            metrics = evaluate_linear(holder, head, val_batches, device, ids)
            history.append({"epoch": epoch, "validation": metrics})
            score = (metrics["top1"], -metrics["ce"])
            if score > best_score:
                best_score = score
                _original_save({"format": LINEAR_FORMAT, "head": head.state_dict(), "classes": list(tr.classes),
                                "reference_ids": ids, "compression_level": level, "epoch": epoch,
                                "protocol": protocol, "validation": metrics,
                                "settings": {"epochs": epochs, "batch_size": rg.BATCH, "lr": lr, **cfg}},
                               out / "best.pt")
        (out / "history.json").write_text(json.dumps(history, indent=2))


# ---------------------------------------------------------------- configs
def num(x):
    return "0" if x == 0 else f"{x:.0e}".replace("e-0", "e-").replace("e+0", "e")


def linear_cfg(lr, wd):
    return {"arm": "linear", "model": "linear", "atoms": 0, "k": 0, "fc_init": "xavier", "weight_decay": wd, "lr": lr}


def dict_cfg(arm, lr, w, atoms, k):
    return {"arm": arm, "model": arm, "atoms": atoms, "k": k, "fc_init": "xavier", "weight_decay": 0.0,
            "lr": lr, "reconstruction_weight": w, "dependency_weight": 0.0, "coherence_weight": 0.0}


def tag(cfg):
    if cfg["model"] == "linear":
        return f"lr{num(cfg['lr'])}_wd{num(cfg['weight_decay'])}"
    t = f"lr{num(cfg['lr'])}_w{cfg['reconstruction_weight']:g}"
    return t if cfg["model"] == "dense" else f"{t}_k{cfg['k']}"


def val_configs():
    out = []
    if "linear" in X.heads:
        out += [linear_cfg(lr, wd) for lr in LINEAR_LRS for wd in LINEAR_WDS]
    if "dense" in X.heads:
        out += [dict_cfg("dense", lr, w, X.atoms, X.atoms) for lr in DICT_LRS for w in DICT_WS]
    if "sparse" in X.heads:
        out += [dict_cfg("sparse", lr, w, X.atoms, X.sparse_k) for lr in DICT_LRS for w in DICT_WS]
    return out


def timing_cfg():
    return dict_cfg("dense", 1e-4, 10.0, X.atoms, X.atoms)


# ---------------------------------------------------------------- one training run (as run_r50.train_run)
def train_run(cfg, level, seed, device, run_dir, phase, bb):
    use_backbone(bb)
    done = run_dir / "done.json"
    if done.exists():
        return json.loads(done.read_text())
    if (run_dir / "best.pt").exists():
        raise ValueError(f"{run_dir} has a partial run (best.pt without done.json). Remove it and rerun.")
    part = rg.pool_split(seed)
    cache = rg.cache_for(part, level)
    width = cache.data.tensors[0].shape[1]
    if width != bb.width:
        raise ValueError(f"Cached features are {width}-d, expected {bb.width}-d for {bb.name}.")
    print(f"[{phase}] {bb.name} {cfg['arm']} {tag(cfg)} M={cfg['atoms']} k={cfg['k']} epochs={EPOCHS} "
          f"{rg.level_name(level)} seed {seed}", flush=True)
    start = time.time()
    if cfg["model"] == "linear":
        ids = rg.reference_ids(part[0].classes, "auto")
        lin = {k: cfg[k] for k in ("model", "atoms", "k", "fc_init", "weight_decay")}
        train_linear(part, cache, ids, level, seed, lin, run_dir, device, bb, cfg["lr"], EPOCHS)
        raw = json.loads((run_dir / "history.json").read_text())
        history = [{"epoch": r["epoch"], "train_loss": None, "train_ce": None,
                    "val_top1": r["validation"]["top1"], "val_ce": r["validation"]["ce"],
                    "val_backbone_top1": r["validation"].get("backbone_top1")} for r in raw]
    else:
        weights = {k: cfg[k] for k in ("reconstruction_weight", "dependency_weight", "coherence_weight")}
        settings = Settings(data=str(rg.POOL.resolve()), train_limit=0, val_limit=0, holdout=rg.HOLDOUT, seed=seed,
                            atoms=cfg["atoms"], k=cfg["k"], compression_level=level, batch_size=rg.BATCH,
                            lr=cfg["lr"], encoder_init="he", fc_init=cfg["fc_init"], cache="memory", **weights)
        with patched(bb):
            raw = sw.train(settings, run_dir, EPOCHS, 0, device, partitions=part, fold_cache=cache)
        history = [{"epoch": r["epoch"], "train_loss": r["train"]["loss"], "train_ce": r["train"]["ce"],
                    "train_mse": r["train"].get("feature_mse"), "val_top1": r["validation"]["top1"],
                    "val_ce": r["validation"]["ce"], "val_backbone_top1": r["validation"].get("backbone_top1"),
                    "val_active_per_image": r["validation"].get("active_per_image")}
                   for r in raw]
        (run_dir / "history.json").write_text(json.dumps(raw, indent=2))
    best = torch.load(run_dir / "best.pt", map_location="cpu", weights_only=True)
    summary = {"head": f"{cfg['arm']}-{tag(cfg)}", **cfg, "backbone": bb.name, "feature_width": bb.width,
               "epochs": EPOCHS, "train_level": rg.level_name(level), "seed": seed, "phase": phase,
               "split_digest": best["protocol"]["digest"], "best_epoch": best["epoch"],
               "val_top1": best["validation"]["top1"], "val_ce": best["validation"]["ce"],
               "run_root": RUN_ROOT.as_posix(), "run_dir": run_dir.relative_to(RUN_ROOT).as_posix(),
               "train_seconds": round(time.time() - start, 1), "history": history}
    done.write_text(json.dumps(summary, indent=2))
    last = run_dir / "last.pt"
    if last.exists():
        last.unlink()
    mirror = OUT / run_dir.relative_to(EXT) / "done.json"
    mirror.parent.mkdir(parents=True, exist_ok=True)
    mirror.write_text(json.dumps(summary, indent=2))
    return summary


# ---------------------------------------------------------------- head-only scorer (as run_r50.head_fn)
def head_fn(best_path, model, device):
    state = torch.load(best_path, map_location="cpu", weights_only=True)
    if model == "linear":
        w = state["head"]["weight"]
        head = nn.Linear(w.shape[1], w.shape[0])
        head.load_state_dict(state["head"])
        return head.to(device).eval()
    m = state["model"]
    enc = nn.Linear(m["encoder.weight"].shape[1], m["encoder.weight"].shape[0])
    enc.load_state_dict({"weight": m["encoder.weight"], "bias": m["encoder.bias"]})
    fc = nn.Linear(m["fc.weight"].shape[1], m["fc.weight"].shape[0])
    fc.load_state_dict({"weight": m["fc.weight"], "bias": m["fc.bias"]})
    enc, fc, center, k = enc.to(device).eval(), fc.to(device).eval(), m["center"].to(device), state["k"]
    return lambda f: fc(ae.sparse_codes(f, center, enc, k))


def test_run(summary, level, device, done_rows):
    best_path = RUN_ROOT / summary["run_dir"] / "best.pt"
    fn, rows = None, []
    for eval_level in dict.fromkeys([None, level]):
        key = (summary["phase"], summary["run_dir"], "imagenetv2", rg.level_name(eval_level))
        if key in done_rows:
            continue
        fn = fn or head_fn(best_path, summary["model"], device)
        rows.append({**summary, "eval_set": "imagenetv2", "eval_level": rg.level_name(eval_level),
                     **rg.score(fn, rg.test_features(eval_level), device)})
    rg.append_results(rows)


# ---------------------------------------------------------------- phase 0
def cmd_sanity18(args, device):
    use_backbone(R18)
    report = {"S1_training": [], "S1_stripped_checkpoint": None, "S2_scorer": []}
    checks = [(linear_cfg(3e-4, 1e-3), FAIR / "val/linear/lr3e-4_wd1e-3/source/seed42"),
              (dict_cfg("dense", 1e-4, 10.0, 2048, 2048), FAIR / "val/dense/w10/source/seed42")]
    keys = ("split_digest", "best_epoch", "val_top1", "val_ce")
    for cfg, ref_dir in checks:
        s = train_run(cfg, None, 42, device, EXT / "sanity18" / cfg["arm"] / tag(cfg) / "source" / "seed42",
                      f"{X.task.lower()}-sanity18", R18)
        ref = json.loads((ref_dir / "done.json").read_text())
        hist_new = [(h["epoch"], h["val_top1"], h["val_ce"]) for h in s["history"]]
        hist_ref = [(h["epoch"], h["val_top1"], h["val_ce"]) for h in ref["history"]]
        report["S1_training"].append({
            "arm": cfg["arm"], "config": tag(cfg), "new": {k: s[k] for k in keys}, "fair001": {k: ref[k] for k in keys},
            "summary_identical": all(s[k] == ref[k] for k in keys), "epochs": len(hist_new),
            "history_identical": hist_new == hist_ref})
    new_path = EXT / "sanity18/dense/lr1e-4_w10/source/seed42/best.pt"
    new = torch.load(new_path, map_location="cpu", weights_only=True)
    old = torch.load(FAIR / "val/dense/w10/source/seed42/best.pt", map_location="cpu", weights_only=True)
    head_keys = sorted(k for k in old["model"] if not k.startswith("backbone."))
    test_src = rg.test_features(None)
    s_new = rg.score(head_fn(new_path, "dense", device), test_src, device)
    s_old = rg.score(head_fn(FAIR / "val/dense/w10/source/seed42/best.pt", "dense", device), test_src, device)
    report["S1_stripped_checkpoint"] = {
        "no_backbone_keys_in_new": not any(k.startswith("backbone.") for k in new["model"]),
        "tensors_identical": sorted(new["model"]) == head_keys and all(torch.equal(new["model"][k], old["model"][k])
                                                                         for k in head_keys),
        "epoch_identical": new["epoch"] == old["epoch"], "scores_identical": s_new == s_old,
        "imagenetv2_source_new": s_new, "imagenetv2_source_fair001": s_old}
    with open(FAIR / "results.csv", newline="", encoding="utf-8") as f:
        fair_rows = list(csv.DictReader(f))
    for model, cfg_tag in (("linear", "lr3e-4_wd1e-3"), ("dense", "w10")):
        for train_level in ("source", "L080"):
            run_dir = f"runs/FAIR-001/test/{model}/{cfg_tag}/{train_level}/seed45"
            fn = head_fn(rg.ROOT / run_dir / "best.pt", model, device)
            for r in [r for r in fair_rows if r["run_dir"] == run_dir and r["eval_set"] == "imagenetv2"]:
                level = None if r["eval_level"] == "source" else int(r["eval_level"][1:])
                got = rg.score(fn, rg.test_features(level), device)
                ref = {k: float(r[k]) for k in ("top1", "top5", "ce")}
                report["S2_scorer"].append({
                    "run_dir": run_dir, "eval_level": r["eval_level"], "new": got, "fair001": ref,
                    "top1_top5_identical": got["top1"] == ref["top1"] and got["top5"] == ref["top5"],
                    "ce_abs_diff": abs(got["ce"] - ref["ce"]), "ce_ok": abs(got["ce"] - ref["ce"]) <= 1e-6})
    s1 = all(c["summary_identical"] and c["history_identical"] and c["epochs"] == EPOCHS for c in report["S1_training"])
    st = report["S1_stripped_checkpoint"]
    s1 = s1 and st["no_backbone_keys_in_new"] and st["tensors_identical"] and st["scores_identical"]
    # 2 source-trained checkpoints x 1 eval level + 2 L080-trained checkpoints x 2 eval levels = 6 rows.
    s2 = len(report["S2_scorer"]) == 6 and all(c["top1_top5_identical"] and c["ce_ok"] for c in report["S2_scorer"])
    report.update(S1_pass=s1, S2_pass=s2)
    (OUT / "sanity18.json").write_text(json.dumps(report, indent=2))
    print(json.dumps(report, indent=2), flush=True)
    if not (s1 and s2):
        raise SystemExit("Phase 0 sanity FAILED; no training on the new backbone may run.")


def task_transform():
    return X.weights.transforms() if X.own_transform else None


def cmd_features(args, device):
    use_backbone(BB)
    BB.features.mkdir(parents=True, exist_ok=True)
    tr = rg.pool_split(42)[0]
    classes, ids = tr.classes, reference_ids(tr.classes, "auto")
    pool_ids = range(len(tr.labels))
    pool_digest = rg.keys_digest(tr, pool_ids)
    test_source, test_idx = evaluation_split(str(rg.TEST.resolve()), classes,
                                             {"folds": 0, "seed": 42, "holdout": rg.HOLDOUT},
                                             "single-pool holdout", 0, True, ids)
    test_digest = rg.keys_digest(test_source, test_idx)
    model = FrozenFeatures(BB.build).to(device).eval()
    transform = task_transform()
    print(f"Backbone {X.label}; transform: {transform if transform is not None else 'ImageView default (ResNet-18 V1)'}",
          flush=True)
    for level in FEATURE_LEVELS:
        for kind, source, indices, digest in (("pool", tr, pool_ids, pool_digest),
                                              ("test", test_source, test_idx, test_digest)):
            path = BB.features / f"{kind}_{rg.level_name(level)}.pt"
            if path.exists():
                print(f"{path.name} exists, skipping", flush=True)
                continue
            start = time.time()
            print(f"Extracting {X.backbone} {kind} features at {rg.level_name(level)} ({len(indices):,} images)", flush=True)
            feats, labels = extract(model, source, indices, level, args.workers, device, transform)
            _original_save({"features": feats, "labels": labels, "level": level, "keys_digest": digest,
                            "classes": classes, "seconds": time.time() - start, "backbone": X.label,
                            "transform": str(transform) if transform is not None else "ImageView default"}, path)
            print(f"  saved {path.name} in {time.time() - start:.0f} s", flush=True)


def fair_digests():
    out = {}
    for p in FAIR.glob("*/*/*/*/seed*/done.json"):
        d = json.loads(p.read_text())
        out.setdefault(d["seed"], set()).add(d["split_digest"])
    return out


def cmd_reference(args, device):
    use_backbone(BB)
    teacher = BB.build().fc.to(device).eval()
    tr = rg.pool_split(42)[0]
    rows_ids = torch.as_tensor(reference_ids(tr.classes, "auto"), device=device)
    logits = lambda f: teacher(f).index_select(1, rows_ids)  # noqa: E731
    out = {"backbone": X.label, "published_top1": published_top1(), "pool": {}, "imagenetv2": {},
           "val_split_backbone_top1": {}, "split_digests": {}, "key_digests": {}, "feature_scale": {}}
    for level in FEATURE_LEVELS:
        out["pool"][rg.level_name(level)] = rg.score(logits, rg.pool_features(level), device)
        out["imagenetv2"][rg.level_name(level)] = rg.score(logits, rg.test_features(level), device)
    top1 = out["pool"]["source"]["top1"]
    out["S3_pool_source_top1"] = top1
    out["S3_pass"] = abs(top1 - published_top1()) <= 0.001
    for kind in ("pool", "test"):
        a = torch.load(BB.features / f"{kind}_source.pt", weights_only=True)
        b = torch.load(R18_FEATURES / f"{kind}_source.pt", weights_only=True)
        out["key_digests"][kind] = {"new": a["keys_digest"], "r18": b["keys_digest"],
                                    "equal": a["keys_digest"] == b["keys_digest"]
                                    and torch.equal(a["labels"], b["labels"]) and a["classes"] == b["classes"]}
    fair = fair_digests()
    pool_src = rg.pool_features(None)
    for seed in VAL_SEEDS + TEST_SEEDS:
        part = rg.pool_split(seed)
        vi = torch.as_tensor(part[3], dtype=torch.long)
        out["split_digests"][seed] = {"digest": part[5], "fair001": sorted(fair.get(seed, [])),
                                      "equal": fair.get(seed) == {part[5]}}
        out["val_split_backbone_top1"][seed] = rg.score(
            logits, {"features": pool_src["features"][vi], "labels": pool_src["labels"][vi]}, device)["top1"]
    out["S4_pass"] = (all(v["equal"] for v in out["key_digests"].values())
                      and all(v["equal"] for v in out["split_digests"].values()))
    for name, folder in (("resnet18", R18_FEATURES), (X.backbone, BB.features)):
        f = torch.load(folder / "pool_source.pt", weights_only=True)["features"].double()
        out["feature_scale"][name] = {"dim": f.shape[1], "mean_per_dim_variance": f.var(0).mean().item(),
                                      "mean_square": f.pow(2).mean().item()}
    (OUT / "reference.json").write_text(json.dumps(out, indent=2))
    print(json.dumps(out, indent=2), flush=True)
    if not (out["S3_pass"] and out["S4_pass"]):
        raise SystemExit("Phase 0 S3/S4 FAILED; no training on the new backbone may run.")


def check_phase0():
    s18 = json.loads((OUT / "sanity18.json").read_text())
    ref = json.loads((OUT / "reference.json").read_text())
    if not (s18["S1_pass"] and s18["S2_pass"] and ref["S3_pass"] and ref["S4_pass"]):
        raise SystemExit("Phase 0 has not passed; no training on the new backbone may run.")


# ---------------------------------------------------------------- phases A and B
def cmd_val(args, device):
    check_phase0()
    configs = [c for c in val_configs() if c["arm"] in args.arms]
    (OUT / "settings_val.json").write_text(json.dumps(
        {"task": X.task, "backbone": X.label, "configs": configs, "epochs": EPOCHS, "batch": rg.BATCH,
         "levels": [rg.level_name(x) for x in VAL_LEVELS], "seeds": VAL_SEEDS, "run_root": EXT.as_posix(),
         "test_evaluation": "none (validation only)", "timing_run": tag(timing_cfg()) + " source seed42"}, indent=2))
    t = timing_cfg()
    s = train_run(t, None, 42, device, EXT / "val" / "dense" / tag(t) / "source" / "seed42", f"{X.task.lower()}-val", BB)
    print(f"TIMING dense {tag(t)} source seed42: {s['train_seconds']} s", flush=True)
    if args.timing_only:
        return
    for seed in args.seeds or VAL_SEEDS:
        for level in VAL_LEVELS:
            for cfg in configs:
                run_dir = EXT / "val" / cfg["arm"] / tag(cfg) / rg.level_name(level) / f"seed{seed}"
                train_run(cfg, level, seed, device, run_dir, f"{X.task.lower()}-val", BB)
    print("phase A finished", flush=True)


def cmd_test(args, device):
    check_phase0()
    if not LOCK.exists():
        raise SystemExit(f"{LOCK} is missing: the selection must be locked before phase B.")
    selected = json.loads(LOCK.read_text())
    (OUT / "settings_test.json").write_text(json.dumps(
        {"task": X.task, "backbone": X.label, "selected": selected, "levels": [rg.level_name(x) for x in TEST_LEVELS],
         "seeds": TEST_SEEDS, "run_root": EXT.as_posix(),
         "test": "ImageNetV2 matched-frequency, eval at source and at the training level"}, indent=2))
    use_backbone(BB)
    done_rows = rg.recorded()
    for seed in args.seeds or TEST_SEEDS:
        for level in TEST_LEVELS:
            for arm in X.heads:
                cfg = selected[arm]["config"]
                run_dir = EXT / "test" / arm / tag(cfg) / rg.level_name(level) / f"seed{seed}"
                summary = train_run(cfg, level, seed, device, run_dir, f"{X.task.lower()}-test", BB)
                use_backbone(BB)
                test_run(summary, level, device, done_rows)
    print("phase B finished", flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("task", choices=sorted(EXPERIMENTS))
    parser.add_argument("phase", choices=("sanity18", "features", "reference", "val", "test"))
    parser.add_argument("--arms", nargs="+", default=["linear", "dense", "sparse"], choices=["linear", "dense", "sparse"])
    parser.add_argument("--seeds", type=int, nargs="+", default=None)
    parser.add_argument("--timing-only", action="store_true")
    parser.add_argument("--workers", type=int, default=4)
    parser.add_argument("--device", default="cuda")
    args = parser.parse_args()
    configure(args.task)
    device = torch.device(args.device)
    OUT.mkdir(parents=True, exist_ok=True)
    EXT.mkdir(parents=True, exist_ok=True)
    {"sanity18": cmd_sanity18, "features": cmd_features, "reference": cmd_reference,
     "val": cmd_val, "test": cmd_test}[args.phase](args, device)


if __name__ == "__main__":
    main()

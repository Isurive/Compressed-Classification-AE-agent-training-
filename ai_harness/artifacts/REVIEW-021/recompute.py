"""REVIEW-021 independent recomputation for R50-001 / R50-001S (reviewer-20261130-g).

Does NOT import the task's analysis scripts (analyze_val.py / analyze.py) or src/run_r50.py.
Reads only data files. Standard library + torch (CPU) for the optional feature/checkpoint re-scoring.

    python -B ai_harness/artifacts/REVIEW-021/recompute.py   (from Final Project)

Writes recompute.json next to this file and prints a summary.
"""
import csv
import hashlib
import json
import math
import statistics
from collections import defaultdict
from pathlib import Path

ROOT = Path(__file__).resolve().parents[3]
HERE = Path(__file__).resolve().parent
R50 = ROOT / "runs" / "R50-001"
EXT = Path("C:/Users/ericw/ai360_runs")
FAIR = ROOT / "runs" / "FAIR-001"
SEED001 = ROOT / "runs" / "SEED-001"
OUT = {}


# ------------------------------------------------------------ Student t via regularized incomplete beta
def betacf(a, b, x, itmax=500, eps=1e-15):
    qab, qap, qam = a + b, a + 1, a - 1
    c, d = 1.0, 1 - qab * x / qap
    d = 1 / (d if abs(d) > 1e-300 else 1e-300)
    h = d
    for m in range(1, itmax + 1):
        m2 = 2 * m
        aa = m * (b - m) * x / ((qam + m2) * (a + m2))
        d = 1 + aa * d
        d = 1 / (d if abs(d) > 1e-300 else 1e-300)
        c = 1 + aa / c if abs(1 + aa / c) > 1e-300 else 1e-300
        h *= d * c
        aa = -(a + m) * (qab + m) * x / ((a + m2) * (qap + m2))
        d = 1 + aa * d
        d = 1 / (d if abs(d) > 1e-300 else 1e-300)
        c = 1 + aa / c if abs(1 + aa / c) > 1e-300 else 1e-300
        de = d * c
        h *= de
        if abs(de - 1) < eps:
            break
    return h


def betai(a, b, x):
    if x <= 0:
        return 0.0
    if x >= 1:
        return 1.0
    bt = math.exp(math.lgamma(a + b) - math.lgamma(a) - math.lgamma(b) + a * math.log(x) + b * math.log(1 - x))
    if x < (a + 1) / (a + b + 2):
        return bt * betacf(a, b, x) / a
    return 1 - bt * betacf(b, a, 1 - x) / b


def p_two(t, df):
    if math.isinf(t):
        return 0.0
    return betai(df / 2, 0.5, df / (df + t * t))


def t_crit(df, alpha=0.05):
    lo, hi = 0.0, 50.0
    for _ in range(200):
        mid = (lo + hi) / 2
        if p_two(mid, df) > alpha:
            lo = mid
        else:
            hi = mid
    return (lo + hi) / 2


T6, T5 = t_crit(6), t_crit(5)
OUT["t_crit"] = {"df6": T6, "df5": T5}


def paired(xs, tc):
    n = len(xs)
    m, sd = statistics.mean(xs), statistics.stdev(xs)
    se = sd / math.sqrt(n)
    t = m / se if se > 0 else float("inf")
    return {"n": n, "mean_pp": 100 * m, "sd_pp": 100 * sd, "ci_pp": [100 * (m - tc * se), 100 * (m + tc * se)],
            "pos": sum(x > 0 for x in xs), "neg": sum(x < 0 for x in xs), "p": p_two(t, n - 1)}


def reading(st, tol_pp):
    mean, lo, hi = st["mean_pp"], st["ci_pp"][0], st["ci_pp"][1]
    if mean < tol_pp and hi < tol_pp:
        return "holds"
    if mean < tol_pp and hi >= tol_pp:
        return "holds on average, not shown"
    if mean >= tol_pp and lo < tol_pp:
        return "does not hold on average"
    if lo >= tol_pp:
        return "shown not to hold"
    return "UNCLASSIFIED"


ORDER = ["holds", "holds on average, not shown", "does not hold on average", "shown not to hold"]

# ------------------------------------------------------------ 0. done.json copies equal the originals
mism, n_pairs = [], 0
for p in R50.rglob("done.json"):
    rel = p.relative_to(R50)
    orig = EXT / "R50-001" / rel
    n_pairs += 1
    if not orig.exists() or hashlib.sha256(orig.read_bytes()).digest() != hashlib.sha256(p.read_bytes()).digest():
        mism.append(str(rel))
OUT["done_copies"] = {"pairs": n_pairs, "mismatches": mism}

# ------------------------------------------------------------ 1. Phase A selection (from val done.json)
val = [json.loads(p.read_text()) for p in (R50 / "val").rglob("done.json")]
groups = defaultdict(dict)
digests = defaultdict(set)
unstable = []
full_hist = 0
for d in val:
    key = (d["arm"], d["lr"], d["weight_decay"] if d["arm"] == "linear" else d["reconstruction_weight"])
    groups[key][(d["train_level"], d["seed"])] = d
    digests[d["seed"]].add(d["split_digest"])
    full_hist += len(d["history"]) == 20
    assert d["phase"] == "r50-val" and d["backbone"] == "resnet50" and d["feature_width"] == 2048
    if d["arm"] == "dense":
        L = [e["train_loss"] for e in d["history"]]
        if any(b > 1.05 * a for a, b in zip(L, L[1:])):
            unstable.append((d["lr"], d["reconstruction_weight"], d["train_level"], d["seed"]))
CELLS = [(lv, s) for lv in ("source", "L090") for s in (42, 43, 44)]
fair_val_dig = defaultdict(set)
for p in (FAIR / "val").rglob("done.json"):
    d = json.loads(p.read_text())
    fair_val_dig[d["seed"]].add(d["split_digest"])
phaseA = {"runs": len(val), "full_histories": full_hist,
          "settings_per_arm": {a: sum(k[0] == a for k in groups) for a in ("linear", "dense")},
          "cells_complete": all(set(g) == set(CELLS) for g in groups.values()),
          "digests_per_seed": {s: len(v) for s, v in digests.items()},
          "digests_equal_fair001_val": all(digests[s] == fair_val_dig[s] for s in (42, 43, 44)),
          "unstable_dense": len(unstable), "unstable_lrs": sorted({u[0] for u in unstable}), "arms": {}}
GRID = {"linear": ([1e-3, 3e-4, 1e-4], [1e-4, 1e-3, 1e-2]), "dense": ([3e-4, 1e-4, 3e-5], [3.0, 10.0, 30.0])}
ref = json.loads((R50 / "reference.json").read_text())
bb_max, bb_n = 0.0, 0
for d in val:
    if d["train_level"] == "source":
        for e in d["history"]:
            bb_n += 1
            bb_max = max(bb_max, abs(e["val_backbone_top1"] - ref["val_split_backbone_top1"][str(d["seed"])]) * 5000)
phaseA["backbone_top1_records"] = bb_n
phaseA["backbone_top1_max_diff_images"] = round(bb_max, 6)
for arm in ("linear", "dense"):
    tab = {}
    for key, g in groups.items():
        if key[0] != arm:
            continue
        runs = [g[c] for c in CELLS]
        tab[key] = {"accs": [r["val_top1"] for r in runs], "mean": statistics.mean(r["val_top1"] for r in runs),
                    "ce": statistics.mean(r["val_ce"] for r in runs),
                    "med_ep": statistics.median(r["best_epoch"] for r in runs)}
    ranked = sorted(tab, key=lambda k: (-tab[k]["mean"], tab[k]["ce"]))
    best, second = ranked[0], ranked[1]
    lrs, knob = GRID[arm]
    flags = []
    if best[1] in (min(lrs), max(lrs)):
        flags.append("lr edge")
    if best[2] in (min(knob), max(knob)):
        flags.append("wd edge" if arm == "linear" else "w edge")
    if tab[best]["med_ep"] >= 19:
        flags.append("budget binds")
    ru = paired([a - b for a, b in zip(tab[second]["accs"], tab[best]["accs"])], T5)
    phaseA["arms"][arm] = {"c_star": list(best), "mean_val_top1_pct": 100 * tab[best]["mean"],
                           "mean_val_ce": tab[best]["ce"], "median_best_epoch": tab[best]["med_ep"], "flags": flags,
                           "runner_up": list(second), "runner_up_minus_cstar": ru,
                           "margin_pp": 100 * (tab[best]["mean"] - tab[second]["mean"]),
                           "tie_at_top": tab[best]["mean"] == tab[second]["mean"]}
    phaseA[arm + "_table"] = {str(k): round(100 * v["mean"], 3) for k, v in tab.items()}
    phaseA["arms"][arm]["_accs"] = tab[best]["accs"]
expl = paired([a - b for a, b in zip(phaseA["arms"]["dense"].pop("_accs"), phaseA["arms"]["linear"].pop("_accs"))], T5)
phaseA["exploratory_dense_minus_linear"] = expl
OUT["phaseA"] = phaseA

# selected.json agreement
sel = json.loads((ROOT / "ai_harness/artifacts/R50-001S/selected.json").read_text())
OUT["selected_json_agrees"] = {
    "linear": (sel["linear"]["config"]["lr"], sel["linear"]["config"]["weight_decay"]) == tuple(phaseA["arms"]["linear"]["c_star"][1:]),
    "dense": (sel["dense"]["config"]["lr"], sel["dense"]["config"]["reconstruction_weight"]) == tuple(phaseA["arms"]["dense"]["c_star"][1:]),
    "flags_linear": sel["linear"]["flags"] == phaseA["arms"]["linear"]["flags"],
    "flags_dense": sel["dense"]["flags"] == phaseA["arms"]["dense"]["flags"]}

# ------------------------------------------------------------ 2. Phase B from results.csv
rows = list(csv.DictReader(open(R50 / "results.csv", encoding="utf-8")))
keys = [(r["run_dir"], r["eval_level"]) for r in rows]
top1 = defaultdict(dict)        # head -> (train_level, seed) -> ImageNetV2-source top1
trainlvl = defaultdict(dict)
top5 = defaultdict(dict)
for r in rows:
    assert r["phase"] == "r50-test" and r["eval_set"] == "imagenetv2"
    head = r["model"]
    cell = (r["train_level"], int(r["seed"]))
    if r["eval_level"] == "source":
        top1[head][cell] = float(r["top1"])
        top5[head][cell] = float(r["top5"])
    if r["eval_level"] == r["train_level"]:
        trainlvl[head][cell] = float(r["top1"])
tags = {m: {Path(r["run_dir"]).parts[3] for r in rows if r["model"] == m} for m in ("linear", "dense")}
LV, SEEDS = ["source", "L080", "L090"], list(range(45, 52))
# phase-B done.json checks
pb = {}
s001 = defaultdict(set)
for r in csv.DictReader(open(SEED001 / "results.csv", encoding="utf-8")):
    s001[int(r["seed"])].add(r["split_digest"])
for head in ("linear", "dense"):
    cfg = sel[head]["config"]
    eps, dig, inst, nb = [], defaultdict(set), 0, 0
    for p in (R50 / "test" / head).rglob("done.json"):
        d = json.loads(p.read_text())
        nb += 1
        assert all(d[k] == v for k, v in cfg.items()), (p, "config differs from lock")
        assert len(d["history"]) == 20
        eps.append(d["best_epoch"])
        dig[d["seed"]].add(d["split_digest"])
        if head == "dense":
            L = [e["train_loss"] for e in d["history"]]
            inst += any(b > 1.05 * a for a, b in zip(L, L[1:]))
    pb[head] = {"runs": nb, "tag": sorted(tags[head]), "median_epoch": statistics.median(eps),
                "ge19": sum(e >= 19 for e in eps), "le2": sum(e <= 2 for e in eps), "unstable": inst,
                "digests_eq_seed001": all(dig[s] == s001[s] for s in SEEDS)}
OUT["phaseB_checks"] = {"rows": len(rows), "unique_keys": len(set(keys)), **pb}


def cost(h, lv):
    return paired([top1[h][("source", s)] - top1[h][(lv, s)] for s in SEEDS], T6)


fam = {"P1": cost("linear", "L080"), "P2": cost("linear", "L090"), "P3": cost("dense", "L080"), "P4": cost("dense", "L090")}
order = sorted(fam, key=lambda k: fam[k]["p"])
run = 0.0
for i, k in enumerate(order):
    run = max(run, min(1.0, (4 - i) * fam[k]["p"]))
    fam[k]["p_holm"] = run
read = {"1_L080_1.0": {"linear": reading(fam["P1"], 1.0), "dense": reading(fam["P3"], 1.0)},
        "3_L080_0.5": {"linear": reading(fam["P1"], 0.5), "dense": reading(fam["P3"], 0.5)},
        "4_L090_1.0": {"linear": reading(fam["P2"], 1.0), "dense": reading(fam["P4"], 1.0)}}
read["2_headline"] = ORDER[max(ORDER.index(v) for v in read["1_L080_1.0"].values())]
s1 = paired([statistics.mean(top1["dense"][(lv, s)] - top1["linear"][(lv, s)] for lv in LV) for s in SEEDS], T6)
per_level = {lv: paired([top1["dense"][(lv, s)] - top1["linear"][(lv, s)] for s in SEEDS], T6) for lv in LV}
means = {h: {lv: 100 * statistics.mean(top1[h][(lv, s)] for s in SEEDS) for lv in LV} for h in ("linear", "dense")}
OUT["phaseB"] = {"family_P": fam, "holm_order": order, "readings": read, "S1": s1, "per_level_dense_minus_linear": per_level,
                 "means_pct": means,
                 "top5_source_pct": {h: 100 * statistics.mean(top5[h][("source", s)] for s in SEEDS) for h in top5},
                 "train_level_eval_pct": {h: {lv: 100 * statistics.mean(trainlvl[h][(lv, s)] for s in SEEDS)
                                              for lv in ("L080", "L090")} for h in trainlvl}}

# ------------------------------------------------------------ 3. Exploratory R50 - R18 spot check (FAIR-001)
f18 = defaultdict(dict)
for r in csv.DictReader(open(FAIR / "results.csv", encoding="utf-8")):
    parts = Path(r["run_dir"]).parts
    if r["phase"] != "fair-test" or r["eval_level"] != "source":
        continue
    if (parts[3], parts[4]) in (("linear", "lr3e-4_wd1e-3"), ("dense", "w10")):
        f18[parts[3]][(r["train_level"], int(r["seed"]))] = float(r["top1"])
expl_b = {}
for h in ("linear", "dense"):
    expl_b[h] = {
        "R18_means_pct": {lv: 100 * statistics.mean(f18[h][(lv, s)] for s in SEEDS) for lv in LV},
        "backbone_effect": {lv: paired([top1[h][(lv, s)] - f18[h][(lv, s)] for s in SEEDS], T6)["mean_pp"] for lv in LV},
        "cost_diff": {lv: paired([(top1[h][("source", s)] - top1[h][(lv, s)]) - (f18[h][("source", s)] - f18[h][(lv, s)])
                                  for s in SEEDS], T6) for lv in ("L080", "L090")},
        "R18_cost": {lv: paired([f18[h][("source", s)] - f18[h][(lv, s)] for s in SEEDS], T6)["mean_pp"] for lv in ("L080", "L090")},
        "retention_R50_pct": {lv: 100 * means[h][lv] / means[h]["source"] for lv in ("L080", "L090")}}
s1_r18 = paired([statistics.mean(f18["dense"][(lv, s)] - f18["linear"][(lv, s)] for lv in LV) for s in SEEDS], T6)
expl_b["R18_dense_minus_linear_pooled"] = s1_r18
OUT["exploratory"] = expl_b

# ------------------------------------------------------------ 4. S3 + feature scale + re-scoring (CPU, torch)
try:
    import torch
    import torch.nn.functional as F

    feat_dir = EXT / "R50-001" / "features"
    wn = (ROOT / "src" / "imagenet1k_wnids.txt").read_text().splitlines()
    lookup = {w: i for i, w in enumerate(wn)}
    sd = torch.load(Path.home() / ".cache/torch/hub/checkpoints/resnet50-0676ba61.pth", map_location="cpu",
                    weights_only=True)
    W, b = sd["fc.weight"].double(), sd["fc.bias"].double()

    def score(logits, labels):
        top = logits.topk(5, 1).indices
        return {"top1": (top[:, 0] == labels).double().mean().item(),
                "top5": (top == labels[:, None]).any(1).double().mean().item(),
                "ce": F.cross_entropy(logits.double(), labels).item()}

    s3 = {}
    feats = {}
    for kind in ("pool", "test"):
        for lv in LV:
            blob = torch.load(feat_dir / f"{kind}_{lv}.pt", map_location="cpu", weights_only=True)
            ids = torch.tensor([lookup[c] for c in blob["classes"]])
            f, y = blob["features"].double(), blob["labels"]
            s3[f"{kind}_{lv}"] = score((f @ W.T + b)[:, ids], y)["top1"] * 100
            if kind == "test":
                feats[lv] = (blob["features"], y)
            if kind == "pool" and lv == "source":
                s3["pool_identity_ids"] = bool(torch.equal(ids, torch.arange(1000)))
                s3["scale_r50"] = {"mean_per_dim_var": f.var(0).mean().item(), "mean_sq": f.pow(2).mean().item()}
            del blob
    f18s = torch.load(ROOT / "runs/GRID-001/features/pool_source.pt", map_location="cpu", weights_only=True)["features"].double()
    s3["scale_r18"] = {"mean_per_dim_var": f18s.var(0).mean().item(), "mean_sq": f18s.pow(2).mean().item()}
    del f18s
    s3["reference_json"] = {"pool_source": 100 * ref["pool"]["source"]["top1"],
                            "imagenetv2": {lv: 100 * ref["imagenetv2"][lv]["top1"] for lv in LV}}
    OUT["S3"] = s3

    # CPU re-score a few phase-B best.pt files on ImageNetV2 (independent head reconstruction)
    picks = [("linear", "lr1e-4_wd1e-3", "source", 45), ("linear", "lr1e-4_wd1e-3", "L080", 51),
             ("dense", "lr3e-5_w30", "source", 45), ("dense", "lr3e-5_w30", "L090", 48)]
    rs = []
    by = {(r["run_dir"], r["eval_level"]): r for r in rows}
    for head, tg, lv, s in picks:
        rd = f"R50-001/test/{head}/{tg}/{lv}/seed{s}"
        st = torch.load(EXT / rd / "best.pt", map_location="cpu", weights_only=True)
        for ev in dict.fromkeys(["source", lv]):
            x, y = feats[ev]
            x = x.float()
            with torch.no_grad():
                if head == "linear":
                    logits = x @ st["head"]["weight"].T + st["head"]["bias"]
                    nkeys = None
                else:
                    m = st["model"]
                    z = (x - m["center"]) @ m["encoder.weight"].T + m["encoder.bias"]
                    k = st["k"]
                    if k >= z.shape[1]:
                        code = z.relu()
                    else:
                        v, i = z.topk(k, 1)
                        code = torch.zeros_like(z).scatter(1, i, v.relu())
                    logits = code @ m["fc.weight"].T + m["fc.bias"]
                    nkeys = sorted(m)
            got = score(logits, y)
            want = by[(rd, ev)]
            rs.append({"run": rd, "eval": ev, "got": got, "csv": {k: float(want[k]) for k in ("top1", "top5", "ce")},
                       "top1_eq": abs(got["top1"] - float(want["top1"])) < 1e-12,
                       "top5_eq": abs(got["top5"] - float(want["top5"])) < 1e-12,
                       "ce_absdiff": abs(got["ce"] - float(want["ce"])), "keys": nkeys})
    OUT["rescore"] = rs
except Exception as exc:  # torch optional
    OUT["torch_error"] = repr(exc)

(HERE / "recompute.json").write_text(json.dumps(OUT, indent=2, default=str) + "\n")
print(json.dumps(OUT, indent=1, default=str))

"""REVIEW-026 independent recomputation for R34-001 / R34-001S (reviewer-20261130-m).

Written from the pre-registered rules in ai_harness/artifacts/R34-001/task.json, without importing the task's
scripts. Uses numpy and mpmath (exact regularized incomplete beta) for the t statistics (the task's scripts use their own Simpson integration).
Reads only; CPU only. Run from Final Project:
    python -B ai_harness/artifacts/REVIEW-026/recompute.py
Writes recompute.json next to this file and prints a summary.
"""
import csv
import glob
import json
import os
import statistics
from collections import defaultdict

import numpy as np
import mpmath

ROOT = os.getcwd()
HERE = os.path.dirname(os.path.abspath(__file__))
R34 = os.path.join(ROOT, "runs", "R34-001")
T = float(mpmath.findroot(lambda x: mpmath.betainc(3, 0.5, 0, 6 / (6 + x * x), regularized=True) - 0.05, 2.4))


def p_two(t, df):
    return float(mpmath.betainc(df / 2, 0.5, 0, df / (df + t * t), regularized=True))
SEEDS = list(range(45, 52))
LEVELS = ["source", "L080", "L090"]
out = {}


def summ(xs):
    xs = np.asarray(xs, dtype=float)
    m, sd = xs.mean(), xs.std(ddof=1)
    se = sd / np.sqrt(len(xs))
    tt = m / se
    return {"mean_pp": 100 * m, "lo_pp": 100 * (m - T * se), "hi_pp": 100 * (m + T * se), "pos": int((xs > 0).sum()),
            "p": p_two(float(tt), len(xs) - 1)}


def read(c, tol):
    lo, m, hi = c["lo_pp"] / 100, c["mean_pp"] / 100, c["hi_pp"] / 100
    if lo >= tol:
        return "shown not to hold"
    if m >= tol:
        return "does not hold on average"
    if hi >= tol:
        return "holds on average, not shown"
    return "holds"


# ---------------- phase A from the val done.json copies
cells = defaultdict(list)
test_keys_in_val = 0
n_val = 0
digests = defaultdict(set)
epochs20 = 0
for p in glob.glob(os.path.join(R34, "val", "**", "done.json"), recursive=True):
    d = json.load(open(p))
    n_val += 1
    parts = os.path.relpath(p, R34).split(os.sep)  # val/arm/tag/level/seedN/done.json
    arm, tag, level, seed = parts[1], parts[2], parts[3], int(parts[4][4:])
    assert d["train_level"] == level and d["seed"] == seed and d["arm"] == arm and d["backbone"] == "resnet34"
    assert d["phase"] == "r34-001-val"
    epochs20 += len(d["history"]) == 20
    digests[seed].add(d["split_digest"])
    test_keys_in_val += any(k in d for k in ("eval_set", "top1", "top5", "imagenetv2"))
    cells[(arm, tag)].append((level, seed, d["val_top1"], d["val_ce"], d["best_epoch"]))
sel = {}
for arm in ("linear", "dense"):
    rows = []
    for (a, tag), v in cells.items():
        if a != arm:
            continue
        assert len(v) == 6 and sorted((x[0], x[1]) for x in v) == sorted(
            (lv, s) for lv in ("source", "L090") for s in (42, 43, 44)), (arm, tag, v)
        rows.append((statistics.mean(x[2] for x in v), -statistics.mean(x[3] for x in v), tag,
                     statistics.median(x[4] for x in v)))
    rows.sort(reverse=True)
    best = rows[0]
    sel[arm] = {"c_star": best[2], "mean_val_top1": best[0], "mean_val_ce": -best[1], "median_best_epoch": best[3],
                "runner_up": rows[1][2], "runner_up_top1": rows[1][0], "n_configs": len(rows)}
locked = json.load(open(os.path.join(ROOT, "ai_harness/artifacts/R34-001S/selected.json")))
out["phaseA"] = {"runs": n_val, "runs_with_20_epochs": epochs20, "digests_per_seed": {s: len(v) for s, v in digests.items()},
                 "test_fields_in_val_done": test_keys_in_val, "selection": sel,
                 "matches_lock": all(sel[a]["c_star"] == locked[a]["c_star"] for a in sel)}

# ---------------- phase B
rows = list(csv.DictReader(open(os.path.join(R34, "results.csv"), encoding="utf-8")))
out["results_rows"] = len(rows)
out["results_phases"] = sorted({r["phase"] for r in rows})


def load(path, phase, part, head, tag):
    acc, top5, train_eval, be = {}, {}, {}, {}
    for r in csv.DictReader(open(path, encoding="utf-8")):
        bits = r["run_dir"].replace("\\", "/").split("/")
        if r["phase"] != phase or bits[part] != head or bits[part + 1] != tag:
            continue
        k = (r["train_level"], int(r["seed"]))
        if r["eval_level"] == "source":
            assert k not in acc
            acc[k] = float(r["top1"])
            top5[k] = float(r["top5"])
            be[k] = int(r["best_epoch"])
        elif r["eval_level"] == r["train_level"]:
            train_eval[k] = float(r["top1"])
    assert len(acc) == 21, (path, head, len(acc))
    return acc, top5, train_eval, be


R34H = {"linear": locked["linear"]["c_star"], "dense": locked["dense"]["c_star"]}
A, T5, TE, BE = {}, {}, {}, {}
for h, tg in R34H.items():
    A[h], T5[h], TE[h], BE[h] = load(os.path.join(R34, "results.csv"), "r34-001-test", 2, h, tg)
O = {"R18": ("runs/FAIR-001/results.csv", "fair-test", 3, {"linear": "lr3e-4_wd1e-3", "dense": "w10"}),
     "R50": ("runs/R50-001/results.csv", "r50-test", 2, {"linear": "lr1e-4_wd1e-3", "dense": "lr3e-5_w30"})}
OA = {name: {h: load(os.path.join(ROOT, p), ph, pa, h, tg[h])[0] for h in ("linear", "dense")}
      for name, (p, ph, pa, tg) in O.items()}

means = {h: {lv: 100 * statistics.mean(A[h][(lv, s)] for s in SEEDS) for lv in LEVELS} for h in A}
cost = {h: {lv: summ([A[h][("source", s)] - A[h][(lv, s)] for s in SEEDS]) for lv in ("L080", "L090")} for h in A}
fam = {"P1": cost["linear"]["L080"], "P2": cost["linear"]["L090"], "P3": cost["dense"]["L080"],
       "P4": cost["dense"]["L090"]}
order = sorted(fam, key=lambda k: fam[k]["p"])
run = 0
for i, k in enumerate(order):
    run = max(run, min(1, (4 - i) * fam[k]["p"]))
    fam[k]["p_holm"] = run
rd = {"L080_1.0": {h: read(cost[h]["L080"], 0.010) for h in A}, "L080_0.5": {h: read(cost[h]["L080"], 0.005) for h in A},
      "L090_1.0": {h: read(cost[h]["L090"], 0.010) for h in A}}
order_r = ["holds", "holds on average, not shown", "does not hold on average", "shown not to hold"]
rd["headline"] = order_r[max(order_r.index(rd["L080_1.0"][h]) for h in A)]
s1 = summ([statistics.mean(A["dense"][(lv, s)] - A["linear"][(lv, s)] for lv in LEVELS) for s in SEEDS])
s1_per_level = {lv: 100 * statistics.mean(A["dense"][(lv, s)] - A["linear"][(lv, s)] for s in SEEDS) for lv in LEVELS}
out["phaseB"] = {"means_pp": means, "family": fam, "readings": rd, "S1": s1, "S1_per_level": s1_per_level,
                 "median_best_epoch": {h: statistics.median(BE[h].values()) for h in A},
                 "ge19": {h: sum(v >= 19 for v in BE[h].values()) for h in A},
                 "top5_source_pp": {h: 100 * statistics.mean(T5[h][("source", s)] for s in SEEDS) for h in A}}

# ---------------- S3 and exploratory
ref = json.load(open(os.path.join(R34, "reference.json")))
out["S3"] = {"pool_source_top1": ref["pool"]["source"]["top1"], "published": ref["published_top1"],
             "diff_pp": 100 * (ref["pool"]["source"]["top1"] - ref["published_top1"]),
             "pass_0.1pp": abs(ref["pool"]["source"]["top1"] - ref["published_top1"]) <= 0.001}
expl = {}
for name in O:
    expl[name] = {"acc": {h: {lv: summ([A[h][(lv, s)] - OA[name][h][(lv, s)] for s in SEEDS])["mean_pp"] for lv in LEVELS}
                          for h in A},
                  "cost": {h: {lv: summ([(A[h][("source", s)] - A[h][(lv, s)])
                                         - (OA[name][h][("source", s)] - OA[name][h][(lv, s)]) for s in SEEDS])
                               for lv in ("L080", "L090")} for h in A},
                  "retention_L080": {h: 100 * statistics.mean(OA[name][h][("L080", s)] for s in SEEDS)
                                     / statistics.mean(OA[name][h][("source", s)] for s in SEEDS) for h in A}}
expl["R34_retention_L080"] = {h: 100 * means[h]["L080"] / means[h]["source"] for h in A}
expl["gap_to_untouched_source_pp"] = {h: means[h]["source"] - 100 * ref["imagenetv2"]["source"]["top1"] for h in A}
out["exploratory"] = expl

json.dump(out, open(os.path.join(HERE, "recompute.json"), "w"), indent=2, default=str)
print(json.dumps({"phaseA": out["phaseA"], "S3": out["S3"]}, indent=1, default=str))
print("means", {h: {lv: round(v, 2) for lv, v in means[h].items()} for h in means})
for k, v in fam.items():
    print(k, f"{v['mean_pp']:+.3f} [{v['lo_pp']:+.3f}, {v['hi_pp']:+.3f}] {v['pos']}/7 p={v['p']:.5f} holm={v['p_holm']:.5f}")
print("readings", rd)
print("S1", {k: round(v, 3) if isinstance(v, float) else v for k, v in s1.items()}, s1_per_level)
print("phaseB", out["phaseB"]["median_best_epoch"], out["phaseB"]["ge19"], out["phaseB"]["top5_source_pp"])
for name in O:
    print(name, "acc", {h: {lv: round(x, 2) for lv, x in v.items()} for h, v in expl[name]["acc"].items()})
    for h in A:
        for lv in ("L080", "L090"):
            c = expl[name]["cost"][h][lv]
            print(f"  cost diff vs {name} {h} {lv}: {c['mean_pp']:+.2f} [{c['lo_pp']:+.2f}, {c['hi_pp']:+.2f}]")
    print("  retention", {h: round(x, 2) for h, x in expl[name]["retention_L080"].items()})
print("R34 retention", {h: round(x, 2) for h, x in expl["R34_retention_L080"].items()})
print("gap", {h: round(x, 2) for h, x in expl["gap_to_untouched_source_pp"].items()})

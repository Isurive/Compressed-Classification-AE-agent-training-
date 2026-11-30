"""REVIEW-019: independent recomputation of COORD-009's post-hoc comparisons and of the numbers COORD-009 added.

    python -I -B ai_harness/artifacts/REVIEW-019/check_numbers.py   (from Final Project; standard library only)

Does not import COORD-009/posthoc.py or any FAIR-001 analysis script. Heads are selected by the CSV columns
(phase, model, atoms, k, weight_decay), not by run_dir path parts, and the t quantile is computed here from a
regularized incomplete beta function, not hard-coded.
"""
import csv
import json
import math
import statistics as st
from pathlib import Path

ROOT = Path(__file__).resolve().parents[3]
LEVELS = ("source", "L080", "L090")
SEEDS = list(range(45, 52))


# ---- Student t from the regularized incomplete beta (Lentz continued fraction) ----
def _betacf(a, b, x):
    tiny = 1e-300
    qab, qap, qam = a + b, a + 1, a - 1
    c, d = 1.0, 1 - qab * x / qap
    d = 1 / (d if abs(d) > tiny else tiny)
    h = d
    for m in range(1, 500):
        m2 = 2 * m
        aa = m * (b - m) * x / ((qam + m2) * (a + m2))
        d = 1 + aa * d; d = 1 / (d if abs(d) > tiny else tiny)
        c = 1 + aa / c; c = c if abs(c) > tiny else tiny
        h *= d * c
        aa = -(a + m) * (qab + m) * x / ((a + m2) * (qap + m2))
        d = 1 + aa * d; d = 1 / (d if abs(d) > tiny else tiny)
        c = 1 + aa / c; c = c if abs(c) > tiny else tiny
        de = d * c
        h *= de
        if abs(de - 1) < 1e-15:
            break
    return h


def betai(a, b, x):
    if x <= 0:
        return 0.0
    if x >= 1:
        return 1.0
    lb = math.lgamma(a + b) - math.lgamma(a) - math.lgamma(b) + a * math.log(x) + b * math.log(1 - x)
    if x < (a + 1) / (a + b + 2):
        return math.exp(lb) * _betacf(a, b, x) / a
    return 1 - math.exp(lb) * _betacf(b, a, 1 - x) / b


def t_two_sided_p(t, df):
    return betai(df / 2, 0.5, df / (df + t * t))


def t_quantile_975(df):
    lo, hi = 0.0, 50.0
    for _ in range(200):
        mid = (lo + hi) / 2
        if t_two_sided_p(mid, df) > 0.05:
            lo = mid
        else:
            hi = mid
    return (lo + hi) / 2


T6 = t_quantile_975(6)


# ---- data ----
def rows(path):
    with open(ROOT / path, encoding="utf-8", newline="") as f:
        return list(csv.DictReader(f))


def head(path, pred, label):
    d = {}
    for r in rows(path):
        if r["eval_set"] == "imagenetv2" and r["eval_level"] == "source" and pred(r):
            key = (r["train_level"], int(r["seed"]))
            assert key not in d, (label, key)
            d[key] = (float(r["top1"]), r["split_digest"])
    assert sorted(d) == sorted((lv, s) for lv in LEVELS for s in SEEDS), (label, len(d))
    return d


RT, FA, LK = "runs/RETEST-001/results.csv", "runs/FAIR-001/results.csv", "runs/LOSSK-001/results.csv"
H = {
    "m4096": head(RT, lambda r: r["phase"] == "retest" and r["model"] == "sparse" and r["atoms"] == "4096" and r["k"] == "1024", "m4096"),
    "m2048_w1": head(RT, lambda r: r["phase"] == "retest" and r["model"] == "sparse" and r["atoms"] == "2048", "m2048_w1"),
    "lin_old": head(RT, lambda r: r["phase"] == "retest" and r["model"] == "linear" and float(r["weight_decay"]) == 1e-4, "lin_old"),
    "dense_old": head(RT, lambda r: r["phase"] == "retest" and r["model"] == "dense", "dense_old"),
    "lin_new": head(FA, lambda r: r["phase"] == "fair-test" and r["model"] == "linear" and float(r["weight_decay"]) == 1e-3, "lin_new"),
    "dense_new": head(FA, lambda r: r["phase"] == "fair-test" and r["model"] == "dense" and r["atoms"] == "2048", "dense_new"),
    "sparse_w3": head(LK, lambda r: r["phase"] == "lossk-test" and r["model"] == "sparse" and "w3_k512" in r["run_dir"], "sparse_w3"),
}

# split digests identical across heads for each (level, seed)
digest_ok = all(len({H[h][key][1] for h in H}) == 1 for key in H["m4096"])


def pooled(a, b):
    xs = [st.mean(H[a][(lv, s)][0] - H[b][(lv, s)][0] for lv in LEVELS) for s in SEEDS]
    m, sd = st.mean(xs), st.stdev(xs)
    h = T6 * sd / math.sqrt(len(xs))
    t = m / (sd / math.sqrt(len(xs)))
    return dict(mean=100 * m, sd=100 * sd, lo=100 * (m - h), hi=100 * (m + h), pos=sum(x > 0 for x in xs),
                p=t_two_sided_p(abs(t), 6), per_seed=[round(100 * x, 2) for x in xs])


def per_level(a, b, lv):
    xs = [H[a][(lv, s)][0] - H[b][(lv, s)][0] for s in SEEDS]
    m, sd = st.mean(xs), st.stdev(xs)
    h = T6 * sd / math.sqrt(7)
    return dict(mean=100 * m, lo=100 * (m - h), hi=100 * (m + h), pos=sum(x > 0 for x in xs))


def fmt(r):
    return f"{r['mean']:+.2f} [{r['lo']:+.2f}, {r['hi']:+.2f}], {r['pos']}/7" + (f", p {r['p']:.4f}" if "p" in r else "")


def means(h):
    return " / ".join(f"{100 * st.mean(H[h][(lv, s)][0] for s in SEEDS):.2f}" for lv in LEVELS)


out = [f"t(0.975, df 6) = {T6:.4f}", f"split digests identical across all 7 heads per (level, seed): {digest_ok}", ""]
out.append("Mean top-1 (source / L080 / L090, %):")
for h in H:
    out.append(f"  {h:10s} {means(h)}")
out.append("")
out.append("COORD-009 post-hoc comparisons (pooled; per-seed mean of per-level differences):")
for a, b in [("m4096", "lin_new"), ("m4096", "dense_new"), ("dense_new", "lin_new")]:
    out.append(f"  {a} - {b}: {fmt(pooled(a, b))}")
out.append("")
out.append("Related checks:")
for a, b in [("m4096", "lin_old"), ("m4096", "m2048_w1"), ("m4096", "sparse_w3"), ("sparse_w3", "m4096"),
             ("sparse_w3", "lin_new"), ("sparse_w3", "dense_new"), ("sparse_w3", "lin_old"),
             ("lin_new", "lin_old"), ("dense_new", "dense_old")]:
    out.append(f"  {a} - {b}: {fmt(pooled(a, b))}")
k2 = pooled("sparse_w3", "lin_old")["per_seed"]
dl = pooled("lin_new", "lin_old")["per_seed"]
f1 = pooled("sparse_w3", "lin_new")["per_seed"]
out.append(f"  identity K2 - (lin_new - lin_old) == F1 per seed: "
           f"{all(abs(a - b - c) < 0.011 for a, b, c in zip(k2, dl, f1))}")
out.append("")
out.append("Per level, m4096 - lin_new and m4096 - dense_new:")
for lv in LEVELS:
    out.append(f"  {lv}: {fmt(per_level('m4096', 'lin_new', lv))} | {fmt(per_level('m4096', 'dense_new', lv))}")

# M4096 run config (reconstruction weight, k) from one done.json, if present
cfgs = sorted((ROOT / "runs/RETEST-001").glob("sparse-M4096/source/seed45/done.json"))
if cfgs:
    j = json.loads(cfgs[0].read_text(encoding="utf-8"))
    flat = json.dumps(j)
    out.append("")
    out.append("M4096 done.json keys mentioning weight/k: " + ", ".join(
        f"{k}={v}" for k, v in (j.get("config") or j).items()
        if isinstance(v, (int, float, str)) and any(s in k.lower() for s in ("weight", "k", "atoms", "lr")))
        if isinstance(j.get("config") or j, dict) else flat[:300])

print("\n".join(out))

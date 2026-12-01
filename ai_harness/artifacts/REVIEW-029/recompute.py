"""REVIEW-029 independent recomputation (CPU only, read-only outside this folder).

Run from the Final Project folder:
    <python> -B ai_harness/artifacts/REVIEW-029/recompute.py
Standard library only; t quantile hard-coded (t(0.975, 6) = 2.446912) and cross-checked by bisection.
"""
import csv
import glob
import json
import math
import os
import statistics as st

ROOT = os.getcwd()
T6 = 2.446912
LEVELS = ("source", "L080", "L090")


def t_cdf(t, df):
    # regularized incomplete beta via continued fraction (Numerical Recipes betacf)
    x = df / (df + t * t)
    a, b = df / 2.0, 0.5

    def betacf(a, b, x):
        qab, qap, qam = a + b, a + 1, a - 1
        c, d = 1.0, 1 - qab * x / qap
        d = 1 / d
        h = d
        for m in range(1, 300):
            m2 = 2 * m
            aa = m * (b - m) * x / ((a + m2) * (qam + m2))
            d = 1 + aa * d; c = 1 + aa / c; d = 1 / d; h *= d * c
            aa = -(a + m) * (qab + m) * x / ((a + m2) * (qap + m2))
            d = 1 + aa * d; c = 1 + aa / c; d = 1 / d; h *= d * c
        return h
    lbeta = math.lgamma(a) + math.lgamma(b) - math.lgamma(a + b)
    ib = math.exp(a * math.log(x) + b * math.log(1 - x) - lbeta) * betacf(a, b, x) / a
    return 1 - 0.5 * ib if t > 0 else 0.5 * ib


lo, hi = 1.0, 5.0
for _ in range(100):
    mid = (lo + hi) / 2
    lo, hi = (mid, hi) if t_cdf(mid, 6) < 0.975 else (lo, mid)
assert abs(lo - T6) < 1e-5, lo


def ci(xs):
    n = len(xs)
    m = st.mean(xs)
    sd = st.stdev(xs)
    h = T6 * sd / math.sqrt(n)
    pos = sum(1 for x in xs if x > 0)
    return m, m - h, m + h, pos


def fmt(r):
    m, a, b, pos = r
    return f"{m:+.3f} [{a:+.3f}, {b:+.3f}] {pos}/7"


def load(path, phase=None, pred=None):
    out = {}
    with open(path, newline="") as f:
        for row in csv.DictReader(f):
            if row["eval_level"] != "source":
                continue
            if phase and row["phase"] != phase:
                continue
            if pred and not pred(row):
                continue
            key = (row["model"], row["train_level"], int(row["seed"]))
            assert key not in out, (path, key)
            out[key] = float(row["top1"]) * 100
    return out


def acc(d, model, level):
    return [d[(model, level, s)] for s in range(45, 52)]


report = []
P = report.append

# ---------------------------------------------------------------- data
r18 = load("runs/FAIR-001/results.csv", "fair-test")
r34 = load("runs/R34-001/results.csv", "r34-001-test")
r50 = load("runs/R50-001/results.csv", "r50-test")
nets = {"R18": r18, "R34": r34, "R50": r50}
for name, d in nets.items():
    assert len(d) == 42, (name, len(d))

P("## Means (ImageNetV2-source top-1, %)")
means = {}
for name, d in nets.items():
    for h in ("linear", "dense"):
        means[(name, h)] = [st.mean(acc(d, h, L)) for L in LEVELS]
        P(f"{name} {h}: " + " / ".join(f"{x:.2f}" for x in means[(name, h)]))

P("\n## Storage cost (source - level), paired by seed")
costs = {}
for name, d in nets.items():
    for h in ("linear", "dense"):
        for L in ("L080", "L090"):
            xs = [a - b for a, b in zip(acc(d, h, "source"), acc(d, h, L))]
            costs[(name, h, L)] = xs
            r = ci(xs)
            reading = ""
            if L == "L080":
                m, a, b, _ = r
                reading = "holds" if b < 1.0 else ("holds on average, not shown" if m < 1.0 else "not")
            P(f"{name} {h} {L}: {fmt(r)} {reading}")

P("\n## Dense - linear pooled (per-seed mean of per-level differences)")
for name, d in nets.items():
    xs = []
    for s in range(45, 52):
        xs.append(st.mean(d[("dense", L, s)] - d[("linear", L, s)] for L in LEVELS))
    P(f"{name}: {fmt(ci(xs))}")

P("\n## Cost differences between backbones (pp; L080 and L090)")
for a, b in (("R34", "R18"), ("R34", "R50"), ("R50", "R18")):
    for h in ("linear", "dense"):
        for L in ("L080", "L090"):
            xs = [x - y for x, y in zip(costs[(a, h, L)], costs[(b, h, L)])]
            P(f"cost({a}) - cost({b}) {h} {L}: {fmt(ci(xs))}")

P("\n## Backbone gains (difference of means, pp)")
for a, b in (("R34", "R18"), ("R50", "R34"), ("R50", "R18")):
    for h in ("linear", "dense"):
        P(f"{a} - {b} {h}: " + " / ".join(f"{x - y:+.2f}" for x, y in zip(means[(a, h)], means[(b, h)])))

P("\n## Retention at L080 (%)")
for k, v in means.items():
    P(f"{k}: L080 {100 * v[1] / v[0]:.2f}  L090 {100 * v[2] / v[0]:.2f}")

ref = {"R18": 57.28}
for name in ("R34", "R50"):
    ref[name] = json.load(open(f"runs/{name}-001/reference.json"))["imagenetv2"]["source"]["top1"] * 100
P("\n## Gap to untouched classifier at source (pp)")
for name in nets:
    for h in ("linear", "dense"):
        P(f"{name} {h}: {ref[name] - means[(name, h)][0]:.2f} (reference {ref[name]:.2f})")

P("\n## R50 at L080 vs R18 at source, same head")
for h in ("linear", "dense"):
    P(f"{h}: {means[('R50', h)][1]:.2f} - {means[('R18', h)][0]:.2f} = {means[('R50', h)][1] - means[('R18', h)][0]:.2f}")

P("\n## Head parameter counts")
def dense_params(width, M, C=1000):
    return width + (width * M + M) + (M * C + C)
P(f"linear 512: {512 * 1000 + 1000:,}; linear 2048: {2048 * 1000 + 1000:,}")
P(f"dense 512/M2048: {dense_params(512, 2048):,}; dense 2048/M8192: {dense_params(2048, 8192):,}")

# ---------------------------------------------------------------- compute (BENCH-001)
bench = json.load(open("ai_harness/artifacts/BENCH-001/evidence/bench.json"))
ips = {k: v["images_per_second"] for k, v in bench["archs"].items() if "images_per_second" in v}
P("\n## BENCH-001 throughput and per-doubling gains")
P(json.dumps({k: round(v, 1) for k, v in ips.items()}))
r1834 = ips["resnet18"] / ips["resnet34"]
r3450 = ips["resnet34"] / ips["resnet50"]
g1 = means[("R34", "linear")][1] - means[("R18", "linear")][1]
g2 = means[("R50", "linear")][1] - means[("R34", "linear")][1]
P(f"R18->R34 ratio {r1834:.3f}, gain {g1:.2f}, per doubling {g1 / math.log2(r1834):.2f}")
P(f"R34->R50 ratio {r3450:.3f}, gain {g2:.2f}, per doubling {g2 / math.log2(r3450):.2f}")
P(f"R18->R50 ratio {ips['resnet18'] / ips['resnet50']:.3f}")


def secs(pattern):
    out = []
    for f in glob.glob(pattern, recursive=True):
        out.append(json.load(open(f))["train_seconds"])
    return out


P("\n## Median head-training seconds from done.json")
fl = secs("runs/FAIR-001/val/linear/**/done.json") + secs("runs/FAIR-001/test/linear/**/done.json")
fd = secs("runs/FAIR-001/val/dense/**/done.json") + secs("runs/FAIR-001/test/dense/**/done.json")
P(f"R18 FAIR-001 linear n={len(fl)} median {st.median(fl):.1f}; dense n={len(fd)} median {st.median(fd):.1f}")
tot = {}
for name in ("R34", "R50"):
    l = secs(f"runs/{name}-001/val/linear/**/done.json") + secs(f"runs/{name}-001/test/linear/**/done.json")
    dd = secs(f"runs/{name}-001/val/dense/**/done.json") + secs(f"runs/{name}-001/test/dense/**/done.json")
    s18 = secs(f"runs/{name}-001/sanity18/**/done.json")
    tot[name] = sum(l) + sum(dd) + sum(s18)
    P(f"{name} linear n={len(l)} median {st.median(l):.1f}; dense n={len(dd)} median {st.median(dd):.1f}; "
      f"sanity18 n={len(s18)}; sum all runs {tot[name] / 3600:.2f} h")
est18 = 75 * st.median(fl) + 75 * st.median(fd) + 2 * st.median(fl + fd)
P(f"R18 estimate (75 linear + 75 dense medians + 2 sanity at pooled median): {est18 / 3600:.2f} h; "
  f"75+75 only: {(75 * st.median(fl) + 75 * st.median(fd)) / 3600:.2f} h")

P("\n## Section 5.3 estimate (input-side, per run)")
pool = 118.0
P(f"20 epochs x full 50k pass: {20 * pool / 60:.1f} min; 20 x 45k share: {20 * pool * 0.9 / 60:.1f} min; "
  f"ratio to dense median {20 * pool * 0.9 / st.median(fd):.0f}x, to linear median {20 * pool * 0.9 / st.median(fl):.0f}x")

P("\n## Feature cache sizes")
P(f"512-d pool 50k fp32: {50000 * 512 * 4 / 2**20:.1f} MiB; 2048-d: {50000 * 2048 * 4 / 2**20:.1f} MiB; "
  f"L080 train45k 615,578,103 B = {615578103 / 2**20:.1f} MiB; ratios {50000 * 512 * 4 / 615578103:.3f} / {50000 * 2048 * 4 / 615578103:.3f}")
P(f"storage: 615,578,103 / 6,040,232,194 -> saving {100 * (1 - 615578103 / 6040232194):.1f}%")

text = "\n".join(report)
print(text)
with open(os.path.join(os.path.dirname(__file__), "recompute_out.txt"), "w", encoding="utf-8") as f:
    f.write(text + "\n")

"""REVIEW-017 independent number check for COORD-007 (standard library only).

Recomputes, from raw run outputs, the LOSSK-001 numbers that COORD-007 quotes in
COORD-004/status.md, WRITE-001/report_draft.md, DECISIONS.md and RESEARCH_STATUS.md,
and compares them with LOSSK-001's analysis.json / analysis_val.json.
Does not import any project script. Read-only.

Usage: python -B -I check_numbers.py "<project root>"
"""
import csv
import glob
import json
import math
import os
import re
import statistics as st
import sys

ROOT = sys.argv[1] if len(sys.argv) > 1 else "."
T975 = {5: 2.570582, 6: 2.446912}
LEVELS = ["source", "L080", "L090"]
SEEDS = list(range(45, 52))


def t_sf_two_sided(t, df):
    """Two-sided p for Student t via Simpson integration of the pdf on [0, |t|]."""
    t = abs(t)
    c = math.gamma((df + 1) / 2) / (math.sqrt(df * math.pi) * math.gamma(df / 2))
    n = 20000
    h = t / n
    s = 0.0
    for i in range(n + 1):
        x = i * h
        f = c * (1 + x * x / df) ** (-(df + 1) / 2)
        s += f * (1 if i in (0, n) else (4 if i % 2 else 2))
    return max(0.0, 1 - 2 * s * h / 3)


def paired(d):
    n = len(d)
    m = st.mean(d)
    sd = st.stdev(d)
    half = T975[n - 1] * sd / math.sqrt(n)
    tstat = m / (sd / math.sqrt(n)) if sd > 0 else float("inf")
    return {"mean": m, "sd": sd, "lo": m - half, "hi": m + half,
            "pos": sum(x > 0 for x in d), "n": n,
            "p": t_sf_two_sided(tstat, n - 1), "min": min(d), "max": max(d)}


def fmt(r, scale=100):
    return ("%+.3f sd %.3f [%+.3f, %+.3f] %d/%d p %.5f (min %+.3f)" %
            (r["mean"] * scale, r["sd"] * scale, r["lo"] * scale, r["hi"] * scale,
             r["pos"], r["n"], r["p"], r["min"] * scale))


# ---------------------------------------------------------------- phase A
print("== Phase A (validation) from runs/LOSSK-001/val/**/done.json ==")
val = {}
for p in glob.glob(os.path.join(ROOT, "runs", "LOSSK-001", "val", "*", "*", "*", "done.json")):
    d = json.load(open(p, encoding="utf-8"))
    cfg = p.replace("\\", "/").split("/")[-4]
    val[(cfg, d["train_level"], d["seed"])] = d
print("runs:", len(val))
cfgs = sorted({k[0] for k in val})
cells = [(lv, s) for lv in ("source", "L090") for s in (42, 43, 44)]
means = {c: st.mean(val[(c, lv, s)]["val_top1"] for lv, s in cells) * 100 for c in cfgs}
for c in sorted(cfgs, key=lambda c: -means[c]):
    be = st.median(val[(c, lv, s)]["best_epoch"] for lv, s in cells)
    print("  %-11s mean %.2f  median best epoch %s" % (c, means[c], be))
best = max(cfgs, key=lambda c: means[c])
gain = paired([val[(best, lv, s)]["val_top1"] - val[("w1_k512", lv, s)]["val_top1"] for lv, s in cells])
print("c* =", best, "gain vs w1_k512:", fmt(gain))
for w in ("0.1", "0.3", "1", "3"):
    print("  w %s mean over k: %.2f" % (w, st.mean(means["w%s_k%d" % (w, k)] for k in (256, 512, 1024))))
print("  runner-up gap: %.3f pp" % (means[best] - sorted(means.values())[-2]))

# ---------------------------------------------------------------- active atoms
print("\n== Realized active atoms at k = 1024 (val_log.txt) ==")
hdr = re.compile(r"^\[lossk-val\] sparse M=2048 k=(\d+) w=([\d.]+) lr=\S+ epochs=20 (\S+) seed (\d+)")
runs_log = {}
cur = None
for line in open(os.path.join(ROOT, "ai_harness", "artifacts", "LOSSK-001", "val_log.txt"), encoding="utf-8"):
    m = hdr.match(line)
    if m:
        k, w, lv, s = m.groups()
        w = w if "." in w and not w.endswith(".0") else str(int(float(w)))
        cur = ("w%s_k%s" % (w, k), lv, int(s))
        runs_log[cur] = []
        continue
    if line.startswith('{"epoch"') and cur is not None:
        runs_log[cur].append(json.loads(line))
mismatch = 0
for key, eps in runs_log.items():
    d = val[key]
    hv = [h["val_top1"] for h in d["history"]]
    lv_ = [e["validation"]["top1"] for e in eps]
    if [round(x, 6) for x in hv] != [round(x, 6) for x in lv_]:
        mismatch += 1
print("log runs:", len(runs_log), "history mismatches vs done.json:", mismatch)
for c in sorted(cfgs):
    a20 = [runs_log[(c, lv, s)][-1]["validation"]["active_per_image"] for lv, s in cells]
    asel = [runs_log[(c, lv, s)][val[(c, lv, s)]["best_epoch"] - 1]["validation"]["active_per_image"] for lv, s in cells]
    print("  %-11s epoch-20 %.1f-%.1f   selected-epoch %.1f-%.1f" % (c, min(a20), max(a20), min(asel), max(asel)))

# ---------------------------------------------------------------- phase B
print("\n== Phase B (ImageNetV2) from results.csv ==")


def head_of(row):
    rd = row["run_dir"].replace("\\", "/")
    if "LOSSK-001" in rd:
        return "w3_k512"
    return rd.split("/")[2]  # runs/RETEST-001/<head>/...


rows = {}
for f in ("LOSSK-001", "RETEST-001"):
    for r in csv.DictReader(open(os.path.join(ROOT, "runs", f, "results.csv"), encoding="utf-8")):
        if r["eval_set"] != "imagenetv2" or r["eval_level"] != "source":
            continue
        if f == "RETEST-001" and r["phase"] != "retest":
            continue
        key = (head_of(r), r["train_level"], int(r["seed"]))
        assert key not in rows, key
        rows[key] = r
heads = sorted({k[0] for k in rows})
print("heads:", heads, "rows:", len(rows))
acc = lambda h, lv, s, m="top1": float(rows[(h, lv, s)][m])
for h in heads:
    print("  %-13s top1 %s   top5 %s" % (h, " / ".join("%.2f" % (100 * st.mean(acc(h, lv, s) for s in SEEDS)) for lv in LEVELS),
                                       " / ".join("%.2f" % (100 * st.mean(acc(h, lv, s, "top5") for s in SEEDS)) for lv in LEVELS)))
dig = {(h, s): {rows[(h, lv, s)]["split_digest"] for lv in LEVELS} for h in heads for s in SEEDS}
print("one split digest per seed across heads:", all(len({rows[(h, lv, s)]["split_digest"] for h in heads for lv in LEVELS}) == 1 for s in SEEDS))


def pooled(a, b):
    return [st.mean(acc(a, lv, s) - acc(b, lv, s) for lv in LEVELS) for s in SEEDS]


K1 = paired(pooled("w3_k512", "sparse-M2048"))
K2 = paired(pooled("w3_k512", "linear"))
ps = sorted([("K1", K1["p"]), ("K2", K2["p"])], key=lambda x: x[1])
holm = {ps[0][0]: min(1, 2 * ps[0][1])}
holm[ps[1][0]] = min(1, max(holm[ps[0][0]], ps[1][1]))
print("K1 w3_k512 - sparse-M2048:", fmt(K1), "Holm %.5f" % holm["K1"])
print("K2 w3_k512 - linear      :", fmt(K2), "Holm %.5f" % holm["K2"])
print("  K1 per seed (pp):", ["%+.2f" % (100 * x) for x in pooled("w3_k512", "sparse-M2048")])
print("  K2 per seed (pp):", ["%+.2f" % (100 * x) for x in pooled("w3_k512", "linear")])
for name, r in (("K1", K1), ("K2", K2)):
    m = r["mean"] * 100
    print("  %s: meaningful@1.0 %s, @0.5 %s; CI lower %.3f %s 0.5; margin over 0.5 = %.3f pp" %
          (name, r["lo"] > 0 and m >= 1.0, r["lo"] > 0 and m >= 0.5, 100 * r["lo"],
           "<" if 100 * r["lo"] < 0.5 else ">=", m - 0.5))
print("  K2 CI upper < 1.0:", 100 * K2["hi"] < 1.0, "; K1 CI upper < 1.0:", 100 * K1["hi"] < 1.0)
for o in ("dense-M2048", "sparse-M4096"):
    print("exploratory w3_k512 -", o, fmt(paired(pooled("w3_k512", o))))
for o in ("sparse-M2048", "linear", "dense-M2048"):
    print("  per level vs %-13s" % o, " / ".join("%+.2f" % (100 * st.mean(acc("w3_k512", lv, s) - acc(o, lv, s) for s in SEEDS)) for lv in LEVELS))
for h in ("w3_k512", "sparse-M2048", "linear"):
    for lv in ("L080", "L090"):
        r = paired([acc(h, "source", s) - acc(h, lv, s) for s in SEEDS])
        print("  cost %-13s %s %s" % (h, lv, fmt(r)))
for o in ("sparse-M2048", "linear"):
    for lv in ("L080", "L090"):
        r = paired([(acc("w3_k512", "source", s) - acc("w3_k512", lv, s)) - (acc(o, "source", s) - acc(o, lv, s)) for s in SEEDS])
        print("  cost diff vs %-13s %s %s" % (o, lv, fmt(r)))

# ---------------------------------------------------------------- compare with task json
print("\n== Comparison with LOSSK-001/analysis.json (confirmatory) ==")
aj = json.load(open(os.path.join(ROOT, "ai_harness", "artifacts", "LOSSK-001", "analysis.json"), encoding="utf-8"))
print(json.dumps(aj.get("confirmatory", aj.get("family", "n/a")), indent=None)[:1500])

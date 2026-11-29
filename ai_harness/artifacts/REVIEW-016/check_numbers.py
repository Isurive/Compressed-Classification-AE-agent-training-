"""REVIEW-016 independent recomputation for LOSSK-001 / LOSSK-001S (reviewer-20261127-y).

Standard library only; does NOT import the task's analyze_val.py / analyze.py.
Usage:  python -B check_numbers.py "<Final Project root>"
Reads: runs/LOSSK-001/val/**/done.json, runs/LOSSK-001/test/**/done.json, runs/LOSSK-001/results.csv,
       runs/RETEST-001/results.csv, runs/LR-002/{sparse-M2048,dense-M2048,linear}/..., runs/SEED-001/results.csv,
       ai_harness/artifacts/LOSSK-001{,S}/selected.json, analysis_val.json, analysis.json (for comparison only).
"""
import csv
import hashlib
import json
import math
import sys
from pathlib import Path

ROOT = Path(sys.argv[1]) if len(sys.argv) > 1 else Path.cwd()
RUNS = ROOT / "runs"
ART = ROOT / "ai_harness" / "artifacts"
W = [0.1, 0.3, 1.0, 3.0]
K = [256, 512, 1024]
CELLS = [(lv, s) for lv in ("source", "L090") for s in (42, 43, 44)]
LEVELS = ["source", "L080", "L090"]
SEEDS = list(range(45, 52))


def jload(p):
    with open(p, encoding="utf-8") as f:
        return json.load(f)


def mean(x):
    return sum(x) / len(x)


def sd(x):
    m = mean(x)
    return math.sqrt(sum((v - m) ** 2 for v in x) / (len(x) - 1))


def median(x):
    y = sorted(x)
    n = len(y)
    return y[n // 2] if n % 2 else (y[n // 2 - 1] + y[n // 2]) / 2


# --- Student t two-sided p via regularized incomplete beta (Lentz continued fraction; Numerical Recipes betacf)
def _betacf(a, b, x):
    tiny, qab, qap, qam = 1e-300, a + b, a + 1, a - 1
    c, d = 1.0, 1 - qab * x / qap
    d = 1 / (d if abs(d) > tiny else tiny)
    h = d
    for m in range(1, 300):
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


def betainc(a, b, x):
    if x <= 0:
        return 0.0
    if x >= 1:
        return 1.0
    lbt = math.lgamma(a + b) - math.lgamma(a) - math.lgamma(b) + a * math.log(x) + b * math.log(1 - x)
    if x < (a + 1) / (a + b + 2):
        return math.exp(lbt) * _betacf(a, b, x) / a
    return 1 - math.exp(lbt) * _betacf(b, a, 1 - x) / b


def p_two(t, df):
    return betainc(df / 2, 0.5, df / (df + t * t))


def paired(diffs, tcrit):
    n, m, s = len(diffs), mean(diffs), sd(diffs)
    se = s / math.sqrt(n)
    t = m / se
    return {"n": n, "mean_pp": 100 * m, "sd_pp": 100 * s, "lo_pp": 100 * (m - tcrit * se),
            "hi_pp": 100 * (m + tcrit * se), "pos": sum(d > 0 for d in diffs), "neg": sum(d < 0 for d in diffs),
            "t": t, "p": p_two(t, n - 1)}


def fmt(r):
    return (f"{r['mean_pp']:+.3f} pp (sd {r['sd_pp']:.3f}) CI [{r['lo_pp']:+.3f}, {r['hi_pp']:+.3f}] "
            f"{r['pos']}/{r['n']} pos, t {r['t']:.3f}, p {r['p']:.5f}")


def sha(p):
    return hashlib.sha256(Path(p).read_bytes()).hexdigest()


def tag(w, k):
    return f"w{w:g}_k{k}"


print("=== (2) LOSSK-001S byte identity")
for f in ("selected.json", "analysis_val.md", "analysis_val.json", "analyze_val.py"):
    a, b = sha(ART / "LOSSK-001" / f), sha(ART / "LOSSK-001S" / f)
    print(f"  {f}: {'IDENTICAL' if a == b else 'DIFFERENT'} {a[:16]}")

print("\n=== (4a) Phase A from done.json")
runs = {}
for w in W:
    for k in K:
        for lv, s in CELLS:
            runs[(w, k, lv, s)] = jload(RUNS / "LOSSK-001" / "val" / tag(w, k) / lv / f"seed{s}" / "done.json")
n_hist = sum(len(r["history"]) == 20 for r in runs.values())
cfg_ok = all(r["reconstruction_weight"] == w and r["k"] == k and r["atoms"] == 2048 and r["lr"] == 1e-4
             and r["epochs"] == 20 and r["train_level"] == lv and r["seed"] == s and r["phase"] == "lossk-val"
             and r["dependency_weight"] == 0 and r["coherence_weight"] == 0
             for (w, k, lv, s), r in runs.items())
# best epoch / val_top1 consistent with history (max top1, ties lower CE)
hist_ok = 0
for r in runs.values():
    b = max(r["history"], key=lambda e: (e["val_top1"], -e["val_ce"]))
    hist_ok += (b["epoch"] == r["best_epoch"] and b["val_top1"] == r["val_top1"])
dig = {}
for (w, k, lv, s), r in runs.items():
    dig.setdefault(s, set()).add(r["split_digest"])
print(f"  runs {len(runs)}, 20-epoch histories {n_hist}, configs match dir {cfg_ok}, "
      f"best epoch = argmax(history) {hist_ok}/72, digests per seed { {s: len(v) for s, v in dig.items()} }")
unstable = [r["run_dir"] for r in runs.values()
            if any(b["train_loss"] > 1.05 * a["train_loss"] for a, b in zip(r["history"], r["history"][1:]))]
print(f"  unstable runs (>5% rise): {len(unstable)}")

tab = {}
for w in W:
    for k in K:
        acc = [runs[(w, k, lv, s)]["val_top1"] for lv, s in CELLS]
        ce = [runs[(w, k, lv, s)]["val_ce"] for lv, s in CELLS]
        ep = [runs[(w, k, lv, s)]["best_epoch"] for lv, s in CELLS]
        tab[(w, k)] = (acc, mean(acc), mean(ce), median(ep))
print("  w\\k   " + "  ".join(f"{k:>7}" for k in K) + "   mean")
for w in W:
    print(f"  {w:<5g} " + "  ".join(f"{100 * tab[(w, k)][1]:7.2f}" for k in K)
          + f"  {100 * mean([tab[(w, k)][1] for k in K]):6.2f}")
print("  mean  " + "  ".join(f"{100 * mean([tab[(w, k)][1] for w in W]):7.2f}" for k in K))
order = sorted(tab, key=lambda c: (-tab[c][1], tab[c][2]))
best = order[0]
base = (1.0, 512)
print(f"  ranking top 3: {[(tag(*c), round(100 * tab[c][1], 3)) for c in order[:3]]}")
d = [a - b for a, b in zip(tab[best][0], tab[base][0])]
g = paired(d, 2.5706)
adopt = best != base and g["mean_pp"] >= 0.30 and g["pos"] >= 5
trig = adopt and g["mean_pp"] >= 0.50
adopted = best if adopt else base
flags = [f for f, c in (("w edge", adopted[0] in (0.1, 3.0)), ("k edge", adopted[1] in (256, 1024)),
                        ("budget binds", tab[adopted][3] >= 19)) if c]
print(f"  c* = {tag(*best)}; c* - b: {fmt(g)}")
print(f"  switch rule met: {adopt}; trigger met: {trig}; adopted {tag(*adopted)}; flags {flags}; "
      f"median best epoch adopted {tab[adopted][3]}")
src = mean(tab[best][0][:3]); l90 = mean(tab[best][0][3:])
print(f"  adopted by level: source {100 * src:.2f}, L090 {100 * l90:.2f}; base source "
      f"{100 * mean(tab[base][0][:3]):.2f}, L090 {100 * mean(tab[base][0][3:]):.2f}")
ru = order[1]
print(f"  runner-up {tag(*ru)} - b: {fmt(paired([a - b for a, b in zip(tab[ru][0], tab[base][0])], 2.5706))}")
print(f"  best - runner-up: {100 * (tab[best][1] - tab[ru][1]):+.3f} pp")
for c in ((0.1, 1024), (0.3, 1024)):
    print(f"  median best epoch {tag(*c)}: {tab[c][3]}")

sel = jload(ART / "LOSSK-001S" / "selected.json")
print(f"  selected.json: adopted {sel['adopted']}, w {sel['reconstruction_weight']}, k {sel['k']}, "
      f"switch {sel['switch_rule_met']}, trigger {sel['retest_triggered']}, flags {sel['flags']}, "
      f"gain {sel['gain_vs_baseline_pp']:.4f}")
match = (sel["adopted"] == tag(*adopted) and sel["switch_rule_met"] == adopt and sel["retest_triggered"] == trig
         and sel["flags"] == flags and abs(sel["gain_vs_baseline_pp"] - g["mean_pp"]) < 1e-9)
print(f"  MATCH selected.json: {match}")
av = jload(ART / "LOSSK-001" / "analysis_val.json")
mx = 0.0
for c in tab:
    if c == base:
        continue
    mine = paired([a - b for a, b in zip(tab[c][0], tab[base][0])], 2.5706)
    theirs = av["vs_baseline"][tag(*c)]
    mx = max(mx, abs(mine["mean_pp"] - theirs["mean_pp"]), abs(mine["lo_pp"] - theirs["ci_pp"][0]),
             abs(mine["hi_pp"] - theirs["ci_pp"][1]), abs(mine["sd_pp"] - theirs["sd_pp"]))
    assert mine["pos"] == theirs["positive"]
print(f"  all 11 configs vs b: max |mine - analysis_val.json| = {mx:.2e} pp (sign counts equal)")

print("\n=== (4b) LR-002 sanity (w1_k512 vs runs/LR-002/sparse-M2048/lr1e-4)")
ok = 0
for lv, s in CELLS:
    n = runs[(1.0, 512, lv, s)]
    o = jload(RUNS / "LR-002" / "sparse-M2048" / "lr1e-4" / lv / f"seed{s}" / "done.json")
    same = (n["val_top1"], n["best_epoch"], n["split_digest"]) == (o["val_top1"], o["best_epoch"], o["split_digest"])
    hsame = [e["val_top1"] for e in n["history"]] == [e["val_top1"] for e in o["history"]]
    ok += same
    print(f"  {lv}/seed{s}: {n['val_top1']:.4f} vs {o['val_top1']:.4f}, epoch {n['best_epoch']} vs {o['best_epoch']}, "
          f"digest same {n['split_digest'] == o['split_digest']}, full val history same {hsame}")
print(f"  identical: {ok}/6")

print("\n=== (4c) Exploratory phase A vs LR-002 dense-M2048 lr1e-4 and linear lr3e-4 (best epoch <= 20)")
for sub in ("dense-M2048/lr1e-4", "linear/lr3e-4"):
    ref = []
    for lv, s in CELLS:
        r = jload(RUNS / "LR-002" / sub / lv / f"seed{s}" / "done.json")
        h = [e for e in r["history"] if e["epoch"] <= 20]
        ref.append(max(h, key=lambda e: (e["val_top1"], -e["val_ce"]))["val_top1"])
        assert len(r["history"]) == 20 and r["val_top1"] == ref[-1]
    print(f"  adopted - {sub}: {fmt(paired([a - b for a, b in zip(tab[adopted][0], ref)], 2.5706))} "
          f"(ref mean {100 * mean(ref):.2f})")

print("\n=== (5) Phase B checks")
s001 = {}
with open(RUNS / "SEED-001" / "results.csv", encoding="utf-8") as f:
    for r in csv.DictReader(f):
        s001.setdefault(int(r["seed"]), set()).add(r["split_digest"])
eps, dig_ok, cfg_ok, inst = [], True, True, 0
for lv in LEVELS:
    for s in SEEDS:
        r = jload(RUNS / "LOSSK-001" / "test" / "w3_k512" / lv / f"seed{s}" / "done.json")
        cfg_ok &= (r["reconstruction_weight"], r["k"], r["atoms"], r["lr"], r["epochs"], len(r["history"]),
                   r["train_level"], r["seed"]) == (3.0, 512, 2048, 1e-4, 20, 20, lv, s)
        dig_ok &= {r["split_digest"]} == s001[s]
        eps.append(r["best_epoch"])
        inst += any(b["train_loss"] > 1.05 * a["train_loss"] for a, b in zip(r["history"], r["history"][1:]))
print(f"  21 runs config ok {cfg_ok}; digests == SEED-001 {dig_ok}; median best epoch {median(eps)}; "
      f">=19: {sum(e >= 19 for e in eps)}; <=2: {sum(e <= 2 for e in eps)}; unstable {inst}")


def read_rows(path, phase, part):
    out, n = {}, 0
    with open(path, encoding="utf-8") as f:
        for r in csv.DictReader(f):
            if r["phase"] != phase:
                continue
            n += 1
            head = r["run_dir"].split("/")[part]
            key = (head, r["eval_level"], r["train_level"], int(r["seed"]))
            assert key not in out, key
            out[key] = r
    return out, n


new, nnew = read_rows(RUNS / "LOSSK-001" / "results.csv", "lossk-test", 3)
old, nold = read_rows(RUNS / "RETEST-001" / "results.csv", "retest", 2)
rows = {**new, **old}
print(f"  LOSSK-001 test rows {nnew} (expect 35), RETEST-001 retest rows {nold} (expect 140)")
# digests of RETEST rows equal to LOSSK rows for same seed
dm = all(old[(h, "source", lv, s)]["split_digest"] == new[("w3_k512", "source", lv, s)]["split_digest"]
         for h in ("sparse-M2048", "linear", "dense-M2048", "sparse-M4096") for lv in LEVELS for s in SEEDS)
print(f"  RETEST-001 split digests equal LOSSK-001 phase-B digests per seed: {dm}")
HEADS = ["w3_k512", "sparse-M2048", "linear", "dense-M2048", "sparse-M4096"]
top1 = {h: {(lv, s): float(rows[(h, "source", lv, s)]["top1"]) for lv in LEVELS for s in SEEDS} for h in HEADS}
top5 = {h: {(lv, s): float(rows[(h, "source", lv, s)]["top5"]) for lv in LEVELS for s in SEEDS} for h in HEADS}
print("  mean ImageNetV2-source top-1 (%) / top-5 (%):")
for h in HEADS:
    print(f"    {h:13s} " + " ".join(f"{100 * mean([top1[h][(lv, s)] for s in SEEDS]):6.2f}" for lv in LEVELS)
          + "  | " + " ".join(f"{100 * mean([top5[h][(lv, s)] for s in SEEDS]):6.2f}" for lv in LEVELS))
print("  train-level eval top-1 L080/L090: " + "; ".join(
    f"{h} " + " ".join(f"{100 * mean([float(rows[(h, lv, lv, s)]['top1']) for s in SEEDS]):.2f}" for lv in ("L080", "L090"))
    for h in HEADS))


def pooled(a, b):
    return paired([mean([top1[a][(lv, s)] - top1[b][(lv, s)] for lv in LEVELS]) for s in SEEDS], 2.447)


print("\n=== (4d) Confirmatory family")
fam = {"K1 w3_k512 - sparse-M2048": pooled("w3_k512", "sparse-M2048"), "K2 w3_k512 - linear": pooled("w3_k512", "linear")}
ordk = sorted(fam, key=lambda k: fam[k]["p"])
run = 0.0
for i, k in enumerate(ordk):
    run = max(run, min(1.0, (len(ordk) - i) * fam[k]["p"]))
    fam[k]["holm"] = run
an = jload(ART / "LOSSK-001" / "analysis.json")["family"]
for k, r in fam.items():
    det = r["lo_pp"] > 0 or r["hi_pp"] < 0
    their = [v for kk, v in an.items() if kk.startswith(k[:2])][0]
    print(f"  {k}: {fmt(r)}, Holm p {r['holm']:.5f}; detected {det}; meaningful@1.0 {det and abs(r['mean_pp']) >= 1.0}; "
          f"meaningful@0.5 {det and abs(r['mean_pp']) >= 0.5}")
    print(f"     task: mean {100 * their['mean']:+.3f} CI [{100 * their['ci_low']:+.3f}, {100 * their['ci_high']:+.3f}] "
          f"p {their['p']:.5f} Holm {their['p_holm']:.5f}")

print("\n=== Exploratory spot checks")
for b in ("dense-M2048", "sparse-M4096"):
    print(f"  pooled w3_k512 - {b}: {fmt(pooled('w3_k512', b))}")
for b in ("sparse-M2048", "linear"):
    print(f"  per level w3_k512 - {b}: " + ", ".join(
        f"{lv} {100 * mean([top1['w3_k512'][(lv, s)] - top1[b][(lv, s)] for s in SEEDS]):+.2f}" for lv in LEVELS))
for h in ("w3_k512", "sparse-M2048", "linear"):
    print(f"  cost {h}: " + ", ".join(
        f"{lv} {100 * mean([top1[h][('source', s)] - top1[h][(lv, s)] for s in SEEDS]):.2f}" for lv in ("L080", "L090")))
for b in ("sparse-M2048", "linear"):
    for lv in ("L080", "L090"):
        dd = [(top1["w3_k512"][("source", s)] - top1["w3_k512"][(lv, s)]) - (top1[b][("source", s)] - top1[b][(lv, s)])
              for s in SEEDS]
        print(f"  cost diff vs {b} {lv}: {fmt(paired(dd, 2.447))}")
# Non-pooled sensitivity: K2 at each level with Holm-free CI
for lv in LEVELS:
    print(f"  per-level K2 {lv}: {fmt(paired([top1['w3_k512'][(lv, s)] - top1['linear'][(lv, s)] for s in SEEDS], 2.447))}")

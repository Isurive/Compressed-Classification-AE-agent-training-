"""FAIR-001 phase B analysis (ImageNetV2), implementing the rule pre-registered in task.json.
Adapted from LOSSK-001/analyze.py (same statistics code). Written while phase A ran, before any phase-A or
phase-B result was read; it handles every switch outcome.

    python -B ai_harness/artifacts/FAIR-001/analyze.py   (from Final Project; standard library only)

Metric: ImageNetV2-source top-1 of best.pt, paired by seed 45-51 (n = 7, df = 6, t = 2.447).
Each arm's adopted config comes from the FAIR-001S lock. A switched arm uses its new FAIR-001 phase-B runs; an arm
that kept its baseline uses its existing runs (linear, dense: RETEST-001; sparse w3_k512: LOSSK-001 phase B).
Confirmatory family (2 tests, pooled over source/L080/L090 as the per-seed mean of per-level differences, Holm):
F1 adopted sparse - adopted linear; F2 adopted sparse - adopted dense. Detected = CI excludes 0; meaningful =
detected and |mean| >= tolerance, reported at 1.0 pp and 0.5 pp.
Exploratory: switched arm new - old, per-level gaps, compression costs, top-5, training-level eval.
Writes analysis.md / analysis.json next to this file.
"""
import csv
import json
import math
import statistics
from collections import defaultdict
from pathlib import Path

ROOT = Path(__file__).resolve().parents[3]
HERE = Path(__file__).resolve().parent
LEVELS = ["source", "L080", "L090"]
SEEDS = list(range(45, 52))
T975 = 2.447
TOLS = (0.010, 0.005)
RISE = 1.05
BASE_RUNS = {"linear": ("runs/RETEST-001/results.csv", "retest", 2, "linear"),
             "dense": ("runs/RETEST-001/results.csv", "retest", 2, "dense-M2048"),
             "sparse": ("runs/LOSSK-001/results.csv", "lossk-test", 3, "w3_k512")}


def t_two_sided_p(t, df):
    """Two-sided p-value of Student's t by Simpson integration (as MSWEEP-001 / RETEST-001; no SciPy)."""
    if math.isinf(t):
        return 0.0
    c = math.exp(math.lgamma((df + 1) / 2) - math.lgamma(df / 2)) / math.sqrt(df * math.pi)
    f = lambda x: c * (1 + x * x / df) ** (-(df + 1) / 2)  # noqa: E731
    a, n = abs(t), 20000
    h = a / n
    s = f(0) + f(a) + sum((4 if i % 2 else 2) * f(i * h) for i in range(1, n))
    return max(0.0, 1 - 2 * s * h / 3)


def stats(xs):
    n = len(xs)
    m, sd = statistics.mean(xs), statistics.stdev(xs)
    se = sd / math.sqrt(n)
    half = T975 * se
    t = m / se if se > 0 else float("inf")
    det = (m - half) > 0 or (m + half) < 0
    return {"n": n, "mean": m, "sd": sd, "ci_low": m - half, "ci_high": m + half, "t": t, "p": t_two_sided_p(t, n - 1),
            "positive": sum(x > 0 for x in xs), "detected": det,
            "meaningful_1.0pp": det and abs(m) >= TOLS[0], "meaningful_0.5pp": det and abs(m) >= TOLS[1], "values": xs}


def load(path, phase, head_part, head):
    """{"source"|"train": {(level, seed): row}} for one head of one results.csv."""
    acc, seen = defaultdict(dict), set()
    for r in csv.DictReader(open(ROOT / path, encoding="utf-8")):
        if r["phase"] != phase or Path(r["run_dir"]).parts[head_part] != head:
            continue
        key = (r["run_dir"], r["eval_level"])
        assert key not in seen, ("duplicate test row", key)
        seen.add(key)
        cell = (r["train_level"], int(r["seed"]))
        if r["eval_level"] == "source":
            acc["source"][cell] = r
        if r["eval_level"] == r["train_level"]:
            acc["train"][cell] = r
    for ev in ("source", "train"):
        assert len(acc[ev]) == 21, (path, head, ev, len(acc[ev]))
    return acc


def main():
    selected = json.loads((ROOT / "ai_harness/artifacts/FAIR-001S/selected.json").read_text())
    assert selected == json.loads((HERE / "selected.json").read_text())
    arms = ("linear", "dense", "sparse")
    acc, label, checks = {}, {}, {}
    s001 = defaultdict(set)
    for r in csv.DictReader(open(ROOT / "runs/SEED-001/results.csv", encoding="utf-8")):
        s001[int(r["seed"])].add(r["split_digest"])
    for arm in arms:
        v = selected[arm]
        old = BASE_RUNS[arm]
        acc[f"{arm} old"] = load(*old)
        if v["switched"]:
            acc[arm] = load("runs/FAIR-001/results.csv", "fair-test", 3, arm)
            label[arm] = f"{arm} {v['adopted']} (FAIR-001 phase B)"
            digests, epochs, instab = defaultdict(set), [], 0
            for lv in LEVELS:
                for s in SEEDS:
                    d = json.loads((ROOT / "runs/FAIR-001/test" / arm / v["adopted"] / lv / f"seed{s}" / "done.json")
                                   .read_text())
                    for key, val in v["config"].items():
                        assert d[key] == val, (arm, key, d[key], val)
                    assert len(d["history"]) == 20 and d["epochs"] == 20
                    digests[s].add(d["split_digest"])
                    epochs.append(d["best_epoch"])
                    if arm != "linear":
                        L = [e["train_loss"] for e in d["history"]]
                        instab += any(b > a * RISE for a, b in zip(L, L[1:]))
            checks[arm] = {"runs": len(epochs), "split_digests_match_seed001": all(digests[s] == s001[s] for s in SEEDS),
                           "median_selected_epoch": statistics.median(epochs), "ge_19": sum(e >= 19 for e in epochs),
                           "unstable_runs": instab}
        else:
            acc[arm] = acc[f"{arm} old"]
            label[arm] = f"{arm} {v['adopted']} (kept; existing runs {old[0].split('/')[1]})"
    heads = list(acc)
    top1 = {h: {k: float(r["top1"]) for k, r in acc[h]["source"].items()} for h in heads}

    def pooled(a, b):
        return stats([statistics.mean(top1[a][(lv, s)] - top1[b][(lv, s)] for lv in LEVELS) for s in SEEDS])

    fam = {"F1 adopted sparse - adopted linear": pooled("sparse", "linear"),
           "F2 adopted sparse - adopted dense": pooled("sparse", "dense")}
    order = sorted(fam, key=lambda k: fam[k]["p"])
    run = 0.0
    for i, k in enumerate(order):
        run = max(run, min(1.0, (len(order) - i) * fam[k]["p"]))
        fam[k]["p_holm"] = run
        fam[k]["holm_detected"] = run < 0.05
    known = {"F1": not (selected["sparse"]["switched"] or selected["linear"]["switched"]),
             "F2": not (selected["sparse"]["switched"] or selected["dense"]["switched"])}
    switch_gain = {f"{arm} new - old": pooled(arm, f"{arm} old") for arm in arms if selected[arm]["switched"]}
    per_level = {f"sparse - {b}": {lv: stats([top1["sparse"][(lv, s)] - top1[b][(lv, s)] for s in SEEDS])
                                   for lv in LEVELS} for b in ("linear", "dense")}
    cost = {f"{h} source - {lv}": stats([top1[h][("source", s)] - top1[h][(lv, s)] for s in SEEDS])
            for h in arms for lv in ("L080", "L090")}
    means = {h: {lv: statistics.mean(top1[h][(lv, s)] for s in SEEDS) for lv in LEVELS} for h in heads}
    top5 = {h: {lv: statistics.mean(float(acc[h]["source"][(lv, s)]["top5"]) for s in SEEDS) for lv in LEVELS}
            for h in arms}
    trainlvl = {h: {lv: statistics.mean(float(acc[h]["train"][(lv, s)]["top1"]) for s in SEEDS)
                    for lv in ("L080", "L090")} for h in arms}
    res = {"selected": selected, "labels": label, "checks": checks, "family": fam, "holm_order": order,
           "already_known": known, "exploratory": {"switch_gain": switch_gain, "per_level": per_level,
                                                   "mean_top1": means, "mean_top5": top5,
                                                   "train_level_eval_top1": trainlvl, "compression_cost": cost}}
    (HERE / "analysis.json").write_text(json.dumps(res, indent=2), encoding="utf-8")

    p = lambda v: f"{100 * v:+.2f}"  # noqa: E731
    q = lambda v: f"{100 * v:.2f}"  # noqa: E731
    yn = lambda b: "yes" if b else "no"  # noqa: E731

    def row(name, e):
        return (f"| {name} | {p(e['mean'])} | {q(e['sd'])} | [{p(e['ci_low'])}, {p(e['ci_high'])}] | "
                f"{e['positive']}/{e['n']} | {e['p']:.4f} |")

    L = ["# FAIR-001 phase B analysis (generated by analyze.py)", "",
         "Locked selection: FAIR-001S. Metric: ImageNetV2-source top-1; paired by seed 45-51 (n = 7, df = 6).", "",
         "## Heads used", ""] + [f"- **{arm}:** {label[arm]}" for arm in arms]
    L += ["", "## Checks for new runs", ""]
    L += [f"- {arm}: {json.dumps(c)}" for arm, c in checks.items()] or ["- none (no arm switched)"]
    L += ["", "## Mean accuracy (%)", "", "| Head | source | L080 | L090 |", "| --- | --- | --- | --- |"]
    L += [f"| {h} | " + " | ".join(q(means[h][lv]) for lv in LEVELS) + " |" for h in heads]
    L += ["", "## CONFIRMATORY family (2 tests)", "",
          "| Test | Mean (pp) | sd | 95% CI | positive | p | Holm p | detected | meaningful @1.0 | meaningful @0.5 | "
          "Holm-detected | both heads' results already known |",
          "| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |"]
    for k, e in fam.items():
        L.append(row(k, e) + f" {e['p_holm']:.4f} | {yn(e['detected'])} | {yn(e['meaningful_1.0pp'])} | "
                 f"{yn(e['meaningful_0.5pp'])} | {yn(e['holm_detected'])} | {yn(known[k[:2]])} |")
    L += ["", "## EXPLORATORY", "", "### Switched arms: new adopted config - old setting", "",
          "| Comparison | Mean (pp) | sd | 95% CI | positive | p |", "| --- | --- | --- | --- | --- | --- |"]
    L += [row(k, e) for k, e in switch_gain.items()] or ["| none | | | | | |"]
    L += ["", "### Per-level differences", "",
          "| Comparison | Level | Mean (pp) | sd | 95% CI | positive | p |", "| --- | --- | --- | --- | --- | --- | --- |"]
    for comp, by in per_level.items():
        for lv, e in by.items():
            L.append(row(f"{comp} | {lv}", e))
    L += ["", "### Compression cost", "", "| Cost | Mean (pp) | sd | 95% CI | positive | p |",
          "| --- | --- | --- | --- | --- | --- |"] + [row(k, e) for k, e in cost.items()]
    L += ["", "### Top-5 (source eval) and top-1 at the training level (%)", "",
          "| Head | top-5 source | top-5 L080 | top-5 L090 | top-1 train-level L080 | top-1 train-level L090 |",
          "| --- | --- | --- | --- | --- | --- |"]
    L += [f"| {h} | {q(top5[h]['source'])} | {q(top5[h]['L080'])} | {q(top5[h]['L090'])} | "
          f"{q(trainlvl[h]['L080'])} | {q(trainlvl[h]['L090'])} |" for h in arms]
    (HERE / "analysis.md").write_text("\n".join(L) + "\n", encoding="utf-8")
    print("\n".join(L))


if __name__ == "__main__":
    main()

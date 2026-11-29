"""LOSSK-001 phase B analysis (ImageNetV2), implementing the rule pre-registered in task.json.
Adapted from WD-001/analyze.py (same statistics code) after phase A and the LOSSK-001S lock, while phase B ran,
before any phase-B result was read.

    python -B ai_harness/artifacts/LOSSK-001/analyze.py   (from Final Project; standard library only)

Metric: ImageNetV2-source top-1 of best.pt, paired by seed 45-51 (n = 7, df = 6, t = 2.447).
Confirmatory family (2 tests, pooled over source/L080/L090 as the per-seed mean of per-level differences):
K1 adopted (w3_k512) - sparse M2048 (w1_k512); K2 adopted - linear. Comparison heads are RETEST-001's runs (same
seeds, levels, splits). Detected = CI excludes 0; meaningful = detected and |mean| >= tolerance, reported at 1.0 pp
(working) and 0.5 pp; Holm over the 2 tests.
Checks: 21 runs with full histories and the locked config, split digests equal SEED-001's, selected epochs, instability.
Exploratory: adopted vs dense M2048 and sparse M4096, per-level gaps, compression costs, top-5, training-level eval.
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
NEW = ["w3_k512"]
OLD = ["sparse-M2048", "linear", "dense-M2048", "sparse-M4096"]
T975 = 2.447
TOLS = (0.010, 0.005)
RISE = 1.05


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


def load(path, phase, head_part):
    acc = defaultdict(dict)  # (head, "source"|"train") -> {(level, seed): row}
    seen, rows = set(), 0
    for r in csv.DictReader(open(path, encoding="utf-8")):
        if r["phase"] != phase:
            continue
        key = (r["run_dir"], r["eval_level"])
        assert key not in seen, ("duplicate test row", key)
        seen.add(key)
        rows += 1
        h = Path(r["run_dir"]).parts[head_part]
        cell = (r["train_level"], int(r["seed"]))
        if r["eval_level"] == "source":
            acc[(h, "source")][cell] = r
        if r["eval_level"] == r["train_level"]:
            acc[(h, "train")][cell] = r
    return acc, rows


def main():
    selected = json.loads((ROOT / "ai_harness/artifacts/LOSSK-001S/selected.json").read_text())
    assert selected == json.loads((HERE / "selected.json").read_text())
    assert selected["adopted"] == NEW[0] and selected["retest_triggered"]
    new, rows = load(ROOT / "runs/LOSSK-001/results.csv", "lossk-test", 3)
    assert rows == 7 + 2 * 14, rows
    old, _ = load(ROOT / "runs/RETEST-001/results.csv", "retest", 2)
    acc = {**new, **old}
    for h in NEW + OLD:
        for ev in ("source", "train"):
            assert len(acc[(h, ev)]) == 21, (h, ev, len(acc[(h, ev)]))
    top1 = {h: {k: float(r["top1"]) for k, r in acc[(h, "source")].items()} for h in NEW + OLD}

    s001 = defaultdict(set)
    for r in csv.DictReader(open(ROOT / "runs/SEED-001/results.csv", encoding="utf-8")):
        s001[int(r["seed"])].add(r["split_digest"])
    digests, epochs, instab, nruns = defaultdict(set), [], 0, 0
    for lv in LEVELS:
        for s in SEEDS:
            d = json.loads((ROOT / "runs/LOSSK-001/test" / NEW[0] / lv / f"seed{s}" / "done.json").read_text())
            assert (d["reconstruction_weight"], d["k"], d["atoms"], d["lr"], d["epochs"]) == (
                selected["reconstruction_weight"], selected["k"], selected["atoms"], selected["lr"], selected["epochs"])
            assert d["dependency_weight"] == 0 and d["coherence_weight"] == 0 and len(d["history"]) == 20
            nruns += 1
            digests[s].add(d["split_digest"])
            epochs.append(d["best_epoch"])
            L = [e["train_loss"] for e in d["history"]]
            instab += any(b > a * RISE for a, b in zip(L, L[1:]))
    digest_ok = all(digests[s] == s001[s] for s in SEEDS)

    def pooled(a, b):
        return stats([statistics.mean(top1[a][(lv, s)] - top1[b][(lv, s)] for lv in LEVELS) for s in SEEDS])

    a = NEW[0]
    fam = {"K1 w3_k512 - sparse-M2048 (w1_k512)": pooled(a, "sparse-M2048"),
           "K2 w3_k512 - linear": pooled(a, "linear")}
    order = sorted(fam, key=lambda k: fam[k]["p"])
    run = 0.0
    for i, k in enumerate(order):
        run = max(run, min(1.0, (len(order) - i) * fam[k]["p"]))
        fam[k]["p_holm"] = run
        fam[k]["holm_detected"] = run < 0.05
    expl_pooled = {"w3_k512 - dense-M2048": pooled(a, "dense-M2048"),
                   "w3_k512 - sparse-M4096": pooled(a, "sparse-M4096")}
    per_level = {f"{a} - {b}": {lv: stats([top1[a][(lv, s)] - top1[b][(lv, s)] for s in SEEDS]) for lv in LEVELS}
                 for b in OLD}
    cost = {f"{h} source - {lv}": stats([top1[h][("source", s)] - top1[h][(lv, s)] for s in SEEDS])
            for h in NEW + OLD for lv in ("L080", "L090")}
    cost_diff = {f"cost({a}) - cost({b}) at {lv}": stats(
        [(top1[a][("source", s)] - top1[a][(lv, s)]) - (top1[b][("source", s)] - top1[b][(lv, s)]) for s in SEEDS])
        for lv in ("L080", "L090") for b in ("sparse-M2048", "linear")}
    means = {h: {lv: statistics.mean(top1[h][(lv, s)] for s in SEEDS) for lv in LEVELS} for h in NEW + OLD}
    top5 = {h: {lv: statistics.mean(float(acc[(h, "source")][(lv, s)]["top5"]) for s in SEEDS) for lv in LEVELS}
            for h in NEW + OLD}
    trainlvl = {h: {lv: statistics.mean(float(acc[(h, "train")][(lv, s)]["top1"]) for s in SEEDS)
                    for lv in ("L080", "L090")} for h in NEW + OLD}
    sel = {"median": statistics.median(epochs), "ge_19": sum(e >= 19 for e in epochs),
           "le2": sum(e <= 2 for e in epochs), "epochs": epochs}
    res = {"runs": nruns, "selected": selected, "split_digests_match_seed001": digest_ok, "selected_epochs": sel,
           "instability_runs": instab, "family": fam, "holm_order": order,
           "exploratory": {"pooled": expl_pooled, "per_level": per_level, "mean_top1": means, "mean_top5": top5,
                           "train_level_eval_top1": trainlvl, "compression_cost": cost,
                           "compression_cost_differences": cost_diff}}
    (HERE / "analysis.json").write_text(json.dumps(res, indent=2), encoding="utf-8")

    p = lambda v: f"{100 * v:+.2f}"  # noqa: E731
    q = lambda v: f"{100 * v:.2f}"  # noqa: E731
    yn = lambda b: "yes" if b else "no"  # noqa: E731

    def row(name, e):
        return (f"| {name} | {p(e['mean'])} | {q(e['sd'])} | [{p(e['ci_low'])}, {p(e['ci_high'])}] | "
                f"{e['positive']}/{e['n']} | {e['p']:.4f} |")

    L = ["# LOSSK-001 phase B analysis (generated by analyze.py)", "",
         f"Runs: {nruns}/21. Locked selection (LOSSK-001S): {json.dumps(selected)}. Split digests equal SEED-001's: "
         f"**{digest_ok}**. Metric: ImageNetV2-source top-1; paired by seed 45-51 (n = 7, df = 6). Comparison heads: "
         "RETEST-001 runs (sparse-M2048 = w1_k512, lr 1e-4; linear lr 3e-4; 20 epochs).", "",
         "## Mean accuracy (%)", "", "| Head | source | L080 | L090 |", "| --- | --- | --- | --- |"]
    L += [f"| {h} | " + " | ".join(q(means[h][lv]) for lv in LEVELS) + " |" for h in NEW + OLD]
    L += ["", "## CONFIRMATORY family (2 tests)", "",
          "| Test | Mean (pp) | sd | 95% CI | positive | p | Holm p | detected | meaningful @1.0 | meaningful @0.5 | "
          "Holm-detected |", "| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |"]
    for k, e in fam.items():
        L.append(row(k, e) + f" {e['p_holm']:.4f} | {yn(e['detected'])} | {yn(e['meaningful_1.0pp'])} | "
                 f"{yn(e['meaningful_0.5pp'])} | {yn(e['holm_detected'])} |")
    L += ["", "## Checks", "",
          f"- Median selected epoch {sel['median']}; at epoch >= 19: {sel['ge_19']}/21; at epoch <= 2: {sel['le2']}/21; "
          f"unstable runs: {instab}/21.",
          "", "## EXPLORATORY", "", "### Pooled, other heads", "",
          "| Comparison | Mean (pp) | sd | 95% CI | positive | p |", "| --- | --- | --- | --- | --- | --- |"]
    L += [row(k, e) for k, e in expl_pooled.items()]
    L += ["", "### Per-level differences", "",
          "| Comparison | Level | Mean (pp) | sd | 95% CI | positive | p |", "| --- | --- | --- | --- | --- | --- | --- |"]
    for comp, by in per_level.items():
        for lv, e in by.items():
            L.append(row(f"{comp} | {lv}", e))
    L += ["", "### Compression cost", "", "| Cost | Mean (pp) | sd | 95% CI | positive | p |",
          "| --- | --- | --- | --- | --- | --- |"] + [row(k, e) for k, e in cost.items()]
    L += ["", "### Compression-cost differences", "", "| Comparison | Mean (pp) | sd | 95% CI | positive | p |",
          "| --- | --- | --- | --- | --- | --- |"] + [row(k, e) for k, e in cost_diff.items()]
    L += ["", "### Top-5 (source eval) and top-1 at the training level (%)", "",
          "| Head | top-5 source | top-5 L080 | top-5 L090 | top-1 train-level L080 | top-1 train-level L090 |",
          "| --- | --- | --- | --- | --- | --- |"]
    L += [f"| {h} | {q(top5[h]['source'])} | {q(top5[h]['L080'])} | {q(top5[h]['L090'])} | "
          f"{q(trainlvl[h]['L080'])} | {q(trainlvl[h]['L090'])} |" for h in NEW + OLD]
    (HERE / "analysis.md").write_text("\n".join(L) + "\n", encoding="utf-8")
    print("\n".join(L))


if __name__ == "__main__":
    main()

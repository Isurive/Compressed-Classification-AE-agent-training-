"""R50-001 phase B analysis (ImageNetV2, frozen ResNet-50 V1), implementing the rules pre-registered in task.json.
Statistics code as FAIR-001/analyze.py. Written while the ResNet-50 features were being extracted, before any
ResNet-50 training or test result existed.

    python -B ai_harness/artifacts/R50-001/analyze.py   (from Final Project; standard library only)

Metric: ImageNetV2-source top-1 of best.pt, paired by seed 45-51 (n 7, df 6, t 2.447). Heads: the R50-001S-locked
linear and dense M8192 settings.
Primary: P1 linear source - L080, P2 linear source - L090, P3 dense source - L080, P4 dense source - L090
(mean, sd, unadjusted 95% CI, sign count, p, Holm over the four; Holm does not enter the readings).
Readings (each head's unadjusted CI), in this order: level 80 per head at 1.0 pp; headline (linear reading with
dense beside it; the one-line headline takes the weaker); level 80 per head at 0.5 pp; level 90 per head at 1.0 pp.
Secondary S1: dense - linear pooled over the 3 levels (per-seed mean of per-level differences).
Checks: runs, configs, histories, split digests vs SEED-001, selected epochs, instability, per-run backbone_top1.
Exploratory: R50 - R18 per head and level, cost(R50) - cost(R18), retention, gap to the untouched ResNet-50,
top-5, training-level evaluation, per-level head differences.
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
OUT = ROOT / "runs" / "R50-001"
LEVELS = ["source", "L080", "L090"]
SEEDS = list(range(45, 52))
T975 = 2.447
TOLS = {"1.0": 0.010, "0.5": 0.005}
RISE = 1.05
TIE_IMAGES = 2
READINGS = ["holds", "holds on average, not shown", "does not hold on average", "shown not to hold"]
R18 = {"linear": "lr3e-4_wd1e-3", "dense": "w10"}  # FAIR-001's locked ResNet-18 heads
R18_COST_L090 = {"linear": 1.45, "dense": 1.90}     # FAIR-001, pp, quoted in task.json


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
            "positive": sum(x > 0 for x in xs), "negative": sum(x < 0 for x in xs), "detected": det,
            "meaningful_1.0pp": det and abs(m) >= TOLS["1.0"], "meaningful_0.5pp": det and abs(m) >= TOLS["0.5"],
            "values": xs}


def reading(cost, tol):
    if cost["ci_low"] >= tol:
        return READINGS[3]
    if cost["mean"] >= tol:
        return READINGS[2]
    if cost["ci_high"] >= tol:
        return READINGS[1]
    return READINGS[0]


def load(path, phase, head_part, head, tag=None):
    """{"source"|"train": {(level, seed): row}} for one head of one results.csv."""
    acc, seen = defaultdict(dict), set()
    for r in csv.DictReader(open(path, encoding="utf-8")):
        parts = Path(r["run_dir"]).parts
        if r["phase"] != phase or parts[head_part] != head or (tag and parts[head_part + 1] != tag):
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


def pp(x):
    return 100 * x


def main():
    selected = json.loads((ROOT / "ai_harness/artifacts/R50-001S/selected.json").read_text())
    assert selected == json.loads((HERE / "selected.json").read_text())
    ref = json.loads((OUT / "reference.json").read_text())
    s001 = defaultdict(set)
    for r in csv.DictReader(open(ROOT / "runs/SEED-001/results.csv", encoding="utf-8")):
        s001[int(r["seed"])].add(r["split_digest"])
    heads = ("linear", "dense")
    acc, checks = {}, {}
    for h in heads:
        v = selected[h]
        acc[h] = load(OUT / "results.csv", "r50-test", 2, h, v["c_star"])
        acc[f"{h} R18"] = load(ROOT / "runs/FAIR-001/results.csv", "fair-test", 3, h, R18[h])
        digests, epochs, instab, bb_fail, bb_max = defaultdict(set), [], 0, 0, 0.0
        for lv in LEVELS:
            for s in SEEDS:
                d = json.loads((OUT / "test" / h / v["c_star"] / lv / f"seed{s}" / "done.json").read_text())
                for key, val in v["config"].items():
                    assert d[key] == val, (h, key, d[key], val)
                assert len(d["history"]) == 20 and d["epochs"] == 20 and d["backbone"] == "resnet50"
                digests[s].add(d["split_digest"])
                epochs.append(d["best_epoch"])
                if h == "dense":
                    L = [e["train_loss"] for e in d["history"]]
                    instab += any(b > a * RISE for a, b in zip(L, L[1:]))
                if lv == "source":
                    for e in d["history"]:
                        diff = abs(e["val_backbone_top1"] - ref["val_split_backbone_top1"][str(s)]) * 5000
                        bb_max = max(bb_max, diff)
                        bb_fail += diff > TIE_IMAGES + 1e-6
        med = statistics.median(epochs)
        checks[h] = {"runs": len(epochs), "split_digests_match_seed001": all(digests[s] == s001[s] for s in SEEDS),
                     "median_selected_epoch": med, "ge_19": sum(e >= 19 for e in epochs),
                     "le_2": sum(e <= 2 for e in epochs), "budget_binds": med >= 19, "unstable_runs": instab,
                     "backbone_top1_max_diff_images": bb_max, "backbone_top1_failures": bb_fail}
    top1 = {h: {k: float(r["top1"]) for k, r in acc[h]["source"].items()} for h in acc}

    def cost(h, lv):
        return stats([top1[h][("source", s)] - top1[h][(lv, s)] for s in SEEDS])

    fam = {"P1 linear source - L080": cost("linear", "L080"), "P2 linear source - L090": cost("linear", "L090"),
           "P3 dense source - L080": cost("dense", "L080"), "P4 dense source - L090": cost("dense", "L090")}
    order = sorted(fam, key=lambda k: fam[k]["p"])
    run = 0.0
    for i, k in enumerate(order):
        run = max(run, min(1.0, (len(order) - i) * fam[k]["p"]))
        fam[k]["p_holm"] = run
        fam[k]["holm_detected"] = run < 0.05
    c80 = {"linear": fam["P1 linear source - L080"], "dense": fam["P3 dense source - L080"]}
    c90 = {"linear": fam["P2 linear source - L090"], "dense": fam["P4 dense source - L090"]}
    readings = {
        "1_level80_1.0pp": {h: reading(c80[h], TOLS["1.0"]) for h in heads},
        "3_level80_0.5pp": {h: reading(c80[h], TOLS["0.5"]) for h in heads},
        "4_level90_1.0pp": {h: reading(c90[h], TOLS["1.0"]) for h in heads}}
    r1 = readings["1_level80_1.0pp"]
    headline = READINGS[max(READINGS.index(r1[h]) for h in heads)]
    readings["2_headline"] = {"linear": r1["linear"], "dense": r1["dense"], "heads_agree": r1["linear"] == r1["dense"],
                              "one_line_headline": headline}
    s1 = stats([statistics.mean(top1["dense"][(lv, s)] - top1["linear"][(lv, s)] for lv in LEVELS) for s in SEEDS])
    if not s1["detected"]:
        s1_reading = ("no detected difference, as in the exploratory ResNet-18 comparison (dense w 10 - linear +0.19 "
                      "[-0.14, +0.52]); not an equivalence result")
    elif s1["mean"] > 0 and s1["meaningful_1.0pp"]:
        s1_reading = "on ResNet-50 the wider dictionary head beats linear (at 1.0 pp)"
    elif s1["mean"] > 0 and s1["meaningful_0.5pp"]:
        s1_reading = "on ResNet-50 the wider dictionary head beats linear (at 0.5 pp only); described as measured"
    else:
        s1_reading = "described as measured"

    # Exploratory
    r50_ref = ref["imagenetv2"]
    backbone_effect = {h: {lv: stats([top1[h][(lv, s)] - top1[f"{h} R18"][(lv, s)] for s in SEEDS]) for lv in LEVELS}
                       for h in heads}
    cost_diff = {h: {lv: stats([(top1[h][("source", s)] - top1[h][(lv, s)])
                                - (top1[f"{h} R18"][("source", s)] - top1[f"{h} R18"][(lv, s)]) for s in SEEDS])
                     for lv in ("L080", "L090")} for h in heads}
    means = {h: {lv: statistics.mean(top1[h][(lv, s)] for s in SEEDS) for lv in LEVELS} for h in acc}
    retention = {h: {lv: means[h][lv] / means[h]["source"] for lv in ("L080", "L090")} for h in acc}
    gap_to_untouched = {h: {lv: means[h][lv] - r50_ref["source"]["top1"] for lv in LEVELS} for h in heads}
    top5 = {h: {lv: statistics.mean(float(acc[h]["source"][(lv, s)]["top5"]) for s in SEEDS) for lv in LEVELS}
            for h in acc}
    trainlvl = {h: {lv: statistics.mean(float(acc[h]["train"][(lv, s)]["top1"]) for s in SEEDS)
                    for lv in ("L080", "L090")} for h in heads}
    per_level = {lv: stats([top1["dense"][(lv, s)] - top1["linear"][(lv, s)] for s in SEEDS]) for lv in LEVELS}

    res = {"selected": selected, "checks": checks, "family_P": fam, "holm_order": order, "readings": readings,
           "S1_dense_minus_linear": s1, "S1_reading": s1_reading,
           "exploratory": {"backbone_effect_R50_minus_R18": backbone_effect, "cost_R50_minus_cost_R18": cost_diff,
                           "mean_top1": means, "retention": retention, "gap_to_untouched_R50": gap_to_untouched,
                           "untouched_R50_imagenetv2": r50_ref, "mean_top5": top5, "train_level_eval": trainlvl,
                           "per_level_dense_minus_linear": per_level}}
    (HERE / "analysis.json").write_text(json.dumps(res, indent=2) + "\n")

    def row(name, e):
        return (f"| {name} | {pp(e['mean']):+.2f} | {pp(e['sd']):.2f} | [{pp(e['ci_low']):+.2f}, {pp(e['ci_high']):+.2f}]"
                f" | {e['positive']}/{e['n']} |")

    yn = lambda b: "yes" if b else "no"  # noqa: E731
    L = ["# R50-001 phase B (ImageNetV2, frozen ResNet-50 V1)", "",
         "Generated by `analyze.py`. Metric: ImageNetV2-source top-1, paired by seed 45-51 (n 7, df 6). "
         "pp = percentage points. Heads: linear " + selected["linear"]["c_star"] + ", dense M8192 "
         + selected["dense"]["c_star"] + " (R50-001S lock).", "",
         "## Mean ImageNetV2-source top-1 (%)", "",
         "| head | source | L080 | L090 |", "| --- | --- | --- | --- |"]
    for h in acc:
        name = h if h in heads else f"{h.split()[0]} (ResNet-18, FAIR-001 {R18[h.split()[0]]})"
        L.append(f"| {name} | " + " | ".join(f"{pp(means[h][lv]):.2f}" for lv in LEVELS) + " |")
    L.append(f"| untouched ResNet-50 classifier (reference) | "
             + " | ".join(f"{pp(r50_ref[lv]['top1']):.2f}" for lv in LEVELS) + " |")
    L += ["", "## Primary family P: storage cost on ResNet-50 (source - level)", "",
          "| quantity | mean (pp) | sd | 95% CI (unadjusted) | positive | p | Holm p | detected | Holm detected |",
          "| --- | --- | --- | --- | --- | --- | --- | --- | --- |"]
    for k, e in fam.items():
        L.append(row(k, e) + f" {e['p']:.4f} | {e['p_holm']:.4f} | {yn(e['detected'])} | {yn(e['holm_detected'])} |")
    L += ["", "Holm detection is reported for completeness and does not enter the readings.", "",
          "## Readings (pre-declared order)", "",
          f"1. **Level 80, 1.0 pp:** linear: **{r1['linear']}**; dense: **{r1['dense']}**.",
          f"2. **Headline:** linear {r1['linear']} (dense {r1['dense']}); heads agree: {yn(r1['linear'] == r1['dense'])}; "
          f"one-line headline (weaker of the two): **{headline}**.",
          f"3. **Level 80, 0.5 pp:** linear: {readings['3_level80_0.5pp']['linear']}; dense: "
          f"{readings['3_level80_0.5pp']['dense']}.",
          f"4. **Level 90, 1.0 pp (for information):** linear: {readings['4_level90_1.0pp']['linear']} "
          f"(ResNet-18: {R18_COST_L090['linear']:.2f} pp); dense: {readings['4_level90_1.0pp']['dense']} "
          f"(ResNet-18: {R18_COST_L090['dense']:.2f} pp).", "",
          "## Secondary S1: dense - linear (pooled over source/L080/L090)", "",
          "| quantity | mean (pp) | sd | 95% CI | positive | p | detected | meaningful 1.0 | meaningful 0.5 |",
          "| --- | --- | --- | --- | --- | --- | --- | --- | --- |",
          row("S1 dense - linear", s1) + f" {s1['p']:.4f} | {yn(s1['detected'])} | {yn(s1['meaningful_1.0pp'])} | "
          f"{yn(s1['meaningful_0.5pp'])} |", "", f"Reading: {s1_reading}. Capacity (25 M vs 2 M deployed parameters) "
          "is disclosed: a positive result could reflect capacity rather than the dictionary design.", "",
          "## Checks", ""]
    for h, c in checks.items():
        L.append(f"- {h}: {c['runs']}/21 runs; split digests match SEED-001: {c['split_digests_match_seed001']}; "
                 f"median selected epoch {c['median_selected_epoch']:g} (>= 19: {c['ge_19']}, <= 2: {c['le_2']}; "
                 f"budget binds: {yn(c['budget_binds'])}); unstable runs: {c['unstable_runs']}; backbone_top1 max "
                 f"difference {c['backbone_top1_max_diff_images']:.1f} images, failures {c['backbone_top1_failures']}.")
    L += ["", "## Exploratory (labeled; uncorrected)", "",
          "Backbone effect, ResNet-50 - ResNet-18 (FAIR-001 heads; for dense this is backbone plus width M 2048 -> 8192):", "",
          "| head | level | mean (pp) | 95% CI | positive |", "| --- | --- | --- | --- | --- |"]
    for h in heads:
        for lv in LEVELS:
            e = backbone_effect[h][lv]
            L.append(f"| {h} | {lv} | {pp(e['mean']):+.2f} | [{pp(e['ci_low']):+.2f}, {pp(e['ci_high']):+.2f}] | "
                     f"{e['positive']}/7 |")
    L += ["", "Cost difference, cost(ResNet-50) - cost(ResNet-18), paired by seed (negative = cheaper on ResNet-50):", "",
          "| head | level | mean (pp) | 95% CI | positive |", "| --- | --- | --- | --- | --- |"]
    for h in heads:
        for lv in ("L080", "L090"):
            e = cost_diff[h][lv]
            L.append(f"| {h} | {lv} | {pp(e['mean']):+.2f} | [{pp(e['ci_low']):+.2f}, {pp(e['ci_high']):+.2f}] | "
                     f"{e['positive']}/7 |")
    L += ["", "Retention (level accuracy / source accuracy): "
          + "; ".join(f"{h}: " + ", ".join(f"{lv} {100 * retention[h][lv]:.2f}%" for lv in ("L080", "L090"))
                      for h in acc) + ".",
          "", "Gap to the untouched ResNet-50 classifier (pp): "
          + "; ".join(f"{h}: " + ", ".join(f"{lv} {pp(gap_to_untouched[h][lv]):+.2f}" for lv in LEVELS) for h in heads)
          + ".",
          "", "Mean top-5 (%): " + "; ".join(f"{h}: " + ", ".join(f"{lv} {pp(top5[h][lv]):.2f}" for lv in LEVELS)
                                             for h in acc) + ".",
          "", "Training-level evaluation, top-1 (%): " + "; ".join(
              f"{h}: " + ", ".join(f"{lv} {pp(trainlvl[h][lv]):.2f}" for lv in ("L080", "L090")) for h in heads) + ".",
          "", "Per-level dense - linear (pp): " + ", ".join(
              f"{lv} {pp(per_level[lv]['mean']):+.2f} [{pp(per_level[lv]['ci_low']):+.2f}, "
              f"{pp(per_level[lv]['ci_high']):+.2f}]" for lv in LEVELS) + "."]
    (HERE / "analysis.md").write_text("\n".join(L) + "\n")
    print("\n".join(L))


if __name__ == "__main__":
    main()

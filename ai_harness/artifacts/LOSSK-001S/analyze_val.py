"""LOSSK-001 phase A analysis (validation only), implementing the rules pre-registered in task.json.
Written while phase A ran, before any phase-A result was read.

    python -B ai_harness/artifacts/LOSSK-001/analyze_val.py   (from Final Project; standard library only)

Configs: reconstruction weight w {0.1, 0.3, 1, 3} x k {256, 512, 1024}, sparse M2048, lr 1e-4, 20 epochs.
Metric: validation top-1 of the run's best epoch (done.json val_top1; best by top-1 then lower CE over 20 epochs).
Cells: source/L090 x seeds 42-44 (6), paired by cell.
(1) baseline b = w1_k512. (2) c* = highest mean top-1, ties by lower mean CE. (3) adopt c* only if c* != b,
mean gain >= 0.30 pp and positive in >= 5/6 cells. (4) re-test trigger: adopted and mean gain >= 0.50 pp.
(5) flags: w edge (0.1 or 3), k edge (256 or 1024), budget binds (median best epoch >= 19).
(6) every config vs b (mean, sd, paired-t 95% CI df 5, sign count); marginal means over w and k.
(7) sanity: w1_k512 reproduces runs/LR-002/sparse-M2048/lr1e-4 exactly. (8) instability (loss rises > 5%).
Exploratory: adopted config vs LR-002 dense-M2048 lr1e-4 and linear lr3e-4 (20 epochs) on the same cells.
Writes selected.json, analysis_val.md and analysis_val.json next to this file.
"""
import json
import math
import statistics
from pathlib import Path

ROOT = Path(__file__).resolve().parents[3]
HERE = Path(__file__).resolve().parent
VAL = ROOT / "runs" / "LOSSK-001" / "val"
LR2 = ROOT / "runs" / "LR-002"
WEIGHTS = [0.1, 0.3, 1.0, 3.0]
KS = [256, 512, 1024]
CELLS = [(lv, s) for lv in ("source", "L090") for s in (42, 43, 44)]
BASE = (1.0, 512)
T975 = 2.5706  # df 5
RISE = 1.05


def tag(w, k):
    return f"w{w:g}_k{k}"


def load(path):
    return json.loads(path.read_text())


def stats(diffs):
    m = statistics.mean(diffs)
    sd = statistics.stdev(diffs)
    h = T975 * sd / math.sqrt(len(diffs))
    return {"mean_pp": 100 * m, "sd_pp": 100 * sd, "ci_pp": [100 * (m - h), 100 * (m + h)],
            "positive": sum(d > 0 for d in diffs), "negative": sum(d < 0 for d in diffs), "n": len(diffs)}


def main():
    runs = {}
    for w in WEIGHTS:
        for k in KS:
            for lv, s in CELLS:
                runs[(w, k, lv, s)] = load(VAL / tag(w, k) / lv / f"seed{s}" / "done.json")
    assert len(runs) == 72
    checks = {"runs": len(runs), "full_histories": sum(len(r["history"]) == 20 for r in runs.values()),
              "phases": sorted({r["phase"] for r in runs.values()}),
              "results_csv_exists": (ROOT / "runs" / "LOSSK-001" / "results.csv").exists()}
    digests = {}
    for (w, k, lv, s), r in runs.items():
        digests.setdefault(s, set()).add(r["split_digest"])
    checks["digests_per_seed"] = {s: len(d) for s, d in digests.items()}

    # (7) sanity vs LR-002
    sanity = []
    for lv, s in CELLS:
        new = runs[(*BASE, lv, s)]
        old = load(LR2 / "sparse-M2048" / "lr1e-4" / lv / f"seed{s}" / "done.json")
        same = all(new[x] == old[x] for x in ("val_top1", "best_epoch", "split_digest"))
        sanity.append({"cell": f"{lv}/seed{s}", "new": new["val_top1"], "lr002": old["val_top1"],
                       "best_epoch": [new["best_epoch"], old["best_epoch"]], "identical": same})
    checks["sanity_identical"] = sum(x["identical"] for x in sanity)

    # (8) instability
    unstable = []
    for key, r in runs.items():
        h = r["history"]
        rises = [e["epoch"] for a, e in zip(h, h[1:]) if e["train_loss"] > RISE * a["train_loss"]]
        if rises:
            unstable.append({"run": r["run_dir"], "epochs": rises})
    checks["unstable_runs"] = len(unstable)

    table = {}
    for w in WEIGHTS:
        for k in KS:
            accs = [runs[(w, k, lv, s)]["val_top1"] for lv, s in CELLS]
            ces = [runs[(w, k, lv, s)]["val_ce"] for lv, s in CELLS]
            eps = [runs[(w, k, lv, s)]["best_epoch"] for lv, s in CELLS]
            table[(w, k)] = {"mean_top1": statistics.mean(accs), "mean_ce": statistics.mean(ces),
                             "accs": accs, "median_best_epoch": statistics.median(eps),
                             "src_top1": statistics.mean(accs[:3]), "l090_top1": statistics.mean(accs[3:])}
    best = max(table, key=lambda c: (table[c]["mean_top1"], -table[c]["mean_ce"]))
    vs_base = {}
    for c, t in table.items():
        if c == BASE:
            continue
        vs_base[c] = stats([a - b for a, b in zip(t["accs"], table[BASE]["accs"])])
    gain = vs_base.get(best)
    adopt = best != BASE and gain["mean_pp"] >= 0.30 and gain["positive"] >= 5
    adopted = best if adopt else BASE
    trigger = adopt and gain["mean_pp"] >= 0.50
    flags = []
    if adopted[0] in (0.1, 3.0):
        flags.append("w edge")
    if adopted[1] in (256, 1024):
        flags.append("k edge")
    if table[adopted]["median_best_epoch"] >= 19:
        flags.append("budget binds")
    marg_w = {w: statistics.mean(table[(w, k)]["mean_top1"] for k in KS) for w in WEIGHTS}
    marg_k = {k: statistics.mean(table[(w, k)]["mean_top1"] for w in WEIGHTS) for k in KS}

    # Exploratory: adopted vs LR-002 dense / linear (20 epochs)
    expl = {}
    for name, sub in (("dense-M2048 lr1e-4", "dense-M2048/lr1e-4"), ("linear lr3e-4", "linear/lr3e-4")):
        ref = [load(LR2 / sub / lv / f"seed{s}" / "done.json") for lv, s in CELLS]
        accs = []
        for r in ref:
            if "history" in r and r["history"]:
                accs.append(max((e for e in r["history"] if e["epoch"] <= 20),
                                key=lambda e: (e["val_top1"], -e["val_ce"]))["val_top1"])
            else:
                accs.append(r["val_top1"])
        expl[name] = stats([a - b for a, b in zip(table[adopted]["accs"], accs)])
        expl[name]["ref_mean_top1"] = statistics.mean(accs)

    selected = {"task": "LOSSK-001", "best_config": tag(*best), "adopted": tag(*adopted),
                "reconstruction_weight": adopted[0], "k": adopted[1], "atoms": 2048, "lr": 1e-4, "epochs": 20,
                "switch_rule_met": adopt, "retest_triggered": trigger, "flags": flags,
                "gain_vs_baseline_pp": None if best == BASE else gain["mean_pp"]}
    out = {"checks": checks, "sanity": sanity, "unstable": unstable, "selected": selected,
           "table": {tag(*c): t for c, t in table.items()},
           "vs_baseline": {tag(*c): v for c, v in vs_base.items()},
           "marginal_w": {f"{w:g}": v for w, v in marg_w.items()}, "marginal_k": {str(k): v for k, v in marg_k.items()},
           "exploratory_vs_lr002": expl}
    (HERE / "selected.json").write_text(json.dumps(selected, indent=2) + "\n")
    (HERE / "analysis_val.json").write_text(json.dumps(out, indent=2) + "\n")

    L = ["# LOSSK-001 phase A (validation only)", "",
         "Generated by `analyze_val.py`. Metric: validation top-1 of each run's best epoch (20 epochs), "
         "6 cells (source/L090 x seeds 42-44). pp = percentage points.", "",
         "## Pre-declared result", "",
         f"- Best config c*: **{tag(*best)}** (mean {100 * table[best]['mean_top1']:.2f}%); "
         f"baseline b = w1_k512 (mean {100 * table[BASE]['mean_top1']:.2f}%).",
         (f"- c* - b: {gain['mean_pp']:+.2f} pp, 95% CI [{gain['ci_pp'][0]:+.2f}, {gain['ci_pp'][1]:+.2f}], "
          f"positive in {gain['positive']}/6 cells." if best != BASE else "- c* is the baseline."),
         f"- Switch rule (>= 0.30 pp and >= 5/6 positive): **{'met: adopt ' + tag(*best) if adopt else 'not met: keep w1_k512'}**.",
         f"- Re-test trigger (adopted and >= 0.50 pp): **{'met' if trigger else 'not met: no test data touched'}**.",
         f"- Flags on the adopted config: {', '.join(flags) if flags else 'none'}.", "",
         "## All configs (mean validation top-1, %)", "",
         "| w \\ k | " + " | ".join(str(k) for k in KS) + " | mean over k |",
         "| --- | " + " | ".join("---" for _ in KS) + " | --- |"]
    for w in WEIGHTS:
        L.append(f"| {w:g} | " + " | ".join(f"{100 * table[(w, k)]['mean_top1']:.2f}" for k in KS)
                 + f" | {100 * marg_w[w]:.2f} |")
    L.append("| mean over w | " + " | ".join(f"{100 * marg_k[k]:.2f}" for k in KS) + " | |")
    L += ["", "## Each config vs the baseline w1_k512 (descriptive)", "",
          "| config | mean (pp) | sd | 95% CI (df 5) | + / - cells | source | L090 | median best epoch |",
          "| --- | --- | --- | --- | --- | --- | --- | --- |"]
    for c in sorted(vs_base, key=lambda c: -vs_base[c]["mean_pp"]):
        v, t = vs_base[c], table[c]
        L.append(f"| {tag(*c)} | {v['mean_pp']:+.2f} | {v['sd_pp']:.2f} | [{v['ci_pp'][0]:+.2f}, {v['ci_pp'][1]:+.2f}] "
                 f"| {v['positive']} / {v['negative']} | {100 * t['src_top1']:.2f} | {100 * t['l090_top1']:.2f} "
                 f"| {t['median_best_epoch']:g} |")
    t = table[BASE]
    L.append(f"| w1_k512 (baseline) | 0 | | | | {100 * t['src_top1']:.2f} | {100 * t['l090_top1']:.2f} "
             f"| {t['median_best_epoch']:g} |")
    L += ["", "## Checks", "",
          f"- Runs: {checks['runs']}/72; 20-epoch histories: {checks['full_histories']}/72; phases {checks['phases']}; "
          f"results.csv (test scores) exists: {checks['results_csv_exists']}.",
          f"- Split digests per seed: {checks['digests_per_seed']} (1 each expected).",
          f"- Sanity (w1_k512 vs LR-002 sparse-M2048 lr1e-4): {checks['sanity_identical']}/6 identical "
          "(val top-1, best epoch, split digest).",
          f"- Unstable runs (training loss rises > 5% between epochs): {checks['unstable_runs']}.", "",
          "## Exploratory (labeled; validation only; selection on the same cells)", ""]
    for name, v in expl.items():
        L.append(f"- Adopted {tag(*adopted)} - {name}: {v['mean_pp']:+.2f} pp, CI [{v['ci_pp'][0]:+.2f}, "
                 f"{v['ci_pp'][1]:+.2f}], {v['positive']}/6 positive (reference mean {100 * v['ref_mean_top1']:.2f}%).")
    (HERE / "analysis_val.md").write_text("\n".join(L) + "\n")
    print("\n".join(L))


if __name__ == "__main__":
    main()

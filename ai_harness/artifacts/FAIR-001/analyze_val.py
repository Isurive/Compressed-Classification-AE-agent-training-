"""FAIR-001 phase A analysis (validation only), implementing the rules pre-registered in task.json.
Written while phase A ran, before any phase-A result was read.

    python -B ai_harness/artifacts/FAIR-001/analyze_val.py   (from Final Project; standard library only)

Arms and grids (20 epochs, metric = validation top-1 of the run's best epoch; 6 cells source/L090 x seeds 42-44):
  linear  lr {1e-3, 3e-4, 1e-4} x wd {0, 1e-5, 1e-4, 1e-3, 1e-2}; wd 1e-4 cells from runs/LR-002/linear; baseline
          lr3e-4_wd1e-4
  dense   w {0.1, 0.3, 1, 3, 10}; w 1 from runs/LR-002/dense-M2048/lr1e-4; baseline w1
  sparse  w {0.1, 0.3, 1, 3, 10} x k {256, 512, 1024}; w <= 3 from runs/LOSSK-001/val; baseline w3_k512
Per arm: (1) c* = highest mean top-1, ties by lower mean CE. (2) adopt c* only if c* != b, mean gain >= 0.30 pp and
positive in >= 5/6 cells. (3) flags. (4) every config vs b (mean, sd, paired-t 95% CI df 5, sign count).
(5) sanity: runs/FAIR-001/sanity.json identical; one split digest per seed across all arms. (6) instability
(dictionary heads, training loss rises > 5%). (7) exploratory: adopted sparse - adopted linear / dense.
Writes selected.json, analysis_val.md and analysis_val.json next to this file.
"""
import json
import math
import statistics
from pathlib import Path

ROOT = Path(__file__).resolve().parents[3]
HERE = Path(__file__).resolve().parent
NEW = ROOT / "runs" / "FAIR-001"
LR2 = ROOT / "runs" / "LR-002"
LOSSK = ROOT / "runs" / "LOSSK-001" / "val"
CELLS = [(lv, s) for lv in ("source", "L090") for s in (42, 43, 44)]
T975 = 2.5706  # df 5
RISE = 1.05
LRS = [1e-3, 3e-4, 1e-4]
WDS = [0.0, 1e-5, 1e-4, 1e-3, 1e-2]
WS = [0.1, 0.3, 1.0, 3.0, 10.0]
KS = [256, 512, 1024]


def num(x):
    return "0" if x == 0 else f"{x:.0e}".replace("e-0", "e-").replace("e+0", "e")


def load(path):
    return json.loads(path.read_text())


def stats(diffs):
    m = statistics.mean(diffs)
    sd = statistics.stdev(diffs)
    h = T975 * sd / math.sqrt(len(diffs))
    return {"mean_pp": 100 * m, "sd_pp": 100 * sd, "ci_pp": [100 * (m - h), 100 * (m + h)],
            "positive": sum(d > 0 for d in diffs), "negative": sum(d < 0 for d in diffs), "n": len(diffs)}


def dict_cfg(arm, w, k):
    return {"arm": arm, "model": arm, "atoms": 2048, "k": k, "fc_init": "xavier", "weight_decay": 0.0, "lr": 1e-4,
            "reconstruction_weight": w, "dependency_weight": 0.0, "coherence_weight": 0.0}


def arms():
    """{arm: {tag: (config dict, source label, [run dirs for the 6 cells])}} plus baselines."""
    out = {"linear": {}, "dense": {}, "sparse": {}}
    for lr in LRS:
        for wd in WDS:
            t = f"lr{num(lr)}_wd{num(wd)}"
            cfg = {"arm": "linear", "model": "linear", "atoms": 0, "k": 0, "fc_init": "xavier", "weight_decay": wd,
                   "lr": lr}
            if wd == 1e-4:
                dirs, src = [LR2 / "linear" / f"lr{num(lr)}" / lv / f"seed{s}" for lv, s in CELLS], "LR-002"
            else:
                dirs, src = [NEW / "val" / "linear" / t / lv / f"seed{s}" for lv, s in CELLS], "FAIR-001"
            out["linear"][t] = (cfg, src, dirs)
    for w in WS:
        t = f"w{w:g}"
        if w == 1.0:
            dirs, src = [LR2 / "dense-M2048" / "lr1e-4" / lv / f"seed{s}" for lv, s in CELLS], "LR-002"
        else:
            dirs, src = [NEW / "val" / "dense" / t / lv / f"seed{s}" for lv, s in CELLS], "FAIR-001"
        out["dense"][t] = (dict_cfg("dense", w, 2048), src, dirs)
    for w in WS:
        for k in KS:
            t = f"w{w:g}_k{k}"
            if w == 10.0:
                dirs, src = [NEW / "val" / "sparse" / t / lv / f"seed{s}" for lv, s in CELLS], "FAIR-001"
            else:
                dirs, src = [LOSSK / t / lv / f"seed{s}" for lv, s in CELLS], "LOSSK-001"
            out["sparse"][t] = (dict_cfg("sparse", w, k), src, dirs)
    return out, {"linear": "lr3e-4_wd1e-4", "dense": "w1", "sparse": "w3_k512"}


def flags_for(arm, cfg, median_epoch):
    f = []
    if arm == "linear":
        if cfg["lr"] in (1e-3, 1e-4):
            f.append("lr edge")
        if cfg["weight_decay"] in (0.0, 1e-2):
            f.append("wd edge")
    else:
        if cfg["reconstruction_weight"] in (0.1, 10.0):
            f.append("w edge")
        if arm == "sparse" and cfg["k"] in (256, 1024):
            f.append("k edge")
    if median_epoch >= 19:
        f.append("budget binds")
    return f


def main():
    grid, base = arms()
    checks = {"new_runs": 0, "new_full_histories": 0, "new_phases": set(), "digests": {},
              "results_csv_exists": (NEW / "results.csv").exists(),
              "test_dirs_exist": (NEW / "test").exists()}
    unstable = []
    tables, vs_base, selected, marginals = {}, {}, {}, {}
    for arm, configs in grid.items():
        table = {}
        for t, (cfg, src, dirs) in configs.items():
            runs = [load(d / "done.json") for d in dirs]
            for (lv, s), r in zip(CELLS, runs):
                checks["digests"].setdefault(s, set()).add(r["split_digest"])
                if src == "FAIR-001":
                    checks["new_runs"] += 1
                    checks["new_full_histories"] += len(r["history"]) == 20
                    checks["new_phases"].add(r["phase"])
                    assert r["train_level"] == lv and r["seed"] == s and r["epochs"] == 20
                if arm != "linear":
                    h = r["history"]
                    rises = [e["epoch"] for a, e in zip(h, h[1:])
                             if e["train_loss"] is not None and e["train_loss"] > RISE * a["train_loss"]]
                    if rises:
                        unstable.append({"run": r["run_dir"], "epochs": rises})
            accs = [r["val_top1"] for r in runs]
            table[t] = {"source": src, "mean_top1": statistics.mean(accs),
                        "mean_ce": statistics.mean(r["val_ce"] for r in runs), "accs": accs,
                        "median_best_epoch": statistics.median(r["best_epoch"] for r in runs),
                        "src_top1": statistics.mean(accs[:3]), "l090_top1": statistics.mean(accs[3:])}
        b = base[arm]
        best = max(table, key=lambda c: (table[c]["mean_top1"], -table[c]["mean_ce"]))
        vs = {c: stats([x - y for x, y in zip(v["accs"], table[b]["accs"])]) for c, v in table.items() if c != b}
        gain = vs.get(best)
        adopt = best != b and gain["mean_pp"] >= 0.30 and gain["positive"] >= 5
        adopted = best if adopt else b
        selected[arm] = {"best_config": best, "baseline": b, "adopted": adopted, "switched": adopt,
                         "gain_vs_baseline_pp": None if best == b else gain["mean_pp"],
                         "gain_ci_pp": None if best == b else gain["ci_pp"],
                         "gain_positive_cells": None if best == b else gain["positive"],
                         "flags": flags_for(arm, configs[adopted][0], table[adopted]["median_best_epoch"]),
                         "config": configs[adopted][0]}
        tables[arm], vs_base[arm] = table, vs
        if arm == "linear":
            marginals[arm] = {"lr": {num(lr): statistics.mean(table[f"lr{num(lr)}_wd{num(wd)}"]["mean_top1"] for wd in WDS)
                                     for lr in LRS},
                              "wd": {num(wd): statistics.mean(table[f"lr{num(lr)}_wd{num(wd)}"]["mean_top1"] for lr in LRS)
                                     for wd in WDS}}
        elif arm == "sparse":
            marginals[arm] = {"w": {f"{w:g}": statistics.mean(table[f"w{w:g}_k{k}"]["mean_top1"] for k in KS) for w in WS},
                              "k": {str(k): statistics.mean(table[f"w{w:g}_k{k}"]["mean_top1"] for w in WS) for k in KS}}
    sanity = load(NEW / "sanity.json")
    checks["sanity_identical"] = f"{sum(x['identical'] for x in sanity)}/{len(sanity)}"
    checks["digests_per_seed"] = {s: len(d) for s, d in checks.pop("digests").items()}
    checks["new_phases"] = sorted(checks["new_phases"])
    checks["unstable_runs"] = len(unstable)

    expl = {}
    sp = tables["sparse"][selected["sparse"]["adopted"]]["accs"]
    for other in ("linear", "dense"):
        ref = tables[other][selected[other]["adopted"]]["accs"]
        expl[f"sparse {selected['sparse']['adopted']} - {other} {selected[other]['adopted']}"] = stats(
            [a - b for a, b in zip(sp, ref)])

    any_switch = any(v["switched"] for v in selected.values())
    sel_out = {"task": "FAIR-001", "phase_b_runs": any_switch,
               "switched_arms": [a for a, v in selected.items() if v["switched"]], **selected}
    (HERE / "selected.json").write_text(json.dumps(sel_out, indent=2) + "\n")
    out = {"checks": checks, "sanity": sanity, "unstable": unstable, "selected": sel_out,
           "tables": tables, "vs_baseline": vs_base, "marginals": marginals, "exploratory": expl}
    (HERE / "analysis_val.json").write_text(json.dumps(out, indent=2) + "\n")

    L = ["# FAIR-001 phase A (validation only)", "",
         "Generated by `analyze_val.py`. Metric: validation top-1 of each run's best epoch (20 epochs), "
         "6 cells (source/L090 x seeds 42-44). pp = percentage points. Configs marked LR-002 or LOSSK-001 reuse "
         "those tasks' existing runs on the same cells.", "",
         "## Pre-declared result per arm", "",
         "| arm | baseline (mean %) | best c* (mean %) | c* - baseline | switch rule | adopted | flags |",
         "| --- | --- | --- | --- | --- | --- | --- |"]
    for arm, v in selected.items():
        t = tables[arm]
        g = vs_base[arm].get(v["best_config"])
        gtxt = ("c* is the baseline" if g is None else
                f"{g['mean_pp']:+.2f} pp [{g['ci_pp'][0]:+.2f}, {g['ci_pp'][1]:+.2f}], {g['positive']}/6 +")
        L.append(f"| {arm} | {v['baseline']} ({100 * t[v['baseline']]['mean_top1']:.2f}) | {v['best_config']} "
                 f"({100 * t[v['best_config']]['mean_top1']:.2f}) | {gtxt} | "
                 f"{'met' if v['switched'] else 'not met'} | **{v['adopted']}** | "
                 f"{', '.join(v['flags']) if v['flags'] else 'none'} |")
    L += ["", f"- Phase B (ImageNetV2 re-test): **{'runs for ' + ', '.join(sel_out['switched_arms']) if any_switch else 'not run: no arm switched, no test data touched'}**.", ""]
    for arm in ("linear", "dense", "sparse"):
        b = base[arm]
        L += [f"## {arm}: each config vs the baseline {b} (descriptive)", "",
              "| config | runs from | mean top-1 (%) | vs baseline (pp) | sd | 95% CI (df 5) | + / - cells | source | L090 | median best epoch |",
              "| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |"]
        for c in sorted(tables[arm], key=lambda c: -tables[arm][c]["mean_top1"]):
            t = tables[arm][c]
            if c == b:
                L.append(f"| {c} (baseline) | {t['source']} | {100 * t['mean_top1']:.2f} | 0 | | | | "
                         f"{100 * t['src_top1']:.2f} | {100 * t['l090_top1']:.2f} | {t['median_best_epoch']:g} |")
                continue
            v = vs_base[arm][c]
            L.append(f"| {c} | {t['source']} | {100 * t['mean_top1']:.2f} | {v['mean_pp']:+.2f} | {v['sd_pp']:.2f} | "
                     f"[{v['ci_pp'][0]:+.2f}, {v['ci_pp'][1]:+.2f}] | {v['positive']} / {v['negative']} | "
                     f"{100 * t['src_top1']:.2f} | {100 * t['l090_top1']:.2f} | {t['median_best_epoch']:g} |")
        if arm in marginals:
            for name, m in marginals[arm].items():
                L.append("")
                L.append(f"Marginal mean over the other knob, by {name}: "
                         + ", ".join(f"{key} {100 * val:.2f}" for key, val in m.items()) + ".")
        L.append("")
    L += ["## Checks", "",
          f"- New runs: {checks['new_runs']}/114; 20-epoch histories: {checks['new_full_histories']}/114; "
          f"phases {checks['new_phases']}; results.csv (test scores) exists: {checks['results_csv_exists']}; "
          f"test run folder exists: {checks['test_dirs_exist']}.",
          f"- Split digests per seed across all arms and reused runs: {checks['digests_per_seed']} (1 each expected).",
          f"- Sanity (linear lr3e-4 wd1e-4 and dense w1, source seed 42, vs LR-002): {checks['sanity_identical']} identical.",
          f"- Unstable dictionary-head runs (training loss rises > 5% between epochs): {checks['unstable_runs']}.", "",
          "## Exploratory (labeled; validation only; selection on the same cells, so optimistic, more so for larger grids)", ""]
    for name, v in expl.items():
        L.append(f"- {name}: {v['mean_pp']:+.2f} pp, CI [{v['ci_pp'][0]:+.2f}, {v['ci_pp'][1]:+.2f}], "
                 f"{v['positive']}/6 positive.")
    (HERE / "analysis_val.md").write_text("\n".join(L) + "\n")
    print("\n".join(L))


if __name__ == "__main__":
    main()

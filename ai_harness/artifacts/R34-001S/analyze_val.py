"""R34-001 phase A analysis (validation only), implementing the rules pre-registered in task.json.
Adapted from the ResNet-50 task's script while the ResNet-34 features were being extracted, before any ResNet-34 training result existed.

    python -B ai_harness/artifacts/R34-001/analyze_val.py   (from Final Project; standard library only)

Heads and grids (ResNet-34 V1 features, 20 epochs, metric = validation top-1 of the run's best epoch;
6 cells source/L090 x seeds 42-44):
  linear  lr {1e-3, 3e-4, 1e-4} x weight decay {1e-4, 1e-3, 1e-2}
  dense   M = k = 2048, lr {3e-4, 1e-4, 3e-5} x reconstruction weight w {3, 10, 30}
Per head: (1) c* = highest mean top-1, ties by lower mean CE; no switch rule (no incumbent). (2) flags: lr / wd / w
edge if c* is on a grid edge; 'budget binds' if c*'s median best epoch >= 19. (3) every setting vs c* (mean, sd,
paired-t 95% CI df 5, sign count) and marginal means. Checks: 108 runs with 20-epoch histories, one split digest per
seed equal to reference.json's, no test scores or test runs yet, instability (dense: training loss rises > 5%),
per source-level run the recorded validation backbone_top1 equals the untouched ResNet-34 classifier's accuracy on
that seed's 5k split (reference.json) within 2 images. Exploratory: dense c* - linear c* on the same 6 cells.
Reads the done.json copies in runs/R34-001/val. Writes selected.json, analysis_val.md, analysis_val.json here.
"""
import json
import math
import statistics
from pathlib import Path

ROOT = Path(__file__).resolve().parents[3]
HERE = Path(__file__).resolve().parent
OUT = ROOT / "runs" / "R34-001"
CELLS = [(lv, s) for lv in ("source", "L090") for s in (42, 43, 44)]
T975 = 2.5706  # df 5
RISE = 1.05
TIE_IMAGES = 2
LINEAR_LRS, LINEAR_WDS = [1e-3, 3e-4, 1e-4], [1e-4, 1e-3, 1e-2]
DENSE_LRS, DENSE_WS = [3e-4, 1e-4, 3e-5], [3.0, 10.0, 30.0]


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


def grids():
    out = {"linear": {}, "dense": {}}
    for lr in LINEAR_LRS:
        for wd in LINEAR_WDS:
            out["linear"][f"lr{num(lr)}_wd{num(wd)}"] = (
                {"arm": "linear", "model": "linear", "atoms": 0, "k": 0, "fc_init": "xavier", "weight_decay": wd,
                 "lr": lr}, (lr, wd))
    for lr in DENSE_LRS:
        for w in DENSE_WS:
            out["dense"][f"lr{num(lr)}_w{w:g}"] = (
                {"arm": "dense", "model": "dense", "atoms": 2048, "k": 2048, "fc_init": "xavier", "weight_decay": 0.0,
                 "lr": lr, "reconstruction_weight": w, "dependency_weight": 0.0, "coherence_weight": 0.0}, (lr, w))
    return out


def flags_for(arm, cfg, median_epoch):
    f = []
    if cfg["lr"] in ((1e-3, 1e-4) if arm == "linear" else (3e-4, 3e-5)):
        f.append("lr edge")
    if arm == "linear" and cfg["weight_decay"] in (1e-4, 1e-2):
        f.append("wd edge")
    if arm == "dense" and cfg["reconstruction_weight"] in (3.0, 30.0):
        f.append("w edge")
    if median_epoch >= 19:
        f.append("budget binds")
    return f


def main():
    ref = load(OUT / "reference.json")
    ref_digest = {int(s): v["digest"] for s, v in ref["split_digests"].items()}
    ref_backbone = {int(s): v for s, v in ref["val_split_backbone_top1"].items()}
    checks = {"runs": 0, "full_histories": 0, "phases": set(), "backbones": set(), "widths": set(), "digests": {},
              "results_csv_exists": (OUT / "results.csv").exists(), "test_dirs_exist": (OUT / "test").exists(),
              "backbone_top1_checked": 0, "backbone_top1_max_diff_images": 0.0, "backbone_top1_failures": []}
    unstable = []
    tables, vs_best, selected, marginals = {}, {}, {}, {}
    for arm, configs in grids().items():
        table = {}
        for t, (cfg, _) in configs.items():
            runs = [load(OUT / "val" / arm / t / lv / f"seed{s}" / "done.json") for lv, s in CELLS]
            for (lv, s), r in zip(CELLS, runs):
                assert r["train_level"] == lv and r["seed"] == s and r["epochs"] == 20 and r["head"] == f"{arm}-{t}"
                checks["runs"] += 1
                checks["full_histories"] += len(r["history"]) == 20
                checks["phases"].add(r["phase"])
                checks["backbones"].add(r["backbone"])
                checks["widths"].add(r["feature_width"])
                checks["digests"].setdefault(s, set()).add(r["split_digest"])
                if lv == "source":
                    for e in r["history"]:
                        diff = abs(e["val_backbone_top1"] - ref_backbone[s]) * 5000
                        checks["backbone_top1_checked"] += 1
                        checks["backbone_top1_max_diff_images"] = max(checks["backbone_top1_max_diff_images"], diff)
                        if diff > TIE_IMAGES + 1e-6:
                            checks["backbone_top1_failures"].append({"run": r["run_dir"], "epoch": e["epoch"]})
                if arm == "dense":
                    h = r["history"]
                    rises = [e["epoch"] for a, e in zip(h, h[1:]) if e["train_loss"] > RISE * a["train_loss"]]
                    if rises:
                        unstable.append({"run": r["run_dir"], "epochs": rises})
            accs = [r["val_top1"] for r in runs]
            table[t] = {"mean_top1": statistics.mean(accs), "mean_ce": statistics.mean(r["val_ce"] for r in runs),
                        "accs": accs, "median_best_epoch": statistics.median(r["best_epoch"] for r in runs),
                        "best_epochs": [r["best_epoch"] for r in runs],
                        "mean_seconds": statistics.mean(r["train_seconds"] for r in runs),
                        "src_top1": statistics.mean(accs[:3]), "l090_top1": statistics.mean(accs[3:])}
        best = max(table, key=lambda c: (table[c]["mean_top1"], -table[c]["mean_ce"]))
        vs = {c: stats([x - y for x, y in zip(v["accs"], table[best]["accs"])]) for c, v in table.items() if c != best}
        selected[arm] = {"c_star": best, "flags": flags_for(arm, configs[best][0], table[best]["median_best_epoch"]),
                         "mean_val_top1": table[best]["mean_top1"], "mean_val_ce": table[best]["mean_ce"],
                         "median_best_epoch": table[best]["median_best_epoch"], "config": configs[best][0]}
        if arm == "dense" and configs[best][0]["reconstruction_weight"] == 30.0:
            selected[arm]["note"] = "c* has w 30: the dense result is stated as conditional on w <= 30"
        tables[arm], vs_best[arm] = table, vs
        if arm == "linear":
            marginals[arm] = {
                "lr": {num(lr): statistics.mean(table[f"lr{num(lr)}_wd{num(wd)}"]["mean_top1"] for wd in LINEAR_WDS)
                       for lr in LINEAR_LRS},
                "wd": {num(wd): statistics.mean(table[f"lr{num(lr)}_wd{num(wd)}"]["mean_top1"] for lr in LINEAR_LRS)
                       for wd in LINEAR_WDS}}
        else:
            marginals[arm] = {
                "lr": {num(lr): statistics.mean(table[f"lr{num(lr)}_w{w:g}"]["mean_top1"] for w in DENSE_WS)
                       for lr in DENSE_LRS},
                "w": {f"{w:g}": statistics.mean(table[f"lr{num(lr)}_w{w:g}"]["mean_top1"] for lr in DENSE_LRS)
                      for w in DENSE_WS}}
    digests = checks.pop("digests")
    checks["digests_per_seed"] = {s: len(d) for s, d in digests.items()}
    checks["digests_equal_reference"] = all(d == {ref_digest[s]} for s, d in digests.items())
    for key in ("phases", "backbones", "widths"):
        checks[key] = sorted(checks[key])
    checks["unstable_runs"] = len(unstable)

    expl = stats([a - b for a, b in zip(tables["dense"][selected["dense"]["c_star"]]["accs"],
                                        tables["linear"][selected["linear"]["c_star"]]["accs"])])
    sel_out = {"task": "R34-001", "backbone": "resnet34 IMAGENET1K_V1", **selected}
    (HERE / "selected.json").write_text(json.dumps(sel_out, indent=2) + "\n")
    out = {"checks": checks, "unstable": unstable, "selected": sel_out, "tables": tables, "vs_c_star": vs_best,
           "marginals": marginals, "exploratory_dense_minus_linear": expl}
    (HERE / "analysis_val.json").write_text(json.dumps(out, indent=2) + "\n")

    L = ["# R34-001 phase A (validation only, frozen ResNet-34 V1)", "",
         "Generated by `analyze_val.py`. Metric: validation top-1 of each run's best epoch (20 epochs), "
         "6 cells (source/L090 x seeds 42-44). pp = percentage points.", "",
         "## Pre-declared selection per head (no switch rule: there is no incumbent on ResNet-34)", "",
         "| head | c* | mean val top-1 (%) | mean val CE | median best epoch | flags |",
         "| --- | --- | --- | --- | --- | --- |"]
    for arm, v in selected.items():
        L.append(f"| {arm} | **{v['c_star']}** | {100 * v['mean_val_top1']:.2f} | {v['mean_val_ce']:.4f} | "
                 f"{v['median_best_epoch']:g} | {', '.join(v['flags']) if v['flags'] else 'none'} |")
    if "note" in selected["dense"]:
        L += ["", f"- Dense: {selected['dense']['note']}."]
    L.append("")
    for arm in ("linear", "dense"):
        c = selected[arm]["c_star"]
        L += [f"## {arm}: each setting vs c* = {c} (descriptive)", "",
              "| setting | mean top-1 (%) | vs c* (pp) | sd | 95% CI (df 5) | + / - cells | source | L090 | median best epoch | mean s/run |",
              "| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |"]
        for s in sorted(tables[arm], key=lambda x: -tables[arm][x]["mean_top1"]):
            t = tables[arm][s]
            tail = (f"{100 * t['src_top1']:.2f} | {100 * t['l090_top1']:.2f} | {t['median_best_epoch']:g} | "
                    f"{t['mean_seconds']:.0f} |")
            if s == c:
                L.append(f"| {s} (c*) | {100 * t['mean_top1']:.2f} | 0 | | | | {tail}")
                continue
            v = vs_best[arm][s]
            L.append(f"| {s} | {100 * t['mean_top1']:.2f} | {v['mean_pp']:+.2f} | {v['sd_pp']:.2f} | "
                     f"[{v['ci_pp'][0]:+.2f}, {v['ci_pp'][1]:+.2f}] | {v['positive']} / {v['negative']} | {tail}")
        for name, m in marginals[arm].items():
            L += ["", f"Marginal mean over the other knob, by {name}: "
                  + ", ".join(f"{key} {100 * val:.2f}" for key, val in m.items()) + "."]
        L.append("")
    L += ["## Checks", "",
          f"- Runs: {checks['runs']}/108; 20-epoch histories: {checks['full_histories']}/108; phases {checks['phases']}; "
          f"backbones {checks['backbones']}; feature widths {checks['widths']}.",
          f"- No test data: results.csv exists: {checks['results_csv_exists']}; test run folder exists: "
          f"{checks['test_dirs_exist']}.",
          f"- Split digests per seed: {checks['digests_per_seed']} (1 each expected); equal to reference.json "
          f"(= FAIR-001's): {checks['digests_equal_reference']}.",
          f"- Validation backbone_top1 vs the untouched ResNet-34 on each seed's 5k split: "
          f"{checks['backbone_top1_checked']} epoch records checked (source-level runs), max difference "
          f"{checks['backbone_top1_max_diff_images']:.1f} images, failures (> {TIE_IMAGES} images): "
          f"{len(checks['backbone_top1_failures'])}.",
          f"- Unstable dense runs (training loss rises > 5% between epochs): {checks['unstable_runs']}.", "",
          "## Exploratory (labeled; validation only; selection on the same cells, so optimistic)", "",
          f"- dense {selected['dense']['c_star']} - linear {selected['linear']['c_star']}: {expl['mean_pp']:+.2f} pp, "
          f"CI [{expl['ci_pp'][0]:+.2f}, {expl['ci_pp'][1]:+.2f}], {expl['positive']}/6 positive."]
    (HERE / "analysis_val.md").write_text("\n".join(L) + "\n")
    print("\n".join(L))


if __name__ == "__main__":
    main()

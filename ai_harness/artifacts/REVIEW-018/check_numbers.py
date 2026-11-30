"""REVIEW-018: independent recomputation for FAIR-001 / FAIR-001S (standard library only).

Does NOT import or execute FAIR-001's analyze_val.py / analyze.py. Reads run files, results.csv files, the
ledger database (read-only) and file timestamps.

    python -I -B ai_harness/artifacts/REVIEW-018/check_numbers.py      (from Final Project)

Sections: [T] timing and interruption, [H] hashes / lock identity, [A] phase-A selections, [S] sanity,
[B] phase-B family F1/F2 with Holm, [X] exploratory spot checks.
"""
import csv
import datetime as dt
import hashlib
import json
import math
import os
import sqlite3
import statistics
import sys
from collections import defaultdict
from pathlib import Path

ROOT = Path(__file__).resolve().parents[3]
FAIR = ROOT / "runs" / "FAIR-001"
ART = ROOT / "ai_harness" / "artifacts" / "FAIR-001"
LOCK = ROOT / "ai_harness" / "artifacts" / "FAIR-001S"
CELLS = [(lv, s) for lv in ("source", "L090") for s in (42, 43, 44)]
LEVELS_B = ["source", "L080", "L090"]
SEEDS_B = list(range(45, 52))


# ---------------------------------------------------------------- statistics (own implementation)
def betacf(a, b, x):
    """Continued fraction for the regularized incomplete beta (Lentz)."""
    tiny, qab, qap, qam = 1e-300, a + b, a + 1.0, a - 1.0
    c, d = 1.0, 1.0 - qab * x / qap
    d = 1.0 / (d if abs(d) > tiny else tiny)
    h = d
    for m in range(1, 500):
        m2 = 2 * m
        aa = m * (b - m) * x / ((qam + m2) * (a + m2))
        d = 1.0 + aa * d
        d = 1.0 / (d if abs(d) > tiny else tiny)
        c = 1.0 + aa / c
        c = c if abs(c) > tiny else tiny
        h *= d * c
        aa = -(a + m) * (qab + m) * x / ((a + m2) * (qap + m2))
        d = 1.0 + aa * d
        d = 1.0 / (d if abs(d) > tiny else tiny)
        c = 1.0 + aa / c
        c = c if abs(c) > tiny else tiny
        de = d * c
        h *= de
        if abs(de - 1.0) < 1e-15:
            break
    return h


def ibeta(a, b, x):
    if x <= 0:
        return 0.0
    if x >= 1:
        return 1.0
    lbt = math.lgamma(a + b) - math.lgamma(a) - math.lgamma(b) + a * math.log(x) + b * math.log(1 - x)
    if x < (a + 1) / (a + b + 2):
        return math.exp(lbt) * betacf(a, b, x) / a
    return 1.0 - math.exp(lbt) * betacf(b, a, 1 - x) / b


def p_two_sided(t, df):
    if math.isinf(t):
        return 0.0
    return ibeta(df / 2, 0.5, df / (df + t * t))


def t_crit(df, alpha=0.05):
    lo, hi = 0.0, 50.0
    for _ in range(200):
        mid = (lo + hi) / 2
        if p_two_sided(mid, df) > alpha:
            lo = mid
        else:
            hi = mid
    return (lo + hi) / 2


T5, T6 = t_crit(5), t_crit(6)


def paired(xs, tcrit):
    n = len(xs)
    m = sum(xs) / n
    sd = math.sqrt(sum((x - m) ** 2 for x in xs) / (n - 1))
    se = sd / math.sqrt(n)
    t = m / se if se > 0 else float("inf")
    return {"n": n, "mean": m, "sd": sd, "lo": m - tcrit * se, "hi": m + tcrit * se, "t": t,
            "p": p_two_sided(t, n - 1), "pos": sum(x > 0 for x in xs), "neg": sum(x < 0 for x in xs)}


def holm(ps):
    order = sorted(ps, key=ps.get)
    out, run = {}, 0.0
    for i, k in enumerate(order):
        run = max(run, min(1.0, (len(order) - i) * ps[k]))
        out[k] = run
    return out


def fmt(e, scale=100):
    return (f"{scale * e['mean']:+.3f} pp (sd {scale * e['sd']:.3f}) CI [{scale * e['lo']:+.3f}, {scale * e['hi']:+.3f}] "
            f"{e['pos']}/{e['n']} positive, p {e['p']:.5f}")


# ---------------------------------------------------------------- helpers
def utc(ts):
    return dt.datetime.fromtimestamp(ts, dt.timezone.utc).strftime("%Y-%m-%dT%H:%M:%S.%fZ")[:-4] + "Z"


def birth(p):
    st = p.stat()
    return getattr(st, "st_birthtime", st.st_ctime)  # Windows: creation time


def sha(p):
    return hashlib.sha256(p.read_bytes()).hexdigest()


def load(p):
    return json.loads(p.read_text())


def iso(s):
    return dt.datetime.fromisoformat(s).timestamp()


def main():
    print(f"python {sys.version.split()[0]}; t crit df5 {T5:.4f}, df6 {T6:.4f}")

    # ============================================================ [T] timing
    print("\n[T] timing")
    con = sqlite3.connect(f"file:{ROOT / 'ai_harness' / 'state.sqlite3'}?mode=ro", uri=True)
    ev = {(t, a): at for t, a, at in con.execute(
        "select task, action, at from events where task in ('FAIR-001','FAIR-001S') order by seq")}
    for k, v in ev.items():
        print(f"  ledger {k[0]} {k[1]}: {v}")
    led = {r[0]: (json.loads(r[1]), r[2]) for r in con.execute(
        "select id, artifacts, state from tasks where id in ('FAIR-001','FAIR-001S')")}

    val_done = sorted(FAIR.glob("val/*/*/*/seed*/done.json"))
    test_done = sorted(FAIR.glob("test/*/*/*/seed*/done.json"))
    san_done = sorted(FAIR.glob("sanity/*/*/*/seed*/done.json"))
    vm = sorted((p.stat().st_mtime, p) for p in val_done)
    tm = sorted((p.stat().st_mtime, p) for p in test_done)
    sm = sorted((p.stat().st_mtime, p) for p in san_done)
    print(f"  done.json counts: val {len(val_done)}, test {len(test_done)}, sanity {len(san_done)}")
    print(f"  sanity done.json: {[utc(t) for t, _ in sm]}")
    print(f"  first val done {utc(vm[0][0])} {vm[0][1].relative_to(FAIR).as_posix()}")
    print(f"  last  val done {utc(vm[-1][0])} {vm[-1][1].relative_to(FAIR).as_posix()}")
    gaps = max(((b[0] - a[0]), a, b) for a, b in zip(vm, vm[1:]))
    print(f"  largest gap between val runs: {gaps[0] / 3600:.2f} h, {utc(gaps[1][0])} "
          f"({gaps[1][1].relative_to(FAIR).as_posix()}) -> {utc(gaps[2][0])} ({gaps[2][1].relative_to(FAIR).as_posix()})")
    before_gap = sum(t <= gaps[1][0] for t, _ in vm)
    print(f"  val runs finished before the interruption: {before_gap}")
    print(f"  first test done {utc(tm[0][0])} {tm[0][1].relative_to(FAIR).as_posix()}; last {utc(tm[-1][0])}")
    files = {
        "FAIR-001/task.json": ART / "task.json", "src/run_fairness.py": ROOT / "src" / "run_fairness.py",
        "runs/FAIR-001/sanity.json": FAIR / "sanity.json", "FAIR-001/analyze_val.py": ART / "analyze_val.py",
        "FAIR-001/analyze.py": ART / "analyze.py", "runs/FAIR-001/settings_val.json": FAIR / "settings_val.json",
        "FAIR-001/selected.json": ART / "selected.json", "FAIR-001S/selected.json": LOCK / "selected.json",
        "runs/FAIR-001/settings_test.json": FAIR / "settings_test.json", "runs/FAIR-001/results.csv": FAIR / "results.csv",
        "FAIR-001/analysis.md": ART / "analysis.md"}
    for name, p in files.items():
        print(f"  {name}: mtime {utc(p.stat().st_mtime)}, created {utc(birth(p))}")
    for name in ("FAIR-001/analyze_val.py", "FAIR-001/analyze.py"):
        t = files[name].stat().st_mtime
        n = [q.relative_to(FAIR).as_posix() for tt, q in vm if tt < t]
        print(f"  val done.json existing at {name} save ({utc(t)}): {len(n)} {n}")
    add, first_run = iso(ev[("FAIR-001", "add")]), min(t for t, _ in sm + vm)
    print(f"  FAIR-001 add {ev[('FAIR-001', 'add')]} < first run end {utc(first_run)}: {add < first_run}")
    lock = iso(ev[("FAIR-001S", "submit")])
    print(f"  FAIR-001S submit < settings_test.json mtime: {lock < (FAIR / 'settings_test.json').stat().st_mtime}; "
          f"< first test done: {lock < tm[0][0]}; < results.csv created: {lock < birth(FAIR / 'results.csv')}; "
          f"last val done < FAIR-001S submit: {vm[-1][0] < lock}")
    first_test_file = min(p.stat().st_mtime for p in (FAIR / "test").rglob("*") if p.is_file())
    first_test_birth = min(birth(p) for p in (FAIR / "test").rglob("*"))
    print(f"  earliest file mtime / creation under runs/FAIR-001/test: {utc(first_test_file)} / {utc(first_test_birth)}"
          f" (after lock: {first_test_birth > lock})")
    # interrupted run
    rd = FAIR / "val" / "linear" / "lr1e-4_wd0" / "source" / "seed44"
    print(f"  resumed run dir files: " + ", ".join(f"{p.name} m {utc(p.stat().st_mtime)} c {utc(birth(p))}"
                                                for p in sorted(rd.iterdir())))
    stray = [p.parent.relative_to(FAIR).as_posix() for p in FAIR.rglob("best.pt") if not (p.parent / "done.json").exists()]
    lastpt = [p.relative_to(FAIR).as_posix() for p in FAIR.rglob("last.pt")]
    print(f"  best.pt without done.json: {stray}; leftover last.pt: {lastpt}")
    log = (ART / "val_log.txt").read_text(encoding="utf-8", errors="replace").splitlines()
    heads = [ln for ln in log if ln.startswith("[fair-val]")]
    dup = sorted({h for h in heads if heads.count(h) > 1})
    print(f"  val_log run headers: {len(heads)} (unique {len(set(heads))}); repeated: {dup}")
    print(f"  resume marker: {[ln for ln in log if 'RESUMED' in ln]}")
    tlog = (ART / "test_log.txt").read_text(encoding="utf-8", errors="replace").splitlines()
    theads = [ln for ln in tlog if ln.startswith("[fair-test]")]
    print(f"  test_log run headers: {len(theads)} (unique {len(set(theads))})")

    # ============================================================ [H] hashes
    print("\n[H] ledger hashes and lock identity")
    for task, (arts, state) in led.items():
        bad = [a["path"] for a in arts if sha(ROOT / a["path"]) != a["sha256"]]
        print(f"  {task} ({state}): {len(arts)} artifacts, hash mismatches: {bad}")
    for f in ("selected.json", "analysis_val.md", "analysis_val.json", "analyze_val.py"):
        print(f"  {f}: FAIR-001 == FAIR-001S bytes: {(ART / f).read_bytes() == (LOCK / f).read_bytes()}")
    for f in ("sanity.json", "settings_val.json", "settings_test.json"):
        print(f"  evidence/{f} == runs/FAIR-001/{f}: {(ART / 'evidence' / f).read_bytes() == (FAIR / f).read_bytes()}")

    # ============================================================ [A] phase A
    print("\n[A] phase-A selections (recomputed from done.json)")
    lr_names = {1e-3: "1e-3", 3e-4: "3e-4", 1e-4: "1e-4"}
    wd_names = {0.0: "0", 1e-5: "1e-5", 1e-4: "1e-4", 1e-3: "1e-3", 1e-2: "1e-2"}
    grid = {"linear": {}, "dense": {}, "sparse": {}}
    for lr, ln in lr_names.items():
        for wd, wn in wd_names.items():
            if wd == 1e-4:
                dirs = [ROOT / "runs/LR-002/linear" / f"lr{ln}" / lv / f"seed{s}" for lv, s in CELLS]
            else:
                dirs = [FAIR / "val/linear" / f"lr{ln}_wd{wn}" / lv / f"seed{s}" for lv, s in CELLS]
            grid["linear"][f"lr{ln}_wd{wn}"] = (dirs, {"lr": lr, "weight_decay": wd})
    for w in ("0.1", "0.3", "1", "3", "10"):
        if w == "1":
            dirs = [ROOT / "runs/LR-002/dense-M2048/lr1e-4" / lv / f"seed{s}" for lv, s in CELLS]
        else:
            dirs = [FAIR / "val/dense" / f"w{w}" / lv / f"seed{s}" for lv, s in CELLS]
        grid["dense"][f"w{w}"] = (dirs, {"reconstruction_weight": float(w), "k": 2048, "lr": 1e-4})
        for k in (256, 512, 1024):
            base = FAIR / "val/sparse" if w == "10" else ROOT / "runs/LOSSK-001/val"
            grid["sparse"][f"w{w}_k{k}"] = ([base / f"w{w}_k{k}" / lv / f"seed{s}" for lv, s in CELLS],
                                            {"reconstruction_weight": float(w), "k": k, "lr": 1e-4})
    baseline = {"linear": "lr3e-4_wd1e-4", "dense": "w1", "sparse": "w3_k512"}
    data, digests, mismatches, new_runs, full_hist, rises = {}, defaultdict(set), [], 0, 0, 0
    for arm, cfgs in grid.items():
        data[arm] = {}
        for name, (dirs, expect) in cfgs.items():
            runs = [load(d / "done.json") for d in dirs]
            for (lv, s), r in zip(CELLS, runs):
                digests[s].add(r["split_digest"])
                if r["train_level"] != lv or r["seed"] != s:
                    mismatches.append((r["run_dir"], "cell"))
                for key, val in expect.items():
                    if key in r and abs(float(r[key]) - val) > 1e-12:
                        mismatches.append((r["run_dir"], key, r[key], val))
                if arm == "linear" and abs(float(r["weight_decay"]) - expect["weight_decay"]) > 1e-12:
                    mismatches.append((r["run_dir"], "wd"))
                if arm != "linear" and r.get("dependency_weight", 0) != 0:
                    mismatches.append((r["run_dir"], "dependency_weight", r.get("dependency_weight")))
                if arm != "linear" and r.get("coherence_weight", 0) != 0:
                    mismatches.append((r["run_dir"], "coherence_weight", r.get("coherence_weight")))
                if r["run_dir"].startswith("runs/FAIR-001/"):
                    new_runs += 1
                    full_hist += len(r["history"]) == 20 and r["epochs"] == 20 and r["phase"] == "fair-val"
                if arm != "linear":
                    L = [e["train_loss"] for e in r["history"]]
                    rises += any(b > 1.05 * a for a, b in zip(L, L[1:]))
                # the selected-epoch metric must equal the history entry of best_epoch
                h = {e["epoch"]: e for e in r["history"]}
                if h[r["best_epoch"]]["val_top1"] != r["val_top1"]:
                    mismatches.append((r["run_dir"], "best epoch vs history"))
                best_hist = max(r["history"], key=lambda e: (e["val_top1"], -e["val_ce"]))
                if best_hist["epoch"] != r["best_epoch"]:
                    mismatches.append((r["run_dir"], "best epoch not argmax", best_hist["epoch"], r["best_epoch"]))
            data[arm][name] = {"acc": [r["val_top1"] for r in runs], "ce": [r["val_ce"] for r in runs],
                               "ep": [r["best_epoch"] for r in runs]}
    print(f"  new runs {new_runs}/114, full 20-epoch fair-val histories {full_hist}; dictionary runs with a >5% "
          f"train-loss rise {rises}; config/cell/best-epoch mismatches {mismatches}")
    print(f"  split digests per seed: {{{', '.join(f'{s}: {len(d)}' for s, d in sorted(digests.items()))}}}")
    sel = {}
    for arm in grid:
        d = data[arm]
        mean = {c: statistics.mean(v["acc"]) for c, v in d.items()}
        mce = {c: statistics.mean(v["ce"]) for c, v in d.items()}
        ranked = sorted(d, key=lambda c: (-mean[c], mce[c]))
        best, b = ranked[0], baseline[arm]
        g = paired([x - y for x, y in zip(d[best]["acc"], d[b]["acc"])], T5) if best != b else None
        adopt = best != b and 100 * g["mean"] >= 0.30 and g["pos"] >= 5
        adopted = best if adopt else b
        med = statistics.median(d[adopted]["ep"])
        sel[arm] = adopted
        print(f"  {arm}: baseline {b} {100 * mean[b]:.3f}; c* {best} {100 * mean[best]:.3f} (runner-up {ranked[1]} "
              f"{100 * mean[ranked[1]]:.3f}); c*-b {fmt(g) if g else 'n/a'}; switch {adopt}; adopted {adopted}; "
              f"median best epoch {med}")
    sel_file = load(LOCK / "selected.json")
    print(f"  matches FAIR-001S selected.json: "
          f"{all(sel_file[a]['adopted'] == sel[a] for a in sel)} "
          f"(file: {', '.join(f'{a} {sel_file[a]['adopted']} switched={sel_file[a]['switched']} flags={sel_file[a]['flags']}' for a in sel)})")
    # sparse w10 vs w3 at k 1024 too, and same-w sparse k512 vs dense table
    print("  same-w table (validation means, %): w | sparse k512 | dense | sparse - dense (paired, df5)")
    for w in ("0.1", "0.3", "1", "3", "10"):
        sp, de = data["sparse"][f"w{w}_k512"]["acc"], data["dense"][f"w{w}"]["acc"]
        e = paired([a - b for a, b in zip(sp, de)], T5)
        print(f"    {w:>4} | {100 * statistics.mean(sp):.2f} | {100 * statistics.mean(de):.2f} | {fmt(e)}")
    for k in (512, 1024):
        e = paired([a - b for a, b in zip(data['sparse'][f'w10_k{k}']['acc'], data['sparse'][f'w3_k{k}']['acc'])], T5)
        print(f"  sparse w10_k{k} - w3_k{k}: {fmt(e)}")
    e = paired([a - b for a, b in zip(data['sparse']['w10_k512']['acc'], data['dense']['w10']['acc'])], T5)
    print(f"  sparse w10_k512 - dense w10 (what an unconstrained best-vs-best F2 would compare, val): {fmt(e)}")
    mw = {w: statistics.mean(statistics.mean(data["sparse"][f"w{w}_k{k}"]["acc"]) for k in (256, 512, 1024))
          for w in ("0.1", "0.3", "1", "3", "10")}
    print(f"  sparse marginal by w: " + ", ".join(f"{w} {100 * v:.2f}" for w, v in mw.items()))
    print("  exploratory (val, same cells):")
    for other in ("linear", "dense"):
        e = paired([a - b for a, b in zip(data["sparse"][sel["sparse"]]["acc"], data[other][sel[other]]["acc"])], T5)
        print(f"    sparse {sel['sparse']} - {other} {sel[other]}: {fmt(e)}")
    for a_arm, a_cfg in (("sparse", "w10_k512"), ("dense", "w10")):
        e = paired([a - b for a, b in zip(data[a_arm][a_cfg]["acc"], data["linear"][sel["linear"]]["acc"])], T5)
        print(f"    best-w {a_arm} {a_cfg} - linear {sel['linear']} (not in the family): {fmt(e)}")

    # ============================================================ [S] sanity
    print("\n[S] sanity (new wrapper vs LR-002, source seed 42)")
    pairs = [(FAIR / "sanity/linear/lr3e-4_wd1e-4/source/seed42", ROOT / "runs/LR-002/linear/lr3e-4/source/seed42"),
             (FAIR / "sanity/dense/w1/source/seed42", ROOT / "runs/LR-002/dense-M2048/lr1e-4/source/seed42")]
    for a, b in pairs:
        x, y = load(a / "done.json"), load(b / "done.json")
        keys = ("split_digest", "best_epoch", "val_top1", "val_ce")
        hx = [(e["val_top1"], e["val_ce"]) for e in x["history"]]
        hy = [(e["val_top1"], e["val_ce"]) for e in y["history"]]
        print(f"  {a.relative_to(FAIR).as_posix()}: summary identical {all(x[k] == y[k] for k in keys)}; "
              f"all 20 val epochs identical {hx == hy}")

    # ============================================================ [B] phase B
    print("\n[B] phase B (ImageNetV2-source top-1)")

    def rows(path, phase, part, head):
        out, seen = {}, set()
        for r in csv.DictReader(open(ROOT / path, encoding="utf-8")):
            if r["phase"] != phase or r["eval_set"] != "imagenetv2" or Path(r["run_dir"]).parts[part] != head:
                continue
            key = (r["run_dir"], r["eval_level"])
            assert key not in seen, key
            seen.add(key)
            if r["eval_level"] == "source":
                out[(r["train_level"], int(r["seed"]))] = r
        assert len(out) == 21 and set(out) == {(lv, s) for lv in LEVELS_B for s in SEEDS_B}, (path, head, len(out))
        return out

    R = {"linear new": rows("runs/FAIR-001/results.csv", "fair-test", 3, "linear"),
         "dense new": rows("runs/FAIR-001/results.csv", "fair-test", 3, "dense"),
         "linear old": rows("runs/RETEST-001/results.csv", "retest", 2, "linear"),
         "dense old": rows("runs/RETEST-001/results.csv", "retest", 2, "dense-M2048"),
         "sparse w3_k512": rows("runs/LOSSK-001/results.csv", "lossk-test", 3, "w3_k512")}
    # config checks on the rows used
    for name, rr in R.items():
        wds = {r["weight_decay"] for r in rr.values()}
        dirs = {str(Path(r["run_dir"]).parent.parent) for r in rr.values()}
        print(f"  {name}: 21 cells; weight_decay {sorted(wds)}; run folders {sorted(dirs)}")
    for name in ("linear new", "dense new"):
        for r in R[name].values():
            d = load(ROOT / r["run_dir"] / "done.json")
            assert d["val_top1"] == float(r["val_top1"]) and d["split_digest"] == r["split_digest"]
    lin_cfg = {load(ROOT / r["run_dir"] / "done.json")["lr"] for r in R["linear new"].values()}
    den_cfg = {(load(ROOT / r["run_dir"] / "done.json")["reconstruction_weight"],
                load(ROOT / r["run_dir"] / "done.json")["dependency_weight"],
                load(ROOT / r["run_dir"] / "done.json")["coherence_weight"]) for r in R["dense new"].values()}
    print(f"  new linear lr {lin_cfg}; new dense (w, dep, coh) {den_cfg}")
    nrows = sum(1 for _ in csv.DictReader(open(FAIR / "results.csv", encoding="utf-8")))
    print(f"  runs/FAIR-001/results.csv rows: {nrows} (expected 42 source-eval + 28 train-level-eval = 70)")
    s001 = defaultdict(set)
    for r in csv.DictReader(open(ROOT / "runs/SEED-001/results.csv", encoding="utf-8")):
        s001[int(r["seed"])].add(r["split_digest"])
    ok = all({R[n][(lv, s)]["split_digest"] for n in R for lv in LEVELS_B} == s001[s] for s in SEEDS_B)
    print(f"  split digests of all five heads equal SEED-001 per seed: {ok}")
    top = {n: {k: float(r["top1"]) for k, r in rr.items()} for n, rr in R.items()}
    for n in R:
        print(f"    mean {n}: " + ", ".join(f"{lv} {100 * statistics.mean(top[n][(lv, s)] for s in SEEDS_B):.2f}"
                                          for lv in LEVELS_B))

    def pooled(a, b):
        per_seed = [statistics.mean(top[a][(lv, s)] - top[b][(lv, s)] for lv in LEVELS_B) for s in SEEDS_B]
        return paired(per_seed, T6), per_seed

    fam = {"F1 sparse - linear new": pooled("sparse w3_k512", "linear new"),
           "F2 sparse - dense new": pooled("sparse w3_k512", "dense new")}
    hp = holm({k: v[0]["p"] for k, v in fam.items()})
    for k, (e, per) in fam.items():
        det = e["lo"] > 0 or e["hi"] < 0
        print(f"  {k}: {fmt(e)}, Holm p {hp[k]:.5f}; detected {det}; meaningful@1.0 {det and abs(e['mean']) >= 0.01}; "
              f"meaningful@0.5 {det and abs(e['mean']) >= 0.005}")
        print(f"     per seed (pp): {', '.join(f'{100 * x:+.2f}' for x in per)}")
    print("  context / exploratory:")
    for a, b in (("sparse w3_k512", "linear old"), ("sparse w3_k512", "dense old"), ("linear new", "linear old"),
                 ("dense new", "dense old"), ("dense new", "linear new")):
        e, _ = pooled(a, b)
        print(f"    {a} - {b}: {fmt(e)}")
    for a, b in (("sparse w3_k512", "linear new"), ("sparse w3_k512", "dense new")):
        for lv in LEVELS_B:
            e = paired([top[a][(lv, s)] - top[b][(lv, s)] for s in SEEDS_B], T6)
            print(f"    {a} - {b} @ {lv}: {fmt(e)}")
    for n in ("linear new", "dense new", "sparse w3_k512"):
        c = [f"{lv} {100 * statistics.mean(top[n][('source', s)] - top[n][(lv, s)] for s in SEEDS_B):.2f}"
             for lv in ("L080", "L090")]
        t5 = 100 * statistics.mean(float(R[n][("source", s)]["top5"]) for s in SEEDS_B)
        print(f"    {n}: compression cost {', '.join(c)}; top-5 (source-trained) {t5:.2f}")
    # median selected epoch in phase B
    for n in ("linear new", "dense new"):
        ep = [int(r["best_epoch"]) for r in R[n].values()]
        print(f"    {n}: median selected epoch {statistics.median(ep)}, >=19: {sum(e >= 19 for e in ep)}/21")
        hs = [load(ROOT / r["run_dir"] / "done.json")["history"] for r in R[n].values()]
        rise = sum(any(b["train_loss"] is not None and b["train_loss"] > 1.05 * a["train_loss"]
                       for a, b in zip(h, h[1:])) for h in hs)
        print(f"    {n}: 20-epoch histories {sum(len(h) == 20 for h in hs)}/21, runs with >5% train-loss rise {rise}")


if __name__ == "__main__":
    main()

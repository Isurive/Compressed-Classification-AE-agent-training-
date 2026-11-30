"""REVIEW-023 checks for COORD-010 (read-only outside this folder).

1. For each of the four shared files, take `git diff HEAD` and check that every
   removed line is a prefix-preserved edit of an added line (i.e. text was only
   appended or a heading/list extended), so no earlier number was altered.
2. Extract every number from the added lines and look it up in the source
   corpus (R50-001 report/analysis/analysis_val, reference.json, REVIEW-021
   report + ledger notes, FAIR-001 analysis, REASON-003 plan, COORD-004 status
   at HEAD). Numbers not found are printed for manual tracing.
3. SHA-256 of COORD-010/evidence vs runs/R50-001.
4. Recompute derived figures quoted in the new text.
"""
import hashlib
import json
import re
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[3]
FILES = [
    "ai_harness/artifacts/COORD-004/status.md",
    "ai_harness/artifacts/WRITE-001/report_draft.md",
    "ai_harness/DECISIONS.md",
    "ai_harness/RESEARCH_STATUS.md",
]
SOURCES = [
    "ai_harness/artifacts/R50-001/report.md",
    "ai_harness/artifacts/R50-001/analysis.md",
    "ai_harness/artifacts/R50-001/analysis_val.md",
    "runs/R50-001/reference.json",
    "ai_harness/artifacts/REVIEW-021/report.md",
    "ai_harness/artifacts/FAIR-001/analysis.md",
    "ai_harness/artifacts/FAIR-001/report.md",
    "ai_harness/artifacts/REASON-003/plan.md",
    "ai_harness/artifacts/R50-001/timing.md",
]


def git(*args):
    return subprocess.run(["git", *args], cwd=ROOT, capture_output=True,
                          text=True, encoding="utf-8").stdout


def norm(s):
    return s.replace("−", "-")


corpus = ""
for s in SOURCES:
    p = ROOT / s
    if p.exists():
        corpus += norm(p.read_text(encoding="utf-8")) + "\n"
# REVIEW-021 ledger notes (cross-review)
led = subprocess.run([sys.executable, "-B", "ai_harness/harness.py", "show", "REVIEW-021"],
                     cwd=ROOT, capture_output=True, text=True, encoding="utf-8").stdout
corpus += norm(led)
# HEAD versions of the four files (pre-existing numbers)
for f in FILES:
    corpus += norm(git("show", f"HEAD:{f}"))

num_re = re.compile(r"(?<![\w.])[+-]?\d+(?:[.,]\d+)?")
out = {"removed_not_prefix": {}, "untraced_numbers": {}}
for f in FILES:
    d = git("diff", "-U0", "HEAD", "--", f)
    removed = [l[1:] for l in d.splitlines() if l.startswith("-") and not l.startswith("---")]
    added = [l[1:] for l in d.splitlines() if l.startswith("+") and not l.startswith("+++")]
    bad = []
    for r in removed:
        # accept if some added line contains the removed line's text up to a small edit
        if any(r in a for a in added):
            continue
        bad.append(r[:200])  # inspected manually
    out["removed_not_prefix"][f] = bad
    miss = set()
    for a in added:
        for m in num_re.findall(norm(a)):
            t = m.lstrip("+")
            if t.replace("-", "") in {"0", "1", "2", "3", "4", "5", "6", "7", "8", "9", "10"}:
                continue
            if t not in corpus and t.lstrip("-") not in corpus:
                miss.add(m)
    out["untraced_numbers"][f] = sorted(miss)

ev = {}
for name in ["sanity18.json", "reference.json", "settings_val.json", "settings_test.json"]:
    a = hashlib.sha256((ROOT / "ai_harness/artifacts/COORD-010/evidence" / name).read_bytes()).hexdigest()
    b = hashlib.sha256((ROOT / "runs/R50-001" / name).read_bytes()).hexdigest()
    ev[name] = {"evidence": a, "runs": b, "equal": a == b}
out["evidence"] = ev

ref = json.loads((ROOT / "runs/R50-001/reference.json").read_text())
out["derived"] = {
    "dense_M8192_deployed": 2048 * 8192 + 8192 + 2048 + 8192 * 1000 + 1000,
    "decoder_M8192": 8192 * 2048,
    "linear_r50": 2048 * 1000 + 1000,
    "linear_r18": 512 * 1000 + 1000,
    "dense_M2048_r18": 512 * 2048 + 2048 + 512 + 2048 * 1000 + 1000,
    "ratio_r50": (2048 * 8192 + 8192 + 2048 + 8192 * 1000 + 1000) / (2048 * 1000 + 1000),
    "ratio_r18": (512 * 2048 + 2048 + 512 + 2048 * 1000 + 1000) / (512 * 1000 + 1000),
    "w_eff_r50": 30 * 0.211, "w_eff_r18": 10 * 0.857,
    "w_equiv_on_r18": 30 * 0.211 / 0.857,
    "var_ratio": 0.857 / 0.211, "meansq_ratio": 1.731 / 0.439,
    "rms_ratio": (1.731 / 0.439) ** 0.5,
    "gpu_min_training": 23.1 + 125.2 + 10.9 + 47.7,
    "reference_json_keys": sorted(ref.keys()) if isinstance(ref, dict) else None,
}
print(json.dumps(out, indent=1, ensure_ascii=False))

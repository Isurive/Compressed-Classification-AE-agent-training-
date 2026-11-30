"""REVIEW-020 check (CPU only, no downloads, no training): parameter counts of REASON-003's heads and the
expected best.pt / last.pt sizes from the tensors sparse_workflow._fit saves (float32, shared storages once).
Run from the project root: <python> -B -I ai_harness/artifacts/REVIEW-020/check_sizes.py"""
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(ROOT / "src"))
from torchvision.models import resnet18, resnet50  # noqa: E402
from resnet18_sparse_ae import SparseDictionaryAE  # noqa: E402


def n(mod):
    return sum(p.numel() for p in mod.parameters())


out = {}
for name, ctor, width, atoms in (("r18_M2048", resnet18, 512, 2048), ("r50_M8192", resnet50, 2048, 8192),
                                 ("r50_M2048", resnet50, 2048, 2048)):
    bb = ctor(weights=None)
    bb_floats = n(bb) - n(bb.fc) + sum(b.numel() for b in bb.buffers())  # backbone saved with fc = Identity
    sae = SparseDictionaryAE(width, atoms, atoms, 0, "he")
    enc, dec = n(sae.encoder) + width, sae.atom_weights.numel()  # encoder + center; decoder atoms
    fc = atoms * 1000 + 1000
    teacher = width * 1000 + 1000
    best = bb_floats + enc + fc
    last = best + dec + teacher + 2 * (enc + dec + fc)  # model, sae extra, teacher, Adam exp_avg + exp_avg_sq
    out[name] = {"deployed_head_params_M": round((enc + fc) / 1e6, 3), "decoder_params_M": round(dec / 1e6, 3),
                 "linear_head_params_M": round(teacher / 1e6, 3),
                 "best_pt_MB_est": round(4 * best / 1e6, 1), "last_pt_MB_est": round(4 * last / 1e6, 1)}
out["observed_r18_dense_best_pt_MB"] = round(
    (ROOT / "runs/FAIR-001/test/dense/w10/source/seed45/best.pt").stat().st_size / 1e6, 1)
print(json.dumps(out, indent=2))

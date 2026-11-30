"""REVIEW-020 check (CPU only, no downloads, no training): how close does the project's cached-feature
pipeline get to torchvision's published ResNet-18 V1 top-1 (69.758%) on the full 50k pool? This calibrates
REASON-003's sanity check 2 tolerance (about 0.5 pp from the published ResNet-50 76.13%).
Uses the locally cached resnet18-f37072fd.pth and runs/GRID-001/features (read only).
Run from the project root: <python> -B -I ai_harness/artifacts/REVIEW-020/check_r18_pool.py"""
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(ROOT / "src"))
import torch  # noqa: E402
from torchvision.models import ResNet18_Weights, ResNet50_Weights, resnet18  # noqa: E402
from image_data import reference_ids  # noqa: E402

torch.set_grad_enabled(False)
fc = resnet18(weights=ResNet18_Weights.IMAGENET1K_V1).fc.eval()
out = {"published_r18_top1": ResNet18_Weights.IMAGENET1K_V1.meta["_metrics"]["ImageNet-1K"]["acc@1"],
       "r18_r50_v1_transforms_equal": vars(ResNet18_Weights.IMAGENET1K_V1.transforms())
       == vars(ResNet50_Weights.IMAGENET1K_V1.transforms())}
for name in ("pool_source", "pool_L080", "pool_L090", "test_source"):
    d = torch.load(ROOT / "runs" / "GRID-001" / "features" / f"{name}.pt", weights_only=True, map_location="cpu")
    rows = torch.as_tensor(reference_ids(d["classes"], "auto"))
    logits = fc(d["features"]).index_select(1, rows)
    top1 = (logits.argmax(1) == d["labels"]).float().mean().item()
    out[name] = {"images": len(d["labels"]), "r18_original_fc_top1_pct": round(100 * top1, 3)}
print(json.dumps(out, indent=2))

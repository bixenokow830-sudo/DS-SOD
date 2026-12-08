"""Train a prompt-free saliency head and evaluate fixed high-confidence fusion."""

import argparse
import json
import random
import sys
import time
from pathlib import Path

import cv2
import numpy as np
import torch
import torch.nn.functional as F
from PIL import Image
from torch import nn

from holdout_validation import DATASETS, ROOT, save_json
from predict_hybrid import load_predictor
from train_backbone_stage import collect_pairs_from_manifest

sys.path.insert(0, str(ROOT / "ds_sod"))
from metrics import cal_mae, cal_smeasure

FUSION_THRESHOLD = .70
MIN_COMPONENT_SUPPORT = .10


class CoarseHead(nn.Module):
    def __init__(self, channels):
        super().__init__()
        self.projections = nn.ModuleList(nn.Conv2d(n, 16, 1) for n in channels)
        self.refine = nn.Sequential(
            nn.Conv2d(16 * len(channels), 32, 3, padding=1),
            nn.GroupNorm(8, 32), nn.GELU(), nn.Conv2d(32, 1, 1),
        )

    def forward(self, features):
        size = features[0].shape[-2:]
        projected = []
        for project, feature in zip(self.projections, features):
            value = project(feature)
            if value.shape[-2:] != size:
                value = F.interpolate(value, size=size, mode="bilinear", align_corners=False)
            projected.append(value)
        return self.refine(torch.cat(projected, dim=1))


def read(path, mode):
    with Image.open(path) as image:
        return np.array(image.convert(mode))


def image_features(predictor, image):
    predictor.set_image(image)
    features = predictor._features
    return [*features["high_res_feats"], features["image_embed"]]


def train(args, predictor):
    torch.manual_seed(args.seed)
    rng = random.Random(args.seed)
    pairs = collect_pairs_from_manifest(args.manifest)
    if args.limit:
        pairs = pairs[:args.limit]
    features = image_features(predictor, read(pairs[0][0], "RGB"))
    channels = [feature.shape[1] for feature in features]
    head = CoarseHead(channels).cuda()
    opt = torch.optim.AdamW(head.parameters(), lr=1e-4)
    print(f"[coarse] {sum(p.numel() for p in head.parameters())} head parameters, "
          f"features {[tuple(f.shape) for f in features]}, {len(pairs)} training images", flush=True)
    step = 0
    total = len(pairs) * args.epochs
    start = time.monotonic()
    for epoch in range(1, args.epochs + 1):
        rng.shuffle(pairs)
        running = 0.0
        for path, gt_path in pairs:
            logits = head(image_features(predictor, read(path, "RGB")))
            height, width = logits.shape[-2:]
            gt = read(gt_path, "L")
            target = torch.from_numpy((cv2.resize(gt, (width, height), interpolation=cv2.INTER_NEAREST) > 128)
                                      .astype(np.float32)).cuda()[None, None]
            prob = logits.sigmoid()
            intersection = (prob * target).sum()
            union = (prob + target - prob * target).sum()
            loss = F.binary_cross_entropy_with_logits(logits, target) + 1 - (intersection + 1) / (union + 1)
            if not torch.isfinite(loss):
                raise RuntimeError(f"Nonfinite coarse loss for {path.name}")
            opt.zero_grad()
            loss.backward()
            if step == 0 and not all(p.grad is not None and torch.isfinite(p.grad).all()
                                      for p in head.parameters()):
                raise RuntimeError("Invalid coarse-head gradients")
            opt.step()
            running += loss.item()
            step += 1
            if step % 25 == 0 or step == total:
                elapsed = (time.monotonic() - start) / 60
                message = (f"epoch {epoch}/{args.epochs} | step {step}/{total} | loss {loss.item():.4f}"
                           f" | elapsed {elapsed:.1f}min | ETA {elapsed * (total - step) / step:.1f}min")
                args.head.with_suffix(".progress.txt").write_text(message, encoding="utf-8")
                print(message, flush=True)
        print(f"[coarse] epoch {epoch} mean loss {running / len(pairs):.4f}", flush=True)
    print(f"[coarse] peak reserved VRAM {torch.cuda.max_memory_reserved() / 1024**3:.2f} GiB", flush=True)
    if not args.no_checkpoint:
        tmp = args.head.with_suffix(".tmp")
        torch.save({"channels": channels, "state_dict": head.state_dict()}, tmp)
        tmp.replace(args.head)


def binary_errors(pred, gt):
    prediction = pred > 127
    truth = gt > 128
    fp = np.count_nonzero(prediction & ~truth) / max(1, np.count_nonzero(~truth))
    fn = np.count_nonzero(~prediction & truth) / max(1, np.count_nonzero(truth))
    return {"FPR": fp, "FNR": fn}


def restrict_to_supported_components(supplement, raw):
    n, labels, stats, _ = cv2.connectedComponentsWithStats(
        (supplement > 0).astype(np.uint8), connectivity=8)
    overlap = np.bincount(labels[raw > 127], minlength=n)
    supported = overlap >= MIN_COMPONENT_SUPPORT * stats[:, cv2.CC_STAT_AREA]
    supported[0] = False
    return np.where(supported[labels], supplement, 0), n - 1, int(supported.sum())


@torch.inference_mode()
def evaluate(args, predictor):
    state = torch.load(args.head, map_location="cuda")
    head = CoarseHead(state["channels"]).cuda().eval()
    head.load_state_dict(state["state_dict"])
    manifest = json.loads(args.manifest.read_text(encoding="utf-8"))
    baseline = json.loads((args.baseline / "metrics.json").read_text(encoding="utf-8"))
    result = {ds: {} for ds in DATASETS}
    diagnostics = {ds: {} for ds in DATASETS}
    for row in manifest["records"]:
        if row["split"] != "dev":
            continue
        ds, key = row["dataset"], row["id"]
        image, gt = read(ROOT / row["image_path"], "RGB"), read(ROOT / row["gt_path"], "L")
        raw = read(args.baseline / ds / "maps" / (Path(row["filename"]).stem + ".png"), "L")
        logits = head(image_features(predictor, image))
        coarse = F.interpolate(logits, size=raw.shape, mode="bilinear",
                               align_corners=False).sigmoid()[0, 0].cpu().numpy()
        supplement = np.clip((coarse - FUSION_THRESHOLD) / (1 - FUSION_THRESHOLD), 0, 1)
        support = {}
        if args.supported_components:
            supplement, proposed, accepted = restrict_to_supported_components(supplement, raw)
            support = {"proposed_components": proposed, "supported_components": accepted}
        fused = np.maximum(raw, (supplement * 255).astype(np.uint8))
        coarse_map = (coarse * 255).astype(np.uint8)
        if gt.shape != raw.shape:
            size = (gt.shape[1], gt.shape[0])
            raw, fused, coarse_map = [np.array(Image.fromarray(m).resize(size)) for m in (raw, fused, coarse_map)]
        if abs(cal_smeasure(raw, gt) - baseline[ds][key]["S"]) > 1e-10:
            raise ValueError(f"Baseline Sα mismatch for {key}")
        result[ds][key] = {"S": cal_smeasure(fused, gt), "MAE": cal_mae(fused, gt)}
        diagnostics[ds][key] = {
            "coarse_only": {"S": cal_smeasure(coarse_map, gt), "MAE": cal_mae(coarse_map, gt)},
            "raw_errors": binary_errors(raw, gt), "fused_errors": binary_errors(fused, gt),
            **support,
        }
    if any(set(result[ds]) != set(baseline[ds]) for ds in DATASETS):
        raise ValueError("Incomplete fused evaluation")
    save_json(args.out / "metrics.json", result)
    save_json(args.out / "coarse_diagnostics.json", diagnostics)
    for ds in DATASETS:
        print(ds, len(result[ds]), np.mean([v["S"] for v in result[ds].values()]), flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action", choices=("train", "evaluate"))
    parser.add_argument("--manifest", type=Path, required=True)
    parser.add_argument("--adapter", type=Path, required=True)
    parser.add_argument("--head", type=Path, required=True)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--epochs", type=int, default=3)
    parser.add_argument("--limit", type=int, default=0)
    parser.add_argument("--no-checkpoint", action="store_true")
    parser.add_argument("--baseline", type=Path)
    parser.add_argument("--out", type=Path)
    parser.add_argument("--supported-components", action="store_true",
                        help="only add coarse regions with at least 10% original foreground support")
    args = parser.parse_args()
    predictor = load_predictor("base_plus", args.adapter)
    predictor.model.requires_grad_(False)
    if args.action == "train":
        args.head.parent.mkdir(parents=True, exist_ok=True)
        train(args, predictor)
    else:
        args.out.mkdir(parents=True, exist_ok=True)
        evaluate(args, predictor)

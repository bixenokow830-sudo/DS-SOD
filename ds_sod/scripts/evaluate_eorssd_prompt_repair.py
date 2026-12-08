"""Test image-derived proposals for missing EORSSD prompts without changing weights."""

import argparse
import json
import sys
from pathlib import Path

import cv2
import numpy as np
import torch
import torch.nn.functional as F
from PIL import Image

from evaluate_flip_tta import flipped_prediction, read, verify_view
from extract_prompt_stats import gt_components
from holdout_validation import ROOT, SEEDS, save_json
from predict_hybrid import box_to_pixels, load_predictor
from train_coarse_saliency_head import CoarseHead, image_features

sys.path.insert(0, str(ROOT / "ds_sod"))
from metrics import cal_mae, cal_smeasure

VIEWS = ((False, False), (True, False), (False, True), (True, True))


def four_views(predictor, image, record):
    total = np.zeros(image.shape[:2], dtype=np.uint16)
    for h, v in VIEWS:
        total += flipped_prediction(predictor, image, record, horizontal=h, vertical=v)
    return (total // len(VIEWS)).astype(np.uint8)


def missing_regions(coarse, raw, existing_boxes):
    covered = np.zeros(raw.shape, dtype=bool)
    height, width = raw.shape
    for box in existing_boxes:
        x1, y1, x2, y2 = np.clip(box, 0, [width, height, width, height])
        covered[int(np.floor(y1)):int(np.ceil(y2)), int(np.floor(x1)):int(np.ceil(x2))] = True
    _, labels, stats, _ = cv2.connectedComponentsWithStats((coarse >= .70).astype(np.uint8), connectivity=8)
    proposed = []
    for label, (x, y, w, h, area) in enumerate(stats[1:], 1):
        if area < .005 * raw.size:
            continue
        component = labels == label
        confidence = float(coarse[component].mean())
        if confidence < .85 or covered[component].mean() >= .10 or (raw[component] > 127).mean() >= .10:
            continue
        proposed.append((confidence, component, [x * 1000 / width, y * 1000 / height,
                                                 w * 1000 / width, h * 1000 / height]))
    return sorted(proposed, key=lambda row: row[0], reverse=True)[:2]


def matched_instances(boxes, gt, shape):
    gh, gw = gt.shape
    height, width = shape
    coverage = []
    for x, y, w, h, _ in gt_components(gt):
        left, right = x * width / gw, (x + w) * width / gw
        top, bottom = y * height / gh, (y + h) * height / gh
        area = (right - left) * (bottom - top)
        ious = []
        for x1, y1, x2, y2 in boxes:
            overlap = max(0, min(right, x2) - max(left, x1)) * max(0, min(bottom, y2) - max(top, y1))
            union = area + max(0, x2 - x1) * max(0, y2 - y1) - overlap
            ious.append(overlap / union)
        coverage.append(bool(max(ious, default=0) >= .50))
    return coverage


@torch.inference_mode()
def run(args):
    root = args.runs
    reference = root / "deep_confirm_v1"
    manifest = json.loads((reference / "manifest.json").read_text(encoding="utf-8"))
    rows = [r for r in manifest["records"] if r["split"] == "dev" and r["dataset"] == "EORSSD"]
    bank = json.loads((reference / "dev_prompts.json").read_text(encoding="utf-8"))["images"]
    if len(rows) != 140 or any(r["official_split"] != "train" for r in rows):
        raise ValueError("Expected 140 EORSSD holdout images")
    args.out.mkdir(parents=True, exist_ok=True)
    results = {}
    for seed in SEEDS:
        tag = f"deep_s{seed}"
        predictor = load_predictor("base_plus", reference / f"{tag}.pt")
        state = torch.load(root / "coarse_saliency_holdout_v1" / f"coarse_s{seed}.pt", map_location="cuda")
        head = CoarseHead(state["channels"]).cuda().eval()
        head.load_state_dict(state["state_dict"])
        baseline = json.loads((root / "four_view_holdout_v1" / f"four_s{seed}/metrics.json").read_text())["EORSSD"]
        scores = {}
        for index, row in enumerate(rows, 1):
            key = row["id"]
            image = read(ROOT / row["image_path"], "RGB")
            gt = read(ROOT / row["gt_path"], "L")
            raw = read(reference / tag / "EORSSD/maps" / (Path(row["filename"]).stem + ".png"), "L")
            record = bank[key]
            prompts = [] if record.get("none") else (record["prompts"] or [])
            raw_boxes = [box_to_pixels(p["box"], *raw.shape) for p in prompts if p["type"] == "box"]
            raw_boxes = [b for b in raw_boxes if np.isfinite(b).all() and b[2] > b[0] and b[3] > b[1]]
            logits = head(image_features(predictor, image))
            coarse = F.interpolate(logits, size=raw.shape, mode="bilinear",
                                   align_corners=False).sigmoid()[0, 0].cpu().numpy()
            proposals = missing_regions(coarse, raw, raw_boxes)
            added = []
            for _, component, box in proposals:
                proposal = {"type": "box", "box": box}
                candidate = four_views(predictor, image, {"prompts": [proposal]})
                mask = candidate > 127
                agreement = np.count_nonzero(mask & component) / max(1, np.count_nonzero(mask | component))
                if agreement >= .50:
                    added.append((box, candidate))
            before = baseline[key]
            after = before
            if added:
                fused = four_views(predictor, image, record)
                verify_view(fused, gt, before, key, "Four-view")
                for _, candidate in added:
                    fused = np.maximum(fused, candidate)
                if fused.shape != gt.shape:
                    fused = np.array(Image.fromarray(fused).resize((gt.shape[1], gt.shape[0])))
                after = {"S": cal_smeasure(fused, gt), "MAE": cal_mae(fused, gt)}
            old_matches = matched_instances(raw_boxes, gt, raw.shape)
            new_matches = matched_instances(raw_boxes + [box_to_pixels(b, *raw.shape) for b, _ in added], gt, raw.shape)
            scores[key] = {
                "before": before, "after": after, "proposals": len(proposals), "added": len(added),
                "gt_instances": len(old_matches), "instances_before": sum(old_matches),
                "instances_after": sum(new_matches),
            }
            if index % 35 == 0:
                print(f"seed {seed}: {index}/{len(rows)}", flush=True)
        save_json(args.out / f"rows_s{seed}.json", scores)
        results[seed] = scores
        del predictor, head

    summary = {}
    for seed, scores in results.items():
        summary[str(seed)] = {
            "n": len(scores),
            **{k: sum(r[k] for r in scores.values()) for k in
               ("proposals", "added", "gt_instances", "instances_before", "instances_after")},
            "changed_images": sum(r["added"] > 0 for r in scores.values()),
            **{mode: {metric: float(np.mean([r[mode][metric] for r in scores.values()])) for metric in ("S", "MAE")}
               for mode in ("before", "after")},
        }
    keys = sorted(results[42])
    delta = np.mean([[results[s][k]["after"]["S"] - results[s][k]["before"]["S"] for k in keys]
                     for s in SEEDS], axis=0)
    bootstrap = delta[np.random.default_rng(20261110).integers(len(keys), size=(10000, len(keys)))].mean(axis=1)
    summary["paired_S"] = {"delta": float(delta.mean()), "ci95": np.percentile(bootstrap, [2.5, 97.5]).tolist()}
    save_json(args.out / "summary.json", summary)
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--runs", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    run(parser.parse_args())

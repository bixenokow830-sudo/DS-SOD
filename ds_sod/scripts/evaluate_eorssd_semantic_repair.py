"""Add Qwen3-VL box prompts from overlapping crops and score EORSSD holdout."""

import argparse
import json
import re
import time
from pathlib import Path

import numpy as np
import torch
from PIL import Image, ImageDraw

from evaluate_eorssd_prompt_repair import (
    cal_mae, cal_smeasure, four_views, matched_instances, read, verify_view,
)
from holdout_validation import ROOT, SEEDS, save_json
from predict_hybrid import box_to_pixels, load_predictor


def overlap_fraction(box, other):
    x1, y1 = np.maximum(box[:2], other[:2])
    x2, y2 = np.minimum(box[2:], other[2:])
    area = np.prod(box[2:] - box[:2])
    other_area = np.prod(other[2:] - other[:2])
    return max(0, x2 - x1) * max(0, y2 - y1) / min(area, other_area)


def decode_boxes(text, crop, image_size):
    match = re.search(r"\[\s*(?:\{.*\}\s*)?\]", text, re.S)
    if not match:
        return None
    try:
        items = json.loads(match.group())
    except json.JSONDecodeError:
        return None
    left, top, right, bottom = crop
    width, height = image_size
    boxes = []
    for item in items:
        if not isinstance(item, dict):
            continue
        coords = item.get("bbox_2d")
        if not isinstance(coords, list) or len(coords) != 4:
            continue
        if not all(type(value) in (float, int) and 0 <= value <= 1000 for value in coords):
            continue
        x1, y1, x2, y2 = coords
        if x2 <= x1 or y2 <= y1:
            continue
        if ((left > 0 and x1 < 25) or (top > 0 and y1 < 25)
                or (right < width and x2 > 975) or (bottom < height and y2 > 975)):
            continue
        box = np.array([left, top, left, top]) + np.array(coords) * np.array(
            [right - left, bottom - top] * 2) / 1000
        boxes.append((item.get("label", ""), box))
    return boxes


@torch.inference_mode()
def propose(args, rows, bank):
    from transformers import AutoModelForImageTextToText, AutoProcessor

    processor = AutoProcessor.from_pretrained(args.model, local_files_only=True)
    processor.tokenizer.padding_side = "left"
    model = AutoModelForImageTextToText.from_pretrained(
        args.model, local_files_only=True, dtype=torch.bfloat16,
        attn_implementation="sdpa", device_map={"": 0},
    ).eval()
    proposals = {}
    started = time.monotonic()
    for index, row in enumerate(rows, 1):
        key = row["id"]
        original = bank[key]
        prompts = [] if original.get("none") else original["prompts"] or []
        categories = sorted({p["category"] for p in prompts if p.get("category") not in (None, "", "none")})
        candidates, invalid = [], 0
        if categories:
            with Image.open(ROOT / row["image_path"]) as source:
                image = source.convert("RGB")
            width, height = image.size
            fine_crops = getattr(args, "fine_crops", False)
            if fine_crops:
                spans = ((0., .50), (.25, .75), (.50, 1.))
            else:
                spans = ((0., .65), (.35, 1.))
            tiles = [(round(left * width), round(top * height), round(right * width), round(bottom * height))
                     for left, right in spans for top, bottom in spans]
            prompt = (
                f"Find separate prominent objects of these categories in this aerial image crop: {', '.join(categories)}. "
                "Return at most four tight boxes around clear, whole objects. Use exact category names, "
                "coordinates normalized to 0–1000 relative to this crop, and only JSON "
                '[{"bbox_2d":[x1,y1,x2,y2],"label":"category"}]. Return [] when none are visible.'
            )
            if getattr(args, "mark_known", False):
                prompt += " Magenta outlines mark already located instances. Return distinct additional instances outside those outlines."
                marked = image.copy()
                draw = ImageDraw.Draw(marked)
                for known in prompts:
                    if known["type"] == "box":
                        box = box_to_pixels(known["box"], height, width)
                        if np.all(box[2:] > box[:2]):
                            draw.rectangle(tuple(box), outline=(255, 0, 255), width=1)
            else:
                marked = image
            chats = [[{"role": "user", "content": [
                {"type": "image", "image": marked.crop(tile)}, {"type": "text", "text": prompt},
            ]}] for tile in tiles]
            texts = []
            for start in range(0, len(chats), 4):
                batch = processor.apply_chat_template(
                    chats[start:start + 4], tokenize=True, add_generation_prompt=True, return_dict=True,
                    return_tensors="pt", processor_kwargs={"padding": True},
                ).to(model.device)
                generated = model.generate(**batch, max_new_tokens=160, do_sample=False)
                texts.extend(processor.batch_decode(generated[:, batch["input_ids"].shape[1]:], skip_special_tokens=True))
            existing = [np.array(box_to_pixels(p["box"], height, width)) for p in prompts if p["type"] == "box"]
            existing = [box for box in existing if np.all(box[2:] > box[:2])]
            for tile, answer in zip(tiles, texts):
                decoded = decode_boxes(answer, tile, image.size)
                if decoded is None:
                    invalid += 1
                    continue
                for label, box in decoded:
                    if label not in categories or any(overlap_fraction(box, other) >= .35 for other in existing):
                        continue
                    if np.prod(box[2:] - box[:2]) > .15 * width * height:
                        continue
                    xywh = np.r_[box[:2], box[2:] - box[:2]] * 1000 / [width, height, width, height]
                    candidates.append({"type": "box", "category": label, "box": xywh.tolist()})
                    existing.append(box)
            candidates = candidates[:2]
        proposals[key] = {"added": candidates, "invalid_crops": invalid, "queried_crops": len(tiles) if categories else 0}
        if index == 1 or index % 10 == 0 or index == len(rows):
            progress(args.out, "Qwen3-VL", index, len(rows), started)
    save_json(args.out / "proposals.json", proposals)
    return proposals


def progress(out, phase, index, total, started):
    eta = (time.monotonic() - started) * (total - index) / index / 60
    message = f"{phase} step {index}/{total} | ETA {eta:.1f}min"
    (out / "progress.txt").write_text(message, encoding="utf-8")
    print(message, flush=True)


@torch.inference_mode()
def evaluate(args, rows, bank, proposals, seed):
    predictor = load_predictor("base_plus", args.runs / "deep_confirm_v1" / f"deep_s{seed}.pt")
    baseline = json.loads((args.runs / "four_view_holdout_v1" / f"four_s{seed}/metrics.json").read_text())["EORSSD"]
    started = time.monotonic()
    scores = {}
    for index, row in enumerate(rows, 1):
        key = row["id"]
        before = after = baseline[key]
        added = proposals[key]["added"]
        image = read(ROOT / row["image_path"], "RGB")
        gt = read(ROOT / row["gt_path"], "L")
        record = bank[key]
        original = [] if record.get("none") else record["prompts"] or []
        if added or index == 1:
            verify_view(four_views(predictor, image, record), gt, before, key, "Four-view")
        if added:
            prediction = four_views(predictor, image, {"prompts": original + added})
            if prediction.shape != gt.shape:
                prediction = np.array(Image.fromarray(prediction).resize((gt.shape[1], gt.shape[0])))
            after = {"S": cal_smeasure(prediction, gt), "MAE": cal_mae(prediction, gt)}
        original_boxes = [box_to_pixels(p["box"], *image.shape[:2]) for p in original if p["type"] == "box"]
        added_boxes = [box_to_pixels(p["box"], *image.shape[:2]) for p in added]
        old_matches = matched_instances(original_boxes, gt, image.shape[:2])
        new_matches = matched_instances(original_boxes + added_boxes, gt, image.shape[:2])
        unmatched = sum(not any(matched_instances([box], gt, image.shape[:2])) for box in added_boxes)
        scores[key] = {"before": before, "after": after, "gt_instances": len(old_matches),
                       "matched_before": sum(old_matches), "matched_after": sum(new_matches),
                       "unmatched_added_boxes": unmatched}
        if index == 1 or index % 25 == 0 or index == len(rows):
            progress(args.out, f"SAM2 seed {seed}", index, len(rows), started)
    save_json(args.out / f"rows_s{seed}.json", scores)
    return scores


def main(args):
    reference = args.runs / "deep_confirm_v1"
    manifest = json.loads((reference / "manifest.json").read_text(encoding="utf-8"))
    rows = [r for r in manifest["records"] if r["split"] == "dev" and r["dataset"] == "EORSSD"]
    if len(rows) != 140 or any(r["official_split"] != "train" for r in rows):
        raise ValueError("Expected 140 EORSSD holdout images")
    if args.limit:
        rows = rows[:args.limit]
    bank = json.loads((reference / "dev_prompts.json").read_text(encoding="utf-8"))["images"]
    args.out.mkdir(parents=True, exist_ok=True)
    proposals = propose(args, rows, bank)
    torch.cuda.empty_cache()
    results = {seed: evaluate(args, rows, bank, proposals, seed) for seed in SEEDS}
    keys = [row["id"] for row in rows]
    delta = np.array([[results[seed][key]["after"]["S"] - results[seed][key]["before"]["S"]
                       for key in keys] for seed in SEEDS])
    sample = np.random.default_rng(20261111).integers(len(keys), size=(10000, len(keys)))
    summary = {
        "images": len(keys),
        "changed_images": sum(bool(p["added"]) for p in proposals.values()),
        "added_boxes": sum(len(p["added"]) for p in proposals.values()),
        "invalid_crops": sum(p["invalid_crops"] for p in proposals.values()),
        "queried_crops": sum(p["queried_crops"] for p in proposals.values()),
        "coverage": {k: sum(r[k] for r in results[SEEDS[0]].values())
                     for k in ("gt_instances", "matched_before", "matched_after", "unmatched_added_boxes")},
        "scores": {seed: {arm: {metric: float(np.mean([r[arm][metric] for r in scores.values()]))
                                 for metric in ("S", "MAE")} for arm in ("before", "after")}
                   for seed, scores in results.items()},
        "paired_S": {"delta": float(delta.mean()), "by_seed": delta.mean(axis=1).tolist(),
                     "ci95": np.percentile(delta.mean(axis=0)[sample].mean(axis=1), [2.5, 97.5]).tolist()},
    }
    save_json(args.out / "summary.json", summary)
    print(json.dumps(summary, indent=2), flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--runs", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--model", type=Path, required=True)
    parser.add_argument("--limit", type=int, default=0)
    main(parser.parse_args())

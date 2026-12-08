"""Measure whether saved large-object failures can be repaired by reranking SAM2 candidates."""

import argparse
import json
import sys
from pathlib import Path

import numpy as np
from PIL import Image

from holdout_validation import METHODS, ROOT, SEEDS, save_json
from predict_hybrid import box_to_pixels, load_predictor, point_to_pixels, soft_from_logits

sys.path.insert(0, str(ROOT / "ds_sod"))
from metrics import cal_smeasure


def union_map(masks, shape):
    result = np.zeros(shape, dtype=np.float32)
    for mask in masks:
        np.maximum(result, mask, out=result)
    result = np.nan_to_num(result, nan=0.0, posinf=1.0, neginf=0.0)
    return (np.clip(result, 0, 1) * 255).astype(np.uint8)


def score_map(pred, gt):
    if pred.shape != gt.shape:
        pred = np.array(Image.fromarray(pred).resize((gt.shape[1], gt.shape[0])))
    return float(cal_smeasure(pred, gt))


def predict_candidates(predictor, prompt, height, width):
    if prompt["type"] == "box":
        box = box_to_pixels(prompt["box"], height, width)
        _, scores, logits = predictor.predict(box=box, multimask_output=True)
    else:
        point = point_to_pixels(prompt["point"], height, width)
        _, scores, logits = predictor.predict(
            point_coords=point, point_labels=np.array([1]), multimask_output=True)
    masks = [soft_from_logits(logits, k, height, width) for k in range(len(scores))]
    return scores, masks


def diagnose(predictor, image, gt, record):
    height, width = image.shape[:2]
    shape = (height, width)
    prompts = [] if record.get("none") else record["prompts"]
    truth = gt > 128
    if gt.shape != shape:
        truth = np.array(Image.fromarray(truth).resize((width, height), Image.Resampling.NEAREST))
    per_prompt, candidates = [], []
    if prompts:
        predictor.set_image(image)
    for prompt in prompts:
        scores, soft = predict_candidates(predictor, prompt, height, width)
        chosen = int(np.argmax(scores))
        details = []
        for score, mask in zip(scores, soft):
            foreground = mask > .5
            intersection = np.count_nonzero(foreground & truth)
            union = np.count_nonzero(foreground | truth)
            details.append({
                "sam2_score": float(score) if np.isfinite(score) else None,
                "mask_iou": intersection / max(1, union),
                "foreground_fraction": float(foreground.mean()),
            })
        candidates.append(soft)
        per_prompt.append({"prompt": prompt, "chosen": chosen, "candidates": details})

    selected = [masks[p["chosen"]] for masks, p in zip(candidates, per_prompt)]
    prediction = union_map(selected, shape)
    ranked_S = score_map(prediction, gt)
    best_swap_S = ranked_S
    for i, (masks, prompt) in enumerate(zip(candidates, per_prompt)):
        for k, (mask, details) in enumerate(zip(masks, prompt["candidates"])):
            swapped = selected.copy()
            swapped[i] = mask
            score = ranked_S if k == prompt["chosen"] else score_map(union_map(swapped, shape), gt)
            details["one_swap_S"] = score
            best_swap_S = max(best_swap_S, score)
    return prediction, {"ranked_S": ranked_S, "best_one_swap_S": best_swap_S, "prompts": per_prompt}


def main(run):
    dataset = "ORSI4199"
    features = json.loads((run / "error_analysis_rows.json").read_text(encoding="utf-8"))
    selected = [row for row in features if row["dataset"] == dataset
                and row["components"] == 1 and row["foreground_fraction"] >= .2]
    manifest = json.loads((run / "manifest.json").read_text(encoding="utf-8"))["records"]
    dev = {row["id"]: row for row in manifest if row["split"] == "dev"}
    bank = json.loads((run / "dev_prompts.json").read_text(encoding="utf-8"))["images"]
    result = {row["id"]: {"features": row, "runs": {}} for row in selected}
    for method in METHODS:
        for seed in SEEDS:
            tag = f"{method}_s{seed}"
            predictor = load_predictor("base_plus", run / f"{tag}.pt")
            saved = json.loads((run / tag / "metrics.json").read_text(encoding="utf-8"))[dataset]
            identical = 0
            max_gap = 0.0
            for row in selected:
                key = row["id"]
                with Image.open(ROOT / dev[key]["image_path"]) as image_file:
                    image = np.array(image_file.convert("RGB"))
                with Image.open(ROOT / dev[key]["gt_path"]) as gt_file:
                    gt = np.array(gt_file.convert("L"))
                pred, info = diagnose(predictor, image, gt, bank[key])
                original = run / tag / dataset / "maps" / (Path(key).stem + ".png")
                with Image.open(original) as image_file:
                    identical += np.array_equal(pred, np.asarray(image_file.convert("L")))
                max_gap = max(max_gap, abs(info["ranked_S"] - saved[key]["S"]))
                result[key]["runs"][tag] = info
            if max_gap > .0001:
                raise RuntimeError(f"{tag}: replay differs from saved Sα by up to {max_gap}")
            print(f"{tag}: {len(selected)} images, {identical} identical saved maps, max Sα gap {max_gap:.6g}",
                  flush=True)
            del predictor
    save_json(run / "candidate_diagnosis.json", result)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run", type=Path, required=True)
    main(parser.parse_args().run.resolve())

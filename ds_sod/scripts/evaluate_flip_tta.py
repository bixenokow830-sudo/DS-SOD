"""Replay horizontal-flip inference with matching prompts on a frozen holdout."""

import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np
from PIL import Image

from diagnose_holdout_candidates import union_map
from holdout_validation import DATASETS, ROOT, save_json
from predict_hybrid import box_to_pixels, load_predictor, point_to_pixels, soft_from_logits

sys.path.insert(0, str(ROOT / "ds_sod"))
from metrics import cal_mae, cal_smeasure


def read(path, mode):
    with Image.open(path) as image:
        return np.array(image.convert(mode))


def flipped_point(coordinates, height, width, horizontal, vertical, quarter_turn):
    point = point_to_pixels(coordinates, height, width)
    if horizontal:
        point[:, 0] = np.clip(width - 1 - point[:, 0], 0, width - 1)
    if vertical:
        point[:, 1] = np.clip(height - 1 - point[:, 1], 0, height - 1)
    if quarter_turn:
        point = np.column_stack((point[:, 1], width - 1 - point[:, 0]))
    return point


def soften_close_candidates(mask, logits, scores, selected, shape):
    alternatives = np.asarray(scores, dtype=float).copy()
    alternatives[selected] = -np.inf
    second = int(np.argmax(alternatives))
    if not np.isfinite(alternatives[second]) or scores[selected] - alternatives[second] > .05:
        return mask
    other = soft_from_logits(logits, second, *shape)
    first_fg, other_fg = mask >= .5, other >= .5
    union = np.count_nonzero(first_fg | other_fg)
    if not union or np.count_nonzero(first_fg & other_fg) < .5 * union:
        return mask
    return .75 * mask + .25 * other


def flipped_prediction(predictor, image, record, horizontal=True, vertical=False, quarter_turn=False,
                       all_candidates=False):
    height, width = image.shape[:2]
    prompts = [] if record.get("none") else (record["prompts"] or [])
    transform = (slice(None, None, -1 if vertical else 1),
                 slice(None, None, -1 if horizontal else 1))
    transformed = image[transform]
    if quarter_turn:
        transformed = np.rot90(transformed)
    out_shape = transformed.shape[:2]
    if prompts:
        predictor.set_image(np.ascontiguousarray(transformed))
    chosen = []
    candidates = []
    for prompt in prompts:
        if prompt["type"] == "box":
            x1, y1, x2, y2 = box_to_pixels(prompt["box"], height, width)
            if horizontal:
                x1, x2 = width - x2, width - x1
            if vertical:
                y1, y2 = height - y2, height - y1
            if quarter_turn:
                x1, y1, x2, y2 = y1, width - x2, y2, width - x1
            box = np.array([x1, y1, x2, y2])
            if "foreground_point" in prompt:
                point = flipped_point(prompt["foreground_point"], height, width, horizontal, vertical, quarter_turn)
                _, scores, logits = predictor.predict(box=box, point_coords=point, point_labels=np.array([1]),
                                                     multimask_output=True)
            elif "background_point" in prompt:
                point = flipped_point(prompt["background_point"], height, width, horizontal, vertical, quarter_turn)
                _, scores, logits = predictor.predict(box=box, point_coords=point, point_labels=np.array([0]),
                                                     multimask_output=True)
            else:
                _, scores, logits = predictor.predict(box=box, multimask_output=True)
                if prompt.get("mask_feedback"):
                    selected = int(np.argmax(scores))
                    _, scores, logits = predictor.predict(box=box, mask_input=logits[selected:selected + 1],
                                                         multimask_output=True)
        else:
            point = flipped_point(prompt["point"], height, width, horizontal, vertical, quarter_turn)
            _, scores, logits = predictor.predict(
                point_coords=point, point_labels=np.array([1]), multimask_output=True)
        if all_candidates:
            masks = [soft_from_logits(logits, k, *out_shape) for k in range(len(scores))]
            if quarter_turn:
                masks = [np.rot90(mask, -1) for mask in masks]
            candidates.append((scores, [mask[transform] for mask in masks]))
        else:
            selected = int(np.argmax(scores))
            mask = soft_from_logits(logits, selected, *out_shape)
            if prompt["type"] == "box" and (record.get("soft_candidate_ties") or prompt.get("soft_candidate_ties")):
                mask = soften_close_candidates(mask, logits, scores, selected, out_shape)
            chosen.append(mask)
    if all_candidates:
        return candidates
    result = union_map(chosen, out_shape)
    if quarter_turn:
        result = np.rot90(result, -1)
    return result[transform]


def holdout_inputs(reference, seed):
    records = json.loads((reference / "manifest.json").read_text(encoding="utf-8"))["records"]
    rows = [row for row in records if row["split"] == "dev"]
    prompts = json.loads((reference / "dev_prompts.json").read_text(encoding="utf-8"))["images"]
    if len(rows) != 400 or set(prompts) != {row["id"] for row in rows}:
        raise ValueError("Unexpected holdout records or prompts")
    base = reference / f"deep_s{seed}"
    baseline = json.loads((base / "metrics.json").read_text(encoding="utf-8"))
    return rows, prompts, base, baseline, reference / f"deep_s{seed}.pt"


def official_inputs(reference, seed):
    prompts = json.loads((ROOT / "ds_sod/banks/sam2_prompts.json").read_text(encoding="utf-8"))["images"]
    tag = f"deep_s{seed}"
    scratch = Path((reference / "scratch_path.txt").read_text().strip())
    base = scratch / "maps" / reference.name / tag
    baseline = json.loads((reference / tag / "metrics.json").read_text(encoding="utf-8"))
    rows = []
    for ds, images, masks, count in (
        ("ORSSD", "ORSSD/Image-test", "ORSSD/GT-test", 200),
        ("EORSSD", "EORSSD/test-images", "EORSSD/test-labels", 600),
        ("ORSI4199", "ORSI-4199/Image-test", "ORSI-4199/GT-test", 2199),
    ):
        keys = sorted(key for key in prompts if key.startswith(ds + "/"))
        names = {Path(key).stem + ".png" for key in keys}
        gt_dir = ROOT / masks
        saved_maps = base / ds / "maps"
        if len(keys) != count or len(names) != count or baseline[ds]["n"] != count or any(
            {p.name for p in folder.glob("*.png")} != names for folder in (gt_dir, saved_maps)
        ):
            raise ValueError(f"Official prompt, GT or baseline coverage differs for {ds}")
        for key in keys:
            name = Path(key).name
            image = ROOT / images / name
            if not image.is_file():
                image = next(p for p in (image.with_suffix(".jpg"), image.with_suffix(".png")) if p.is_file())
            rows.append({"id": key, "dataset": ds, "image_path": image,
                         "gt_path": gt_dir / (Path(name).stem + ".png"), "filename": name})
    return rows, prompts, base, baseline, reference / "weights" / f"{tag}.pt"


def read_view_scores(reference, tag, rows):
    scores = json.loads((reference / tag / "metrics.json").read_text("utf-8"))
    if any(set(scores[ds]) != {row["id"] for row in rows if row["dataset"] == ds} for ds in DATASETS):
        raise ValueError(f"{tag} reference covers different images")
    return scores


def verify_view(pred, gt, scores, key, description):
    if pred.shape != gt.shape:
        pred = np.array(Image.fromarray(pred).resize((gt.shape[1], gt.shape[0])))
    if (abs(cal_smeasure(pred, gt) - scores["S"]) > 1e-10
            or abs(cal_mae(pred, gt) - scores["MAE"]) > 1e-10):
        raise ValueError(f"{description} replay differs from the saved score for {key}")


def main(reference, out, seed, official=False, four_view_reference=None, eight_view_reference=None):
    inputs = official_inputs if official else holdout_inputs
    rows, prompts, base, baseline, adapter = inputs(reference, seed)
    predictor = load_predictor("base_plus", adapter)
    results = {ds: {} for ds in DATASETS}
    details = {ds: {} for ds in DATASETS}
    raw_results = {ds: {} for ds in DATASETS}
    inference_seconds = 0.0
    additional_views_seconds = 0.0
    quarter_turn_seconds = 0.0
    two_view = read_view_scores(four_view_reference, f"flip_s{seed}", rows) if four_view_reference else None
    four_view = read_view_scores(eight_view_reference, f"four_s{seed}", rows) if eight_view_reference else None
    out.mkdir(parents=True, exist_ok=True)
    start = time.monotonic()
    for index, row in enumerate(rows, 1):
        ds, key = row["dataset"], row["id"]
        image = read(ROOT / row["image_path"], "RGB")
        gt = read(ROOT / row["gt_path"], "L")
        raw = read(base / ds / "maps" / (Path(row["filename"]).stem + ".png"), "L")
        flip_start = time.monotonic()
        flip = flipped_prediction(predictor, image, prompts[key])
        inference_seconds += time.monotonic() - flip_start
        if raw.shape != flip.shape:
            raise ValueError(f"Flip shape mismatch for {key}")
        view_sum = raw.astype(np.uint16) + flip.astype(np.uint16)
        fused = (view_sum // 2).astype(np.uint8)
        if two_view:
            verify_view(fused, gt, two_view[ds][key], key, "Two-view")
            additional_start = time.monotonic()
            vertical = flipped_prediction(predictor, image, prompts[key], horizontal=False, vertical=True)
            rotated = flipped_prediction(predictor, image, prompts[key], horizontal=True, vertical=True)
            additional_views_seconds += time.monotonic() - additional_start
            view_sum += vertical
            view_sum += rotated
            fused = (view_sum // 4).astype(np.uint8)
        if four_view:
            verify_view(fused, gt, four_view[ds][key], key, "Four-view")
            quarter_start = time.monotonic()
            for horizontal, vertical in ((False, False), (True, False), (False, True), (True, True)):
                view_sum += flipped_prediction(predictor, image, prompts[key], horizontal, vertical, quarter_turn=True)
            quarter_turn_seconds += time.monotonic() - quarter_start
            fused = (view_sum // 8).astype(np.uint8)
        if raw.shape != gt.shape:
            size = (gt.shape[1], gt.shape[0])
            raw, flip, fused = [np.array(Image.fromarray(m).resize(size)) for m in (raw, flip, fused)]
        raw_score = cal_smeasure(raw, gt)
        if not official and abs(raw_score - baseline[ds][key]["S"]) > 1e-10:
            raise ValueError(f"Baseline Sα mismatch for {key}")
        raw_results[ds][key] = {"S": raw_score, "MAE": cal_mae(raw, gt)}
        results[ds][key] = {"S": cal_smeasure(fused, gt), "MAE": cal_mae(fused, gt)}
        details[ds][key] = {
            "flip_S": cal_smeasure(flip, gt), "raw_S": raw_score,
            "prediction_abs_delta": float(np.mean(np.abs(raw.astype(float) - flip))) / 255,
            "image_height": image.shape[0], "image_width": image.shape[1],
        }
        if index % 100 == 0 or index == len(rows):
            elapsed = time.monotonic() - start
            eta = elapsed * (len(rows) - index) / index / 60
            message = f"step {index}/{len(rows)} | elapsed {elapsed / 60:.1f}min | ETA {eta:.1f}min"
            (out / "progress.txt").write_text(message, encoding="utf-8")
            print(message, flush=True)
    if not official and any(set(results[ds]) != set(baseline[ds]) for ds in DATASETS):
        raise ValueError("Incomplete flip evaluation")
    if official:
        for ds in DATASETS:
            for metric in ("S", "MAE"):
                actual = np.mean([v[metric] for v in raw_results[ds].values()])
                if abs(actual - baseline[ds][metric]) > 1e-10:
                    raise ValueError(f"Official baseline {ds} {metric} differs: {actual}")
        raw_dir = out.parent / f"deep_s{seed}"
        raw_dir.mkdir(exist_ok=True)
        save_json(raw_dir / "metrics.json", raw_results)
    save_json(out / "timing.json", {"n_images": len(rows), "extra_inference_seconds": inference_seconds,
                                   "additional_views_seconds": additional_views_seconds,
                                   "quarter_turn_seconds": quarter_turn_seconds,
                                   "total_seconds": time.monotonic() - start})
    save_json(out / "metrics.json", results)
    save_json(out / "flip_diagnostics.json", details)
    for ds in DATASETS:
        print(ds, len(results[ds]), np.mean([r["S"] for r in results[ds].values()]), flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--reference", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--seed", type=int, choices=(42, 43), required=True)
    parser.add_argument("--official", action="store_true")
    parser.add_argument("--four-view-reference", type=Path, help="saved two-view run for replay verification")
    parser.add_argument("--eight-view-reference", type=Path, help="saved four-view run for replay verification")
    args = parser.parse_args()
    if args.eight_view_reference and not args.four_view_reference:
        parser.error("--eight-view-reference requires --four-view-reference")
    main(args.reference.resolve(), args.out.resolve(), args.seed, args.official,
         args.four_view_reference, args.eight_view_reference)

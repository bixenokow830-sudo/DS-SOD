"""Train a candidate switch on image-level S-alpha gains, then test fixed four-view inference."""

import argparse
import json
import time
from pathlib import Path

import numpy as np
import torch
from PIL import Image

from diagnose_holdout_candidates import union_map
from evaluate_eorssd_prompt_repair import VIEWS, cal_mae, cal_smeasure
from evaluate_eorssd_semantic_repair import progress
from evaluate_flip_tta import flipped_prediction, read, verify_view
from holdout_validation import ROOT, save_json
from predict_hybrid import load_predictor


MIN_PREDICTED_GAIN = .005


def load_json(path):
    return json.loads(path.read_text(encoding="utf-8"))


def candidates_by_view(predictor, image, record):
    shape = image.shape[:2]
    views = []
    for horizontal, vertical in VIEWS:
        ranked = []
        for scores, masks in flipped_prediction(predictor, image, record, horizontal, vertical,
                                                all_candidates=True):
            best = int(np.argmax(scores))
            order = [best] + [int(i) for i in np.argsort(-scores, kind="stable") if i != best]
            ranked.append([(float(scores[i]), union_map([masks[i]], shape)) for i in order])
        views.append(ranked)
    return views


def combine(views, shape, swap=None):
    summed = np.zeros(shape, dtype=np.uint16)
    for view in views:
        union = np.zeros(shape, dtype=np.uint8)
        for index, ranks in enumerate(view):
            rank = swap[1] if swap is not None and swap[0] == index else 0
            np.maximum(union, ranks[rank][1], out=union)
        summed += union
    return (summed // len(views)).astype(np.uint8)


def switch_features(views, prompts, index, rank):
    stats = []
    for view in views:
        base_score, base = view[index][0]
        score, alternative = view[index][rank]
        base_fg, alt_fg = base > 127, alternative > 127
        overlap = (base_fg & alt_fg).sum() / max(1, (base_fg | alt_fg).sum())
        stats.append((base_score, score - base_score, base_fg.mean(), alt_fg.mean(), overlap,
                      base.mean() / 255, alternative.mean() / 255))
    prompt = prompts[index]
    w, h = prompt["box"][2:] if prompt["type"] == "box" else (0, 0)
    values = np.r_[np.mean(stats, axis=0), np.std(stats, axis=0), rank, len(prompts),
                   prompt.get("confidence") or 0, w / 1000, h / 1000]
    return np.nan_to_num(values, nan=0., posinf=0., neginf=0.)


def measure(prediction, gt):
    if prediction.shape != gt.shape:
        prediction = np.array(Image.fromarray(prediction).resize((gt.shape[1], gt.shape[0])))
    return {"S": cal_smeasure(prediction, gt), "MAE": cal_mae(prediction, gt)}


def example(predictor, row, record, expected=None):
    image = read(ROOT / row["image_path"], "RGB")
    gt = read(ROOT / row["gt_path"], "L")
    shape = image.shape[:2]
    prompts = [] if record.get("none") else record["prompts"] or []
    views = candidates_by_view(predictor, image, record)
    prediction = combine(views, shape)
    if expected is not None:
        verify_view(prediction, gt, expected, row["id"], "Four-view reranking baseline")
    base = measure(prediction, gt)
    actions = []
    for index in range(len(prompts)):
        for rank in range(1, min(len(view[index]) for view in views)):
            after = measure(combine(views, shape, (index, rank)), gt)
            actions.append((switch_features(views, prompts, index, rank), after, index, rank))
    return base, actions


def fit(features, targets, sample_weights=None):
    data = np.array(features)
    if sample_weights is not None:
        sample_weights = np.asarray(sample_weights, dtype=float)
        center = np.average(data, axis=0, weights=sample_weights)
        scale = np.sqrt(np.average((data - center) ** 2, axis=0, weights=sample_weights))
        scale[scale < 1e-6] = 1
        standardized = (data - center) / scale
        intercept = float(np.average(targets, weights=sample_weights))
        weighted_design = standardized.T * sample_weights
        penalty = .05 * sample_weights.sum() * np.eye(data.shape[1])
        weights = np.linalg.solve(weighted_design @ standardized + penalty, weighted_design @ (targets - intercept))
        return center, scale, weights, intercept
    center, scale = data.mean(axis=0), data.std(axis=0)
    scale[scale < 1e-6] = 1
    standardized = (data - center) / scale
    intercept = float(np.mean(targets))
    penalty = .05 * len(data) * np.eye(data.shape[1])
    weights = np.linalg.solve(standardized.T @ standardized + penalty, standardized.T @ (targets - intercept))
    return center, scale, weights, intercept


@torch.inference_mode()
def main(args):
    reference = args.runs / "deep_confirm_v1"
    baseline = args.runs / "mixed_continuation_holdout_v1"
    rows = load_json(reference / "manifest.json")["records"]
    train, dev = [[r for r in rows if r["dataset"] == "EORSSD" and r["split"] == split]
                  for split in ("train", "dev")]
    if (len(train), len(dev)) != (980, 140) or any(r["official_split"] != "train" for r in train + dev):
        raise ValueError("Unexpected train or holdout coverage")
    if {r["id"] for r in train} & {r["id"] for r in dev}:
        raise ValueError("Training overlaps holdout")
    train_bank = load_json(ROOT / "ds_sod/banks/sam2_prompts_train.json")["images"]
    dev_bank = load_json(reference / "dev_prompts.json")["images"]
    expected = load_json(baseline / "metrics.json")["EORSSD"]
    if set(expected) != {r["id"] for r in dev}:
        raise ValueError("Baseline covers different holdout images")
    predictor = load_predictor("base_plus", Path((baseline / "scratch_path.txt").read_text().strip()) / "averaged.pt")
    args.out.mkdir(parents=True, exist_ok=True)
    if args.smoke:
        for row in dev[:4]:
            base, actions = example(predictor, row, dev_bank[row["id"]], expected[row["id"]])
            print(row["id"], base["S"], len(actions), flush=True)
        return
    features, targets = [], []
    started = time.monotonic()
    for index, row in enumerate(train, 1):
        base, actions = example(predictor, row, train_bank[row["id"]])
        for feature, score, _, _ in actions:
            features.append(feature)
            targets.append(score["S"] - base["S"])
        if index == 1 or index % 25 == 0 or index == len(train):
            progress(args.out, "Training candidates", index, len(train), started)
    center, scale, weights, intercept = fit(features, np.asarray(targets))
    save_json(args.out / "ranker.json", {
        "center": center.tolist(), "scale": scale.tolist(), "weights": weights.tolist(),
        "intercept": intercept, "threshold": MIN_PREDICTED_GAIN, "training_actions": len(targets),
    })
    scores = {}
    started = time.monotonic()
    for index, row in enumerate(dev, 1):
        key = row["id"]
        base, actions = example(predictor, row, dev_bank[key], expected[key])
        best_gain = MIN_PREDICTED_GAIN
        selected = None
        after = base
        for feature, score, prompt, rank in actions:
            predicted_gain = float(((feature - center) / scale) @ weights + intercept)
            if predicted_gain > best_gain:
                best_gain, after, selected = predicted_gain, score, [prompt, rank]
        oracle = max([base["S"]] + [score["S"] for _, score, _, _ in actions])
        scores[key] = {"before": base, "after": after, "oracle_S": oracle, "selected": selected}
        if index == 1 or index % 25 == 0 or index == len(dev):
            progress(args.out, "Holdout reranking", index, len(dev), started)
    save_json(args.out / "rows.json", scores)
    rows = list(scores.values())
    delta = np.array([r["after"]["S"] - r["before"]["S"] for r in rows])
    oracle_delta = np.array([r["oracle_S"] - r["before"]["S"] for r in rows])
    samples = np.random.default_rng(20261112).integers(len(rows), size=(10000, len(rows)))
    summary = {
        "images": len(rows), "training_actions": len(targets), "switched": sum(r["selected"] is not None for r in rows),
        "scores": {arm: {m: float(np.mean([r[arm][m] for r in rows])) for m in ("S", "MAE")}
                   for arm in ("before", "after")},
        "paired_S": {label: {"delta": float(diff.mean()),
                             "ci95": np.percentile(diff[samples].mean(axis=1), [2.5, 97.5]).tolist()}
                     for label, diff in (("learned", delta), ("oracle", oracle_delta))},
    }
    save_json(args.out / "summary.json", summary)
    print(json.dumps(summary, indent=2), flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--runs", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--smoke", action="store_true")
    main(parser.parse_args())

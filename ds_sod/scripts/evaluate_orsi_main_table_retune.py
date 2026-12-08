"""Evaluate continuation weights with the frozen DS-SOD main-table pipeline."""

import argparse
import json
import time
from pathlib import Path

import numpy as np
import torch
from PIL import Image

from evaluate_fusion_view_consensus import refine_edges
from train_eorssd_dense_fusion import (
    ROOT, VIEWS, DenseFusion, frozen_features, load_json, load_predictor,
    measure, progress, protocol, read, save_json, verify_view,
)

EXPECTED_IMAGES = {"ORSSD": (60, 200), "EORSSD": (140, 600), "ORSI4199": (200, 2199)}


def sharpening_lut():
    probabilities = np.arange(256) / 255
    foreground = probabilities ** 1.25
    return np.rint(255 * foreground / (foreground + (1 - probabilities) ** 1.25)).astype(np.uint8)


SHARPEN = sharpening_lut()


def predict_four_views(predictor, fusion, image, record):
    total = np.zeros(image.shape[:2], dtype=np.uint16)
    for h, v in VIEWS:
        features, raw, _, transform = frozen_features(predictor, image, record, h, v)
        _, fused = fusion(features, raw, image.shape[:2])
        total += (fused[0, 0].cpu().numpy()[transform] * 255).astype(np.uint8)
    return SHARPEN[refine_edges(image, (total // len(VIEWS)).astype(np.uint8), radius=2, spatial_sigma=1.5)]


@torch.inference_mode()
def evaluate(args):
    runs = args.runs
    args.orsi_specialist = True
    _, rows, bank, _ = protocol(args)
    rows = [row for row in rows if row["dataset"] == args.dataset]
    records = load_json(runs / "deep_confirm_v1/manifest.json")["records"]
    train_ids = {r["id"] for r in records if r["dataset"] == args.dataset and r["split"] == "train"}
    if len(rows) != EXPECTED_IMAGES[args.dataset][int(args.official)] or train_ids & {r["id"] for r in rows}:
        raise ValueError(f"Unexpected {args.dataset} split")

    official = runs / "official_mixed_continuation_v1"
    init = Path((official / "scratch_path.txt").read_text().strip()) / "averaged.pt"
    predictor = load_predictor("base_plus", init)
    state = torch.load(runs / "official_dense_fusion_v1/dense_fusion.pt", map_location="cpu", weights_only=True)
    fusion = DenseFusion(state["channels"]).cuda().eval()
    fusion.load_state_dict(state["state_dict"])
    saved = load_json(runs / "official_fusion_wide_edge_refinement_v1/rows.json")[args.dataset]
    if args.official and saved.keys() != {r["id"] for r in rows}:
        raise ValueError("Official main-table baseline has different test images")

    def predict(row):
        image = read(ROOT / row["image_path"], "RGB")
        gt = read(ROOT / row["gt_path"], "L")
        return predict_four_views(predictor, fusion, image, bank[row["id"]]), gt

    if args.official:
        for row in rows[::max(1, len(rows) // 8)]:
            pred, gt = predict(row)
            verify_view(pred, gt, saved[row["id"]]["wide_edge_refinement"], row["id"], "Main-table baseline")

    if args.checkpoint:
        checkpoint = torch.load(args.checkpoint, map_location="cpu", weights_only=True)
        if checkpoint["format"] != "ds_sod_stage4_v1":
            raise ValueError("Expected a SAM2 stage checkpoint")
        base = predictor.model.state_dict()
        updated = {name: base[name].lerp(weight.to(base[name]), 0.5)
                   for name, weight in checkpoint["state_dict"].items()}
        predictor.model.load_state_dict(updated, strict=False)

    args.out.mkdir(parents=True, exist_ok=True)
    started = time.monotonic()
    results = {}
    threshold_totals = np.zeros((2, 256))
    if args.mccnet_metrics:
        from mccnet_threshold_metrics import THRESHOLDS, threshold_curves

    for index, row in enumerate(rows, 1):
        pred, gt = predict(row)
        key = row["id"]
        if pred.shape != gt.shape:
            pred = np.array(Image.fromarray(pred).resize((gt.shape[1], gt.shape[0])))
        scores = measure(pred, gt)
        results[key] = scores
        if args.mccnet_metrics:
            if not args.checkpoint:
                reference = saved[key]["wide_edge_refinement"]
                if any(abs(scores[metric] - reference[metric]) > 1e-10 for metric in scores):
                    raise ValueError(f"Main-table baseline replay differs for {key}")
            threshold_totals += threshold_curves(pred, gt)
        if index == 1 or index % 20 == 0 or index == len(rows):
            progress(args.out, "main_table_retune", index, len(rows), started)
    scores = {m: float(np.mean([r[m] for r in results.values()])) for m in ("S", "MAE")}
    summary = {"images": len(rows), "checkpoint": str(args.checkpoint or "main_table"), "scores": scores}
    if args.mccnet_metrics:
        f, e = threshold_totals / len(rows)
        summary["scores"].update(Fmax=float(f.max()), Emax=float(e.max()))
        save_json(args.out / "threshold_curves.json", {
            "thresholds": THRESHOLDS.tolist(), "F": f.tolist(), "E": e.tolist()
        })
    if args.official:
        rng = np.random.default_rng(20261208)
        summary["main_table_baseline"] = {}
        summary["candidate_minus_main_table"] = {}
        for metric in ("S", "MAE"):
            baseline = np.array([saved[key]["wide_edge_refinement"][metric] for key in results])
            delta = np.array([r[metric] for r in results.values()]) - baseline
            draws = np.concatenate([delta[rng.integers(len(delta), size=(500, len(delta)))].mean(axis=1)
                                    for _ in range(20)])
            summary["main_table_baseline"][metric] = float(baseline.mean())
            summary["candidate_minus_main_table"][metric] = {
                "delta": float(delta.mean()), "ci95_paired_images": np.percentile(draws, [2.5, 97.5]).tolist(),
            }
    save_json(args.out / "rows.json", results)
    save_json(args.out / "summary.json", summary)
    print(json.dumps(summary, ensure_ascii=False), flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--runs", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--checkpoint", type=Path)
    parser.add_argument("--dataset", choices=EXPECTED_IMAGES, default="ORSI4199")
    parser.add_argument("--official", action="store_true")
    parser.add_argument("--mccnet-metrics", action="store_true", help="Add MCCNet Fmax and Emax curves")
    args = parser.parse_args()
    if args.mccnet_metrics and not args.official:
        parser.error("--mccnet-metrics requires --official")
    evaluate(args)

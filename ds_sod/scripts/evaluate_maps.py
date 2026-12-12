import argparse
import json
from pathlib import Path

import numpy as np
from PIL import Image

from mccnet_threshold_metrics import threshold_curves, THRESHOLDS
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'eval'))
from metrics import cal_mae, cal_smeasure


def metrics(pred, gt):
    if pred.shape != gt.shape:
        pred = np.asarray(Image.fromarray(pred).resize(gt.shape[::-1]))
    f, e = threshold_curves(pred, gt)
    mask = gt > 128
    n = int(mask.sum())
    counts = np.bincount(pred.ravel(), minlength=256)
    positives = np.bincount(pred[mask], minlength=256)
    levels = np.arange(256, dtype=float) / 255
    lo, hi = np.flatnonzero(counts)[[0, -1]]
    if hi > lo:
        levels = (levels-levels[lo])/(levels[hi]-levels[lo])
    idx = levels.searchsorted(THRESHOLDS)
    tp = n - np.r_[0, positives.cumsum()][idx]
    total = gt.size - np.r_[0, counts.cumsum()][idx]
    precision, recall = tp/np.maximum(total, 1), tp/max(n, 1)
    threshold = min(2 * levels[pred].mean(), 1.)
    cut = levels.searchsorted(threshold)
    hits, area = positives[cut:].sum(), counts[cut:].sum()
    fadp = 1.3 * hits / max(area + .3*n, 1e-16)
    binary = (pred >= cut).astype(np.uint8) * 255
    # At t=0.5 the binary map gives the same mask, including constant maps.
    eadp = threshold_curves(binary, gt)[1][128]
    return np.stack((precision, recall, f, e)), np.array([fadp, eadp])


def main():
    parser = argparse.ArgumentParser(description="Evaluate paired PNG saliency maps and masks.")
    parser.add_argument("--predictions", type=Path, required=True)
    parser.add_argument("--ground-truth", type=Path, required=True)
    args = parser.parse_args()

    names = {path.name for path in args.ground_truth.glob("*.png")}
    predictions = {path.name for path in args.predictions.glob("*.png")}
    if not names or names != predictions:
        parser.error(f"Expected identical nonempty PNG sets; missing={len(names - predictions)}, extra={len(predictions - names)}")

    curves = np.zeros((4, 256))
    adaptive = np.zeros(2)
    scores = []
    for name in sorted(names):
        with Image.open(args.predictions / name) as image:
            pred = np.asarray(image.convert("L"))
        with Image.open(args.ground_truth / name) as image:
            gt = np.asarray(image.convert("L"))
        if pred.shape != gt.shape:
            parser.error(f"Size mismatch for {name}: {pred.shape} and {gt.shape}")
        scores.append((cal_smeasure(pred, gt), cal_mae(pred, gt)))
        series, adp = metrics(pred, gt)
        curves += series
        adaptive += adp

    s, mae = np.mean(scores, axis=0)
    _, _, f, e = curves / len(names)
    fa, ea = adaptive / len(names)
    print(json.dumps({"images": len(names), "S": s, "Fmax": f.max(), "Fmean": f.mean(), "Fadp": fa, "Emax": e.max(), "Emean": e.mean(), "Eadp": ea, "MAE": mae}, indent=2))


if __name__ == "__main__":
    main()

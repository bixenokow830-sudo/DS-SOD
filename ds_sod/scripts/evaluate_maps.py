import argparse
import json
from pathlib import Path

import numpy as np
from PIL import Image

from mccnet_threshold_metrics import threshold_curves
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'eval'))
from metrics import cal_mae, cal_smeasure


def main():
    parser = argparse.ArgumentParser(description="Evaluate paired PNG saliency maps and masks.")
    parser.add_argument("--predictions", type=Path, required=True)
    parser.add_argument("--ground-truth", type=Path, required=True)
    args = parser.parse_args()

    names = {path.name for path in args.ground_truth.glob("*.png")}
    predictions = {path.name for path in args.predictions.glob("*.png")}
    if not names or names != predictions:
        parser.error(f"Expected identical nonempty PNG sets; missing={len(names - predictions)}, extra={len(predictions - names)}")

    curves = np.zeros((2, 256))
    scores = []
    for name in sorted(names):
        with Image.open(args.predictions / name) as image:
            pred = np.asarray(image.convert("L"))
        with Image.open(args.ground_truth / name) as image:
            gt = np.asarray(image.convert("L"))
        if pred.shape != gt.shape:
            parser.error(f"Size mismatch for {name}: {pred.shape} and {gt.shape}")
        scores.append((cal_smeasure(pred, gt), cal_mae(pred, gt)))
        curves += threshold_curves(pred, gt)

    s, mae = np.mean(scores, axis=0)
    fmax, emax = (curves / len(names)).max(axis=1)
    print(json.dumps({"images": len(names), "S": s, "Fmax": fmax, "Emax": emax, "MAE": mae}, indent=2))


if __name__ == "__main__":
    main()

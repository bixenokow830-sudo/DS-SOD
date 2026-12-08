import argparse
from pathlib import Path

import torch
from PIL import Image

from evaluate_orsi_main_table_retune import predict_four_views
from train_eorssd_dense_fusion import DenseFusion, load_json, load_predictor, read


@torch.inference_mode()
def main():
    parser = argparse.ArgumentParser(description="Export DS-SOD four-view grayscale PNG predictions.")
    parser.add_argument("--images", type=Path, required=True)
    parser.add_argument("--dataset", choices=["ORSSD", "EORSSD", "ORSI4199"], required=True)
    parser.add_argument("--prompts", type=Path, required=True)
    parser.add_argument("--adapter", type=Path, required=True)
    parser.add_argument("--fusion", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    files = sorted(p for p in args.images.iterdir() if p.suffix.lower() in {".png", ".jpg", ".jpeg"})
    if not files or len({p.stem for p in files}) != len(files):
        parser.error("Provide images with unique stems.")
    bank = load_json(args.prompts)["images"]
    keys = [f"{args.dataset}/{p.name}" for p in files]
    missing = set(keys) - bank.keys()
    if missing:
        parser.error(f"Missing prompts for {len(missing)} images, including {min(missing)}")

    predictor = load_predictor("base_plus", args.adapter)
    state = torch.load(args.fusion, map_location="cpu", weights_only=True)
    fusion = DenseFusion(state["channels"]).cuda().eval()
    fusion.load_state_dict(state["state_dict"])
    args.out.mkdir(parents=True, exist_ok=True)
    for path, key in zip(files, keys):
        rgb = read(path, "RGB")
        saliency = predict_four_views(predictor, fusion, rgb, bank[key])
        Image.fromarray(saliency).save(args.out / f"{path.stem}.png")


if __name__ == "__main__":
    main()

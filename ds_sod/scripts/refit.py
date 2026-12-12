"""Fit one stage from the public upstream weights, prompts and training split."""
import argparse
import numpy as np
import torch
from reproduce import DATA, ROOT, DenseFusion, load_json, load_predictor, policy, collect, finish, read
from train_eorssd_dense_fusion import train, measure
from train_four_view_guarded_adapter import propose, fit_variants, MODES
import train_four_view_risk_adapter as risk
from train_four_view_consensus_adapter import consensus_proposals
from evaluate_four_view_adapter_reproducibility import train_gate


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("stage", choices=["dense", "ensemble", "risk", "guarded"])
    args = parser.parse_args()
    args.out = ROOT / "runs" / ("refit_" + args.stage)
    args.out.mkdir(parents=True, exist_ok=False)
    rows = [r for r in load_json(DATA / "manifest.json")["records"] if r["split"] == "train"]
    bank = load_json(DATA / "sam2_prompts_train.json")["images"]
    weights = ROOT / "weights"
    predictor = load_predictor("base_plus", weights / "averaged.pt")
    predictor.model.eval().requires_grad_(False)
    if args.stage == "dense":
        args.smoke = False
        train(predictor, [r for r in rows if r["dataset"] == "EORSSD"], bank, args)
        return
    if args.stage == "ensemble":
        rows = [r for r in rows if r["dataset"] == "ORSI4199"]
    else:
        index = {r["id"]: r for r in rows}
        rows = [index[k] for k in load_json(DATA / "training_split.json")["training_ids"]]
    state = torch.load(weights / "dense_fusion.pt", map_location="cpu", weights_only=True)
    fusion = DenseFusion(state["channels"]).eval().cuda().requires_grad_(False)
    fusion.load_state_dict(state["state_dict"])
    consensus = policy("reproducibility")[1:]
    frozen_risk = policy("risk_adapter")
    xs, ys = [], []
    with torch.no_grad():
        for i, row in enumerate(rows, 1):
            rgb = read(ROOT / row["image_path"], "RGB")
            gt = read(ROOT / row["gt_path"], "L")
            inputs = collect(predictor, fusion, rgb, bank[row["id"]], return_views=True)
            if args.stage == "ensemble":
                candidates, _, x = consensus_proposals(*inputs)
            elif args.stage == "risk":
                candidates, _, x = risk.propose(*inputs, *consensus)
            else:
                candidates, _, x = propose(*inputs, consensus, frozen_risk)
            xs.append(x)
            ys.append([measure(finish(rgb, m), gt)["S"] for m in candidates])
            if i % 50 == 0:
                print(i, "/", len(rows), flush=True)
    data = (rows, np.array(xs), np.array(ys), args.out)
    if args.stage == "ensemble":
        train_gate(*data)
    elif args.stage == "risk":
        risk.calibrate(*data, 42, risk.MODES)
    else:
        fit_variants(*data, 42, MODES)


if __name__ == "__main__":
    main()

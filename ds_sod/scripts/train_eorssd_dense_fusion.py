"""Train a multiscale saliency decoder and a pixelwise fusion gate on EORSSD."""

import argparse
import random
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
from PIL import Image
from torch import nn

from evaluate_eorssd_prompt_repair import VIEWS
from evaluate_eorssd_saliency_rerank import load_json, measure
from evaluate_eorssd_semantic_repair import progress
from evaluate_flip_tta import flipped_prediction, official_inputs, read, verify_view
from holdout_validation import DATASETS, ROOT, save_json
from predict_hybrid import box_to_pixels, load_predictor
from train_backbone_stage import collect_pairs, jitter_mllm_box, structure_loss
from tile_prompt_crops import prompt_tiles


def resize(tensor, size):
    return F.interpolate(tensor, size=size, mode="bilinear", align_corners=False)


def conv_block(in_channels, out_channels):
    return nn.Sequential(nn.Conv2d(in_channels, out_channels, 3, padding=1),
                         nn.GroupNorm(8, out_channels), nn.GELU())


class DenseFusion(nn.Module):
    def __init__(self, channels, width=48):
        super().__init__()
        self.project = nn.ModuleList(nn.Conv2d(ch, width, 1) for ch in channels)
        self.refine = nn.ModuleList(conv_block(width, width) for _ in channels)
        self.dense = nn.Conv2d(width, 1, 1)
        self.gate = nn.Sequential(conv_block(width + 2, 16), nn.Conv2d(16, 1, 1))
        nn.init.zeros_(self.gate[-1].weight)
        nn.init.constant_(self.gate[-1].bias, -4)

    def forward(self, features, prompted, output_size, *, return_gate_logits=False):
        value = None
        for project, refine, feature in zip(reversed(self.project), reversed(self.refine), reversed(features)):
            lateral = project(feature)
            value = refine(lateral if value is None else lateral + resize(value, lateral.shape[-2:]))
        dense_logits = self.dense(value)
        small_prompted = resize(prompted, value.shape[-2:])
        gate_logits = self.gate(torch.cat((value, dense_logits.sigmoid(), small_prompted), dim=1))
        dense = resize(dense_logits, output_size).sigmoid()
        gate_logits = resize(gate_logits, output_size)
        gate = gate_logits.sigmoid()
        fused = torch.lerp(resize(prompted, output_size), dense, gate)
        if return_gate_logits:
            return dense, fused, gate_logits
        return dense, fused


@torch.no_grad()
def frozen_features(predictor, image, record, h=False, v=False, quarter_turn=False):
    transform = (slice(None, None, -1 if v else 1), slice(None, None, -1 if h else 1))
    prompted = flipped_prediction(predictor, image, record, horizontal=h, vertical=v,
                                  quarter_turn=quarter_turn)
    aligned = prompted[transform]
    if quarter_turn:
        aligned = np.rot90(aligned)
    if record.get("none") or not record["prompts"]:
        transformed = image[transform]
        if quarter_turn:
            transformed = np.rot90(transformed)
        predictor.set_image(np.ascontiguousarray(transformed))
    features = predictor._features
    raw = torch.from_numpy(np.ascontiguousarray(aligned)).cuda()[None, None].float() / 255
    return [*features["high_res_feats"], features["image_embed"]], raw, prompted, transform


def saliency_loss(prob, target):
    inter = (prob * target).sum()
    union = (prob + target - prob * target).sum()
    return F.binary_cross_entropy(prob, target) + 1 - (inter + 1) / (union + 1)


def balanced_epoch(rows, epoch, rng, budget):
    per_dataset, remainder = divmod(budget, len(DATASETS))
    sampled = []
    for index, dataset in enumerate(DATASETS):
        count = per_dataset + ((index - epoch) % len(DATASETS) < remainder)
        sampled.extend(rng.sample([r for r in rows if r["dataset"] == dataset], count))
    return sampled


def box_indices(record):
    if record.get("none"):
        return []
    return [i for i, prompt in enumerate(record["prompts"] or []) if prompt["type"] == "box"]


def drop_one_box(record, rng, probability):
    indices = box_indices(record)
    if len(indices) < 2 or rng.random() >= probability:
        return record
    removed = rng.choice(indices)
    return {**record, "prompts": [p for i, p in enumerate(record["prompts"]) if i != removed]}


def jitter_one_box(record, rng, probability):
    indices = box_indices(record)
    if not indices or rng.random() >= probability:
        return record
    prompts = list(record["prompts"])
    index = rng.choice(indices)
    box = box_to_pixels(prompts[index]["box"], 1000, 1000)
    if not np.all(box[2:] > box[:2]):
        return record
    x1, y1, x2, y2 = jitter_mllm_box(box, 1000, 1000, rng).tolist()
    prompts[index] = {**prompts[index], "box": [x1, y1, x2 - x1, y2 - y1]}
    return {**record, "prompts": prompts}


def train(predictor, rows, bank, args, *, initial_checkpoint=None, learning_rate=2e-4, epochs_override=None):
    torch.manual_seed(42)
    rng = random.Random(42)
    row = rows[0]
    features, _, _, _ = frozen_features(predictor, read(ROOT / row["image_path"], "RGB"), bank[row["id"]])
    channels = [feature.shape[1] for feature in features]
    model = DenseFusion(channels).cuda()
    if initial_checkpoint is not None:
        saved = torch.load(initial_checkpoint, map_location="cpu", weights_only=True)
        if saved["channels"] != channels:
            raise ValueError("Initial fusion checkpoint does not match the encoder feature channels")
        model.load_state_dict(saved["state_dict"])
    optimizer = torch.optim.AdamW(model.parameters(), lr=learning_rate)
    checkpoint_epochs = (1,) if args.smoke else (3, 5, 8)
    epoch_comparison = getattr(args, "epoch_comparison", False)
    epochs = epochs_override or (checkpoint_epochs[-1] if epoch_comparison else (1 if args.smoke else 3))
    balanced = getattr(args, "balanced", False)
    prompt_dropout = getattr(args, "prompt_dropout", False)
    box_jitter = getattr(args, "prompt_box_jitter", False)
    jitter_seed = 20261119
    jitter_rng = random.Random(jitter_seed)
    jitter_probability = 1.0 if args.smoke else .5
    jittered = 0
    flip_augmentation = getattr(args, "high_resolution_flip_augmentation", False)
    crop_augmentation = getattr(args, "high_resolution_crop_augmentation", False)
    boundary_supervision = getattr(args, "high_resolution_boundary_supervision", False)
    crop_rng = random.Random(20261115)
    cropped = 0
    augmentation_rng = random.Random(20261114)
    view_counts = {f"h{int(h)}v{int(v)}": 0 for h, v in VIEWS}
    structure_weight = getattr(args, "structure_weight", 0.)
    gate_weight = getattr(args, "boundary_gate_weight", 0.)
    dropout_rng = random.Random(20261112)
    drop_probability = 1.0 if args.smoke else .25
    dropped = 0
    steps_per_epoch = (6 if args.smoke else 980) if balanced else len(rows)
    total = epochs * steps_per_epoch
    print(f"Trainable decoder parameters: {sum(p.numel() for p in model.parameters())}", flush=True)
    started = time.monotonic()
    for epoch in range(epochs):
        epoch_rows = balanced_epoch(rows, epoch, rng, steps_per_epoch) if balanced else rows
        rng.shuffle(epoch_rows)
        if balanced:
            print(f"Epoch {epoch + 1} samples: "
                  f"{ {ds: sum(r['dataset'] == ds for r in epoch_rows) for ds in DATASETS} }", flush=True)
        for index, row in enumerate(epoch_rows, 1):
            image = read(ROOT / row["image_path"], "RGB")
            gt = read(ROOT / row["gt_path"], "L")
            record = bank[row["id"]]
            if crop_augmentation and (args.smoke or crop_rng.random() < .5):
                tiles = list(prompt_tiles(image.shape[:2], record))
                if tiles:
                    if gt.shape != image.shape[:2]:
                        raise ValueError(f"Image and label dimensions differ for {row['id']}")
                    (top, bottom, left, right), record = crop_rng.choice(tiles)
                    image = np.ascontiguousarray(image[top:bottom, left:right])
                    gt = np.ascontiguousarray(gt[top:bottom, left:right])
                    cropped += 1
            if prompt_dropout:
                reduced = drop_one_box(record, dropout_rng, drop_probability)
                dropped += reduced is not record
                record = reduced
            if box_jitter:
                moved = jitter_one_box(record, jitter_rng, jitter_probability)
                jittered += moved is not record
                record = moved
            h, v = augmentation_rng.choice(VIEWS) if flip_augmentation else (False, False)
            features, prompted, _, transform = frozen_features(predictor, image, record, h, v)
            gt = gt[transform]
            view_counts[f"h{int(h)}v{int(v)}"] += 1
            size = features[0].shape[-2:]
            if (getattr(args, "high_resolution_supervision", False) or flip_augmentation
                    or crop_augmentation or boundary_supervision):
                size = tuple(dimension * 2 for dimension in size)
            target = torch.from_numpy((gt > 128).astype(np.float32)).cuda()[None, None]
            target = F.interpolate(target, size=size, mode="nearest")
            output = model(features, prompted, size, return_gate_logits=bool(gate_weight))
            dense, fused = output[:2]
            loss = saliency_loss(fused, target) + .5 * saliency_loss(dense, target)
            if gate_weight:
                with torch.no_grad():
                    dense_error = (dense - target).abs()
                    prompt_error = (resize(prompted, size) - target).abs()
                    preference = prompt_error - dense_error
                    outer = F.max_pool2d(target, 5, stride=1, padding=2)
                    inner = -F.max_pool2d(-target, 5, stride=1, padding=2)
                    importance = preference.abs() * (outer - inner)
                    better_dense = (preference > 0).to(target.dtype)
                error = F.binary_cross_entropy_with_logits(output[2], better_dense, reduction="none")
                loss = loss + gate_weight * (error * importance).sum() / importance.sum().clamp_min(1)
            if boundary_supervision:
                outer = F.max_pool2d(target, 5, stride=1, padding=2)
                inner = -F.max_pool2d(-target, 5, stride=1, padding=2)
                boundary = outer - inner
                error = F.binary_cross_entropy(fused, target, reduction="none")
                loss = loss + .25 * (error * boundary).sum() / boundary.sum().clamp_min(1)
            if structure_weight:
                loss = loss + structure_weight * structure_loss(fused, target)
            if not torch.isfinite(loss):
                raise RuntimeError(f"Nonfinite loss for {row['id']}")
            optimizer.zero_grad(set_to_none=True)
            loss.backward()
            optimizer.step()
            step = epoch * steps_per_epoch + index
            if step == 1 or step % 25 == 0 or step == total:
                progress(args.out, f"Dense decoder epoch {epoch + 1}/{epochs} loss {loss.item():.4f}",
                         step, total, started)
        if epoch_comparison and epoch + 1 in checkpoint_epochs:
            checkpoint_dir = args.out / f"epoch_{epoch + 1}"
            checkpoint_dir.mkdir(exist_ok=True)
            torch.save({"channels": channels, "state_dict": model.state_dict()}, checkpoint_dir / "dense_fusion.pt")
    if crop_augmentation:
        save_json(args.out / "training.json", {
            "updates": total, "epochs": epochs, "seed": 42, "crop_seed": 20261115,
            "crop_probability": 1.0 if args.smoke else .5, "cropped_updates": cropped,
            "full_image_updates": total - cropped, "crop_fraction": "2/3",
            "supervision_size": list(size), "training_images": len(rows),
        })
        if cropped == 0:
            raise RuntimeError("No eligible prompt crop was used during crop augmentation")
    if boundary_supervision:
        save_json(args.out / "training.json", {
            "updates": total, "epochs": epochs, "seed": 42,
            "boundary_window": 5, "boundary_loss_weight": .25,
            "supervision_size": list(size), "comparison_run": "fusion_high_resolution_supervision_v1",
        })
    if flip_augmentation:
        save_json(args.out / "training.json", {
            "updates": total, "epochs": epochs, "seed": 42, "augmentation_seed": 20261114,
            "view_counts": view_counts, "supervision_size": list(size),
            "comparison_run": "fusion_high_resolution_supervision_v1",
        })
    if prompt_dropout:
        save_json(args.out / "training.json", {"updates": total, "dropped_one_box": dropped,
                                              "drop_probability": drop_probability})
        print(f"Removed one box on {dropped}/{total} updates", flush=True)
    if box_jitter:
        if not jittered:
            raise RuntimeError("No valid prompt box was jittered during training")
        save_json(args.out / "training.json", {"jittered_updates": jittered, "jitter_seed": jitter_seed,
                                              "jitter_probability": jitter_probability})
        print(f"Jittered one box on {jittered}/{total} updates", flush=True)
    if not epoch_comparison:
        torch.save({"channels": channels, "state_dict": model.state_dict()}, args.out / "dense_fusion.pt")
    return model.eval()


@torch.inference_mode()
def evaluate(predictor, model, rows, bank, baseline, out, previous_fusion=None, previous_model=None):
    scores = {ds: {} for ds in DATASETS}
    started = time.monotonic()
    for index, row in enumerate(rows, 1):
        key, ds = row["id"], row["dataset"]
        image = read(ROOT / row["image_path"], "RGB")
        gt = read(ROOT / row["gt_path"], "L")
        sums = {arm: np.zeros(image.shape[:2], dtype=np.uint16) for arm in ("prompted", "dense", "fused")}
        if previous_model is not None:
            sums["previous"] = np.zeros(image.shape[:2], dtype=np.uint16)
        for h, v in VIEWS:
            features, raw, original, transform = frozen_features(predictor, image, bank[key], h, v)
            dense, fused = model(features, raw, image.shape[:2])
            sums["prompted"] += original
            sums["dense"] += (dense[0, 0].cpu().numpy()[transform] * 255).astype(np.uint8)
            sums["fused"] += (fused[0, 0].cpu().numpy()[transform] * 255).astype(np.uint8)
            if previous_model is not None:
                _, previous = previous_model(features, raw, image.shape[:2])
                sums["previous"] += (previous[0, 0].cpu().numpy()[transform] * 255).astype(np.uint8)
        maps = {arm: (value // len(VIEWS)).astype(np.uint8) for arm, value in sums.items()}
        verify_view(maps["prompted"], gt, baseline[ds][key], key, "Four-view dense fusion baseline")
        scores[ds][key] = {arm: measure(prediction, gt) for arm, prediction in maps.items()}
        if previous_model is not None:
            verify_view(maps["previous"], gt, previous_fusion[ds][key]["fused"], key, "Existing fusion")
            background = gt <= 128
            rates = {}
            for arm in ("previous", "fused"):
                mask = maps[arm]
                if mask.shape != gt.shape:
                    mask = np.array(Image.fromarray(mask).resize((gt.shape[1], gt.shape[0])))
                rates[arm] = float(np.count_nonzero((mask > 127) & background) / max(1, background.sum()))
            scores[ds][key].update(box_count=len(box_indices(bank[key])), false_positive_rate=rates)
        if index == 1 or index % 20 == 0 or index == len(rows):
            progress(out, "Holdout dense fusion", index, len(rows), started)
    save_json(out / "rows.json", scores)
    rng = np.random.default_rng(20261112)
    summary = {"images": len(rows), "scores": {}, "paired_fused_S": {}}
    bootstraps = []
    for ds, data in scores.items():
        records = list(data.values())
        summary["scores"][ds] = {arm: {m: float(np.mean([r[arm][m] for r in records])) for m in ("S", "MAE")}
                                 for arm in ("prompted", "dense", "fused")}
        delta = np.array([r["fused"]["S"] - r["prompted"]["S"] for r in records])
        bootstrap = delta[rng.integers(len(delta), size=(10000, len(delta)))].mean(axis=1)
        bootstraps.append(bootstrap)
        summary["paired_fused_S"][ds] = {"delta": float(delta.mean()),
                                        "ci95": np.percentile(bootstrap, [2.5, 97.5]).tolist()}
    summary["paired_fused_S"]["macro"] = {
        "delta": float(np.mean([v["delta"] for v in summary["paired_fused_S"].values()])),
        "ci95": np.percentile(np.mean(bootstraps, axis=0), [2.5, 97.5]).tolist(),
    }
    summary["macro"] = {arm: {metric: float(np.mean([d[arm][metric] for d in summary["scores"].values()]))
                              for metric in ("S", "MAE")} for arm in ("prompted", "dense", "fused")}
    if previous_fusion is not None:
        paired, bootstrap = {}, []
        summary["previous_fusion"] = {}
        for ds, data in scores.items():
            comparison = previous_fusion[ds]
            summary["previous_fusion"][ds] = {
                metric: float(np.mean([comparison[key]["fused"][metric] for key in data]))
                for metric in ("S", "MAE")
            }
            delta = np.array([r["fused"]["S"] - comparison[key]["fused"]["S"] for key, r in data.items()])
            draws = delta[rng.integers(len(delta), size=(10000, len(delta)))].mean(axis=1)
            bootstrap.append(draws)
            paired[ds] = {"delta": float(delta.mean()), "ci95": np.percentile(draws, [2.5, 97.5]).tolist()}
        paired["macro"] = {"delta": float(np.mean([v["delta"] for v in paired.values()])),
                           "ci95": np.percentile(np.mean(bootstrap, axis=0), [2.5, 97.5]).tolist()}
        summary["paired_vs_previous_fusion_S"] = paired
    if previous_model is not None:
        summary["eorssd_by_box_count"] = {}
        for label, lower, upper in (("no_box", 0, 0), ("one_box", 1, 1), ("multiple_boxes", 2, float("inf"))):
            group = [r for r in scores["EORSSD"].values() if lower <= r["box_count"] <= upper]
            if group:
                delta = np.array([r["fused"]["S"] - r["previous"]["S"] for r in group])
                draws = delta[rng.integers(len(delta), size=(10000, len(delta)))].mean(axis=1)
                summary["eorssd_by_box_count"][label] = {
                    "images": len(group), "delta_S": float(delta.mean()),
                    "ci95": np.percentile(draws, [2.5, 97.5]).tolist(),
                    "false_positive_rate": {arm: float(np.mean([r["false_positive_rate"][arm] for r in group]))
                                            for arm in ("previous", "fused")},
                }
    save_json(out / "summary.json", summary)
    print(summary, flush=True)


def protocol(args):
    if args.official:
        baseline = args.runs / "official_mixed_continuation_v1"
        training = [{"id": f"EORSSD/{image.name}", "image_path": image, "gt_path": gt}
                    for image, gt in collect_pairs("EORSSD")]
        dev, dev_bank, _, _, _ = official_inputs(args.runs / "official_base_full_v1", 42)
        if len(training) != 1400 or len(dev) != 2999:
            raise ValueError("Unexpected official dataset coverage")
        return training, dev, dev_bank, baseline
    reference = args.runs / "deep_confirm_v1"
    baseline = args.runs / "mixed_continuation_holdout_v1"
    rows = load_json(reference / "manifest.json")["records"]
    balanced = getattr(args, "balanced", False)
    orsi_specialist = getattr(args, "orsi_specialist", False)
    train_dataset = "ORSI4199" if orsi_specialist else "EORSSD"
    training = [r for r in rows if r["split"] == "train" and (balanced or r["dataset"] == train_dataset)]
    dev = [r for r in rows if r["split"] == "dev"]
    expected_training = 2800 if balanced else (1400 if orsi_specialist else 980)
    if len(training) != expected_training or len(dev) != 400 or any(
        r["official_split"] != "train" for r in training + dev
    ):
        raise ValueError("Unexpected frozen split coverage")
    return training, dev, load_json(reference / "dev_prompts.json")["images"], baseline


def evaluate_checkpoints(predictor, model, dev, dev_bank, expected, previous_fusion, args):
    checkpoints = (1,) if args.smoke else (3, 5, 8)
    reports = {}
    epoch_three_rows = previous_fusion
    for epoch in checkpoints:
        directory = args.out / f"epoch_{epoch}"
        state = torch.load(directory / "dense_fusion.pt", map_location="cuda", weights_only=True)
        model.load_state_dict(state["state_dict"])
        save_json(args.out / "active_epoch.json", epoch)
        evaluate(predictor, model, dev, dev_bank, expected, directory, epoch_three_rows)
        if epoch == 3:
            epoch_three_rows = load_json(directory / "rows.json")
        reports[str(epoch)] = load_json(directory / "summary.json")
    save_json(args.out / "summary.json", {"images_per_checkpoint": len(dev), "epochs": reports})


def compare_structure_loss(predictor, training, bank, dev, dev_bank, expected, historical, args):
    reports = {}
    comparison = historical
    for arm, weight in (("control", 0.), ("structure", .25)):
        directory = args.out / arm
        directory.mkdir(exist_ok=True)
        (args.out / "active_stage.txt").write_text(f"train_{arm}", encoding="utf-8")
        arm_args = argparse.Namespace(out=directory, smoke=args.smoke, structure_weight=weight)
        print(f"Training {arm} with structure loss weight {weight}", flush=True)
        model = train(predictor, list(training), bank, arm_args)
        (args.out / "active_stage.txt").write_text(f"eval_{arm}", encoding="utf-8")
        evaluate(predictor, model, dev, dev_bank, expected, directory, comparison)
        if arm == "control":
            comparison = load_json(directory / "rows.json")
        reports[arm] = load_json(directory / "summary.json")
    save_json(args.out / "summary.json", {"images_per_arm": len(dev), "arms": reports})


def main(args):
    training, dev, dev_bank, baseline = protocol(args)
    if {r["id"] for r in training} & {r["id"] for r in dev}:
        raise ValueError("Training overlaps evaluation")
    compare_previous = (args.balanced or args.prompt_dropout or args.epoch_comparison
                        or args.structure_comparison or args.high_resolution_supervision
                        or args.high_resolution_flip_augmentation or args.high_resolution_crop_augmentation
                        or args.high_resolution_boundary_supervision or args.orsi_specialist)
    if compare_previous and (
        {r["group"] for r in training} & {r["group"] for r in dev}
    ):
        raise ValueError("Training groups overlap evaluation")
    bank = load_json(ROOT / "ds_sod/banks/sam2_prompts_train.json")["images"]
    if any(row["id"] not in bank for row in training):
        raise ValueError("Missing training prompt records")
    expected = load_json(baseline / "metrics.json")
    if any(set(expected[ds]) != {r["id"] for r in dev if r["dataset"] == ds} for ds in DATASETS):
        raise ValueError("Mismatched baseline coverage")
    previous_fusion = None
    previous_dir = args.runs / "eorssd_dense_fusion_v1"
    if args.high_resolution_flip_augmentation or args.high_resolution_boundary_supervision:
        previous_dir = args.runs / "fusion_high_resolution_supervision_v1"
    if compare_previous:
        previous_fusion = load_json(previous_dir / "rows.json")
        if any(set(previous_fusion[ds]) != set(expected[ds]) for ds in DATASETS):
            raise ValueError("Previous fusion covers different evaluation images")
    if args.smoke:
        if args.prompt_dropout:
            training = [row for row in training if len(box_indices(bank[row["id"]])) >= 2][:4]
        elif not args.balanced:
            training = training[:4]
        dev = [next(r for r in dev if r["dataset"] == ds) for ds in DATASETS]
    adapter = Path((baseline / "scratch_path.txt").read_text(encoding="utf-8").strip()) / "averaged.pt"
    predictor = load_predictor("base_plus", adapter)
    predictor.model.requires_grad_(False)
    args.out.mkdir(parents=True, exist_ok=True)
    if args.structure_comparison:
        compare_structure_loss(predictor, training, bank, dev, dev_bank, expected, previous_fusion, args)
        return
    model = train(predictor, training, bank, args)
    if args.high_resolution_crop_augmentation:
        return  # The runner evaluates this checkpoint in the complete tile pipeline.
    if args.epoch_comparison:
        evaluate_checkpoints(predictor, model, dev, dev_bank, expected, previous_fusion, args)
        return
    previous_model = None
    if args.prompt_dropout:
        checkpoint = torch.load(previous_dir / "dense_fusion.pt", map_location="cuda", weights_only=True)
        previous_model = DenseFusion(checkpoint["channels"]).cuda().eval()
        previous_model.load_state_dict(checkpoint["state_dict"])
    evaluate(predictor, model, dev, dev_bank, expected, args.out, previous_fusion, previous_model)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--runs", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--smoke", action="store_true")
    protocol_mode = parser.add_mutually_exclusive_group()
    protocol_mode.add_argument("--official", action="store_true")
    protocol_mode.add_argument("--balanced", action="store_true")
    protocol_mode.add_argument("--prompt-dropout", action="store_true")
    protocol_mode.add_argument("--epoch-comparison", action="store_true")
    protocol_mode.add_argument("--structure-comparison", action="store_true")
    protocol_mode.add_argument("--high-resolution-supervision", action="store_true")
    protocol_mode.add_argument("--high-resolution-flip-augmentation", action="store_true")
    protocol_mode.add_argument("--high-resolution-crop-augmentation", action="store_true")
    protocol_mode.add_argument("--high-resolution-boundary-supervision", action="store_true")
    protocol_mode.add_argument("--orsi-specialist", action="store_true")
    main(parser.parse_args())

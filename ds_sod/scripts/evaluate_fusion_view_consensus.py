"""Evaluate fixed refinements of the four-view dense fusion baseline."""

import argparse
import time
from pathlib import Path

import numpy as np
import torch
from PIL import Image, ImageFilter
from evaluate_flip_tta import flipped_prediction
from predict_hybrid import box_to_pixels
from tile_prompt_crops import prompt_tiles

from train_eorssd_dense_fusion import (
    DATASETS, ROOT, VIEWS, DenseFusion, frozen_features, load_json, load_predictor,
    measure, progress, protocol, read, save_json, verify_view,
)


def align_prompt_boxes(predictor, image, record, expand_only=False):
    """Adjust each box toward a mask envelope shared by all four views."""
    prompts = [] if record.get("none") else record["prompts"] or []
    if not any(prompt["type"] == "box" for prompt in prompts):
        return record, 0
    height, width = image.shape[:2]
    limits = np.array([width, height, width, height])

    def area(box):
        return np.prod(np.maximum(0, box[2:] - box[:2]))

    def iou(first, second):
        shared = area(np.r_[np.maximum(first[:2], second[:2]), np.minimum(first[2:], second[2:])])
        return shared / max(1, area(first) + area(second) - shared)

    views = [flipped_prediction(predictor, image, record, h, v, all_candidates=True) for h, v in VIEWS]
    adjusted = list(prompts)
    changed = 0
    for index, prompt in enumerate(prompts):
        if prompt["type"] != "box":
            continue
        original = box_to_pixels(prompt["box"], height, width)
        if area(original) > .25 * height * width:
            continue
        bounds = []
        for view in views:
            scores, masks = view[index]
            ys, xs = np.nonzero(masks[int(np.argmax(scores))] >= .5)
            if len(xs) < 16:
                break
            bounds.append(np.array([xs.min(), ys.min(), xs.max() + 1, ys.max() + 1]))
        if len(bounds) != len(VIEWS):
            continue
        envelope = np.median(bounds, axis=0)
        if min(iou(box, envelope) for box in bounds) < .75 or iou(original, envelope) < .40:
            continue
        pad = .05 * (envelope[2:] - envelope[:2])
        target = np.clip(envelope + np.r_[-pad, pad], 0, limits)
        shifted = (original + target) / 2
        if expand_only:
            # Every view must place the mask near or beyond the same input edge.
            margin = .02 * (original[2:] - original[:2])
            bounds = np.asarray(bounds)
            touched = np.r_[np.all(bounds[:, :2] <= original[:2] + margin, axis=0),
                            np.all(bounds[:, 2:] >= original[2:] - margin, axis=0)]
            extension = .10 * (original[2:] - original[:2])
            extended = np.r_[np.clip(shifted[:2], original[:2] - extension, original[:2]),
                             np.clip(shifted[2:], original[2:], original[2:] + extension)]
            shifted = np.where(touched, extended, original)
        if np.max(np.abs(shifted - original)) < 1:
            continue
        normalized = 1000 * np.r_[shifted[:2], shifted[2:] - shifted[:2]] / limits
        adjusted[index] = {**prompt, "box": normalized.tolist()}
        changed += 1
    return ({**record, "prompts": adjusted}, changed) if changed else (record, 0)


def refine_edges(image, prediction, radius=1, spatial_sigma=1.0, color_sigma=25.0, strength=1.0):
    """Smooth uncertain pixels using nearby pixels with similar RGB values."""
    image = image.astype(np.float32)
    probability = prediction.astype(np.float32) / 255
    height, width = probability.shape
    padded_image = np.pad(image, ((radius, radius), (radius, radius), (0, 0)), mode="edge")
    padded_probability = np.pad(probability, radius, mode="edge")
    weighted_sum = probability.copy()
    weights = np.ones_like(probability)
    for dy in range(-radius, radius + 1):
        for dx in range(-radius, radius + 1):
            if dy == dx == 0:
                continue
            region = (slice(radius + dy, radius + dy + height), slice(radius + dx, radius + dx + width))
            rgb_delta = padded_image[region] - image
            distance = (dx ** 2 + dy ** 2) / (2 * spatial_sigma ** 2)
            weight = np.exp(-np.sum(rgb_delta ** 2, axis=2) / (2 * color_sigma ** 2) - distance)
            weighted_sum += weight * padded_probability[region]
            weights += weight
    blend = 2 * probability * (1 - probability)
    if strength != 1.0:
        blend *= strength
    refined = probability + blend * (weighted_sum / weights - probability)
    return np.rint(refined * 255).clip(0, 255).astype(np.uint8)


def fill_small_holes(prediction):
    """Raise small, enclosed low-confidence regions toward foreground."""
    from scipy import ndimage

    foreground = prediction >= 128
    connectivity = np.ones((3, 3), dtype=bool)
    holes = ndimage.binary_fill_holes(foreground, structure=connectivity) & ~foreground
    labels, count = ndimage.label(holes, structure=connectivity)
    if not count:
        return prediction
    sizes = np.bincount(labels[holes], minlength=count + 1)
    sums = np.bincount(labels[holes], weights=prediction[holes], minlength=count + 1)
    eligible = (sizes <= max(1, prediction.size // 2000)) & (sums >= 51 * sizes)
    eligible[0] = False
    return np.where(eligible[labels], 153, prediction).astype(np.uint8)


def suppress_small_islands(prediction):
    from scipy import ndimage

    foreground = prediction >= 128
    labels, count = ndimage.label(foreground, structure=np.ones((3, 3), dtype=bool))
    if count < 2 or prediction.max() < 230:
        return prediction
    regions = labels[foreground]
    sizes = np.bincount(regions, minlength=count + 1)
    peaks = np.zeros(count + 1, dtype=np.uint8)
    np.maximum.at(peaks, regions, prediction[foreground])
    eligible = (sizes <= max(1, prediction.size // 2000)) & (peaks < 192)
    eligible[0] = False
    return np.where(eligible[labels], prediction // 2, prediction)


def blend_tiles(predictor, model, image, record, full, foreground_only=False,
                near_foreground=False, background_only=False, larger_context=False, max_weight=0.25,
                require_background_agreement=False, full_view_background=None, tile_tta=False,
                center_tile=False, second_model=None, background_threshold=0.20,
                recover_both_boundaries=False):
    """Blend overlapping crops that contain a prompt back into the full image."""
    prompts = [] if record.get("none") else record["prompts"] or []
    height, width = full.shape
    if not prompts or min(height, width) < 16:
        return full
    total = np.zeros(full.shape, dtype=np.float32)
    weights = np.zeros_like(total)
    if require_background_agreement:
        background_votes = np.zeros(full.shape, dtype=np.uint8)
    for (top, bottom, left, right), crop_record in prompt_tiles(full.shape, record, larger_context, center_tile):
        tile_h, tile_w = bottom - top, right - left
        region = np.s_[top:bottom, left:right]
        crop = np.ascontiguousarray(image[region])
        tile_prediction = np.zeros(crop.shape[:2], dtype=np.float32)
        tile_views = VIEWS if tile_tta else ((False, False),)
        for h_flip, v_flip in tile_views:
            features, raw, _, transform = frozen_features(
                predictor, crop, crop_record, h_flip, v_flip
            )
            _, fused = model(features, raw, crop.shape[:2])
            if second_model is not None:
                _, second = second_model(features, raw, crop.shape[:2])
                fused = (fused + second) * 0.5
            tile_prediction += fused[0, 0].cpu().numpy()[transform] * 255
        tile_prediction /= len(tile_views)
        wy = np.ones(tile_h, dtype=np.float32)
        wx = np.ones(tile_w, dtype=np.float32)
        for axis, start, end, size in ((wy, top, bottom, height), (wx, left, right, width)):
            count = max(1, len(axis) // 4)
            ramp = np.linspace(0, 1, count, dtype=np.float32)
            if start:
                axis[:count] = ramp
            if end < size:
                axis[-count:] = ramp[::-1]
        weight = wy[:, None] * wx[None, :]
        total[region] += weight * tile_prediction
        weights[region] += weight
        if require_background_agreement:
            background_votes[region] += (weight >= 0.25) & (tile_prediction <= 51)
    tile_mean = np.divide(total, weights, out=full.astype(np.float32), where=weights > 0)
    blend = max_weight * weights.clip(0, 1)
    if recover_both_boundaries:
        foreground = Image.fromarray((full >= 204).astype(np.uint8))
        background = Image.fromarray((full <= 51).astype(np.uint8))
        near_fg = np.asarray(foreground.filter(ImageFilter.MaxFilter(5))) > 0
        near_bg = np.asarray(background.filter(ImageFilter.MaxFilter(5))) > 0
        supported = (near_fg & (tile_mean >= 204)) | (near_bg & (tile_mean <= 255 * background_threshold))
        blend *= (full >= 64) & (full <= 191) & supported
    else:
        if foreground_only:
            blend *= (full >= 64) & (full <= 191) & (tile_mean >= 204)
        if near_foreground:
            core = Image.fromarray((full >= 204).astype(np.uint8))
            nearby = np.asarray(core.filter(ImageFilter.MaxFilter(5))) > 0
            blend *= nearby
        if background_only:
            core = Image.fromarray((full <= 51).astype(np.uint8))
            nearby = np.asarray(core.filter(ImageFilter.MaxFilter(5))) > 0
            blend *= nearby & (full >= 64) & (full <= 191) & (tile_mean <= 255 * background_threshold)
    if require_background_agreement:
        blend *= background_votes >= 2
    if full_view_background is not None:
        blend *= full_view_background
    return np.rint(full + blend * (tile_mean - full)).clip(0, 255).astype(np.uint8)


def summarize(scores, candidate, extra_metrics=(), control="mean"):
    arms = (control, candidate)
    metrics = ("S", "MAE", "background_fpr", *extra_metrics)
    means, paired, draws = {}, {}, []
    rng = np.random.default_rng(20261112)
    for ds, data in scores.items():
        records = list(data.values())
        means[ds] = {arm: {} for arm in arms}
        for arm in arms:
            for metric in metrics:
                values = [r[arm][metric] for r in records if r[arm].get(metric) is not None]
                means[ds][arm][metric] = float(np.mean(values)) if values else None
        delta = np.array([r[candidate]["S"] - r[control]["S"] for r in records])
        samples = delta[rng.integers(len(delta), size=(10000, len(delta)))].mean(axis=1)
        draws.append(samples)
        paired[ds] = {"delta": float(delta.mean()), "ci95": np.percentile(samples, [2.5, 97.5]).tolist()}
    macro = {arm: {} for arm in arms}
    for arm in arms:
        for metric in metrics:
            values = [d[arm][metric] for d in means.values() if d[arm][metric] is not None]
            macro[arm][metric] = float(np.mean(values)) if values else None
    paired["macro"] = {
        "delta": macro[candidate]["S"] - macro[control]["S"],
        "ci95": np.percentile(np.mean(draws, axis=0), [2.5, 97.5]).tolist(),
    }
    return {"images": sum(map(len, scores.values())), "scores": means, "macro": macro, "paired_S": paired}


@torch.inference_mode()
def evaluate(args):
    orsi_backbone = args.orsi_backbone_adapter is not None
    eorssd_backbone = args.eorssd_backbone_adapter is not None
    if args.eorssd_adapt_tiles and (not eorssd_backbone or args.orsi_backbone_fraction != .75):
        raise ValueError("Adapted tiles require the EORSSD 75% backbone update")
    if eorssd_backbone and (orsi_backbone or args.dataset != "EORSSD"
                            or not args.tile_background_suppression or not args.high_resolution_tiles
                            or not args.wide_tile_edges or args.tile_sharpen_power != 1.4
                            or args.orsi_backbone_fraction not in (.5, .75, 1.0)):
        raise ValueError("EORSSD backbone comparison requires a supported update fraction and sharpen 1.40 tile recipe")
    if args.orsi_box_alignment and (not orsi_backbone or args.orsi_backbone_fraction != .5):
        raise ValueError("Box alignment requires the matched 50% backbone update")
    orsi_comparison = args.orsi_specialist_wide or orsi_backbone
    training, dev, bank, baseline = protocol(args)
    if orsi_comparison:
        manifest = load_json(args.runs / "deep_confirm_v1" / "manifest.json")["records"]
        training = [r for r in manifest if r["dataset"] == "ORSI4199" and r["split"] == "train"]
        if len(training) != 1400 or any(r["official_split"] != "train" for r in training):
            raise ValueError("Unexpected ORSI-4199 specialist training coverage")
    if {r["id"] for r in training} & {r["id"] for r in dev}:
        raise ValueError("Training overlaps evaluation")
    source = args.runs / ("official_dense_fusion_v1" if args.official else "eorssd_dense_fusion_v1")
    expected = load_json(source / "rows.json")
    if any(set(expected[ds]) != {r["id"] for r in dev if r["dataset"] == ds} for ds in DATASETS):
        raise ValueError("Saved fusion covers different evaluation images")
    rotate_views = args.orsi_eight_views or args.orsi_guarded_rotation
    repair_components = args.fill_holes or args.suppress_islands
    foreground_tiles = args.tile_foreground_recovery or args.tile_boundary_recovery
    use_tiles = args.overlapping_tiles or foreground_tiles or args.tile_background_suppression
    compare_wide = args.strict_color_edges or args.larger_edge_neighborhood or use_tiles or orsi_comparison
    compare_fixed = (repair_components or args.log_odds_fusion or args.decoder_ensemble
                     or args.mild_sharpening or args.wide_edge_refinement or compare_wide)
    sharpen_confidence = args.confidence_sharpening or args.adaptive_sharpening or compare_fixed
    compare_edges = args.combined or rotate_views or sharpen_confidence
    if compare_edges:
        edge_source = "official_fusion_edge_refinement_v1" if args.official else "fusion_edge_refinement_v1"
        expected_edge = load_json(args.runs / edge_source / "rows.json")
        if any(set(expected_edge[ds]) != set(expected[ds]) for ds in DATASETS):
            raise ValueError("Saved edge refinement covers different evaluation images")
    if args.adaptive_sharpening or compare_fixed:
        fixed_source = ("official_fusion_confidence_sharpening_v1" if args.official
                        else "fusion_confidence_sharpening_v1")
        expected_fixed = load_json(args.runs / fixed_source / "rows.json")
        if any(set(expected_fixed[ds]) != set(expected[ds]) for ds in DATASETS):
            raise ValueError("Saved fixed sharpening covers different evaluation images")
    if compare_wide:
        wide_source = ("official_fusion_wide_edge_refinement_v1" if args.official
                       else "fusion_wide_edge_refinement_v1")
        expected_wide = load_json(args.runs / wide_source / "rows.json")
        if any(set(expected_wide[ds]) != set(expected[ds]) for ds in DATASETS):
            raise ValueError("Saved wide refinement covers different evaluation images")
    datasets = ("ORSI4199",) if rotate_views or orsi_comparison else DATASETS
    if args.dataset:
        if args.dataset not in datasets:
            raise ValueError(f"Dataset {args.dataset} is incompatible with the selected mode")
        datasets = (args.dataset,)
    dev = [r for r in dev if r["dataset"] in datasets]
    compare_standard_tiles = (args.larger_tile_context or args.stronger_tile_background
                              or args.weaker_tile_background or args.tile_background_agreement
                              or args.tile_full_view_confirmation or args.tile_tta or args.center_tile
                              or args.high_resolution_decoder or args.high_resolution_tiles
                              or args.tile_decoder_ensemble)
    if compare_standard_tiles:
        if datasets != ("EORSSD",) or not args.tile_background_suppression:
            raise ValueError("This mode compares against EORSSD background suppression")
        standard_run = "official_eorssd_tile_background_v1" if args.official else "eorssd_tile_background_v1"
        prior_tiles = load_json(args.runs / standard_run / "rows.json")["EORSSD"]
        if set(prior_tiles) != {row["id"] for row in dev}:
            raise ValueError("Saved tile background suppression covers different images")
    if args.wide_tile_edges and not args.high_resolution_tiles:
        raise ValueError("Wider tile edges require the high-resolution tile decoder")
    if args.tile_edge_radius == 4 and not args.wide_tile_edges:
        raise ValueError("9×9 tile refinement requires wider tile edges")
    broader_weights = args.tile_spatial_sigma != 1.5
    stronger_refinement = args.tile_refinement_strength != 1.0
    wider_color = args.tile_color_sigma != 25.0
    stronger_sharpening = args.tile_sharpen_power != 1.25
    changed_background = args.tile_background_threshold != 0.20
    if args.tile_checkpoint is not None and not args.crop_trained_tiles:
        raise ValueError("A tile checkpoint override is only supported for crop-trained tiles")
    if (args.flip_augmented_tiles or args.crop_trained_tiles or args.crop_full_ensemble) and (
        not args.high_resolution_tiles or not args.tile_background_suppression
        or not args.wide_tile_edges or args.tile_edge_radius != 3
        or args.tile_spatial_sigma != 2.0 or args.tile_refinement_strength != 1.5
        or args.tile_color_sigma != 25.0 or args.tile_sharpen_power != 1.40
        or changed_background or args.sharpen_before_refinement
    ):
        raise ValueError("Augmented tiles require the unchanged sharpening 1.40 reference recipe")
    if changed_background and (not args.high_resolution_tiles or not args.tile_background_suppression
                               or not args.wide_tile_edges or args.tile_sharpen_power != 1.40
                               or args.sharpen_before_refinement):
        raise ValueError("The background threshold comparison requires the 7×7 high-resolution tile recipe")
    if args.sharpen_before_refinement and (not args.high_resolution_tiles
                                           or args.tile_sharpen_power != 1.40):
        raise ValueError("Sharpening before refinement requires high-resolution tiles at power 1.40")
    if stronger_sharpening and (not args.wide_tile_edges or args.tile_refinement_strength != 1.5
                               or wider_color):
        raise ValueError("Stronger tile sharpening requires the 1.5× refinement at color sigma 25")
    if wider_color and (not args.wide_tile_edges or args.tile_refinement_strength != 1.5):
        raise ValueError("Wider color weights require 1.5× tile refinement")
    if stronger_refinement and (not args.wide_tile_edges or args.tile_spatial_sigma != 2.0):
        raise ValueError("Stronger tile refinement requires the 7×7 sigma 2.0 configuration")
    if broader_weights and (not args.wide_tile_edges or args.tile_edge_radius != 3):
        raise ValueError("Broader spatial weights require 7×7 tile refinement")
    if args.smoke:
        dev = [next(r for r in dev if r["dataset"] == ds) for ds in datasets]
    adapter = Path((baseline / "scratch_path.txt").read_text(encoding="utf-8").strip()) / "averaged.pt"
    predictor = load_predictor("base_plus", adapter)
    state = torch.load(source / "dense_fusion.pt", map_location="cpu", weights_only=True)
    model = DenseFusion(state["channels"]).cuda().eval()
    model.load_state_dict(state["state_dict"])
    if orsi_backbone or eorssd_backbone:
        # The stage checkpoint stores only updated tensors. Restore its training base
        # even when the control uses the official adapter.
        training_base = args.runs / "mixed_continuation_holdout_v1" / "scratch_path.txt"
        stage_base = Path(training_base.read_text(encoding="utf-8").strip()) / "averaged.pt"
        backbone_predictor = load_predictor("base_plus", args.orsi_backbone_base or stage_base)
        update = torch.load(args.orsi_backbone_adapter or args.eorssd_backbone_adapter,
                            map_location="cpu", weights_only=True)
        if update["format"] != "ds_sod_stage4_v1":
            raise ValueError("Expected a SAM2 stage adapter")
        updated_tensors = update["state_dict"]
        if args.orsi_backbone_encoder_only:
            updated_tensors = {name: tensor for name, tensor in updated_tensors.items()
                               if name.startswith("image_encoder.")}
            if not updated_tensors:
                raise ValueError("Stage checkpoint has no image encoder tensors")
        elif args.orsi_backbone_decoder_only:
            updated_tensors = {name: tensor for name, tensor in updated_tensors.items()
                               if name.startswith("sam_mask_decoder.")}
            if not updated_tensors:
                raise ValueError("Stage checkpoint has no mask decoder tensors")
        if args.orsi_backbone_fraction != 1.0 or args.orsi_mask_decoder_fraction is not None:
            base_tensors = backbone_predictor.model.state_dict()
            for name, tensor in updated_tensors.items():
                fraction = args.orsi_backbone_fraction
                if args.orsi_mask_decoder_fraction is not None and name.startswith("sam_mask_decoder."):
                    fraction = args.orsi_mask_decoder_fraction
                base_tensor = base_tensors[name]
                updated_tensors[name] = base_tensor.lerp(tensor.to(base_tensor), fraction)
        incompatible = backbone_predictor.model.load_state_dict(updated_tensors, strict=False)
        if incompatible.unexpected_keys:
            raise ValueError(f"Unexpected adapter tensors: {incompatible.unexpected_keys}")
    if args.orsi_specialist_wide:
        specialist_path = args.runs / "fusion_orsi_specialist_v1" / "dense_fusion.pt"
        specialist_state = torch.load(specialist_path, map_location="cpu", weights_only=True)
        specialist = DenseFusion(specialist_state["channels"]).cuda().eval()
        specialist.load_state_dict(specialist_state["state_dict"])
    if args.high_resolution_decoder or args.high_resolution_tiles or args.tile_decoder_ensemble:
        if args.official and args.high_resolution_decoder:
            raise ValueError("Use the high-resolution decoder on the holdout split")
        high_run = ("fusion_high_resolution_flip_augmentation_v1" if args.flip_augmented_tiles
                    else "fusion_high_resolution_supervision_v1")
        if args.crop_trained_tiles:
            high_run = "fusion_high_resolution_crop_augmentation_v1"
        checkpoint = args.runs / high_run / "dense_fusion.pt"
        if args.tile_checkpoint is not None:
            checkpoint = args.tile_checkpoint
        high_state = torch.load(checkpoint, map_location="cpu", weights_only=True)
        high_model = DenseFusion(high_state["channels"]).cuda().eval()
        high_model.load_state_dict(high_state["state_dict"])
    if args.decoder_ensemble:
        if args.official:
            raise ValueError("The structure-loss decoder was trained for the holdout experiment")
        alternate_path = args.runs / "dense_fusion_structure_loss_v1/structure/dense_fusion.pt"
        alternate_state = torch.load(alternate_path, map_location="cpu", weights_only=True)
        alternate = DenseFusion(alternate_state["channels"]).cuda().eval()
        alternate.load_state_dict(alternate_state["state_dict"])
    if args.crop_full_ensemble:
        crop_checkpoint = args.runs / "fusion_high_resolution_crop_augmentation_v1/dense_fusion.pt"
        crop_state = torch.load(crop_checkpoint, map_location="cpu", weights_only=True)
        crop_model = DenseFusion(crop_state["channels"]).cuda().eval()
        crop_model.load_state_dict(crop_state["state_dict"])
    args.out.mkdir(parents=True, exist_ok=True)
    if args.crop_full_ensemble:
        save_json(args.out / "experiment.json", {
            "full_image_decoder": str(source / "dense_fusion.pt"),
            "alternate_decoder": str(crop_checkpoint), "alternate_weight": 0.25,
            "tile_decoder": str(args.runs / "fusion_high_resolution_supervision_v1/dense_fusion.pt"),
            "official": args.official, "smoke": args.smoke,
        })
    scores = {ds: {} for ds in datasets}
    use_edges = args.edge_refinement or compare_edges
    control = "edge_refinement" if compare_edges else "mean"
    candidate = "combined" if args.combined else ("edge_refinement" if use_edges else "consensus")
    if args.orsi_eight_views:
        candidate = "eight_views"
    elif args.orsi_guarded_rotation:
        candidate = "guarded_rotation"
    elif sharpen_confidence:
        candidate = "adaptive_sharpening" if args.adaptive_sharpening else "confidence_sharpening"
        probabilities = np.arange(256) / 255
        foreground = probabilities ** 1.25
        background = (1 - probabilities) ** 1.25
        sharpen = np.rint(255 * foreground / (foreground + background)).astype(np.uint8)
        tile_sharpen = sharpen
        if stronger_sharpening:
            tile_fg = probabilities ** args.tile_sharpen_power
            tile_bg = (1 - probabilities) ** args.tile_sharpen_power
            tile_sharpen = np.rint(255 * tile_fg / (tile_fg + tile_bg)).astype(np.uint8)
        if args.mild_sharpening:
            mild_fg = probabilities ** 1.10
            mild_bg = (1 - probabilities) ** 1.10
            mild_sharpen = np.rint(255 * mild_fg / (mild_fg + mild_bg)).astype(np.uint8)
    if compare_fixed:
        control = "confidence_sharpening"
        if args.log_odds_fusion:
            candidate = "log_odds_fusion"
        elif args.decoder_ensemble:
            candidate = "decoder_ensemble"
        elif args.mild_sharpening:
            candidate = "mild_sharpening"
        elif args.wide_edge_refinement:
            candidate = "wide_edge_refinement"
        elif args.orsi_specialist_wide:
            candidate = "orsi_specialist_wide"
        elif orsi_backbone:
            candidate = {1.0: "orsi_backbone_wide", 0.75: "orsi_backbone_three_quarter_update",
                         0.5: "orsi_backbone_half_update", 0.25: "orsi_backbone_quarter_update",
                         0.125: "orsi_backbone_eighth_update"}[args.orsi_backbone_fraction]
            if args.orsi_backbone_encoder_only:
                candidate += "_encoder_only"
            elif args.orsi_backbone_decoder_only:
                candidate += "_decoder_only"
            elif args.orsi_mask_decoder_fraction is not None:
                candidate += f"_decoder_{args.orsi_mask_decoder_fraction * 100:g}pct"
            if args.orsi_box_alignment:
                candidate = "orsi_box_edge_expansion" if args.orsi_box_expand_only else "orsi_box_alignment"
        elif args.strict_color_edges:
            candidate = "strict_color_edges"
        elif args.larger_edge_neighborhood:
            candidate = "larger_edge_neighborhood"
        elif args.tile_boundary_recovery:
            candidate = "tile_boundary_recovery"
        elif args.tile_background_suppression:
            candidate = "larger_tile_context" if args.larger_tile_context else "tile_background_suppression"
            if args.stronger_tile_background:
                candidate = "stronger_tile_background"
            elif args.weaker_tile_background:
                candidate = "weaker_tile_background"
            elif args.tile_background_agreement:
                candidate = "tile_background_agreement"
            elif args.tile_full_view_confirmation:
                candidate = "tile_full_view_confirmation"
            elif args.tile_tta:
                candidate = "tile_tta"
            elif args.center_tile:
                candidate = "center_tile"
            elif args.high_resolution_decoder:
                candidate = "high_resolution_decoder"
            elif args.high_resolution_tiles:
                candidate = "wide_tile_edges" if args.wide_tile_edges else "high_resolution_tiles"
                if args.tile_edge_radius == 4:
                    candidate = "tile_edges_9x9"
                elif broader_weights:
                    candidate = ("tile_edges_sigma_2_5" if args.tile_spatial_sigma == 2.5
                                 else "tile_edges_broader_weights")
                if stronger_refinement:
                    candidate = ("tile_edges_refinement_2x" if args.tile_refinement_strength == 2.0
                                 else "tile_edges_stronger_refinement")
                if wider_color:
                    candidate = f"tile_edges_color_{args.tile_color_sigma:g}"
                if stronger_sharpening:
                    candidate = ("tile_edges_sharpen_1_5" if args.tile_sharpen_power == 1.50
                                 else "tile_edges_sharpen_1_4")
                if args.sharpen_before_refinement:
                    candidate = "tile_sharpen_before_refinement"
                if changed_background:
                    candidate = f"tile_background_threshold_{round(args.tile_background_threshold * 100):03d}"
                if args.flip_augmented_tiles:
                    candidate = "flip_augmented_tiles"
                if args.crop_trained_tiles:
                    candidate = "crop_trained_tiles"
                if args.crop_full_ensemble:
                    candidate = "crop_full_ensemble"
            elif args.tile_decoder_ensemble:
                candidate = "tile_decoder_ensemble"
        elif use_tiles:
            candidate = "tile_foreground_recovery" if foreground_tiles else "overlapping_tiles"
        else:
            candidate = "fill_holes" if args.fill_holes else "suppress_islands"
    if eorssd_backbone:
        candidate = {.5: "eorssd_backbone_half_update", .75: "eorssd_backbone_three_quarter_update",
                     1.0: "eorssd_backbone_full_update"}[args.orsi_backbone_fraction]
        if args.eorssd_adapt_tiles:
            candidate = "eorssd_backbone_adapted_tiles"
    started = time.monotonic()
    box_changes = {}
    for index, row in enumerate(dev, 1):
        key, ds = row["id"], row["dataset"]
        image = read(ROOT / row["image_path"], "RGB")
        gt = read(ROOT / row["gt_path"], "L")
        adapted_record = bank[key]
        if args.orsi_box_alignment:
            adapted_record, box_changes[key] = align_prompt_boxes(
                backbone_predictor, image, adapted_record, expand_only=args.orsi_box_expand_only)
        views = []
        if orsi_comparison or eorssd_backbone:
            specialist_total = np.zeros(image.shape[:2], dtype=np.uint16)
        if args.high_resolution_decoder:
            high_total = np.zeros(image.shape[:2], dtype=np.uint16)
        if args.decoder_ensemble:
            alternate_total = np.zeros(image.shape[:2], dtype=np.uint16)
        if args.crop_full_ensemble:
            crop_total = np.zeros(image.shape[:2], dtype=np.uint16)
        for h, v in VIEWS:
            features, raw, _, transform = frozen_features(predictor, image, bank[key], h, v)
            _, fused = model(features, raw, image.shape[:2])
            views.append((fused[0, 0].cpu().numpy()[transform] * 255).astype(np.uint8))
            if args.orsi_specialist_wide:
                _, specialist_fused = specialist(features, raw, image.shape[:2])
                specialist_total += (specialist_fused[0, 0].cpu().numpy()[transform] * 255).astype(np.uint8)
            elif orsi_backbone or eorssd_backbone:
                adapted_features, adapted_raw, _, _ = frozen_features(backbone_predictor, image, adapted_record, h, v)
                _, adapted_fused = model(adapted_features, adapted_raw, image.shape[:2])
                specialist_total += (adapted_fused[0, 0].cpu().numpy()[transform] * 255).astype(np.uint8)
            if args.crop_full_ensemble:
                _, crop_fused = crop_model(features, raw, image.shape[:2])
                crop_total += (crop_fused[0, 0].cpu().numpy()[transform] * 255).astype(np.uint8)
            if args.high_resolution_decoder:
                _, high_fused = high_model(features, raw, image.shape[:2])
                high_total += (high_fused[0, 0].cpu().numpy()[transform] * 255).astype(np.uint8)
            if args.decoder_ensemble:
                _, other = alternate(features, raw, image.shape[:2])
                alternate_total += (other[0, 0].cpu().numpy()[transform] * 255).astype(np.uint8)
        views = np.stack(views)
        total = views.sum(axis=0, dtype=np.uint16)
        mean = (total // 4).astype(np.uint8)
        verify_view(mean, gt, expected[ds][key]["fused"], key, "Four-view fusion")
        background = gt <= 128
        control_map = mean
        if args.combined or not use_edges:
            middle = total - views.min(axis=0) - views.max(axis=0)
            consensus = ((total + 2 * middle) // 8).astype(np.uint8)
        if rotate_views:
            rotated_views = []
            for h, v in VIEWS:
                features, raw, _, transform = frozen_features(
                    predictor, image, bank[key], h, v, quarter_turn=True
                )
                _, fused = model(features, raw, raw.shape[-2:])
                restored = np.rot90(fused[0, 0].cpu().numpy(), -1)[transform]
                rotated_views.append((restored * 255).astype(np.uint8))
            rotated_views = np.stack(rotated_views)
            rotated_total = rotated_views.sum(axis=0, dtype=np.uint16)
            if args.orsi_guarded_rotation:
                uncertain = (mean >= 51) & (mean <= 204)
                more_consistent = np.ptp(rotated_views, axis=0) < np.ptp(views, axis=0)
                weighted = ((3 * total + rotated_total) // 16).astype(np.uint8)
                consensus = np.where(uncertain & more_consistent, weighted, mean)
            else:
                consensus = ((total + rotated_total) // 8).astype(np.uint8)
        if use_edges:
            if compare_edges:
                control_map = refine_edges(image, mean)
                verify_view(control_map, gt, expected_edge[ds][key]["edge_refinement"], key, "Edge refinement")
            if sharpen_confidence:
                fixed = sharpen[control_map]
                refined = fixed
                if args.adaptive_sharpening:
                    verify_view(fixed, gt, expected_fixed[ds][key]["confidence_sharpening"],
                                key, "Fixed sharpening")
                    # Full sharpening at zero disagreement, tapering to zero at a 0.25 range.
                    strength = np.clip(1 - np.ptp(views, axis=0).astype(np.float32) / 64, 0, 1)
                    refined = np.rint(control_map + strength * (
                        fixed.astype(np.float32) - control_map
                    )).astype(np.uint8)
                if compare_fixed:
                    verify_view(fixed, gt, expected_fixed[ds][key][control], key, "Fixed sharpening")
                    edge_map = control_map
                    control_map = fixed
                    if args.log_odds_fusion:
                        probabilities = views.astype(np.float32) / 255
                        bounded = np.clip(probabilities, .02, .98)
                        logits = np.log(bounded / (1 - bounded))
                        geometric = 1 / (1 + np.exp(-logits.mean(axis=0)))
                        arithmetic = probabilities.mean(axis=0)
                        # Keep exactly unanimous pixels intact, including fully black backgrounds.
                        mixed = np.where(np.ptp(views, axis=0) == 0, arithmetic,
                                         (arithmetic + geometric) / 2)
                        fused = np.floor(255 * mixed + 1e-5).astype(np.uint8)
                        refined = sharpen[refine_edges(image, fused)]
                    elif args.decoder_ensemble:
                        fused = ((total + alternate_total) // (2 * len(VIEWS))).astype(np.uint8)
                        refined = sharpen[refine_edges(image, fused)]
                    elif args.mild_sharpening:
                        refined = mild_sharpen[edge_map]
                    elif args.wide_edge_refinement:
                        refined = sharpen[refine_edges(image, mean, radius=2, spatial_sigma=1.5)]
                    elif compare_wide:
                        wide = sharpen[refine_edges(image, mean, radius=2, spatial_sigma=1.5)]
                        verify_view(wide, gt, expected_wide[ds][key]["wide_edge_refinement"], key, "Wide refinement")
                        control_map = wide
                        if orsi_comparison:
                            specialist_mean = (specialist_total // len(VIEWS)).astype(np.uint8)
                            refined = sharpen[refine_edges(image, specialist_mean, radius=2, spatial_sigma=1.5)]
                        elif args.larger_edge_neighborhood:
                            refined = sharpen[refine_edges(image, mean, radius=3, spatial_sigma=1.5)]
                        elif use_tiles:
                            tile_weight = 0.25
                            if args.stronger_tile_background:
                                tile_weight = 0.40
                            elif args.weaker_tile_background:
                                tile_weight = 0.15
                            tile_model = high_model if (args.high_resolution_decoder or args.high_resolution_tiles) else model
                            tile_mean = ((high_total // len(VIEWS)).astype(np.uint8)
                                         if args.high_resolution_decoder else mean)
                            if args.crop_full_ensemble:
                                tile_mean = ((3 * total + crop_total) // (4 * len(VIEWS))).astype(np.uint8)
                            if eorssd_backbone:
                                tile_mean = (specialist_total // len(VIEWS)).astype(np.uint8)
                            tile_predictor = backbone_predictor if args.eorssd_adapt_tiles else predictor
                            tiled = blend_tiles(tile_predictor, tile_model, image, bank[key], tile_mean,
                                                foreground_only=foreground_tiles,
                                                near_foreground=args.tile_boundary_recovery,
                                                background_only=args.tile_background_suppression,
                                                larger_context=args.larger_tile_context,
                                                max_weight=tile_weight,
                                                require_background_agreement=args.tile_background_agreement,
                                                full_view_background=(views.min(axis=0) <= 51
                                                                      if args.tile_full_view_confirmation else None),
                                                tile_tta=args.tile_tta, center_tile=args.center_tile,
                                                second_model=high_model if args.tile_decoder_ensemble else None,
                                                background_threshold=args.tile_background_threshold)
                            radius = args.tile_edge_radius if args.wide_tile_edges else 2
                            edge_input = tile_sharpen[tiled] if args.sharpen_before_refinement else tiled
                            refined = refine_edges(image, edge_input, radius=radius,
                                                           spatial_sigma=args.tile_spatial_sigma,
                                                           color_sigma=args.tile_color_sigma,
                                                           strength=args.tile_refinement_strength)
                            if not args.sharpen_before_refinement:
                                refined = tile_sharpen[refined]
                        else:
                            refined = sharpen[refine_edges(image, mean, radius=2, spatial_sigma=1.5,
                                                            color_sigma=args.color_sigma)]
                    else:
                        refined = fill_small_holes(fixed) if args.fill_holes else suppress_small_islands(fixed)
            else:
                refined = refine_edges(image, consensus if compare_edges else mean)
            mask = Image.fromarray((~background).astype(np.uint8))
            boundary = np.asarray(mask.filter(ImageFilter.MaxFilter(5))) != np.asarray(
                mask.filter(ImageFilter.MinFilter(5))
            )
        else:
            refined = consensus
        record = {}
        control_arm = "wide_edge_refinement" if compare_wide else control
        maps = {control_arm: control_map, candidate: refined}
        if args.adaptive_sharpening:
            maps["confidence_sharpening"] = fixed
        for arm, pred in maps.items():
            record[arm] = measure(pred, gt)
            if pred.shape != gt.shape:
                pred = np.array(Image.fromarray(pred).resize((gt.shape[1], gt.shape[0])))
            record[arm]["background_fpr"] = float(np.count_nonzero((pred > 127) & background)
                                                   / max(1, background.sum()))
            if use_edges:
                record[arm]["boundary_mae"] = (
                    float(np.abs(pred[boundary].astype(np.float32) - gt[boundary]).mean() / 255)
                    if boundary.any() else None
                )
            if args.suppress_islands:
                foreground = ~background
                record[arm]["foreground_fnr"] = (
                    float(np.count_nonzero((pred <= 127) & foreground) / foreground.sum())
                    if foreground.any() else None
                )
        scores[ds][key] = record
        if index == 1 or index % 20 == 0 or index == len(dev):
            progress(args.out, candidate, index, len(dev), started)
    save_json(args.out / "rows.json", scores)
    extra_metrics = ("boundary_mae",) if use_edges else ()
    if args.suppress_islands:
        extra_metrics += ("foreground_fnr",)
    summary = summarize(scores, candidate, extra_metrics, control_arm)
    if compare_standard_tiles:
        for key, record in scores["EORSSD"].items():
            if prior_tiles[key][control_arm] != record[control_arm]:
                raise ValueError(f"Saved tile control differs for {key}")
            record["tile_background_suppression"] = prior_tiles[key]["tile_background_suppression"]
        summary["vs_standard_tiles"] = summarize(
            scores, candidate, extra_metrics, "tile_background_suppression"
        )
    if args.adaptive_sharpening:
        summary["vs_fixed_sharpening"] = summarize(
            scores, candidate, ("boundary_mae",), "confidence_sharpening"
        )
    if args.tile_decoder_ensemble or args.wide_tile_edges:
        high_run = "official_eorssd_high_resolution_tiles_v1" if args.official else "eorssd_high_resolution_tiles_v1"
        high_rows = load_json(args.runs / high_run / "rows.json")["EORSSD"]
        for key, record in scores["EORSSD"].items():
            if high_rows[key][control_arm] != record[control_arm]:
                raise ValueError(f"Saved high-resolution control differs for {key}")
            record["high_resolution_tiles"] = high_rows[key]["high_resolution_tiles"]
        summary["vs_high_resolution_tiles"] = summarize(scores, candidate, extra_metrics, "high_resolution_tiles")
        save_json(args.out / "rows.json", scores)
    if args.tile_edge_radius == 4 or broader_weights:
        reference_run = "official_eorssd_wide_tile_edges_v1" if args.official else "eorssd_wide_tile_edges_v1"
        reference = load_json(args.runs / reference_run / "rows.json")["EORSSD"]
        for key, record in scores["EORSSD"].items():
            if reference[key][control_arm] != record[control_arm]:
                raise ValueError(f"Saved 7×7 control differs for {key}")
            record["wide_tile_edges"] = reference[key]["wide_tile_edges"]
        summary["vs_7x7"] = summarize(scores, candidate, extra_metrics, "wide_tile_edges")
        save_json(args.out / "rows.json", scores)
    if args.tile_spatial_sigma == 2.5 or stronger_refinement:
        run = ("official_eorssd_tile_edges_broader_weights_v1" if args.official
               else "eorssd_tile_edges_broader_weights_v1")
        reference = load_json(args.runs / run / "rows.json")["EORSSD"]
        for key, record in scores["EORSSD"].items():
            if reference[key][control_arm] != record[control_arm]:
                raise ValueError(f"Saved sigma 2.0 control differs for {key}")
            record["tile_edges_broader_weights"] = reference[key]["tile_edges_broader_weights"]
        summary["vs_sigma_2_0"] = summarize(scores, candidate, extra_metrics, "tile_edges_broader_weights")
        save_json(args.out / "rows.json", scores)
    if args.tile_refinement_strength == 2.0 or wider_color or stronger_sharpening:
        reference_run = ("official_eorssd_tile_edges_stronger_refinement_v1" if args.official
                         else "eorssd_tile_edges_stronger_refinement_v1")
        reference = load_json(args.runs / reference_run / "rows.json")["EORSSD"]
        arm = "tile_edges_stronger_refinement"
        for key, record in scores["EORSSD"].items():
            if reference[key][control_arm] != record[control_arm]:
                raise ValueError(f"Saved 1.5× refinement control differs for {key}")
            record[arm] = reference[key][arm]
        summary["vs_refinement_1_5x"] = summarize(scores, candidate, extra_metrics, arm)
        save_json(args.out / "rows.json", scores)
    if (args.tile_sharpen_power == 1.50 or args.sharpen_before_refinement
            or changed_background or args.flip_augmented_tiles or args.crop_trained_tiles
            or args.crop_full_ensemble or eorssd_backbone):
        run = ("official_eorssd_tile_edges_sharpen_1_4_v1" if args.official
               else "eorssd_tile_edges_sharpen_1_4_v1")
        reference = load_json(args.runs / run / "rows.json")["EORSSD"]
        arm = "tile_edges_sharpen_1_4"
        for key, record in scores["EORSSD"].items():
            if reference[key][control_arm] != record[control_arm]:
                raise ValueError(f"Saved sharpening 1.40 control differs for {key}")
            record[arm] = reference[key][arm]
        summary["vs_sharpen_1_4"] = summarize(scores, candidate, extra_metrics, arm)
        save_json(args.out / "rows.json", scores)
    if eorssd_backbone and args.orsi_backbone_fraction in (.75, 1.0):
        prefix = "official" if args.official else "fusion"
        if args.orsi_backbone_fraction == 1.0 or args.eorssd_adapt_tiles or args.eorssd_compare_three_quarter:
            run, arm, comparison = ("eorssd_backbone_three_quarter_v1", "eorssd_backbone_three_quarter_update",
                                    "vs_three_quarter_update")
        else:
            run, arm, comparison = "eorssd_mllm_two_stages_v1", "eorssd_backbone_half_update", "vs_half_update"
        original = load_json(args.runs / f"{prefix}_{run}" / "rows.json")["EORSSD"]
        for key, record in scores["EORSSD"].items():
            if record[control_arm] != original[key][control_arm]:
                raise ValueError(f"Saved EORSSD baseline differs for {key}")
            reference_label = f"reference_{arm}" if arm == candidate else arm
            record[reference_label] = original[key][arm]
        summary[comparison] = summarize(scores, candidate, extra_metrics, reference_label)
        save_json(args.out / "rows.json", scores)
    if args.orsi_box_alignment or args.orsi_compare_half:
        prefix = "official" if args.official else "fusion"
        half_reference = args.orsi_half_reference or args.runs / f"{prefix}_orsi_mllm_full_half_update_v1"
        original = load_json(half_reference / "rows.json")["ORSI4199"]
        reference_arm = "orsi_backbone_half_update"
        arm = reference_arm if args.orsi_box_alignment else "reference_half_update"
        for key, record in scores["ORSI4199"].items():
            if record[control_arm] != original[key][control_arm]:
                raise ValueError(f"Saved baseline differs for {key}")
            record[arm] = original[key][reference_arm]
            if args.orsi_box_alignment:
                if not box_changes[key] and record[candidate] != record[arm]:
                    raise ValueError(f"Unchanged prompts did not reproduce the original result for {key}")
                record["adjusted_boxes"] = box_changes[key]
        comparison = "vs_original_boxes" if args.orsi_box_alignment else "vs_half_update"
        summary[comparison] = summarize(scores, candidate, extra_metrics, arm)
        if args.orsi_box_alignment:
            summary["box_changes"] = {"images": sum(n > 0 for n in box_changes.values()),
                                      "boxes": sum(box_changes.values())}
        save_json(args.out / "rows.json", scores)
    elif orsi_backbone and (args.orsi_compare_quarter or args.orsi_backbone_fraction in (0.125, 0.5)
                          or args.orsi_backbone_encoder_only or args.orsi_backbone_decoder_only
                          or args.orsi_mask_decoder_fraction is not None):
        prefix = "official" if args.official else "fusion"
        reference_run = args.orsi_quarter_reference or args.runs / f"{prefix}_orsi_backbone_quarter_update_v1"
        reference = load_json(reference_run / "rows.json")["ORSI4199"]
        reference_arm = "orsi_backbone_quarter_update"
        arm = "reference_quarter_update" if candidate == reference_arm else reference_arm
        for key, record in scores["ORSI4199"].items():
            if record[control_arm] != reference[key][control_arm]:
                raise ValueError(f"Saved 25% update control differs for {key}")
            record[arm] = reference[key][reference_arm]
        summary["vs_quarter_update"] = summarize(scores, candidate, extra_metrics, arm)
        save_json(args.out / "rows.json", scores)
    save_json(args.out / "summary.json", summary)
    print(summary, flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--runs", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--smoke", action="store_true")
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--edge-refinement", action="store_true")
    mode.add_argument("--combined", action="store_true")
    mode.add_argument("--orsi-eight-views", action="store_true")
    mode.add_argument("--orsi-guarded-rotation", action="store_true")
    mode.add_argument("--orsi-specialist-wide", action="store_true")
    mode.add_argument("--orsi-backbone-adapter", type=Path)
    parser.add_argument("--eorssd-backbone-adapter", type=Path)
    parser.add_argument("--eorssd-adapt-tiles", action="store_true")
    parser.add_argument("--eorssd-compare-three-quarter", action="store_true")
    parser.add_argument("--orsi-backbone-base", type=Path, help="Initialization checkpoint for the stage update")
    parser.add_argument("--orsi-box-alignment", action="store_true")
    parser.add_argument("--orsi-compare-half", action="store_true", help="Compare with the saved actual-prompt 50% update")
    parser.add_argument("--orsi-half-reference", type=Path, help="Run directory for the 50% comparison")
    parser.add_argument("--orsi-box-expand-only", action="store_true")
    parser.add_argument("--orsi-backbone-fraction", type=float, choices=(0.125, 0.25, 0.5, 0.75, 1.0), default=1.0)
    parser.add_argument("--orsi-compare-quarter", action="store_true", help="Compare against the saved 25% update")
    parser.add_argument("--orsi-quarter-reference", type=Path, help="Run directory for the 25% comparison")
    components = parser.add_mutually_exclusive_group()
    components.add_argument("--orsi-backbone-encoder-only", action="store_true")
    components.add_argument("--orsi-backbone-decoder-only", action="store_true")
    components.add_argument("--orsi-mask-decoder-fraction", type=float, choices=(0.5,))
    mode.add_argument("--confidence-sharpening", action="store_true")
    mode.add_argument("--adaptive-sharpening", action="store_true")
    mode.add_argument("--fill-holes", action="store_true")
    mode.add_argument("--suppress-islands", action="store_true")
    mode.add_argument("--log-odds-fusion", action="store_true")
    mode.add_argument("--decoder-ensemble", action="store_true")
    mode.add_argument("--mild-sharpening", action="store_true")
    mode.add_argument("--wide-edge-refinement", action="store_true")
    mode.add_argument("--strict-color-edges", action="store_true")
    mode.add_argument("--larger-edge-neighborhood", action="store_true")
    mode.add_argument("--overlapping-tiles", action="store_true")
    mode.add_argument("--tile-foreground-recovery", action="store_true")
    mode.add_argument("--tile-boundary-recovery", action="store_true")
    mode.add_argument("--tile-background-suppression", action="store_true")
    tile_variant = parser.add_mutually_exclusive_group()
    tile_variant.add_argument("--larger-tile-context", action="store_true")
    tile_variant.add_argument("--stronger-tile-background", action="store_true")
    tile_variant.add_argument("--weaker-tile-background", action="store_true")
    tile_variant.add_argument("--tile-background-agreement", action="store_true")
    tile_variant.add_argument("--tile-full-view-confirmation", action="store_true")
    tile_variant.add_argument("--tile-tta", action="store_true")
    tile_variant.add_argument("--center-tile", action="store_true")
    tile_variant.add_argument("--high-resolution-decoder", action="store_true")
    tile_variant.add_argument("--high-resolution-tiles", action="store_true")
    tile_variant.add_argument("--tile-decoder-ensemble", action="store_true")
    parser.add_argument("--wide-tile-edges", action="store_true")
    tile_training = parser.add_mutually_exclusive_group()
    tile_training.add_argument("--flip-augmented-tiles", action="store_true")
    tile_training.add_argument("--crop-trained-tiles", action="store_true")
    tile_training.add_argument("--crop-full-ensemble", action="store_true")
    parser.add_argument("--tile-checkpoint", type=Path)
    parser.add_argument("--tile-edge-radius", type=int, choices=(3, 4), default=3)
    parser.add_argument("--tile-spatial-sigma", type=float, choices=(1.5, 2.0, 2.5), default=1.5)
    parser.add_argument("--tile-refinement-strength", type=float, choices=(1.0, 1.5, 2.0), default=1.0)
    parser.add_argument("--tile-color-sigma", type=float, choices=(15.0, 25.0, 40.0), default=25.0)
    parser.add_argument("--tile-sharpen-power", type=float, choices=(1.25, 1.40, 1.50), default=1.25)
    parser.add_argument("--sharpen-before-refinement", action="store_true")
    parser.add_argument("--tile-background-threshold", type=float, choices=(0.10, 0.20, 0.30), default=0.20)
    parser.add_argument("--color-sigma", type=float, choices=(15, 40), default=15)
    parser.add_argument("--official", action="store_true")
    parser.add_argument("--dataset", choices=DATASETS)
    evaluate(parser.parse_args())

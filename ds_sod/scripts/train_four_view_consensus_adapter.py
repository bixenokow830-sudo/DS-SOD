from train_eorssd_dense_fusion import resize

from train_four_view_prompt_adapter import GRID

import numpy as np

import torch

def consensus_proposals(inputs, baseline, views):
    cues, prior, _, _ = inputs
    _, spread, original_delta, _, prompt, dense, _, coverage, edges, overlap, core, small = cues.split(1, 1)
    ordered = torch.as_tensor(np.sort(views, axis=0), device=prior.device).float() / 255
    low, lower_middle, upper_middle, high = ordered[:, None, None]
    middle = (lower_middle + upper_middle) / 2
    low_gap, high_gap = lower_middle-low, high-upper_middle
    middle_gap = upper_middle-lower_middle
    # A single view must disagree more than the middle two disagree with one another.
    upward = (low_gap-torch.maximum(high_gap, middle_gap)).clamp_min(0)
    downward = (high_gap-torch.maximum(low_gap, middle_gap)).clamp_min(0)
    foreground = resize(torch.minimum(prompt, dense), prior.shape[-2:])
    background = resize(1-torch.maximum(prompt, dense), prior.shape[-2:])
    movement = 0.25 * (upward*foreground - downward*background)
    selective = (prior+movement).clamp(0, 1)
    trimmed = torch.lerp(prior, middle, 0.65)

    def quantize(value):
        return value[0, 0].mul(255).round().byte().cpu().numpy()

    maps = (spread, original_delta.abs(), prompt, dense, resize(upward, GRID),
            resize(downward, GRID), resize(movement.abs(), GRID))
    features = []
    for region in (coverage, 1-coverage, (cues[:, :1] >= 0.5).float(), (spread >= 0.10).float()):
        area = region.sum().clamp_min(1)
        features.append(region.mean())
        features.extend((region*signal).sum()/area for signal in maps)
    features.extend((edges.mean(), overlap.mean(), core.mean(), small.mean()))
    trim_map = quantize(trimmed)
    return (baseline, trim_map, quantize(selective)), trim_map, torch.stack(features).cpu().numpy().astype(np.float64)

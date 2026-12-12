from train_four_view_incumbent_adapter import propose as prior_proposals

from train_eorssd_dense_fusion import resize

from train_four_view_incumbent_adapter import MODES as PREVIOUS_MODES

import numpy as np

import torch

import torch.nn.functional as F

MODES = (*PREVIOUS_MODES, "half_regional", "prompt_boundary", "branch_agreement")

ORDER = (4, 0, 1, 2, 3, 5, 6, 7)

def propose(inputs, baseline, views, frozen_models, frozen_policy):
    candidates, current, features = prior_proposals(inputs, baseline, views, frozen_models, frozen_policy)
    cues, prior, low, high = inputs
    size = prior.shape[-2:]
    incumbent = torch.as_tensor(current, device=prior.device)[None, None].float() / 255
    regional = torch.as_tensor(candidates[3], device=prior.device)[None, None].float() / 255
    _, spread, _, _, prompt, dense, _, coverage, edges, _, core, _ = cues.split(1, 1)
    # A slightly dilated box support tolerates imprecise MLLM coordinates.
    support = F.max_pool2d(coverage, 5, stride=1, padding=2).clamp(0, 1)
    uncertainty = (spread / 0.15).clamp(0, 1)
    boundary_weight = support * uncertainty * (0.25 + 0.75 * edges.clamp(0, 1))
    half = torch.lerp(incumbent, regional, 0.5)
    boundary = torch.lerp(incumbent, regional, resize(boundary_weight, size))

    # Raise agreement on salient interiors and suppress disputed background peaks
    # only where both branches support the direction and the four views differ.
    center = resize(incumbent, spread.shape[-2:])
    foreground = (2 * torch.minimum(prompt, dense) - 1).clamp_min(0)
    background = (1 - 2 * torch.maximum(prompt, dense)).clamp_min(0)
    correction = uncertainty * (
        (1 - center) * foreground * support * (0.5 + 0.5 * core.clamp(0, 1))
        - center * background * (1 - 0.5 * support)
    )
    agreed = (incumbent + 0.25 * resize(correction, size)).clamp(
        torch.minimum(low, incumbent), torch.maximum(high, incumbent))

    def quantize(value):
        return value[0, 0].clamp(0, 1).mul(255).round().byte().cpu().numpy()

    variants = (half, boundary, agreed)
    changes = [resize((value - incumbent).abs(), spread.shape[-2:]) for value in variants]
    new_features = [(region * change).sum() / region.sum().clamp_min(1)
                    for region in (support, 1 - support) for change in changes]
    return (*candidates, *(quantize(value) for value in variants)), current, np.r_[
        features, torch.stack(new_features).cpu().numpy()]

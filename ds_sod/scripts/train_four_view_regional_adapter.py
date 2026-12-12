from train_four_view_consensus_adapter import consensus_proposals

from train_eorssd_dense_fusion import resize

from train_four_view_prompt_adapter import GRID

import numpy as np

import torch

import torch.nn.functional as F

def regional_proposals(inputs, baseline, views):
    choices, _, original_features = consensus_proposals(inputs, baseline, views)
    cues, prior, _, _ = inputs
    spread, prompted, dense, coverage = (cues[:, index:index+1] for index in (1, 4, 5, 7))
    native = torch.as_tensor(views, device=prior.device)[None].float()/255
    maps = resize(native, GRID)
    ordered = maps.sort(1).values
    middle = ordered[:, 1:3].mean(1, keepdim=True)
    branch = (prompted+dense)/2
    confidence = (1-(prompted-dense).abs())*(2*branch-1).abs()

    # Smooth relative per-view errors over neighboring pixels before assigning weights.
    def pool(values):
        return F.avg_pool2d(values, 15, stride=1, padding=7, count_include_pad=False)

    area = pool(spread)
    error = pool(spread*((1-confidence)*(maps-middle).abs()+confidence*(maps-branch).abs()))
    error = error / area.clamp_min(0.02)
    weights = torch.softmax(-5*error, dim=1)
    weights = 0.5*weights + 0.125
    weighted = (native*resize(weights, prior.shape[-2:])).sum(1, keepdim=True)
    amount = resize((spread/0.15).clamp(0, 1), prior.shape[-2:])
    correction = amount*(weighted-native.mean(1, keepdim=True))
    regional = (prior+correction).clamp(0, 1)[0, 0].mul(255).round().byte().cpu().numpy()

    magnitude = resize(correction.abs(), GRID)
    rank_spread = weights.amax(1, keepdim=True)-weights.amin(1, keepdim=True)
    spatial = []
    for region in (coverage, 1-coverage, (spread >= 0.10).float()):
        mass = region.sum().clamp_min(1)
        spatial.extend((region*signal).sum()/mass for signal in (magnitude, rank_spread))
    features = np.r_[original_features, torch.stack(spatial).cpu().numpy()]
    return (*choices, regional), regional, features

from train_four_view_risk_adapter import propose as risk_proposals

from train_four_view_risk_adapter import select

from train_eorssd_dense_fusion import resize

from train_four_view_risk_adapter import MODES as RISK_MODES

import numpy as np

import torch

import torch.nn.functional as F

def propose(inputs, baseline, views, consensus, risk):
    candidates, incumbent, features = risk_proposals(inputs, baseline, views, *consensus)
    previous_choice = select(features, risk)
    current = candidates[previous_choice]
    cues, prior, _, _ = inputs
    size = prior.shape[-2:]
    old, frozen, regional = torch.as_tensor(
        np.stack((incumbent, current, candidates[-1])), device=prior.device
    ).float()[:, None, None] / 255
    _, spread, _, _, prompt, dense, _, coverage, _, _, _, _ = cues.split(1, 1)
    support = F.max_pool2d(coverage, 5, stride=1, padding=2).clamp(0, 1)
    agreement = (2 * torch.minimum(prompt, dense) - 1).relu() - (
        1 - 2 * torch.maximum(prompt, dense)).relu()
    movement = frozen - old
    half = torch.lerp(old, frozen, 0.5)
    disagreement = (prompt - dense).abs()
    restore_weight = resize((0.15 + 0.65 * disagreement + 0.20 * (1 - support)).clamp(0, 1), size)
    restore = frozen - movement * restore_weight
    change = regional - frozen
    evidence = (resize(agreement, size) * change.sign()).relu()
    local = frozen + change.clamp(-0.12, 0.12) * evidence * resize((spread / 0.15).clamp(0, 1), size)
    variants = (half, restore, local)

    def quantize(value):
        return value[0, 0].clamp(0, 1).mul(255).round().byte().cpu().numpy()

    changes = [resize((value - frozen).abs(), spread.shape[-2:]) for value in variants]
    stats = [(region * delta).sum() / region.sum().clamp_min(1)
             for region in (support, 1 - support) for delta in changes]
    return (*candidates, current, *(quantize(value) for value in variants)), current, np.r_[
        features, np.eye(len(RISK_MODES))[previous_choice], torch.stack(stats).cpu().numpy()]

def frozen_models(config):
    return [[tuple(np.asarray(value, dtype=float) for value in model) for model in group]
            for group in config["models"]]

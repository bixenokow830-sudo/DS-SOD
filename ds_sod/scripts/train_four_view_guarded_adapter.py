from train_four_view_residual_adapter import propose as residual_proposals

from train_eorssd_dense_fusion import resize

from train_four_view_risk_adapter import calibrate

from train_eorssd_dense_fusion import save_json

import numpy as np

import torch

import torch.nn.functional as F

MODES = ("risk_gate", "supported_region_refine", "foreground_recovery", "background_suppression")

ORDER = tuple(range(len(MODES)))

MARGINS = (0.0005, 0.00025, 0.0001, 0.00005)

def propose(inputs, baseline, views, consensus, risk):
    candidates, current, features = residual_proposals(inputs, baseline, views, consensus, risk)
    cues, prior, _, _ = inputs
    size = prior.shape[-2:]
    frozen, supported = torch.as_tensor(
        np.stack((current, candidates[-1])), device=prior.device
    ).float()[:, None, None] / 255
    _, spread, _, _, prompt, dense, _, coverage, _, _, core, _ = cues.split(1, 1)
    support = F.max_pool2d(coverage, 5, stride=1, padding=2).clamp(0, 1)
    foreground = (2 * torch.minimum(prompt, dense) - 1).relu()
    background = (1 - 2 * torch.maximum(prompt, dense)).relu()
    uncertainty = (spread / 0.15).clamp(0, 1)
    base_grid = resize(frozen, spread.shape[-2:])
    # Recovery stays close to the box group. Suppression favors pixels outside
    # the box group, where both branches already regard them as background.
    recover = uncertainty * support * foreground * (0.5 + 0.5 * core.clamp(0, 1)) * (1 - base_grid)
    suppress = uncertainty * (1 - 0.85 * support) * background * base_grid
    up = (0.15 * resize(recover, size)).clamp(max=0.06)
    down = (0.15 * resize(suppress, size)).clamp(max=0.06)

    def quantize(value):
        return value[0, 0].clamp(0, 1).mul(255).round().byte().cpu().numpy()

    changes = (supported - frozen, up, down)
    stats = [signal for change in changes for signal in (
        change.abs().mean(), (change.abs() > 0.02).float().mean(),
        change.relu().mean(), (-change).relu().mean())]
    return (current, candidates[-1], quantize(frozen + up), quantize(frozen - down)), current, np.r_[
        features, torch.stack(stats).cpu().numpy()]

def fit_variants(rows, features, scores, out, seed, modes):
    comparisons = {}
    for index, name in enumerate(modes[1:], 1):
        dest = out/f"ablation_{name}"
        dest.mkdir(exist_ok=True)
        _, _, comparisons[name] = calibrate(rows, features, scores, dest, seed, modes,
                                            order=(0, index), margins=MARGINS)
    policy = calibrate(rows, features, scores, out, seed, modes, order=ORDER, margins=MARGINS)
    save_json(out/"ablation.json", {**comparisons, "all_candidates": policy[2]})
    return policy

from train_prompt_aware_gate_adapter import original_view

from train_eorssd_dense_fusion import VIEWS

from train_prompt_point_anchor_adapter import point_inputs

from train_prompt_aware_single_view import as_map

from train_eorssd_dense_fusion import frozen_features

from train_prompt_aware_gate_adapter import box_geometry

from train_prompt_box_group_adapter import box_group_signals

from train_eorssd_dense_fusion import resize

import numpy as np

import torch

GRID = (128, 128)

@torch.no_grad()
def collect(predictor, fusion, image, record, router=None, *, return_views=False):
    shape = image.shape[:2]
    first, shallow, deep, gate, p, d = original_view(predictor, fusion, image, record)
    routed = None
    if router is not None:
        inputs = point_inputs(shallow, deep, gate, p, d, record, shape, predictor=predictor)
        routed = as_map(router(*inputs))
    maps = [as_map(first)]
    for horizontal, vertical in VIEWS[1:]:
        features, prompt, _, transform = frozen_features(predictor, image, record, horizontal, vertical)
        _, fused = fusion(features, prompt, shape)
        maps.append(as_map(fused)[transform])
    views = np.stack(maps)
    average = (views.sum(0, dtype=np.uint16) // len(views)).astype(np.uint8)

    def probability(array):
        return torch.as_tensor(array, device=p.device).float()[None, None] / 255

    base, low, high = map(probability, (average, views.min(0), views.max(0)))
    consensus = probability(np.sort(views, axis=0)[1:3].mean(0))
    pattern = torch.cat((base, high-low, probability(maps[0])-base, consensus-base, p, d, p-d), dim=1)
    geometry = torch.cat((box_geometry(record, shape), box_group_signals(record, p.device)), dim=1)
    return (torch.cat((resize(pattern, GRID), resize(geometry, GRID)), dim=1),
            base, low, high), average, views if return_views else routed

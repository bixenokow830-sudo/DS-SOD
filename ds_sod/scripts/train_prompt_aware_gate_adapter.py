from train_eorssd_dense_fusion import frozen_features

from train_eorssd_dense_fusion import resize

from train_prompt_aware_single_view import prompt_coverage

import torch

import torch.nn.functional as F

GRID = (96, 96)

def box_geometry(record, shape):
    coverage = F.adaptive_max_pool2d(prompt_coverage(record, shape), GRID)
    outer = F.max_pool2d(coverage, 7, stride=1, padding=3)
    inner = -F.max_pool2d(-coverage, 7, stride=1, padding=3)
    return torch.cat((coverage, outer - inner), dim=1)

@torch.no_grad()
def original_view(predictor, fusion, image, record):
    features, prompted, _, _ = frozen_features(predictor, image, record)
    dense, baseline, gate = fusion(features, prompted, image.shape[:2], return_gate_logits=True)
    return baseline, features[0], features[-1], gate, resize(prompted, image.shape[:2]), dense

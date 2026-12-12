from train_prompt_box_group_adapter import group_inputs

from train_eorssd_dense_fusion import resize

from train_prompt_highres_adapter import DETAIL_GRID

from predict_hybrid import box_to_pixels

import numpy as np

import torch

import torch.nn.functional as F

def box_slice(box, shape):
    height, width = DETAIL_GRID
    scaled = box * np.array([width / shape[1], height / shape[0], width / shape[1], height / shape[0]])
    x1, y1, x2, y2 = np.r_[np.floor(scaled[:2]), np.ceil(scaled[2:])].astype(int)
    x1, y1, x2, y2 = np.clip([x1, y1, x2, y2], 0, [width, height, width, height])
    return y1, y2, x1, x2

def anchor_candidates(predictor, record, shape, prompted, dense):
    branches = resize(torch.cat((prompted, dense), dim=1), DETAIL_GRID)
    agreement = F.avg_pool2d(branches.amin(dim=1, keepdim=True), 3, stride=1, padding=1)[0, 0]
    disagreement = (branches[0, 0] - branches[0, 1]).abs()
    evidence = torch.stack((agreement, disagreement)).cpu().numpy()
    proposed = torch.zeros_like(branches[:, :1])
    coverage = torch.zeros_like(proposed)
    for item in () if record.get("none") else record.get("prompts") or ():
        if item["type"] != "box" or any(item.get(k) for k in ("foreground_point", "background_point", "mask_feedback")):
            continue
        box = box_to_pixels(item["box"], *shape)
        if np.any(box[2:] <= box[:2]):
            continue
        y1, y2, x1, x2 = box_slice(box, shape)
        if y2 <= y1 or x2 <= x1:
            continue
        region = evidence[:, y1:y2, x1:x2]
        if region[0].max() < 0.40 or np.quantile(region[1], 0.75) < 0.10:
            continue
        iy, ix = np.unravel_index(region[0].argmax(), region[0].shape)
        h, w = DETAIL_GRID
        point = np.array([[(x1 + ix + 0.5) * shape[1] / w, (y1 + iy + 0.5) * shape[0] / h]])
        point[0] = np.clip(point[0], box[:2], box[2:])
        expanded = box_to_pixels(item["box"], *shape, expand=0.10)
        _, scores, logits = predictor.predict(box=expanded, point_coords=point, point_labels=np.array([1]),
                                              multimask_output=True)
        predictions = resize(torch.as_tensor(logits, device=prompted.device, dtype=prompted.dtype)[None],
                             DETAIL_GRID).sigmoid()
        region_gt = agreement[y1:y2, x1:x2]
        local = predictions[0, :, y1:y2, x1:x2]
        match = (local * region_gt).sum((1, 2)) / ((local + region_gt - local * region_gt).sum((1, 2)) + 1e-6)
        selected = (torch.as_tensor(scores, device=match.device) + 0.30 * match).argmax()
        iy1, iy2, ix1, ix2 = box_slice(expanded, shape)
        window = (..., slice(iy1, iy2), slice(ix1, ix2))
        proposed[window] = torch.maximum(proposed[window], predictions.index_select(1, selected.reshape(1))[window])
        coverage[window] = 1
    return proposed, coverage

def point_inputs(shallow, deep, gate, prompted, dense, record, shape, *, predictor):
    *inputs, geometry = group_inputs(shallow, deep, gate, prompted, dense, record, shape)
    proposed, coverage = anchor_candidates(predictor, record, shape, prompted, dense)
    return (*inputs, torch.cat((F.interpolate(geometry, DETAIL_GRID, mode="nearest"), proposed, coverage), dim=1))

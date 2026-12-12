from train_prompt_highres_adapter import detail_inputs

from train_prompt_aware_gate_adapter import GRID

from predict_hybrid import box_to_pixels

import numpy as np

import torch

def box_group_signals(record, device):
    height, width = GRID
    overlap = np.zeros(GRID, dtype=np.float32)
    core = np.zeros_like(overlap)
    small = np.zeros_like(overlap)
    for prompt in [] if record.get("none") else record.get("prompts") or []:
        if prompt["type"] != "box":
            continue
        l, t, r, b = box_to_pixels(prompt["box"], height, width)
        l, t, r, b = np.clip([np.floor(l), np.floor(t), np.ceil(r), np.ceil(b)],
                             0, [width, height, width, height]).astype(int)
        if l >= r or t >= b:
            continue
        overlap[t:b, l:r] += 1
        fraction = (b - t) * (r - l) / (height * width)
        strength = 1 / (1 + fraction / 0.04)
        small[t:b, l:r] = np.maximum(small[t:b, l:r], strength)
        dx, dy = (r - l) // 4, (b - t) // 4
        core[t + dy:b - dy, l + dx:r - dx] = 1
    return torch.from_numpy(np.stack((np.minimum(overlap, 3) / 3, core, small))).to(device)[None]

def group_inputs(shallow, deep, gate, prompted, dense, record, shape):
    *inputs, geometry = detail_inputs(shallow, deep, gate, prompted, dense, record, shape)
    return (*inputs, torch.cat((geometry, box_group_signals(record, geometry.device)), dim=1))

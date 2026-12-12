from predict_hybrid import box_to_pixels

import numpy as np

import torch

def prompt_coverage(record, shape):
    height, width = shape
    coverage = np.zeros(shape, dtype=np.float32)
    for prompt in [] if record.get("none") else record["prompts"]:
        if prompt["type"] == "box":
            x0, y0, x1, y1 = np.rint(box_to_pixels(prompt["box"], height, width)).astype(int)
            coverage[max(0, y0):min(height, y1), max(0, x0):min(width, x1)] = 1
        elif prompt["type"] == "point":
            x, y = np.rint(np.asarray(prompt["point"]) * [width, height] / 1000).astype(int)
            radius = max(1, round(min(shape) / 64))
            coverage[max(0, y-radius):min(height, y+radius+1),
                     max(0, x-radius):min(width, x+radius+1)] = 1
    return torch.from_numpy(coverage).cuda()[None, None]

def as_map(tensor):
    return (tensor[0, 0].cpu().numpy() * 255).astype(np.uint8)

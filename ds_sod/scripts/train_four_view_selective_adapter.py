import numpy as np

LEVELS = np.arange(256) / 255

SHARPEN = np.rint(255 * LEVELS**1.25 / (LEVELS**1.25 + (1-LEVELS)**1.25)).astype(np.uint8)

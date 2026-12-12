import numpy as np

def fit(x, y, sample_weights=None):
    if sample_weights is not None:
        weights = np.asarray(sample_weights, dtype=float)
        weights = weights/weights.sum()
        mu = weights @ x
        scale = np.maximum(np.sqrt(weights @ (x-mu)**2), 1e-5)
        z = np.clip((x-mu)/scale, -5, 5)
        offset, average = weights @ z, weights @ y
        centered = z-offset
        weighted = centered * weights[:, None]
        w = np.linalg.solve(centered.T @ weighted + 0.03*np.eye(x.shape[1]), weighted.T @ (y-average))
        return mu, scale, w, average-offset @ w
    mu, scale = x.mean(0), np.maximum(x.std(0), 1e-5)
    z = np.clip((x-mu)/scale, -5, 5)
    offset = z.mean(0)
    centered = z-offset
    w = np.linalg.solve(centered.T @ centered + 0.03*len(x)*np.eye(x.shape[1]), centered.T @ (y-y.mean(0)))
    return mu, scale, w, y.mean(0) - offset @ w

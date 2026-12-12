from train_eorssd_dense_fusion import save_json

from train_prompt_sa_router import fit

import numpy as np

SEEDS = (42, 43, 44)

FOLDS = 5

MODES = ("four_view", "trimmed_blend", "branch_supported_correction")

def predict(x, coefficients):
    center, scale, weight, bias = coefficients
    return np.clip((x-center)/scale, -5, 5) @ weight + bias

def choose(expected, margin):
    if margin is None:
        return np.zeros(expected.shape[:-1], dtype=int)
    baseline = np.full((*expected.shape[:-1], 1), margin)
    return np.concatenate((baseline, expected), axis=-1).argmax(axis=-1)

def train_gate(rows, features, scores, out, modes=MODES, *, balance_datasets=False):
    gain = scores[:, 1:] - scores[:, :1]
    groups = sorted({row["group"] for row in rows})
    datasets = np.array([row["dataset"] for row in rows])

    def weights(labels):
        _, inverse, counts = np.unique(labels, return_inverse=True, return_counts=True)
        return 1.0/counts[inverse]

    predictions, ensembles = [], []
    for seed in SEEDS:
        shuffled = np.random.default_rng(seed).permutation(groups)
        mapping = {group: index % FOLDS for index, group in enumerate(shuffled)}
        fold_ids = np.array([mapping[row["group"]] for row in rows])
        estimates = np.empty_like(gain)
        models = []
        for index in range(FOLDS):
            valid = fold_ids == index
            weight = weights(datasets[~valid]) if balance_datasets else None
            model = fit(features[~valid], gain[~valid], weight)
            models.append(model)
            estimates[valid] = predict(features[valid], model)
        predictions.append(estimates)
        ensembles.append(models)
    estimates = np.stack(predictions)
    average, spread = estimates.mean(0), estimates.std(0)
    policies = []
    for penalty, margin in [(0., None), *((p, m) for p in (0., .5, 1.) for m in (.003, .001, 0.))]:
        picked = choose(average-penalty*spread, margin)
        delta = scores[np.arange(len(rows)), picked]-scores[:, 0]
        average_gain = np.average(delta, weights=weights(datasets)) if balance_datasets else delta.mean()
        policies.append(dict(penalty=penalty, margin=margin, mean_gain=float(average_gain),
                             counts=np.bincount(picked, minlength=len(modes)).tolist()))
    selected = max(policies, key=lambda policy: policy["mean_gain"])
    save_json(out/"training_diagnostics.json", dict(seeds=list(SEEDS), folds=FOLDS, images=len(rows),
              selected=selected, policies=policies, modes=list(modes), balance_datasets=balance_datasets,
              models=[[[value.tolist() for value in model] for model in ensemble] for ensemble in ensembles]))
    return ensembles, selected

from train_four_view_detail_adapter import propose as detail_proposals

from train_eorssd_dense_fusion import resize

from train_four_view_detail_adapter import ORDER as DETAIL_ORDER

from train_four_view_detail_adapter import MODES as DETAIL_MODES

from evaluate_four_view_adapter_reproducibility import choose

from evaluate_four_view_adapter_reproducibility import predict

from evaluate_four_view_adapter_reproducibility import SEEDS

from train_eorssd_dense_fusion import save_json

from evaluate_four_view_adapter_reproducibility import FOLDS

from train_prompt_sa_router import fit

import numpy as np

import torch

MODES = (*DETAIL_MODES, "agreement_filtered_regional")

ORDER = (*DETAIL_ORDER, len(DETAIL_MODES))

MARGINS = (0.006, 0.003, 0.001)

RISK_WEIGHTS = (0.0, 0.25, 0.5, 1.0)

LARGE_LOSS = 0.01

def propose(inputs, baseline, views, frozen_models, frozen_policy):
    candidates, current, features = detail_proposals(inputs, baseline, views, frozen_models, frozen_policy)
    cues, prior, _, _ = inputs
    size = prior.shape[-2:]
    incumbent, regional, plain = torch.as_tensor(
        np.stack((current, candidates[3], baseline)), device=prior.device
    ).float()[:, None, None] / 255
    prompt, dense = (resize(cues[:, i:i+1], size) for i in (4, 5))
    agreement = (2 * torch.minimum(prompt, dense) - 1).clamp_min(0) - (
        1 - 2 * torch.maximum(prompt, dense)).clamp_min(0)
    movement = regional - incumbent
    opposition = (-agreement * movement.sign()).clamp_min(0)
    filtered = (incumbent + movement.clamp(-0.20, 0.20) * (1 - opposition)).clamp(0, 1)
    extra = []
    for candidate in (plain, regional, filtered):
        change = candidate - incumbent
        magnitude = change.abs()
        extra.extend(((magnitude > 0.05).float().mean(), (magnitude > 0.15).float().mean(),
                      (-change * agreement).clamp_min(0).mean()))
    return (*candidates, filtered[0, 0].mul(255).round().byte().cpu().numpy()), current, np.r_[
        features, torch.stack(extra).cpu().numpy()]

def utility(predictions, risk_weight, spread_weight):
    gains, losses = np.split(predictions, 2, axis=-1)
    adjusted = gains - risk_weight * losses.clip(min=0)
    return adjusted.mean(0) - spread_weight * adjusted.std(0)

def calibrate(rows, features, scores, out, seed, modes, *, order=ORDER, margins=MARGINS):
    scores = scores[:, order]
    gains = scores[:, 1:] - scores[:, :1]
    targets = np.concatenate((gains, np.maximum(-gains - LARGE_LOSS, 0)), axis=1)
    datasets = np.array([row["dataset"] for row in rows])
    groups = sorted({row["group"] for row in rows})
    ensembles, held_out = [], []
    for shuffle_seed in SEEDS:
        mapping = {group: i % FOLDS for i, group in enumerate(np.random.default_rng(shuffle_seed).permutation(groups))}
        folds = np.array([mapping[row["group"]] for row in rows])
        models, estimates = [], np.empty_like(targets)
        for fold in range(FOLDS):
            valid = folds == fold
            _, inverse, counts = np.unique(datasets[~valid], return_counts=True, return_inverse=True)
            model = fit(features[~valid], targets[~valid], 1.0 / counts[inverse])
            estimates[valid] = predict(features[valid], model)
            models.append(model)
        held_out.append(estimates)
        ensembles.append(models)

    def assess(margin, risk_weight, spread_weight):
        picked = choose(utility(np.stack(held_out), risk_weight, spread_weight), margin)
        delta = scores[np.arange(len(rows)), picked] - scores[:, 0]
        per_dataset = {dataset: float(delta[datasets == dataset].mean()) for dataset in np.unique(datasets)}
        return dict(margin=margin, risk_weight=risk_weight, spread_weight=spread_weight,
                    mean_gain=float(np.mean(list(per_dataset.values()))), per_dataset=per_dataset,
                    large_losses=int((delta < -LARGE_LOSS).sum()),
                    counts=np.bincount(picked, minlength=len(order)).tolist())

    policies = [assess(None, 0.0, 0.0)]
    policies.extend(assess(margin, risk, spread)
                    for margin in margins for risk in RISK_WEIGHTS for spread in (0.0, 0.5, 1.0))
    eligible = [policy for policy in policies if min(policy["per_dataset"].values()) >= 0]
    selected = max(eligible, key=lambda policy: (policy["mean_gain"], -policy["large_losses"]))
    save_json(out/"training_diagnostics.json", dict(
        seeds=list(SEEDS), folds=FOLDS, large_loss_threshold=LARGE_LOSS,
        modes=[modes[i] for i in order], selected=selected, policies=policies,
        models=[[[value.tolist() for value in model] for model in group] for group in ensembles]))
    return selected["margin"], ensembles, selected

def select(features, policy, *, order=ORDER):
    margin, models, selected = policy
    estimates = np.array([np.mean([predict(features, model) for model in group], axis=0) for group in models])
    adjusted = utility(estimates, selected["risk_weight"], selected["spread_weight"])
    return order[int(choose(adjusted, margin))]

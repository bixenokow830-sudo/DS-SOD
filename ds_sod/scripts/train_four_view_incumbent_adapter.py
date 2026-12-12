from train_four_view_regional_adapter import regional_proposals

from evaluate_four_view_adapter_reproducibility import choose

from evaluate_four_view_adapter_reproducibility import predict

from evaluate_four_view_adapter_reproducibility import MODES as FROZEN_MODES

import numpy as np

MODES = (*FROZEN_MODES, "regional_weighting", "incumbent")

def propose(inputs, baseline, views, frozen_models, frozen_policy):
    candidates, _, features = regional_proposals(inputs, baseline, views)
    old_features = features[:-6]
    estimates = np.stack([np.mean([predict(old_features, model) for model in group], axis=0)
                          for group in frozen_models])
    mean, spread = estimates.mean(0), estimates.std(0)
    action = int(choose(mean-frozen_policy["penalty"]*spread, frozen_policy["margin"]))
    current = candidates[action]
    augmented = np.r_[features, mean, spread, np.eye(len(FROZEN_MODES))[action]]
    return (*candidates, current), current, augmented

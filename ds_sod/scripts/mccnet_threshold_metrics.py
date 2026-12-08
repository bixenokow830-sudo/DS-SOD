"""F and E threshold curves following MathLee/MatlabEvaluationTools."""

import numpy as np


THRESHOLDS = np.linspace(0.0, 1.0, 256)
EPS = np.finfo(np.float64).eps


def threshold_curves(prediction, gt):
    """Return one image's F and E scores at each ascending threshold."""
    if prediction.dtype != np.uint8 or prediction.shape != gt.shape or prediction.ndim != 2:
        raise ValueError("Expected a grayscale uint8 prediction and a size-matched GT")

    foreground = gt > 128
    counts = np.bincount(prediction.ravel(), minlength=256)
    positive_counts = np.bincount(prediction[foreground], minlength=256)
    positive = int(positive_counts.sum())
    pixels = gt.size

    levels = np.arange(256, dtype=np.float64) / 255
    low, high = np.flatnonzero(counts)[[0, -1]]
    if low != high:
        levels = (levels - levels[low]) / (levels[high] - levels[low])

    # The author uses >= for F and > for E. Count pixels by intensity once.
    cumulative = np.r_[0, counts.cumsum()]
    cumulative_positive = np.r_[0, positive_counts.cumsum()]
    f_index = levels.searchsorted(THRESHOLDS, side="left")
    f_predicted = pixels - cumulative[f_index]
    f_tp = positive - cumulative_positive[f_index]
    f_denominator = f_predicted + 0.3 * positive
    f = np.divide(1.3 * f_tp, f_denominator, out=np.zeros(256), where=f_denominator > 0)

    e_index = levels.searchsorted(THRESHOLDS, side="right")
    e_predicted = pixels - cumulative[e_index]
    tp = positive - cumulative_positive[e_index]
    fp = e_predicted - tp
    fn = positive - tp
    tn = pixels - e_predicted - fn
    if positive == 0:
        return f, tn / (pixels - 1 + EPS)
    if positive == pixels:
        return f, tp / (pixels - 1 + EPS)

    pred_mean = e_predicted / pixels
    gt_mean = positive / pixels
    enhanced_sum = np.zeros(256)
    for count, pred_bias, gt_bias in (
        (tp, 1 - pred_mean, 1 - gt_mean),
        (fp, 1 - pred_mean, -gt_mean),
        (fn, -pred_mean, 1 - gt_mean),
        (tn, -pred_mean, -gt_mean),
    ):
        alignment = 2 * pred_bias * gt_bias / (pred_bias**2 + gt_bias**2 + EPS)
        enhanced_sum += count * (1 + alignment)**2 / 4
    return f, enhanced_sum / (pixels - 1 + EPS)

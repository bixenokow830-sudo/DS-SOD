# -*- coding: utf-8 -*-
"""SOD 评测指标：Sα / Fβ / Eξ / MAE（纯 numpy 实现）
实现移植自 PySODMetrics（lartpang, MIT License, https://github.com/lartpang/PySODMetrics），
其口径与社区 MATLAB 评测工具箱（Fan et al. 的 S-measure / E-measure 官方实现）一致。
引用：
- S-measure: Fan et al., "Structure-measure: A new way to evaluate foreground maps", ICCV 2017
- E-measure: Fan et al., "Enhanced-alignment Measure for Binary Foreground Map Evaluation", IJCAI 2018
- F-measure: Achanta et al., CVPR 2009
- MAE: Perazzi et al., CVPR 2012
"""
from pathlib import Path

import numpy as np

EPS = np.spacing(1)
TYPE = np.float64


def _prepare_data(pred: np.ndarray, gt: np.ndarray):
    """pred/gt: uint8 (0-255)。gt>128 二值化；pred 归一化到 [0,1]（与 MATLAB im2double+mapminmax 一致）"""
    gt = gt > 128
    pred = pred.astype(np.float64) / 255
    if pred.max() != pred.min():
        pred = (pred - pred.min()) / (pred.max() - pred.min())
    return pred, gt


def _adaptive_threshold(matrix: np.ndarray, max_value: float = 1) -> float:
    return min(2 * matrix.mean(), max_value)


# ---------------- MAE ----------------
def cal_mae(pred: np.ndarray, gt: np.ndarray) -> float:
    pred, gt = _prepare_data(pred, gt)
    return float(np.mean(np.abs(pred - gt)))


# ---------------- F-measure (beta^2=0.3) ----------------
def cal_fmeasure(pred: np.ndarray, gt: np.ndarray, beta: float = 0.3):
    """返回 (f_max, f_mean, precisions, recalls)"""
    pred, gt = _prepare_data(pred, gt)
    pred_u8 = (pred * 255).astype(np.uint8)
    bins = np.linspace(0, 256, 257)
    fg_hist, _ = np.histogram(pred_u8[gt], bins=bins)
    bg_hist, _ = np.histogram(pred_u8[~gt], bins=bins)
    fg_w = np.cumsum(np.flip(fg_hist), axis=0)
    bg_w = np.cumsum(np.flip(bg_hist), axis=0)
    TPs = fg_w
    Ps = fg_w + bg_w
    Ps[Ps == 0] = 1
    T = max(np.count_nonzero(gt), 1)
    precisions = TPs / Ps
    recalls = TPs / T
    numerator = (1 + beta) * precisions * recalls
    denominator = np.where(numerator == 0, 1, beta * precisions + recalls)
    fms = numerator / denominator
    return float(fms.max()), float(fms.mean()), precisions, recalls


# ---------------- S-measure ----------------
def _s_object(x: np.ndarray) -> float:
    mean = np.mean(x)
    if x.size > 1:
        std = np.std(x, ddof=1)
    else:
        std = 0.0
    return float(2 * mean / (mean ** 2 + 1 + std + EPS))


def _object_score(pred: np.ndarray, gt: np.ndarray) -> float:
    gt_mean = np.mean(gt)
    fg_score = _s_object(pred[gt]) * gt_mean
    bg_score = _s_object((1 - pred)[~gt]) * (1 - gt_mean)
    return fg_score + bg_score


def _ssim(pred: np.ndarray, gt: np.ndarray) -> float:
    h, w = pred.shape
    N = h * w
    x = np.mean(pred)
    y = np.mean(gt)
    sigma_x = np.sum((pred - x) ** 2) / (N - 1 + EPS)
    sigma_y = np.sum((gt - y) ** 2) / (N - 1 + EPS)
    sigma_xy = np.sum((pred - x) * (gt - y)) / (N - 1 + EPS)
    alpha = 4 * x * y * sigma_xy
    beta = (x ** 2 + y ** 2) * (sigma_x + sigma_y)
    if alpha != 0:
        return float(alpha / (beta + EPS))
    if alpha == 0 and beta == 0:
        return 1.0
    return 0.0


def _region_score(pred: np.ndarray, gt: np.ndarray) -> float:
    h, w = gt.shape
    area = h * w
    n_fg = np.count_nonzero(gt)
    if n_fg == 0:
        cy, cx = round(h / 2), round(w / 2)
    else:
        cy, cx = np.argwhere(gt).mean(axis=0).round()
    cy, cx = int(cy) + 1, int(cx) + 1
    w_lt = cx * cy / area
    w_rt = cy * (w - cx) / area
    w_lb = (h - cy) * cx / area
    w_rb = 1 - w_lt - w_rt - w_lb
    score_lt = _ssim(pred[0:cy, 0:cx], gt[0:cy, 0:cx]) * w_lt
    score_rt = _ssim(pred[0:cy, cx:w], gt[0:cy, cx:w]) * w_rt
    score_lb = _ssim(pred[cy:h, 0:cx], gt[cy:h, 0:cx]) * w_lb
    score_rb = _ssim(pred[cy:h, cx:w], gt[cy:h, cx:w]) * w_rb
    return score_lt + score_rt + score_lb + score_rb


def cal_smeasure(pred: np.ndarray, gt: np.ndarray, alpha: float = 0.5) -> float:
    pred, gt = _prepare_data(pred, gt)
    y = np.mean(gt)
    if y == 0:
        sm = 1 - np.mean(pred)
    elif y == 1:
        sm = np.mean(pred)
    else:
        sm = max(0.0, _object_score(pred, gt) * alpha
                 + _region_score(pred, gt) * (1 - alpha))
    return float(sm)


# ---------------- E-measure ----------------
def _cal_em_with_threshold(pred: np.ndarray, gt: np.ndarray, threshold: float) -> float:
    bpred = pred >= threshold
    gt_fg = np.count_nonzero(gt)
    gt_size = gt.size
    fg_fg = np.count_nonzero(bpred & gt)
    fg_bg = np.count_nonzero(bpred & ~gt)
    fg_num = fg_fg + fg_bg
    bg_num = gt_size - fg_num
    if gt_fg == 0:
        return float(bg_num / (gt_size - 1 + EPS))
    if gt_fg == gt_size:
        return float(fg_num / (gt_size - 1 + EPS))
    bg_fg = gt_fg - fg_fg
    bg_bg = bg_num - bg_fg
    parts = [fg_fg, fg_bg, bg_fg, bg_bg]
    mean_pred = fg_num / gt_size
    mean_gt = gt_fg / gt_size
    combos = [
        (1 - mean_pred, 1 - mean_gt),
        (1 - mean_pred, 0 - mean_gt),
        (0 - mean_pred, 1 - mean_gt),
        (0 - mean_pred, 0 - mean_gt),
    ]
    em_sum = 0.0
    for part, (a, b) in zip(parts, combos):
        align = 2 * a * b / (a ** 2 + b ** 2 + EPS)
        em_sum += ((align + 1) ** 2 / 4) * part
    return float(em_sum / (gt_size - 1 + EPS))


def cal_emeasure(pred: np.ndarray, gt: np.ndarray):
    """返回 (e_max, e_mean, curve)"""
    pred, gt = _prepare_data(pred, gt)
    pred_u8 = (pred * 255).astype(np.uint8)
    bins = np.linspace(0, 256, 257)
    fg_fg_hist, _ = np.histogram(pred_u8[gt], bins=bins)
    fg_bg_hist, _ = np.histogram(pred_u8[~gt], bins=bins)
    fg_fg_w = np.cumsum(np.flip(fg_fg_hist), axis=0)
    fg_bg_w = np.cumsum(np.flip(fg_bg_hist), axis=0)
    gt_fg = np.count_nonzero(gt)
    gt_size = gt.size
    fg_num_w = fg_fg_w + fg_bg_w
    bg_num_w = gt_size - fg_num_w
    if gt_fg == 0:
        ems = bg_num_w / (gt_size - 1 + EPS)
    elif gt_fg == gt_size:
        ems = fg_num_w / (gt_size - 1 + EPS)
    else:
        bg_fg_w = gt_fg - fg_fg_w
        bg_bg_w = bg_num_w - bg_fg_w
        parts = [fg_fg_w, fg_bg_w, bg_fg_w, bg_bg_w]
        mean_pred_w = fg_num_w / gt_size
        mean_gt = gt_fg / gt_size
        combos = [
            (1 - mean_pred_w, 1 - mean_gt),
            (1 - mean_pred_w, 0 - mean_gt),
            (0 - mean_pred_w, 1 - mean_gt),
            (0 - mean_pred_w, 0 - mean_gt),
        ]
        results = np.empty((4, 256), dtype=np.float64)
        for i, (part, (a, b)) in enumerate(zip(parts, combos)):
            align = 2 * a * b / (a ** 2 + b ** 2 + EPS)
            results[i] = ((align + 1) ** 2 / 4) * part
        ems = results.sum(axis=0) / (gt_size - 1 + EPS)
    return float(ems.max()), float(ems.mean()), ems


# ---------------- 批量评测入口 ----------------
def evaluate_folder(pred_dir, gt_dir, beta: float = 0.3, verbose: bool = True):
    """对整目录显著图计算指标。pred 文件与 gt 文件按同名匹配（pred .png ↔ gt .png）"""
    pred_dir, gt_dir = Path(pred_dir), Path(gt_dir)
    preds = sorted(pred_dir.glob("*.png"))
    assert len(preds) > 0, f"no predictions in {pred_dir}"
    s_sum = f_maxs = f_means = e_maxs = e_means = mae_sum = 0.0
    n = 0
    pr_curves = []
    fm_curves = []
    for p in preds:
        g = gt_dir / p.name
        if not g.exists():
            continue
        pred = _read_gray(p)
        gt = _read_gray(g)
        if pred.shape != gt.shape:
            from PIL import Image
            pred = np.array(Image.fromarray(pred).resize((gt.shape[1], gt.shape[0])),
                            dtype=np.uint8)
        s_sum += cal_smeasure(pred, gt)
        f_max, f_mean, pr, rc = cal_fmeasure(pred, gt, beta)
        e_max, e_mean, _ = cal_emeasure(pred, gt)
        f_maxs += f_max; f_means += f_mean
        e_maxs += e_max; e_means += e_mean
        mae_sum += cal_mae(pred, gt)
        pr_curves.append((pr, rc))
        fm_curves.append(fm_curve_from_pr(pr, rc, beta))
        n += 1
    res = {
        "S": s_sum / n,
        "F_max": f_maxs / n,
        "F_mean": f_means / n,
        "E_max": e_maxs / n,
        "E_mean": e_means / n,
        "MAE": mae_sum / n,
        "n": n,
        "pr_curves": pr_curves,
        "fm_curves": fm_curves,
    }
    if verbose:
        print(f"[eval {pred_dir.name}] n={n} S={res['S']:.4f} F_max={res['F_max']:.4f} "
              f"F_mean={res['F_mean']:.4f} E_max={res['E_max']:.4f} E_mean={res['E_mean']:.4f} "
              f"MAE={res['MAE']:.4f}")
    return res


def fm_curve_from_pr(p: np.ndarray, r: np.ndarray, beta: float = 0.3):
    num = (1 + beta) * p * r
    den = np.where(num == 0, 1, beta * p + r)
    return num / den


def _read_gray(path: Path) -> np.ndarray:
    from PIL import Image
    return np.array(Image.open(path).convert("L"), dtype=np.uint8)

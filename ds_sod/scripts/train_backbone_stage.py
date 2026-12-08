# -*- coding: utf-8 -*-
"""S1: fine-tune SAM2 Hiera's final stage and neck with the mask decoder.

训练提示：GT 连通域框 + 抖动（模拟 MLLM 框的不完美）
损失：BCE + IoU（在 256×256 低分辨率 logits 上）
用法：
  python scripts/train_adapter.py --limit 20 --epochs 1    # 冒烟
  python scripts/train_adapter.py --epochs 3               # 全量（EORSSD 原图 1400）
"""
import argparse
import json
import math
import random
import re
import sys
import time
from collections import Counter
from pathlib import Path

import cv2
import numpy as np
import torch
import torch.nn.functional as F
from PIL import Image

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "sam2_repo"))

from sam2.build_sam import build_sam2  # noqa: E402
from sam2.sam2_image_predictor import SAM2ImagePredictor  # noqa: E402

MODEL_FILES = {
    "base_plus": ("sam2.1_hiera_base_plus.pt", "sam2.1_hiera_b+.yaml"),
    "large": ("sam2.1_hiera_large.pt", "sam2.1_hiera_l.yaml"),
}


def resolve_model(name):
    ckpt_name, cfg_name = MODEL_FILES[name]
    ckpt = ROOT / "sam2_repo" / "checkpoints" / ckpt_name
    cfg = ROOT / "sam2_repo" / "sam2" / "configs" / "sam2.1" / cfg_name
    return f"configs/sam2.1/{cfg_name}", str(ckpt)

AUG_RE = re.compile(r"(_(90|180|270|fl|fl90|fl180|fl270))\.(jpg|png)$", re.I)


def base_name(fname):
    return AUG_RE.sub(lambda m: "." + m.group(3), fname)


PROMPT_STATS = ROOT / "ds_sod" / "banks" / "prompt_stats.json"


def get_real_boxes(gt, stats, rng, n_pos=1, n_neg=1, min_area=16, spread=1.0):
    """按**真实 MLLM 框的经验分布**采样提示框（train_adapter --prompt_src real）

    与 get_boxes 的"GT 框 + 抖动"的本质区别：真实分布里 53% 的框是"选错目标/大幅偏移"
    （中心偏移均值 -1.52 个目标边长），而不是围绕 GT 框的小扰动。只喂合成抖动，解码器
    就永远没见过这类输入，也没有机会学会"把坏提示解码成空掩码"。

    返回 (boxes, is_hit) —— is_hit 仅用于统计；真值掩码由 GT 与框的重叠自动决定。
    """
    import cv2
    n, lab, comps, _ = cv2.connectedComponentsWithStats(
        (gt > 128).astype(np.uint8), connectivity=8)
    refs = [comps[i] for i in range(1, n) if comps[i][4] >= min_area]
    if not refs:
        return [], []
    H, W = gt.shape[:2]
    pos_s = stats["raw"]["hit"]
    neg_s = stats["raw"]["wrong"]
    out, hits = [], []
    for pool, k, is_hit in ((pos_s, n_pos, True), (neg_s, n_neg, False)):
        if not pool:
            continue
        for _ in range(k):
            gx, gy, gw, gh, ga = refs[rng.randrange(len(refs))]
            s = pool[rng.randrange(len(pool))]
            w = max(4.0, gw * s["sw"])
            h = max(4.0, gh * s["sh"])
            cx = gx + gw / 2 + spread * s["dx"] * gw
            cy = gy + gh / 2 + spread * s["dy"] * gh
            x1, y1 = cx - w / 2, cy - h / 2
            # 允许越界再裁剪（真实 MLLM 框也会贴边），但裁剪后面积过小则丢弃
            x1c, y1c = max(0.0, x1), max(0.0, y1)
            x2c, y2c = min(float(W), x1 + w), min(float(H), y1 + h)
            if x2c - x1c < 4 or y2c - y1c < 4:
                continue
            out.append([x1c, y1c, x2c, y2c])
            hits.append(is_hit)
    return out, hits


def collect_pairs(datasets):
    """收集 (img_path, gt_path) 原图对；ORSSD/ORSI 按基名去增强"""
    pairs = []
    for ds in datasets.split(","):
        if ds == "EORSSD":
            imgd, gtd = ROOT / "EORSSD" / "train-images", ROOT / "EORSSD" / "train-labels"
            for f in sorted(imgd.glob("*.jpg")):
                g = gtd / f"{f.stem}.png"
                if g.exists():
                    pairs.append((f, g))
        elif ds in ("ORSSD", "ORSI4199"):
            sub = "ORSSD" if ds == "ORSSD" else "ORSI-4199"
            imgd, gtd = ROOT / sub / "Image-train", ROOT / sub / "GT-train"
            for f in sorted(imgd.glob("*.jpg")):
                if base_name(f.name) == f.name:  # 仅原图
                    g = gtd / f"{f.stem}.png"
                    if g.exists():
                        pairs.append((f, g))
    return pairs


def collect_pairs_from_manifest(manifest_path, split="train", datasets=None):
    """按冻结manifest收集训练对，禁止官方测试记录进入训练。"""
    path = Path(manifest_path)
    if not path.is_absolute():
        path = ROOT / path
    manifest = json.loads(path.read_text(encoding="utf-8"))
    pairs = []
    seen = set()
    for record in manifest["records"]:
        if record["split"] != split or (datasets and record["dataset"] not in datasets):
            continue
        if record.get("official_split") != "train":
            raise RuntimeError(f"manifest包含官方测试记录：{record['id']}")
        image_path = ROOT / record["image_path"]
        gt_path = ROOT / record["gt_path"]
        if not image_path.exists() or not gt_path.exists():
            raise FileNotFoundError(f"manifest路径缺失：{record['id']}")
        if record["id"] in seen:
            raise RuntimeError(f"manifest重复ID：{record['id']}")
        seen.add(record["id"])
        pairs.append((image_path, gt_path))
    return pairs


def load_mllm_box_groups(manifest_path, bank_path):
    """Read raw box groups only for records in the frozen training split."""
    manifest = json.loads((ROOT / manifest_path).read_text(encoding="utf-8"))
    bank = json.loads((ROOT / bank_path).read_text(encoding="utf-8"))["images"]
    groups = {}
    for row in manifest["records"]:
        if row["split"] != "train":
            continue
        if row.get("official_split") != "train":
            raise ValueError(f"Non-training record in mixed prompt bank: {row['id']}")
        key = f"{row['dataset']}/{row['filename']}"
        record = bank[key]
        prompts = [] if record.get("none") else (record.get("prompts") or [])
        groups[ROOT / row["image_path"]] = [
            prompt["box"] for prompt in prompts if prompt.get("type") == "box"
            and np.isfinite(prompt["box"]).all()
        ]
    return groups


def get_boxes(gt, jitter=0.1, min_area=16, rng=None):
    """GT 连通域框 + 随机抖动（模拟 MLLM 框不完美）→ 像素 XYXY 列表"""
    rng = rng or random
    n, labels, stats, _ = cv2.connectedComponentsWithStats(
        (gt > 128).astype(np.uint8), connectivity=8)
    boxes = []
    for i in range(1, n):
        x, y, w, h, a = stats[i]
        if a < min_area:
            continue
        cx, cy = x + w / 2, y + h / 2
        wj = w * rng.uniform(1 - jitter, 1 + jitter)
        hj = h * rng.uniform(1 - jitter, 1 + jitter)
        dx = rng.uniform(-jitter, jitter) * w
        dy = rng.uniform(-jitter, jitter) * h
        x1 = cx - wj / 2 + dx
        y1 = cy - hj / 2 + dy
        boxes.append([x1, y1, x1 + wj, y1 + hj])
    return boxes


def box_region(box, shape, image_height, image_width):
    height, width = shape
    x0, y0, x1, y1 = np.asarray(box) * ([width / image_width, height / image_height] * 2)
    left, right = np.clip([int(np.floor(x0)), int(np.ceil(x1))], 0, width)
    top, bottom = np.clip([int(np.floor(y0)), int(np.ceil(y1))], 0, height)
    return np.s_[top:bottom, left:right]


def box_contains_foreground(gt, box, image_height, image_width):
    return bool((gt[box_region(box, gt.shape, image_height, image_width)] > 128).any())


def matched_components(target, boxes, image_height, image_width):
    _, labels, stats, _ = cv2.connectedComponentsWithStats(target.astype(np.uint8), connectivity=8)
    areas = stats[:, cv2.CC_STAT_AREA]
    if np.count_nonzero(areas[1:] >= 16) < 2:
        return [None] * len(boxes)
    matched = []
    for box in boxes:
        region = box_region(box, target.shape, image_height, image_width)
        counts = np.bincount(labels[region].ravel(), minlength=len(stats))
        counts[0] = 0
        component = int(np.argmax(counts))
        covered = counts[component]
        adequate = (component > 0 and areas[component] >= 16 and covered >= .50 * areas[component]
                    and covered >= .80 * counts.sum())
        matched.append(labels == component if adequate else None)
    return matched


def get_negative_boxes(gt, pos_boxes, ratio=0.5, min_area=16, rng=None, max_try=30):
    """采样"负样本框"：框内几乎没有显著前景（模拟 MLLM 打在非显著区域的框）

    用途：教解码器在被喂到坏提示时输出接近空的掩码（提示拒绝能力）。
    尺寸从正样本框的尺寸分布抽取，保证与正样本同量纲。
    """
    rng = rng or random
    if ratio <= 0 or not pos_boxes:
        return []
    k = max(1, int(round(len(pos_boxes) * ratio)))
    H, W = gt.shape[:2]
    fg = (gt > 128)
    negs = []
    tries = 0
    while len(negs) < k and tries < max_try * k:
        tries += 1
        ref = pos_boxes[rng.randrange(len(pos_boxes))]
        w = (ref[2] - ref[0]) * rng.uniform(0.7, 1.4)
        h = (ref[3] - ref[1]) * rng.uniform(0.7, 1.4)
        if w < 8 or h < 8 or w > W or h > H:
            continue
        x1 = rng.uniform(0, W - w)
        y1 = rng.uniform(0, H - h)
        x2, y2 = x1 + w, y1 + h
        sub = fg[int(y1):int(y2), int(x1):int(x2)]
        if sub.size and sub.mean() < 0.01:      # 框内几乎没有显著前景
            negs.append([x1, y1, x2, y2])
    return negs


def iou_bin(pred_bin, gt_bin):
    inter = (pred_bin * gt_bin).sum()
    union = ((pred_bin + gt_bin) > 0).sum()
    return inter / union.clamp(min=1.0)


def boundary_weighted_loss(prob, gt):
    """BCE and soft IoU with extra weight near changes in the target mask."""
    local_mean = F.avg_pool2d(gt[None, None], 31, stride=1, padding=15,
                             count_include_pad=False)[0, 0]
    weight = 1 + 5 * (local_mean - gt).abs()
    bce = F.binary_cross_entropy(prob, gt, weight=weight, reduction="sum") / weight.sum()
    intersection = (weight * prob * gt).sum()
    union = (weight * (prob + gt - prob * gt)).sum()
    return bce + 1 - intersection / union.clamp(min=1e-6)


def tversky_loss(prob, gt, alpha=0.7, beta=0.3, smooth=1.0):
    """Tversky 损失：alpha 加权 FP、beta 加权 FN（alpha>beta → 更怕误检）

    依据：本文实测 Sα 对误检的敏感度远高于漏检（T2：多补一块假前景使 Sα 掉 10～30 点；
    漏掉 0.2% 的小目标几乎无感）。而 BCE + IoU 对 FP/FN 是对称的，与下游指标不匹配。
    """
    p = prob.reshape(-1)
    g = gt.reshape(-1)
    tp = (p * g).sum()
    fp = (p * (1 - g)).sum()
    fn = ((1 - p) * g).sum()
    return 1.0 - (tp + smooth) / (tp + alpha * fp + beta * fn + smooth)


def forward_box(model, predictor, box_np):
    """手动复刻 _predict 的 box 分支（绕过 @torch.no_grad），返回带梯度的 low_res logits"""
    mi, uc, lb, ub = predictor._prep_prompts(
        None, None, box_np, None, normalize_coords=True)
    box_coords = ub.reshape(-1, 2, 2)
    box_labels = torch.tensor([[2, 3]], dtype=torch.int, device=ub.device).repeat(
        box_coords.size(0), 1)
    sparse_emb, dense_emb = model.sam_prompt_encoder(
        points=(box_coords, box_labels), boxes=None, masks=None)
    idx = -1
    high_res = [feat[idx].unsqueeze(0) for feat in predictor._features["high_res_feats"]]
    image_embed = predictor._features["image_embed"][idx].unsqueeze(0)
    low_res, iou_pred, _, _ = model.sam_mask_decoder(
        image_embeddings=image_embed,
        image_pe=model.sam_prompt_encoder.get_dense_pe(),
        sparse_prompt_embeddings=sparse_emb,
        dense_prompt_embeddings=dense_emb,
        multimask_output=True,
        repeat_image=False,
        high_res_features=high_res,
    )
    return low_res, iou_pred


def set_image_with_grad(predictor, image):
    """The public set_image method has no_grad; retain the encoder graph here."""
    predictor.reset_predictor()
    predictor._orig_hw = [image.shape[:2]]
    input_image = predictor._transforms(image)[None, ...].to(predictor.device)
    backbone_out = predictor.model.forward_image(input_image)
    _, vision_feats, _, _ = predictor.model._prepare_backbone_features(backbone_out)
    if predictor.model.directly_add_no_mem_embed:
        vision_feats[-1] = vision_feats[-1] + predictor.model.no_mem_embed
    feats = [feat.permute(1, 2, 0).view(1, -1, *size)
             for feat, size in zip(vision_feats[::-1], predictor._bb_feat_sizes[::-1])][::-1]
    predictor._features = {"image_embed": feats[-1], "high_res_feats": feats[:-1]}
    predictor._is_image_set = True


def reflect_box(box, width, height, horizontal, vertical):
    x1, y1, x2, y2 = box
    if horizontal:
        x1, x2 = width - x2, width - x1
    if vertical:
        y1, y2 = height - y2, height - y1
    return x1, y1, x2, y2


def save_trainable(model, path):
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    if not any(p.requires_grad for p in model.image_encoder.parameters()):
        torch.save(model.sam_mask_decoder.state_dict(), path)
        return
    torch.save({"format": "ds_sod_stage4_v1",
                "state_dict": {n: p.detach().cpu() for n, p in model.named_parameters()
                               if p.requires_grad}}, path)


def jitter_mllm_box(box, width, height, rng):
    extent = box[2:] - box[:2]
    center = (box[:2] + box[2:]) / 2
    center += extent * [rng.uniform(-.05, .05), rng.uniform(-.05, .05)]
    half = extent * [rng.uniform(.9, 1.1), rng.uniform(.9, 1.1)] / 2
    return np.r_[np.maximum(0, center - half), np.minimum([width, height], center + half)]


def is_small_foreground(gt):
    return bool(0 < np.count_nonzero(gt > 128) <= .02 * gt.size)


def structure_loss(prob, target):
    """Differentiable object and region similarity on unnormalized probabilities."""
    pred, truth = prob[0, 0], target[0, 0]
    foreground = truth.bool()
    coords = foreground.nonzero()
    if not len(coords) or len(coords) == truth.numel():
        return (pred - truth).abs().mean()
    fraction = truth.mean()

    def object_score(values):
        mean = values.mean()
        std = (values.var(unbiased=False) + 1e-6).sqrt() - 1e-3
        return 2 * mean / (1 + mean.square() + std)

    obj = fraction * object_score(pred[foreground]) + (1 - fraction) * object_score(1 - pred[~foreground])
    cy, cx = (coords.float().mean(dim=0).round().long() + 1).tolist()
    height, width = truth.shape
    region = pred.new_zeros(())
    for top, bottom in ((0, cy), (cy, height)):
        for left, right in ((0, cx), (cx, width)):
            p, t = pred[top:bottom, left:right], truth[top:bottom, left:right]
            if not p.numel():
                continue
            p_mean, t_mean = p.mean(), t.mean()
            p_centered, t_centered = p - p_mean, t - t_mean
            covariance = (p_centered * t_centered).mean()
            denom = (p_mean.square() + t_mean.square()) * (p_centered.square() + t_centered.square()).mean()
            ssim = 4 * p_mean * t_mean * covariance / (denom + 1e-6)
            constant = (t_mean == 0) | (t_mean == 1)
            similarity = torch.where(constant, 1 - (p - t).abs().mean(), ssim)
            region = region + similarity * (p.numel() / truth.numel())
    return 1 - .5 * (obj + region)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--epochs", type=int, default=3)
    ap.add_argument("--limit", type=int, default=0, help="每 epoch 最多 N 张（冒烟用）")
    ap.add_argument("--lr", type=float, default=1e-4)
    ap.add_argument("--encoder_lr", type=float, default=1e-5)
    ap.add_argument("--encoder_stages", type=int, choices=(1, 2, 3, 4), default=1,
                    help="number of final Hiera stages to train; 4 trains the full trunk")
    ap.add_argument("--sam_checkpoint", help="override the original SAM2 model checkpoint path")
    ap.add_argument("--no_checkpoint", action="store_true",
                    help="measure training without writing a model checkpoint")
    ap.add_argument("--decoder_only", action="store_true",
                    help="matched control: freeze image encoder and neck")
    ap.add_argument("--init_decoder", default="", help="initial decoder-only checkpoint")
    ap.add_argument("--init_adapter", help="initial complete encoder and decoder adapter")
    ap.add_argument("--max_updates", type=int, default=0, help="stop after exactly this many optimizer updates")
    ap.add_argument("--checkpoint_updates", type=int, nargs="+", default=[],
                    help="save weights at these optimizer updates without interrupting training")
    ap.add_argument("--lr_decay_after", type=int, default=0,
                    help="reduce both learning rates after this many optimizer updates")
    ap.add_argument("--lr_decay_factor", type=float, default=.25, help="learning rate multiplier after the decay")
    ap.add_argument("--sync_flip", action="store_true", help="randomly reflect image, boxes and target together")
    ap.add_argument("--gamma_aug", action="store_true", help="apply a random gamma in [0.8, 1.25] to half the images")
    ap.add_argument("--mllm_box_jitter", action="store_true",
                    help="slightly shift and resize cached MLLM boxes on half the real-prompt updates")
    ap.add_argument("--jitter", type=float, default=0.1)
    ap.add_argument("--neg_ratio", type=float, default=0.0,
                    help="每图负样本框数 / 正样本框数（>0 时启用提示拒绝训练）")
    ap.add_argument("--neg_weight", type=float, default=1.0, help="负样本损失权重")
    ap.add_argument("--wrong_box_background_weight", type=float, default=0.0,
                    help="extra background BCE for synthetic wrong boxes, or background-only real MLLM boxes when mixing")
    ap.add_argument("--component_weight", type=float, default=0.,
                    help="extra per-prompt BCE-IoU against an unambiguously matched component")
    ap.add_argument("--component_supervision", choices=("bce_iou", "foreground", "quality"), default="bce_iou",
                    help="supervise component masks, foreground pixels, or candidate quality scores")
    ap.add_argument("--model", default="base_plus", choices=list(MODEL_FILES),
                    help="SAM2 模型：base_plus / large")
    ap.add_argument("--datasets", default="EORSSD,ORSSD,ORSI4199")
    ap.add_argument("--prompt_src", default="jitter", choices=["jitter", "real"],
                    help="jitter=GT框+抖动（旧）；real=真实 MLLM 框经验分布（含约半数错框）")
    ap.add_argument("--n_pos", type=int, default=1, help="real 模式下每图采样的命中型框数")
    ap.add_argument("--n_neg", type=int, default=1, help="real 模式下每图采样的错框数")
    ap.add_argument("--neg_spread", type=float, default=1.0,
                    help="real 模式下错框偏移量的缩放（1.0=真实分布；<1 更贴目标、>1 更远）")
    ap.add_argument("--prompt_stats", default="",
                    help="real 模式使用的经验分布文件（留空=默认测试集统计；"
                         "泄漏检验时可指向 dev 自己的统计）")
    ap.add_argument("--mllm_bank", help="training image MLLM prompt bank")
    ap.add_argument("--mllm_mix_ratio", type=float, default=0,
                    help="probability of replacing a synthetic prompt group with the real box group")
    ap.add_argument("--seed", type=int, default=42, help="随机种子（提示采样）")
    ap.add_argument("--loss", default="bce_iou", choices=["bce_iou", "boundary_bce_iou", "tversky", "bce_tversky"],
                    help="bce_iou=旧损失；tversky=只做 Tversky；bce_tversky=BCE+IoU+Tversky")
    ap.add_argument("--tv_alpha", type=float, default=0.7, help="Tversky FP 权重")
    ap.add_argument("--tv_beta", type=float, default=0.3, help="Tversky FN 权重")
    ap.add_argument("--tv_weight", type=float, default=1.0, help="bce_tversky 下 Tversky 项权重")
    ap.add_argument("--structure_weight", type=float, default=0., help="weight of the object and region structure loss")
    ap.add_argument("--small_foreground_weight", type=float, default=0.,
                    help="extra foreground BCE weight on images with at most 2%% foreground")
    ap.add_argument("--small_foreground_sampling", action="store_true",
                    help="give small-foreground images 2.5 times the sampling weight without replacement")
    ap.add_argument("--cand_rule", default="gt", choices=["gt", "score"],
                    help="候选选择规则：gt=按与GT的IoU选（旧，含真值泄漏）；score=SAM2自报分（与推理一致）")
    ap.add_argument("--epochs_per_img", type=int, default=1,
                    help="每图每 epoch 采样几组提示（real 模式下可加大以提升数据利用率）")
    ap.add_argument("--out", default="",
                    help="输出权重路径；留空则自动 adapter/mask_decoder_{model}_e{epochs}.pt")
    ap.add_argument("--manifest", default="", help="可选冻结manifest；提供时不扫描默认数据目录")
    ap.add_argument("--manifest_split", default="train", choices=["train", "dev"])
    ap.add_argument("--manifest_datasets", help="comma-separated dataset subset within the manifest split")
    ap.add_argument("--save_each_epoch", action="store_true", help="每个epoch保存独立检查点")
    args = ap.parse_args()
    checkpoint_updates = set(args.checkpoint_updates)
    if checkpoint_updates and (args.no_checkpoint or min(checkpoint_updates) <= 0
                               or (args.max_updates and max(checkpoint_updates) > args.max_updates)):
        ap.error("Checkpoint updates must be positive, within the update budget, and enable weight saving")
    if args.lr_decay_after < 0 or not 0 < args.lr_decay_factor <= 1:
        ap.error("Expected a nonnegative decay update and a learning rate multiplier in (0, 1]")
    if args.lr_decay_after and args.max_updates and args.lr_decay_after >= args.max_updates:
        ap.error("The decay update must precede the final update")
    if not 0 <= args.structure_weight < float("inf"):
        ap.error("--structure_weight must be finite and nonnegative")
    if not 0 <= args.small_foreground_weight < float("inf"):
        ap.error("--small_foreground_weight must be finite and nonnegative")
    if args.mllm_box_jitter and (not args.mllm_bank or not args.mllm_mix_ratio):
        ap.error("--mllm_box_jitter requires cached MLLM box groups")
    if args.wrong_box_background_weight < 0 or (args.wrong_box_background_weight and
            (args.prompt_src != "real" or (not args.mllm_mix_ratio and args.n_neg <= 0))):
        ap.error("Wrong-box background loss requires real sampling with wrong boxes or a training prompt bank")
    if args.epochs_per_img != 1:
        raise SystemExit("stage training requires --epochs_per_img 1")
    if args.init_adapter and args.init_decoder:
        ap.error("--init_adapter and --init_decoder are mutually exclusive")
    if args.sync_flip and args.prompt_src != "real":
        ap.error("--sync_flip currently requires --prompt_src real")
    if args.max_updates < 0 or (args.manifest_datasets and not args.manifest):
        ap.error("invalid update limit or manifest dataset subset")
    if not 0 <= args.mllm_mix_ratio <= 1:
        ap.error("--mllm_mix_ratio must be between 0 and 1")
    if args.mllm_mix_ratio and not (args.mllm_bank and args.manifest and args.prompt_stats
                                    and args.manifest_split == "train" and args.prompt_src == "real"):
        ap.error("MLLM mixing requires a training manifest, prompt bank and explicit training prompt stats")
    if args.component_weight < 0 or (args.component_weight and not args.mllm_mix_ratio):
        ap.error("Component supervision requires a training MLLM prompt bank")

    random.seed(args.seed)
    np.random.seed(args.seed)
    torch.manual_seed(args.seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(args.seed)

    CFG, CKPT = resolve_model(args.model)
    if args.sam_checkpoint:
        CKPT = args.sam_checkpoint
    if not args.out:
        args.out = str(ROOT / "ds_sod" / "runs" / "mllm" / "adapter" /
                       f"mask_decoder_{args.model}_e{args.epochs}.pt")

    pstats = None
    if args.prompt_src == "real":
        stats_path = Path(args.prompt_stats) if args.prompt_stats else PROMPT_STATS
        if not stats_path.is_absolute():
            stats_path = ROOT / stats_path
        if not stats_path.exists():
            raise SystemExit(f"[train] 缺少 {stats_path}，先跑 extract_prompt_stats.py")
        pstats = json.loads(stats_path.read_text("utf-8"))
        print(f"[train] 提示来源=real（{stats_path.name}：命中 {pstats['n_hit']} / "
              f"错框 {pstats['n_wrong']}，命中率 {pstats['hit_rate']*100:.1f}%）")

    if args.init_adapter:
        from predict_hybrid import load_predictor

        predictor = load_predictor(args.model, args.init_adapter, CKPT)
        model = predictor.model
    else:
        model = build_sam2(CFG, CKPT, device="cuda")
        if args.init_decoder:
            model.sam_mask_decoder.load_state_dict(torch.load(args.init_decoder, map_location="cuda"))
        predictor = SAM2ImagePredictor(model)
    trunk = model.image_encoder.trunk
    first_block = trunk.stage_ends[-args.encoder_stages - 1] + 1 if args.encoder_stages < 4 else 0
    for n, p in model.named_parameters():
        p.requires_grad = (n.startswith("sam_mask_decoder") or
                           (not args.decoder_only and (
                               n.startswith("image_encoder.neck") or
                               (args.encoder_stages == 4 and n.startswith("image_encoder.trunk.")) or
                               (n.startswith("image_encoder.trunk.blocks.") and
                                int(n.split(".")[3]) >= first_block))))
    trainable = [p for p in model.parameters() if p.requires_grad]
    train_scope = ("mask decoder only" if args.decoder_only else
                   f"Hiera final {args.encoder_stages} stage(s) + neck + mask decoder")
    print(f"[train] 模型 {args.model} | 可训练参数 {sum(p.numel() for p in trainable) / 1e6:.2f}M "
          f"（{train_scope}）")
    print(f"[train] 损失={args.loss} 提示来源={args.prompt_src} 候选规则={args.cand_rule}"
          + (f" Tversky(α={args.tv_alpha},β={args.tv_beta},w={args.tv_weight})"
             if args.loss in ("tversky", "bce_tversky") else ""))

    encoder_params = [p for n, p in model.named_parameters()
                      if p.requires_grad and n.startswith("image_encoder")]
    decoder_params = [p for n, p in model.named_parameters()
                      if p.requires_grad and n.startswith("sam_mask_decoder")]
    opt = torch.optim.AdamW([{"params": encoder_params, "lr": args.encoder_lr},
                             {"params": decoder_params, "lr": args.lr}])

    subset = set(args.manifest_datasets.split(",")) if args.manifest_datasets else None
    pairs = (collect_pairs_from_manifest(args.manifest, args.manifest_split, subset)
             if args.manifest else collect_pairs(args.datasets))
    if args.limit > 0:
        pairs = pairs[: args.limit]
    print(f"[train] 训练样本 {len(pairs)} 张（{args.manifest_datasets or args.datasets} 原图）")

    mllm_groups = {}
    if args.mllm_mix_ratio:
        from predict_hybrid import box_to_pixels

        mllm_groups = load_mllm_box_groups(args.manifest, args.mllm_bank)
        available = sum(bool(mllm_groups[f]) for f, _ in pairs)
        print(f"[train] raw MLLM box mix {args.mllm_mix_ratio:.0%}; "
              f"{available}/{len(pairs)} training images have raw boxes", flush=True)

    rng = random.Random(args.seed)
    mix_rng = random.Random(f"mllm-mix:{args.seed}")
    flip_rng = random.Random(f"sync-flip:{args.seed}")
    gamma_rng = random.Random(f"gamma-aug:{args.seed}")
    jitter_rng = random.Random(f"mllm-box-jitter:{args.seed}")
    sampling_rng = random.Random(f"small-foreground-sampling:{args.seed}")
    sampling_weights = {}
    if args.small_foreground_sampling:
        for image_path, gt_path in pairs:
            with Image.open(gt_path) as label:
                small = is_small_foreground(np.array(label.convert("L")))
            sampling_weights[image_path] = 2.5 if small else 1.
        total_small = sum(weight > 1 for weight in sampling_weights.values())
        if not total_small:
            raise ValueError("Training split contains no eligible small-foreground image")
        print(f"[train] small foreground pool: {total_small}/{len(pairs)} images", flush=True)
    gamma_levels = np.linspace(0, 1, 256)
    orientations = Counter()
    t0 = time.time()
    step = 0
    jitter_updates = 0
    small_foreground_updates = 0
    sampled_small_updates = 0
    wrong_box_updates = 0
    component_updates = 0
    component_pairs = 0
    total_steps = args.max_updates or len(pairs) * args.epochs * max(1, args.epochs_per_img)
    prog_file = Path(args.out).with_suffix(".progress.txt")
    prog_file.parent.mkdir(parents=True, exist_ok=True)

    def write_progress(ep, loss_val):
        el = time.time() - t0
        eta = (total_steps - step) / max(step, 1) * el if step > 0 else 0
        prog_file.write_text(
            f"epoch {ep}/{args.epochs} | step {step}/{total_steps} | "
            f"loss {loss_val:.4f} | elapsed {el / 60:.1f}min | ETA {eta / 60:.1f}min",
            encoding="utf-8")

    for ep in range(1, args.epochs + 1):
        rng.shuffle(pairs)
        if sampling_weights:
            pairs.sort(key=lambda pair: -math.log1p(-sampling_rng.random()) / sampling_weights[pair[0]])
        total_loss = 0.0
        n_valid = 0
        n_mllm = 0
        for f, gp in pairs:
            if args.max_updates and step >= args.max_updates:
                break
            gt = np.array(Image.open(gp).convert("L"))
            img = np.array(Image.open(f).convert("RGB"))
            if args.gamma_aug and gamma_rng.random() < .5:
                gamma = gamma_rng.uniform(.8, 1.25)
                img = np.rint(255 * gamma_levels ** gamma).astype(np.uint8)[img]
            H, W = img.shape[:2]
            view = flip_rng.randrange(4) if args.sync_flip else 0
            horizontal, vertical = bool(view & 1), bool(view & 2)
            axes = (slice(None, None, -1 if vertical else 1),
                    slice(None, None, -1 if horizontal else 1))
            set_image_with_grad(predictor, np.ascontiguousarray(img[axes]) if view else img)
            target = cv2.resize(gt, (256, 256), interpolation=cv2.INTER_NEAREST) > 128
            gt_lr = torch.from_numpy(
                target[axes].astype(np.float32)).to("cuda")
            emphasize_foreground = args.small_foreground_weight and target.any() and is_small_foreground(gt)

            for _rep in range(max(1, args.epochs_per_img)):
                using_actual = False
                # ---- 提示框：合成抖动 或 真实 MLLM 分布 ----
                if args.prompt_src == "real":
                    boxes, hits = get_real_boxes(
                        gt, pstats, rng, n_pos=args.n_pos, n_neg=args.n_neg,
                        spread=args.neg_spread)
                    # real 模式下负样本已包含在 boxes 里（错框的目标掩码自然为空），
                    # 因此不再额外走 neg_ratio 分支，避免同一个机制被计两次
                    use_extra_neg = False
                else:
                    boxes = get_boxes(gt, jitter=args.jitter, rng=rng)
                    use_extra_neg = args.neg_ratio > 0
                if not boxes:
                    continue
                if mllm_groups and args.wrong_box_background_weight:
                    hits = [True] * len(boxes)
                # Keep synthetic sampling and image shuffle on their original RNG stream.
                if mllm_groups and mix_rng.random() < args.mllm_mix_ratio:
                    actual = [box_to_pixels(box, H, W) for box in mllm_groups[f]]
                    actual = [box for box in actual if box[2] > box[0] and box[3] > box[1]]
                    if actual:
                        if args.mllm_box_jitter and jitter_rng.random() < .5:
                            actual = [jitter_mllm_box(box, W, H, jitter_rng) for box in actual]
                            jitter_updates += 1
                        boxes = actual
                        using_actual = True
                        n_mllm += 1
                        if args.wrong_box_background_weight:
                            hits = [box_contains_foreground(gt, box, H, W) for box in boxes]
                if view:
                    boxes = [reflect_box(box, W, H, horizontal, vertical) for box in boxes]

                probs, per_box_lr, quality_inputs = [], [], []
                for box in boxes:
                    box_np = np.array(box, dtype=np.float32)
                    low_res, iou_p = forward_box(model, predictor, box_np)
                    if args.component_weight and args.component_supervision == "quality":
                        quality_inputs.append((low_res[0].detach(), iou_p[0]))
                    p = torch.sigmoid(low_res[0])  # (3,256,256)
                    if args.cand_rule == "gt":
                        best = int(max(range(3), key=lambda i: iou_bin(
                            (p[i] > 0.5).float(), gt_lr).item()))
                    else:  # score：用 SAM2 自报 IoU 选候选，与推理时一致
                        best = int(torch.argmax(iou_p[0]).item())
                    probs.append(p[best])
                    per_box_lr.append(low_res[0][best])
                if not probs:
                    continue
                prob_union = torch.stack(probs).max(dim=0)[0]

                bce = F.binary_cross_entropy(prob_union, gt_lr)
                inter = (prob_union * gt_lr).sum()
                union = (prob_union + gt_lr - prob_union * gt_lr).sum()
                iou_loss = 1.0 - inter / union.clamp(min=1e-6)
                if args.loss == "bce_iou":
                    loss = bce + iou_loss
                elif args.loss == "boundary_bce_iou":
                    loss = boundary_weighted_loss(prob_union, gt_lr)
                elif args.loss == "tversky":
                    loss = tversky_loss(prob_union, gt_lr, args.tv_alpha, args.tv_beta)
                else:  # bce_tversky
                    loss = (bce + iou_loss
                            + args.tv_weight * tversky_loss(
                                prob_union, gt_lr, args.tv_alpha, args.tv_beta))

                if args.structure_weight:
                    structural = structure_loss(prob_union[None, None], gt_lr[None, None])
                    loss = loss + args.structure_weight * structural

                if emphasize_foreground:
                    foreground = prob_union[gt_lr.bool()]
                    loss = loss + args.small_foreground_weight * F.binary_cross_entropy(
                        foreground, torch.ones_like(foreground))
                    small_foreground_updates += 1

                if args.wrong_box_background_weight:
                    wrong_logits = [logits for logits, hit in zip(per_box_lr, hits) if not hit]
                    background = gt_lr == 0
                    if wrong_logits and background.any():
                        # Penalize false positives without treating true foreground as background.
                        background_logits = torch.stack(wrong_logits)[:, background]
                        loss = loss + args.wrong_box_background_weight * F.softplus(background_logits).mean()
                        wrong_box_updates += 1

                if args.component_weight and using_actual and len(boxes) > 1:
                    assigned = matched_components(target[axes], boxes, H, W)
                    losses = []
                    for index, component in enumerate(assigned):
                        if component is None:
                            continue
                        prob, logits = probs[index], per_box_lr[index]
                        truth = torch.from_numpy(component).to(prob.device)
                        if args.component_supervision == "quality":
                            candidate_logits, prediction = quality_inputs[index]
                            masks = candidate_logits > 0
                            intersection = (masks & truth).sum(dim=(-2, -1))
                            union = (masks | truth).sum(dim=(-2, -1)).clamp(min=1)
                            losses.append(F.mse_loss(prediction, (intersection / union).to(prediction.dtype)))
                            continue
                        if args.component_supervision == "foreground":
                            losses.append(F.softplus(-logits[truth]).mean())
                            continue
                        truth = truth.to(prob.dtype)
                        intersection = (prob * truth).sum()
                        union = (prob + truth - prob * truth).sum().clamp(min=1e-6)
                        losses.append(F.binary_cross_entropy(prob, truth) + 1 - intersection / union)
                    if losses:
                        loss = loss + args.component_weight * torch.stack(losses).mean()
                        component_updates += 1
                        component_pairs += len(losses)

                # ---- 负样本：教解码器在被喂到坏提示时输出空掩码 ----
                if use_extra_neg:
                    negs = get_negative_boxes(gt, boxes, ratio=args.neg_ratio, rng=rng)
                    if negs:
                        zeros = torch.zeros_like(gt_lr)
                        neg_losses = []
                        for nb in negs:
                            low_res, _ = forward_box(model, predictor,
                                                     np.array(nb, dtype=np.float32))
                            pn = torch.sigmoid(low_res[0])
                            # 候选选择：训练时对负样本取"最像前景"的候选（最难的一个）
                            hardest = int(max(range(3), key=lambda i: pn[i].mean().item()))
                            pn = pn[hardest]
                            # 空目标下 IoU 项无梯度，改用 BCE + 面积惩罚
                            neg_losses.append(F.binary_cross_entropy(pn, zeros) + pn.mean())
                        loss = loss + args.neg_weight * torch.stack(neg_losses).mean()

                opt.zero_grad()
                loss.backward()
                if step == 0 and encoder_params:
                    encoder_grad = sum(p.grad is not None and torch.isfinite(p.grad).all().item()
                                       and p.grad.abs().sum().item() > 0 for p in encoder_params)
                    print(f"[train] encoder tensors with nonzero finite grad: {encoder_grad}/{len(encoder_params)}", flush=True)
                    if encoder_grad == 0:
                        raise RuntimeError("encoder gradient did not reach final stage")
                opt.step()

                step += 1
                if step in checkpoint_updates:
                    step_path = Path(args.out).with_suffix(f".step{step}.pt")
                    save_trainable(model, step_path)
                    print(f"[train] saved update {step}: {step_path}", flush=True)
                if sampling_weights and sampling_weights[f] > 1:
                    sampled_small_updates += 1
                if args.lr_decay_after and step == args.lr_decay_after:
                    for group in opt.param_groups:
                        group["lr"] *= args.lr_decay_factor
                    print(f"[train] step {step}: learning rates now {[group['lr'] for group in opt.param_groups]}",
                          flush=True)
                if args.sync_flip:
                    orientations[view] += 1
                total_loss += loss.item()
                n_valid += 1
                if step % 25 == 0:
                    write_progress(ep, loss.item())
                    print(f"  step {step}/{total_steps} ep {ep} loss {loss.item():.4f} "
                          f"({time.time() - t0:.0f}s)", flush=True)
        write_progress(ep, total_loss / max(1, n_valid))
        print(f"[train] epoch {ep}/{args.epochs} avg_loss "
              f"{total_loss / max(1, n_valid):.4f}", flush=True)
        if mllm_groups:
            print(f"[train] epoch {ep}: raw MLLM prompts used on {n_mllm}/{n_valid} updates", flush=True)
        if args.save_each_epoch and not args.no_checkpoint:
            epoch_path = Path(args.out).with_name(f"{Path(args.out).stem}.epoch{ep}.pt")
            epoch_path.parent.mkdir(parents=True, exist_ok=True)
            save_trainable(model, epoch_path)
            print(f"[train] epoch {ep} 检查点 -> {epoch_path}", flush=True)
        if args.max_updates and step >= args.max_updates:
            break

    if args.max_updates and step != args.max_updates:
        raise RuntimeError(f"Expected {args.max_updates} optimizer updates, completed {step}")
    if args.max_updates:
        print(f"[train] completed exactly {step} optimizer updates", flush=True)
    if args.mllm_box_jitter:
        if not jitter_updates:
            raise RuntimeError("No cached MLLM box group was augmented")
        print(f"[train] MLLM box jitter applied on {jitter_updates}/{step} updates", flush=True)
    if args.small_foreground_weight:
        if not small_foreground_updates:
            raise RuntimeError("No eligible small-foreground sample was seen")
        print(f"[train] small foreground loss applied on {small_foreground_updates}/{step} updates", flush=True)
    if sampling_weights:
        print(f"[train] sampled small-foreground images on {sampled_small_updates}/{step} updates", flush=True)
    if args.wrong_box_background_weight:
        if wrong_box_updates == 0:
            raise RuntimeError("Wrong-box background loss was never applied")
        print(f"[train] wrong-box background loss applied on {wrong_box_updates}/{step} updates "
              f"(weight={args.wrong_box_background_weight:g})", flush=True)
    if args.component_weight:
        if not component_pairs:
            raise RuntimeError("Component supervision was never applied")
        print(f"[train] component supervision: {component_pairs} pairs over {component_updates}/{step} updates "
              f"(mode={args.component_supervision}, weight={args.component_weight:g})", flush=True)
    if args.sync_flip:
        print(f"[train] sync flip updates (original, horizontal, vertical, 180°): "
              f"{[orientations[i] for i in range(4)]}", flush=True)
    Path(args.out).parent.mkdir(parents=True, exist_ok=True)
    if not args.no_checkpoint:
        save_trainable(model, args.out)
    print(f"[train] peak allocated VRAM {torch.cuda.max_memory_allocated() / 1024**3:.2f} GiB")
    print(f"[train] peak reserved VRAM {torch.cuda.max_memory_reserved() / 1024**3:.2f} GiB")
    if args.no_checkpoint:
        print(f"[train] {train_scope} 显存试跑完成")
    else:
        print(f"[train] 完成，{train_scope} 权重 -> {args.out}")


if __name__ == "__main__":
    main()

# -*- coding: utf-8 -*-
"""DS-SOD-Hybrid 推理：SAM2 提示 → 像素级 soft 掩码

读提示库（bank_to_prompts.py 产物），对每个 box/point 提示调用 SAM2：
multimask 多候选 → 按 score 选最佳 → 该候选 logits 上采样 + sigmoid → 软掩码；
多实例并集（max）→ 显著图 PNG(0-255)。
用法：
  python scripts/predict_hybrid.py --prompts banks/sam2_prompts.json \
      --img_dir ORSSD/Image-test --out_dir runs/mllm/hybrid-b/ORSSD/maps
"""
import argparse
import json
import sys
import time
from pathlib import Path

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


def box_to_pixels(box, H, W, expand=0.0):
    x, y, w, h = box
    ex, ey = w * expand / 2, h * expand / 2
    x, y = x - ex, y - ey
    w, h = w + 2 * ex, h + 2 * ey
    x, y = max(0.0, x), max(0.0, y)
    w, h = min(1000.0 - x, w), min(1000.0 - y, h)
    return np.array([x / 1000 * W, y / 1000 * H,
                     (x + w) / 1000 * W, (y + h) / 1000 * H])


def point_to_pixels(pt, H, W):
    return np.array([[pt[0] / 1000 * W, pt[1] / 1000 * H]])


def soft_from_logits(logits, k, H, W):
    """候选 k 的 logits → 上采样 + sigmoid → soft 掩码 [0,1] H×W"""
    lk = torch.from_numpy(np.asarray(logits[k], dtype=np.float32))[None, None]
    return torch.sigmoid(
        F.interpolate(lk, size=(H, W), mode="bilinear",
                      align_corners=False))[0, 0].cpu().numpy()


def load_predictor(model_name, adapter=None, sam_checkpoint=None):
    cfg, checkpoint = resolve_model(model_name)
    predictor = SAM2ImagePredictor(build_sam2(cfg, sam_checkpoint or checkpoint, device="cuda"))
    if adapter:
        state = torch.load(adapter, map_location="cuda")
        if isinstance(state, dict) and state.get("format") == "ds_sod_stage4_v1":
            missing, unexpected = predictor.model.load_state_dict(state["state_dict"], strict=False)
            if unexpected:
                raise RuntimeError(f"Unexpected stage checkpoint keys: {unexpected[:5]}")
            if not missing:
                raise RuntimeError("Stage checkpoint unexpectedly contains the full SAM2 state")
        else:
            predictor.model.sam_mask_decoder.load_state_dict(state)
        print(f"[hybrid] 已加载适配器: {adapter}")
    return predictor


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--prompts", required=True)
    ap.add_argument("--img_dir", required=True)
    ap.add_argument("--out_dir", required=True)
    ap.add_argument("--limit", type=int, default=0)
    ap.add_argument("--dataset", default="", help="按 key 前缀过滤（如 ORSSD/EORSSD/ORSI4199）")
    ap.add_argument("--model", default="base_plus", choices=list(MODEL_FILES),
                    help="SAM2 模型：base_plus / large")
    ap.add_argument("--adapter", default="", help="训练好的 mask decoder 权重（R3 适配器）")
    ap.add_argument("--sam-checkpoint", help="override the original SAM2 checkpoint path")
    ap.add_argument("--multimask", action="store_true", default=True)
    ap.add_argument("--box_expand", type=float, default=0.0,
                    help="box 外扩比例（0.1 = 外扩 10 个百分点，帮 SAM2 抓全目标）")
    args = ap.parse_args()

    prompts = json.loads(Path(args.prompts).read_text(encoding="utf-8"))["images"]
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    predictor = load_predictor(args.model, args.adapter, args.sam_checkpoint)

    img_dir = Path(args.img_dir)
    keys = sorted(prompts.keys())
    if args.dataset:
        keys = [k for k in keys if k.startswith(args.dataset + "/")]
    if args.limit > 0:
        keys = keys[: args.limit]

    t0 = time.time()
    n_done = 0
    for key in keys:
        rec = prompts[key]
        stem = Path(key).name
        img_path = img_dir / stem
        if not img_path.exists():
            # 尝试同名不同扩展名
            for ext in (".jpg", ".png"):
                if (img_dir / f"{Path(stem).stem}{ext}").exists():
                    img_path = img_dir / f"{Path(stem).stem}{ext}"
                    break
        if not img_path.exists():
            print(f"  [warn] 图像缺失 {key}，跳过")
            continue
        img = np.asarray(Image.open(img_path).convert("RGB"))
        H, W = img.shape[:2]
        if rec.get("none") or not rec["prompts"]:
            S = np.zeros((H, W), dtype=np.float32)
        else:
            predictor.set_image(img)
            out = np.zeros((H, W), dtype=np.float32)
            for p in rec["prompts"]:
                if p["type"] == "box":
                    box = box_to_pixels(p["box"], H, W, expand=args.box_expand)
                    masks, scores, logits = predictor.predict(
                        point_coords=None, point_labels=None, box=box,
                        multimask_output=True)
                else:  # point
                    pt = point_to_pixels(p["point"], H, W)
                    masks, scores, logits = predictor.predict(
                        point_coords=pt, point_labels=np.array([1]),
                        box=None, multimask_output=True)
                k = int(np.argmax(scores))
                soft = soft_from_logits(logits, k, H, W)
                out = np.maximum(out, soft)
            S = out
        # 守卫：退化框（贴边被裁剪为零面积）可能让 SAM2 返回 NaN，统一按 0 处理
        S = np.nan_to_num(np.asarray(S, dtype=np.float32), nan=0.0, posinf=1.0, neginf=0.0)
        S = np.clip(S, 0.0, 1.0)
        Image.fromarray((S * 255).astype(np.uint8)).save(out_dir / f"{Path(stem).stem}.png")
        n_done += 1
        if n_done % 100 == 0:
            print(f"  [{n_done}/{len(keys)}] {key} ({time.time() - t0:.0f}s)")

    print(f"[hybrid] 完成 {n_done} 张，耗时 {time.time() - t0:.0f}s")


if __name__ == "__main__":
    main()

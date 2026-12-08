# -*- coding: utf-8 -*-
"""提取真实 MLLM 框的形态与命中统计 → 用于"训练提示分布对齐"训练

动机：T1 已证明「训练提示分布 ≠ 推理提示分布」是最大的一处可修正损失（抖动 0.1→0.3 值
+3.30 点）。但 T1 只把**合成**抖动调大，用的是"以 GT 框为中心的松框"，而真实 MLLM 框还包含
**选错目标**（32%）、**偏离中心**、**长宽比失配**、**置信度分层**等结构性偏差。本脚本把
这些偏差量化成经验分布，供 train_adapter.py --prompt_src real 重采样。

对每个 MLLM 框，找同图中与之 IoU 最大的 GT 连通域，记录：
  hit        : best IoU ≥ 0.5（框确实框住了某个目标）
  dx, dy     : 框中心相对该连通域中心的偏移，以连通域边长归一化
  sw, sh     : 框边长 / 连通域边长
  ar         : 框长宽比 / 连通域长宽比
  conf       : MLLM 自报置信度
  box_area   : 框面积占比、gt_area : 目标面积占比
与"GT 框 + 抖动"的对照也一并输出，便于看清差异有多大。

用法：
  python scripts/extract_prompt_stats.py --out ds_sod/banks/prompt_stats.json
"""
import argparse
import json
import sys
from pathlib import Path

import numpy as np
import yaml
from PIL import Image

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "ds_sod" / "scripts"))
from progress_io import ProgressWriter  # noqa: E402

BANK = ROOT / "ds_sod" / "banks" / "sam2_prompts.json"


def gt_components(gt, min_area=16):
    import cv2
    n, lab, stats, _ = cv2.connectedComponentsWithStats(
        (gt > 128).astype(np.uint8), connectivity=8)
    out = []
    for i in range(1, n):
        x, y, w, h, a = stats[i]
        if a < min_area:
            continue
        out.append((float(x), float(y), float(w), float(h), float(a)))
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--bank", default=str(BANK))
    ap.add_argument("--datasets", default="ORSSD,EORSSD,ORSI4199")
    ap.add_argument("--out", default="ds_sod/banks/prompt_stats.json")
    ap.add_argument("--split", default="test", choices=["test", "train"],
                    help="test=官方测试集；train=训练集（dev 50 属于训练集）")
    ap.add_argument("--state", default="ds_sod/runs/mllm/_t2_progress.json")
    ap.add_argument("--manifest", default="",
                    help="可选manifest；提供时只统计其中指定split的记录，并使用记录内GT路径")
    ap.add_argument("--manifest_split", default="train", choices=["train", "dev"])
    args = ap.parse_args()

    bank = json.loads(Path(args.bank).read_text("utf-8"))["images"]
    ds_list = [d.strip() for d in args.datasets.split(",") if d.strip()]
    gt_by_key = {}
    if args.manifest:
        manifest_path = Path(args.manifest)
        if not manifest_path.is_absolute():
            manifest_path = ROOT / manifest_path
        manifest = json.loads(manifest_path.read_text("utf-8"))
        selected_records = [
            record for record in manifest["records"]
            if record["split"] == args.manifest_split and record["dataset"] in ds_list
        ]
        for record in selected_records:
            if record.get("official_split") != "train":
                raise RuntimeError(f"manifest包含官方测试记录：{record['id']}")
            key = f"{record['dataset']}/{record['filename']}"
            if key in gt_by_key:
                raise RuntimeError(f"manifest提示键冲突：{key}")
            gt_by_key[key] = ROOT / record["gt_path"]
        missing_keys = sorted(set(gt_by_key) - set(bank))
        if missing_keys:
            raise RuntimeError(f"提示库缺少{len(missing_keys)}条manifest记录：{missing_keys[:10]}")
        keys = sorted(gt_by_key)
    else:
        cfg = yaml.safe_load((ROOT / "ds_sod" / "configs" / "default.yaml").read_text("utf-8"))
        manifest_path = None
        keys = [k for k in sorted(bank) if k.split("/")[0] in ds_list]

    pw = ProgressWriter(ROOT / args.state, stage="PSTATS",
                        task="提取真实 MLLM 框经验分布", total=len(keys), unit="图")
    pos, neg = [], []
    n_box = 0
    n_no_ref = 0          # 落在"无 GT 连通域"图上的框数（不计入形态分布）
    t0 = __import__("time").time()
    for i, key in enumerate(keys, 1):
        ds = key.split("/")[0]
        stem = Path(key).stem
        gt_p = gt_by_key.get(key)
        if gt_p is None:
            gt_p = (Path(cfg["data"][ds]["train_gt" if args.split == "train" else "test_gt"])
                    / f"{stem}.png")
        if not gt_p.exists():
            continue
        gt = np.array(Image.open(gt_p).convert("L"))
        H, W = gt.shape
        comps = gt_components(gt)
        for p in (bank[key].get("prompts") or []):
            if p.get("type") != "box":
                continue
            bx, by, bw, bh = p["box"]
            x1, y1 = bx / 1000 * W, by / 1000 * H
            w, h = bw / 1000 * W, bh / 1000 * H
            conf = float(p.get("confidence") or 0.0)
            n_box += 1
            # 找 IoU 最大的 GT 连通域
            best = None
            for (gx, gy, gw, gh, ga) in comps:
                ix = max(0.0, min(x1 + w, gx + gw) - max(x1, gx))
                iy = max(0.0, min(y1 + h, gy + gh) - max(y1, gy))
                inter = ix * iy
                union = w * h + gw * gh - inter
                iou = inter / union if union > 0 else 0.0
                if best is None or iou > best[0]:
                    best = (iou, gx, gy, gw, gh, ga)
            if best is None:
                # 该图没有任何 GT 连通域（空标注图），无参照物 → dx/sw/sh 等形态量
                # 无法定义（历史测试库恰好没有这种图，故此处从未暴露）。
                # 这类框不进入形态分布：它们描述的是"标注为空"，不是 MLLM 的框形态。
                n_no_ref += 1
                continue
            iou, gx, gy, gw, gh, ga = best
            rec = {
                "iou": round(float(iou), 4),
                "dx": round(float((x1 + w / 2 - (gx + gw / 2)) / max(gw, 1)), 4),
                "dy": round(float((y1 + h / 2 - (gy + gh / 2)) / max(gh, 1)), 4),
                "sw": round(float(w / max(gw, 1)), 4),
                "sh": round(float(h / max(gh, 1)), 4),
                "ar_box": round(float(w / max(h, 1e-6)), 4),
                "ar_gt": round(float(gw / max(gh, 1e-6)), 4),
                "conf": conf,
                "box_area": round(float(w * h / (W * H)), 6),
                "gt_area": round(float(ga / (W * H)), 6),
            }
            (pos if iou >= 0.5 else neg).append(rec)
        if i % 100 == 0 or i == len(keys):
            pw.update(i, __import__("time").time() - t0, note=f"{key} · 框 {n_box}")

    def summ(rows, name, fields):
        if not rows:
            return {"name": name, "n": 0}
        out = {"name": name, "n": len(rows)}
        for f in fields:
            v = np.asarray([r[f] for r in rows], dtype=float)
            out[f] = {"mean": round(float(v.mean()), 4),
                      "p10": round(float(np.percentile(v, 10)), 4),
                      "p50": round(float(np.percentile(v, 50)), 4),
                      "p90": round(float(np.percentile(v, 90)), 4)}
        return out

    fields = ["dx", "dy", "sw", "sh", "ar_box", "ar_gt", "conf", "box_area", "gt_area"]
    res = {
        "provenance": {"bank": str(Path(args.bank).resolve()),
                       "split": args.split, "datasets": ds_list,
                       "manifest": str(manifest_path) if manifest_path else None,
                       "manifest_split": args.manifest_split if manifest_path else None,
                       "record_count": len(keys)},
        "n_box": n_box, "n_hit": len(pos), "n_wrong": len(neg),
        "n_no_ref": n_no_ref,
        "hit_rate": round(len(pos) / max(len(pos) + len(neg), 1), 4),
        "hit": summ(pos, "命中框(IoU>=0.5)", fields),
        "wrong": summ(neg, "选错/偏移框", fields),
        "raw": {"hit": pos, "wrong": neg},
    }
    Path(args.out).parent.mkdir(parents=True, exist_ok=True)
    Path(args.out).write_text(json.dumps(res, ensure_ascii=False, indent=1), encoding="utf-8")
    pw.finish(note=f"{n_box} 框：命中 {len(pos)}（{res['hit_rate']*100:.1f}%）")
    for s in (res["hit"], res["wrong"]):
        print(f"\n== {s['name']} n={s['n']} ==")
        for f in fields:
            if f in s:
                d = s[f]
                print(f"  {f:9s} mean={d['mean']:>8.3f}  p10={d['p10']:>8.3f}  "
                      f"p50={d['p50']:>8.3f}  p90={d['p90']:>8.3f}")
    print(f"\n[pstats] -> {args.out}")


if __name__ == "__main__":
    main()

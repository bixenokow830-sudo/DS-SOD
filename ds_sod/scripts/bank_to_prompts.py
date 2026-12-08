# -*- coding: utf-8 -*-
"""H0-3 提示词提取器：掩码库 / 试点结果 → SAM2 提示库

从 pass2_clean 提取 SAM2 提示（归一化 [0,1000] 坐标，推理时再转像素）：
  polygon → 包围盒 [x, y, w, h]
  box     → 原样 [x, y, w, h]
  point   → 点提示 [x, y]（标签 1 = 前景）
每个提示保留 category / confidence（供 H3-2 多候选掩码筛选用）。
用法：
  python scripts/bank_to_prompts.py                                # 默认 mask_bank.json
  python scripts/bank_to_prompts.py --source runs/mllm/pilot/results.jsonl --out banks/pilot_prompts.json
"""
import argparse
import json
import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[2]
BANK = PROJECT_ROOT / "ds_sod" / "banks" / "mask_bank.json"
OUT = PROJECT_ROOT / "ds_sod" / "banks" / "sam2_prompts.json"


def instance_to_prompt(inst, with_polygon=False):
    """一个实例 → 一个提示 dict"""
    geo = inst.get("geometry")
    conf = inst.get("confidence", 1.0)
    cat = inst.get("category", "")
    if geo == "polygon":
        if with_polygon:
            return {"type": "polygon", "polygon": [list(p) for p in inst["polygon"]],
                    "category": cat, "confidence": conf}
        xs = [p[0] for p in inst["polygon"]]
        ys = [p[1] for p in inst["polygon"]]
        x, y = min(xs), min(ys)
        w, h = max(xs) - x, max(ys) - y
        return {"type": "box", "box": [x, y, w, h], "category": cat,
                "confidence": conf}
    if geo == "box":
        return {"type": "box", "box": list(inst["box"]), "category": cat,
                "confidence": conf}
    if geo == "point":
        return {"type": "point", "point": list(inst["point"]), "category": cat,
                "confidence": conf}
    return None


def load_records(path: Path):
    """兼容 JSON dict（含 images 键）与 JSONL（每行一条记录）"""
    text = path.read_text(encoding="utf-8").strip()
    try:
        data = json.loads(text)
        return data["images"] if "images" in data else data
    except json.JSONDecodeError:
        pass
    # JSONL
    recs = {}
    for line in text.splitlines():
        line = line.strip()
        if not line:
            continue
        r = json.loads(line)
        recs[r["key"]] = r
    return recs


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--source", default=str(BANK))
    ap.add_argument("--out", default=str(OUT))
    ap.add_argument("--with_polygon", action="store_true",
                    help="多边形实例保留顶点（供 SAM2 mask 提示变体）")
    args = ap.parse_args()
    images = load_records(Path(args.source))
    prompts = {}
    n_prompts = 0
    n_none = 0
    for key, rec in images.items():
        if rec.get("status") != "ok":
            continue
        insts = rec["pass2_clean"]["instances"]
        plist = []
        for inst in insts:
            p = instance_to_prompt(inst, with_polygon=args.with_polygon)
            if p is not None:
                plist.append(p)
        prompts[key] = {"prompts": plist, "none": not plist,
                        "n": len(plist)}
        n_prompts += len(plist)
        if not plist:
            n_none += 1
    out = {"meta": {"source": Path(args.source).name}, "images": prompts}
    Path(args.out).write_text(json.dumps(out, ensure_ascii=False), encoding="utf-8")
    print(f"[prompts] {len(prompts)} 张图 -> {args.out}")
    print(f"[prompts] 提示总数 {n_prompts}（平均 {n_prompts / max(1, len(prompts)):.2f}/图）"
          f" | none 图 {n_none}")


if __name__ == "__main__":
    main()

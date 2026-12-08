# -*- coding: utf-8 -*-
"""DS-SOD v2 全量掩码库构建（任务 V1-1，方案 A：三数据集测试集 2999 张）

每图：Pass1 PromptGen → Pass2 MaskGen（携带 Pass1 文本）→ validate_geometry
工程要求：断点续跑（mask_bank_progress.json）、失败重试（call_vision_json 内 3 次）、
并发（mllm.workers）、花费监控（usage 回调 → 精确 token 计费，超预算自动暂停）、日志。

用法：
  python scripts/build_mask_bank.py                       # 方案 A：测试集全量
  python scripts/build_mask_bank.py --limit 20            # 小批量验证
  python scripts/build_mask_bank.py --dry_run             # 不调 API 验证管线
  python scripts/build_mask_bank.py --train               # +训练集原始图（方案 B）
  python scripts/build_mask_bank.py --max_cost_usd 30     # 预算线（默认 32）
"""
import argparse
import json
import re
import sys
import threading
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import yaml

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "utils"))

from rasterize import validate_geometry  # noqa: E402
from llm import (PROMPTGEN_PROMPT, SYSTEM_V2,  # noqa: E402
                 build_maskgen_prompt, call_vision_json)

PROJECT_ROOT = Path(__file__).resolve().parents[2]
BANK = PROJECT_ROOT / "ds_sod" / "banks" / "mask_bank.json"
PROGRESS = PROJECT_ROOT / "ds_sod" / "banks" / "mask_bank_progress.json"
AUG_SUFFIX_RE = re.compile(r"(_(90|180|270|fl|fl90|fl180|fl270))\.(jpg|png)$", re.I)

PRICE_IN = 0.15 / 1e6   # 输入 $/token（flash 非高峰）
PRICE_OUT = 0.6 / 1e6   # 输出 $/token

# ---- dry-run 假应答 ----
DRY_PASS1 = {"reasoning": "dry-run", "salient_instances": [], "challenge_tags": ["none"]}
DRY_PASS2 = {"instances": [], "none": True}


def base_name(fname: str) -> str:
    return AUG_SUFFIX_RE.sub(lambda m: "." + m.group(3), fname)


def collect_images(cfg, include_train: bool, train_per_ds: int = 0) -> list:
    """[(dataset_key, filename, path)]。方案 A：仅测试集；--train：追加训练集原始图（去增强）

    train_per_ds > 0 时，每个数据集只取前 N 张训练原图（用于构建均衡的训练侧提示库）。
    """
    items = []
    for ds, dkey in (("ORSSD", "ORSSD"), ("EORSSD", "EORSSD"), ("ORSI4199", "ORSI4199")):
        dcfg = cfg["data"][dkey]
        test_dir = Path(dcfg["test_img"])
        files = sorted(list(test_dir.glob("*.jpg")) + list(test_dir.glob("*.png")))
        for f in files:
            items.append((ds, f.name, f))
        if include_train:
            train_dir = Path(dcfg["train_img"])
            seen = set()
            n_ds = 0
            for f in sorted(list(train_dir.glob("*.jpg")) + list(train_dir.glob("*.png"))):
                b = base_name(f.name)
                if b not in seen:
                    seen.add(b)
                    items.append((ds, b, train_dir / b))
                    n_ds += 1
                    if train_per_ds > 0 and n_ds >= train_per_ds:
                        break
    return items


def process_image(item, mcfg, dry_run, usage):
    """单图 Pass1→Pass2→校验；usage=[in_tokens, out_tokens, lock]；记录每图 tokens"""
    ds, name, path = item

    def cb(u):
        with usage[2]:
            usage[0] += getattr(u, "prompt_tokens", 0) or 0
            usage[1] += getattr(u, "completion_tokens", 0) or 0

    with usage[2]:
        t_in0, t_out0 = usage[0], usage[1]
    rec = {"key": f"{ds}/{name}", "file": name, "dataset": ds, "dry_run": dry_run}
    p1 = DRY_PASS1 if dry_run else call_vision_json(
        path, PROMPTGEN_PROMPT, max_tokens=mcfg["max_tokens"],
        system=SYSTEM_V2, usage_cb=cb)
    if p1 is None:
        rec["status"] = "failed_pass1"
        return rec
    p2 = DRY_PASS2 if dry_run else call_vision_json(
        path, build_maskgen_prompt(p1), max_tokens=mcfg["max_tokens"],
        system=SYSTEM_V2, usage_cb=cb)
    with usage[2]:
        rec["in_tokens"] = usage[0] - t_in0
        rec["out_tokens"] = usage[1] - t_out0
    if p2 is None:
        rec.update(status="failed_pass2", pass1=p1)
        return rec
    cleaned, issues = validate_geometry(p2)
    rec.update(
        status="ok",
        pass1=p1,
        pass2_raw=p2,
        pass2_clean=cleaned,
        issues=issues,
        n_instances=len(cleaned["instances"]),
        none=bool(cleaned["none"]),
    )
    return rec


def load_progress(path=PROGRESS):
    if path.exists():
        try:
            return json.loads(path.read_text(encoding="utf-8"))
        except Exception:
            pass
    return {"images": {}}


def save_progress(prog, path=PROGRESS):
    path.write_text(json.dumps(prog, ensure_ascii=False), encoding="utf-8")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--limit", type=int, default=0, help="只处理前 N 张")
    ap.add_argument("--dry_run", action="store_true")
    ap.add_argument("--train", action="store_true", help="追加训练集原始图（方案 B）")
    ap.add_argument("--train_per_ds", type=int, default=0,
                    help="每数据集只取前 N 张训练原图（构建均衡训练侧提示库；0=全部）")
    ap.add_argument("--max_cost_usd", type=float, default=32.0, help="累计费用预算线")
    ap.add_argument("--max_tokens", type=int, default=0,
                    help="覆盖 mllm.max_tokens（V1-3 重试失败图时加大思考预算）")
    ap.add_argument("--out", default="", help="输出 bank 路径（留空=默认 mask_bank.json）")
    ap.add_argument("--progress", default="",
                    help="断点续跑文件（留空=默认 mask_bank_progress.json）。"
                         "构建训练集提示库时必须另行指定，避免污染测试库的进度文件")
    args = ap.parse_args()

    cfg = yaml.safe_load(
        (PROJECT_ROOT / "ds_sod" / "configs" / "default.yaml").read_text(encoding="utf-8"))
    mcfg = dict(cfg["mllm"])
    if args.max_tokens > 0:
        mcfg["max_tokens"] = args.max_tokens
        print(f"[bank] max_tokens 覆盖为 {args.max_tokens}")
    items = collect_images(cfg, args.train, args.train_per_ds)
    # train_per_ds 已对训练侧定量，此时 --limit 不再截断（否则只会截到测试集部分）
    if args.limit > 0 and args.train_per_ds == 0:
        items = items[: args.limit]

    bank_path = Path(args.out) if args.out else BANK
    if not bank_path.is_absolute():
        bank_path = PROJECT_ROOT / bank_path
    prog_path = Path(args.progress) if args.progress else PROGRESS
    if not prog_path.is_absolute():
        prog_path = PROJECT_ROOT / prog_path

    prog = load_progress(prog_path)
    done = prog["images"]
    # 已完成（status=ok）跳过；失败图每次续跑重试
    todo = [it for it in items if f"{it[0]}/{it[1]}" not in done
            or done[f"{it[0]}/{it[1]}"].get("status") != "ok"]
    print(f"[bank] total={len(items)} done={len(items) - len(todo)} todo={len(todo)} "
          f"dry_run={args.dry_run} train={args.train} workers={mcfg['workers']} "
          f"budget=${args.max_cost_usd:.0f}")

    usage = [0, 0, threading.Lock()]  # [in_tokens, out_tokens, lock]
    t0 = time.time()
    n_ok = n_fail = 0

    def cost():
        with usage[2]:
            return usage[0] * PRICE_IN + usage[1] * PRICE_OUT

    with ThreadPoolExecutor(max_workers=mcfg["workers"]) as ex:
        for i in range(0, len(todo), 25):
            chunk = todo[i:i + 25]
            for rec in ex.map(lambda it: process_image(it, mcfg, args.dry_run, usage),
                              chunk):
                if rec.get("status") == "ok":
                    n_ok += 1
                else:
                    n_fail += 1
                done[rec["key"]] = rec
                save_progress(prog, prog_path)
            c = cost()
            print(f"  [{min(i + 25, len(todo))}/{len(todo)}] ok={n_ok} fail={n_fail} "
                  f"cost=${c:.2f} elapsed={time.time() - t0:.0f}s")
            if c >= args.max_cost_usd:
                print(f"[bank] 达到预算线 ${args.max_cost_usd:.0f}，暂停。"
                      f"续跑：再次运行本脚本")
                break
            time.sleep(mcfg["interval_s"])

    # ---- 落盘最终 bank ----
    bank = {
        "meta": {
            "model": mcfg["model"],
            "template_version": mcfg["template_version"],
            "system": mcfg["system"],
            "max_tokens": mcfg["max_tokens"],
            "scope": "test" if not args.train else "test+train-originals",
            "generated": time.strftime("%Y-%m-%d %H:%M:%S"),
            "price_in": PRICE_IN, "price_out": PRICE_OUT,
        },
        "images": done,
    }
    bank_path.write_text(json.dumps(bank, ensure_ascii=False), encoding="utf-8")
    ok = [r for r in done.values() if r.get("status") == "ok"]
    by_ds = {}
    for r in ok:
        by_ds.setdefault(r["dataset"], [0, 0])
        by_ds[r["dataset"]][0] += 1
        if r["n_instances"] == 0 and not r.get("none"):
            by_ds[r["dataset"]][1] += 1
    print("\n[bank] 汇总")
    print(f"  图片总数 : {len(done)}（ok {len(ok)} / fail {n_fail + sum(1 for r in done.values() if r.get('status') != 'ok') - n_fail}）")
    print(f"  解析成功率 : {len(ok)}/{len(done)} = {len(ok) / max(1, len(done)):.1%}")
    for ds, (n, _z) in sorted(by_ds.items()):
        print(f"    {ds}: ok {n}")
    if ok:
        insts = [r["n_instances"] for r in ok]
        print(f"  平均实例数 : {sum(insts) / len(insts):.2f}")
        print(f"  none 图    : {sum(1 for r in ok if r['none'])}/{len(ok)}")
    with usage[2]:
        it, ot = usage[0], usage[1]
    print(f"  tokens     : in {it:,} out {ot:,}")
    print(f"  估算费用   : ${it * PRICE_IN + ot * PRICE_OUT:.2f}（不含此前试点）")
    print(f"  耗时       : {time.time() - t0:.0f}s")
    fails = [k for k, r in done.items() if r.get("status") != "ok"]
    if fails:
        (bank_path.parent / "mask_bank_failed.txt").write_text(
            "\n".join(fails), encoding="utf-8")
        print(f"  失败清单   : {len(fails)} 张 → banks/mask_bank_failed.txt")
    print(f"[bank] 产出：{bank_path}")
    print(f"[bank] 进度文件：{prog_path}")


if __name__ == "__main__":
    main()

"""Freeze a train-only holdout and score the matched DS-SOD ablation."""

import argparse
import hashlib
import json
import subprocess
import sys
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np
from PIL import Image

ROOT = Path(__file__).resolve().parents[2]
DATASETS = ("ORSSD", "EORSSD", "ORSI4199")
SEEDS = (42, 43)
METHODS = ("decoder", "stage4")


def save_json(path, data):
    temp = path.with_suffix(".tmp")
    temp.write_text(json.dumps(data, ensure_ascii=False, indent=2), encoding="utf-8")
    temp.replace(path)


def image_group(path):
    with Image.open(path) as image:
        pixels = np.array(image.convert("RGB"))
    # Group exact decoded copies, including rotations and reflections.
    variants = (np.rot90(pixels, k) for k in range(4))
    return min(hashlib.sha256(f"{variant.shape}:".encode() + variant.tobytes()).hexdigest()
               for rotated in variants for variant in (rotated, rotated[:, ::-1]))


def prepare(run, bank_path, exclude_dev=()):
    from train_backbone_stage import collect_pairs

    manifest_path = run / "manifest.json"
    if manifest_path.exists():
        raise FileExistsError(manifest_path)
    run.mkdir(parents=True, exist_ok=True)
    bank = json.loads(bank_path.read_text(encoding="utf-8"))["images"]
    groups = defaultdict(list)
    records = []
    for dataset in DATASETS:
        for image, gt in collect_pairs(dataset):
            key = f"{dataset}/{image.name}"
            if key not in bank:
                raise ValueError(f"Missing train prompt: {key}")
            record = {
                "id": key, "dataset": dataset, "filename": image.name,
                "image_path": str(image.relative_to(ROOT)), "gt_path": str(gt.relative_to(ROOT)),
                "official_split": "train", "split": "train", "group": image_group(image),
            }
            records.append(record)
            groups[record["group"]].append(record)
    if len(records) != 4000 or len({row["id"] for row in records}) != len(records):
        raise ValueError("Expected 4000 unique original training records")

    totals = Counter(row["dataset"] for row in records)
    targets = {ds: round(totals[ds] * 0.1) for ds in DATASETS}
    excluded = Counter()
    protocol = {"salt": "ds-sod-holdout-v1"}
    if exclude_dev:
        current_ids = {row["id"] for row in records}
        ids, checksums = set(), []
        for previous_path in exclude_dev:
            previous = previous_path.read_bytes()
            previous_ids = {row["id"] for row in json.loads(previous)["records"] if row["split"] == "dev"}
            if not previous_ids or not previous_ids <= current_ids or ids & previous_ids:
                raise ValueError(f"Invalid or overlapping previous holdout: {previous_path}")
            ids.update(previous_ids)
            checksums.append(hashlib.sha256(previous).hexdigest())
        for rows in groups.values():
            if any(row["id"] in ids for row in rows):
                for row in rows:
                    row["split"] = "excluded"
                    excluded[row["dataset"]] += 1
        if len(checksums) == 1:
            protocol = {"salt": "ds-sod-fallback-confirm-v1",
                        "excluded_dev_manifest_sha256": checksums[0]}
        else:
            protocol = {"salt": "ds-sod-deep-confirm-v1", "excluded_dev_manifest_sha256": checksums}
    held = Counter()
    salt = protocol["salt"]
    for group in sorted(groups, key=lambda key: hashlib.sha256(f"{salt}:{key}".encode()).digest()):
        rows = groups[group]
        if rows[0]["split"] == "excluded":
            continue
        counts = Counter(row["dataset"] for row in rows)
        if all(held[ds] + n <= targets[ds] for ds, n in counts.items()):
            for row in rows:
                row["split"] = "dev"
            held.update(counts)
    if dict(held) != targets:
        raise ValueError(f"Grouped holdout could not meet quotas: {held} vs {targets}")
    dev = {row["id"]: bank[row["id"]] for row in records if row["split"] == "dev"}
    save_json(run / "dev_prompts.json", {"images": dev})
    save_json(manifest_path, {"protocol": protocol, "records": records})
    print("train", {ds: totals[ds] - held[ds] - excluded[ds] for ds in DATASETS},
          "dev", dict(held), "excluded", dict(excluded))
    print("manifest SHA256", hashlib.sha256(manifest_path.read_bytes()).hexdigest())


def evaluate(run, adapter, tag, model="base_plus", sam_checkpoint=None):
    sys.path.insert(0, str(ROOT / "ds_sod"))
    from metrics import cal_mae, cal_smeasure

    rows = json.loads((run / "manifest.json").read_text(encoding="utf-8"))["records"]
    result = {}
    for ds in DATASETS:
        selected = [row for row in rows if row["split"] == "dev" and row["dataset"] == ds]
        maps = run / tag / ds / "maps"
        image_dir = (ROOT / selected[0]["image_path"]).parent
        command = [
            sys.executable, str(ROOT / "ds_sod/scripts/predict_hybrid.py"),
            "--prompts", str(run / "dev_prompts.json"), "--img_dir", str(image_dir),
            "--out_dir", str(maps), "--dataset", ds, "--adapter", str(adapter), "--model", model,
        ]
        if sam_checkpoint:
            command.extend(("--sam-checkpoint", str(sam_checkpoint)))
        subprocess.run(command, check=True, cwd=ROOT)
        expected = {Path(row["filename"]).stem + ".png" for row in selected}
        if {path.name for path in maps.glob("*.png")} != expected:
            raise ValueError(f"Incomplete or unexpected maps for {tag}/{ds}")
        result[ds] = {}
        for row in selected:
            with Image.open(ROOT / row["gt_path"]) as gt_image:
                gt = np.array(gt_image.convert("L"))
            with Image.open(maps / (Path(row["filename"]).stem + ".png")) as pred_image:
                gray = pred_image.convert("L")
                if gray.size != (gt.shape[1], gt.shape[0]):
                    gray = gray.resize((gt.shape[1], gt.shape[0]))
                pred = np.array(gray)
            result[ds][row["id"]] = {"S": float(cal_smeasure(pred, gt)), "MAE": float(cal_mae(pred, gt))}
        print(ds, len(selected), np.mean([value["S"] for value in result[ds].values()]), flush=True)
    save_json(run / tag / "metrics.json", result)


def summarize(run, candidate="stage4", reference="decoder", summary_file="summary.json"):
    rng = np.random.default_rng(20261109)
    scores = {}
    for seed in SEEDS:
        for method in (reference, candidate):
            tag = f"{method}_s{seed}"
            scores[tag] = json.loads((run / tag / "metrics.json").read_text(encoding="utf-8"))
    summary = {"scores": {
        tag: {ds: {metric: float(np.mean([row[metric] for row in by_ds[ds].values()]))
                   for metric in ("S", "MAE")} for ds in DATASETS}
        for tag, by_ds in scores.items()
    }}
    for by_ds in summary["scores"].values():
        by_ds["macro_S"] = float(np.mean([by_ds[ds]["S"] for ds in DATASETS]))

    observed, sampled = [], []
    for ds in DATASETS:
        keys = sorted(scores[f"{reference}_s42"][ds])
        if any(set(by_ds[ds]) != set(keys) for by_ds in scores.values()):
            raise ValueError(f"Unpaired results for {ds}")
        delta = np.mean([
            [scores[f"{candidate}_s{seed}"][ds][key]["S"] - scores[f"{reference}_s{seed}"][ds][key]["S"]
             for key in keys] for seed in SEEDS
        ], axis=0)
        observed.append(float(delta.mean()))
        sampled.append(delta[rng.integers(len(keys), size=(10000, len(keys)))].mean(axis=1))
    summary["paired_macro_S"] = {
        "delta": float(np.mean(observed)),
        "ci95": np.percentile(np.mean(sampled, axis=0), [2.5, 97.5]).tolist(),
        "bootstrap": "10000 draws, paired by image, stratified by dataset, averaged over fixed seeds",
    }
    save_json(run / summary_file, summary)
    print(json.dumps(summary, indent=2), flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("action", choices=("prepare", "evaluate", "summarize"))
    parser.add_argument("--run", type=Path, required=True)
    parser.add_argument("--bank", type=Path)
    parser.add_argument("--exclude-dev", type=Path, action="append", default=[],
                        help="exclude prior dev groups from training and evaluation; may be repeated")
    parser.add_argument("--adapter", type=Path)
    parser.add_argument("--model", default="base_plus", choices=("base_plus", "large"))
    parser.add_argument("--sam-checkpoint", type=Path)
    parser.add_argument("--tag")
    parser.add_argument("--candidate", default="stage4")
    parser.add_argument("--reference", default="decoder")
    parser.add_argument("--summary-file", default="summary.json")
    args = parser.parse_args()
    if args.action == "prepare":
        prepare(args.run.resolve(), args.bank, args.exclude_dev)
    elif args.action == "evaluate":
        evaluate(args.run.resolve(), args.adapter.resolve(), args.tag, args.model, args.sam_checkpoint)
    else:
        summarize(args.run.resolve(), args.candidate, args.reference, args.summary_file)

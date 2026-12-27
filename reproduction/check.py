"""Offline consistency checks for the frozen DS-SOD experiment (standard library only)."""
from pathlib import Path
import csv
import hashlib
import json
from statistics import mean

DATA = Path(__file__).resolve().parent


def read(name):
    return json.loads((DATA / name).read_text(encoding="utf8"))


def main():
    for line in (DATA / "SHA256SUMS").read_text().splitlines():
        digest, name = line.split()
        if hashlib.sha256((DATA / name).read_bytes()).hexdigest() != digest:
            raise ValueError("Checksum mismatch: " + name)
    scores = read("scores.json")
    if scores.keys() != read("sam2_prompts.json")["images"].keys():
        raise ValueError("Score and prompt identifiers differ")
    records = read("manifest.json")["records"]
    train = {r["id"] for r in records if r["split"] == "train" and r["official_split"] == "train"}
    gate = set(read("training_split.json")["training_ids"])
    if len(train) != 2800 or len(gate) != 2785 or not gate <= train or train.intersection(scores):
        raise ValueError("Unexpected split membership")
    if not train <= read("sam2_prompts_train.json")["images"].keys():
        raise ValueError("Missing training prompts")
    with (DATA / "metrics.csv").open(encoding="utf-8-sig") as f:
        table = {r["Dataset"]: r for r in csv.DictReader(f) if r["Method"] == "Guarded"}
    values, errors = [], []
    for ds, stage, count in [("ORSSD", "orssd", 200), ("EORSSD", "eorssd", 600),
                             ("ORSI-4199", "official", 2199)]:
        items = [r["selective_adapter"] for k, r in scores.items()
                 if k.startswith(ds.replace("-", "") + "/")]
        if len(items) != count:
            raise ValueError(ds)
        _, _, f, e = read(stage + "-curves.json")["guarded"]
        checks = dict(S=mean(r["S"] for r in items), MAE=mean(r["MAE"] for r in items),
                      Fmax=max(f), Fmean=mean(f), Emax=max(e), Emean=mean(e))
        for key, value in checks.items():
            if abs(value - float(table[ds][key])) > 5.01e-7:
                raise ValueError((ds, key, value))
        print(ds, count, checks)
        values.append(checks["S"])
        errors.append(checks["MAE"])
    print("Macro S: %.6f" % mean(values))
    print("Macro MAE: %.6f" % mean(errors))


if __name__ == "__main__":
    main()


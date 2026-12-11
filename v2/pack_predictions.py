"""Pack per-image corruption predictions into compact archives for public release.

The full robust_preds/*.npz files (class probabilities, ~860 MB) are not versioned. This script keeps the
evidence needed to recompute every corruption metric from per-image predictions: for each run/condition it
stores y_pred (uint8) aligned to one shared sample_id/y_true order, plus the true-class probability (float16)
so that qualitative selections can be re-derived.

Run from the repository root:  python -m v2.pack_predictions
Outputs: results_v2/robust_ypred/{protocol,revision2}.npz and a SHA-256 manifest.
Self-check: macro-F1 recomputed from the packed arrays must match the per-condition CSVs to 1e-12.
"""
import csv
import hashlib
import os
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
SOURCES = {
    "protocol": ROOT / "results_v2/robust_preds",
    "revision2": ROOT / "results_v2/revision2/robust_preds",
}
OUT = ROOT / "results_v2/robust_ypred"


def macro_f1(y_true, y_pred, labels):
    f1 = []
    for c in labels:
        tp = np.sum((y_pred == c) & (y_true == c))
        fp = np.sum((y_pred == c) & (y_true != c))
        fn = np.sum((y_pred != c) & (y_true == c))
        f1.append(0.0 if tp == 0 else 2 * tp / (2 * tp + fp + fn))
    return float(np.mean(f1))


def pack(name, folder):
    files = sorted(folder.glob("*.npz"))
    keys, preds, ptrue = [], [], []
    sample_id = y_true = None
    for f in files:
        z = np.load(f, allow_pickle=False)
        sid, yt = z["sample_id"].astype(str), z["y_true"].astype(np.int64)
        if sample_id is None:
            sample_id, y_true = sid, yt
        assert np.array_equal(sid, sample_id) and np.array_equal(yt, y_true), f
        keys.append(f.stem)
        preds.append(z["y_pred"].astype(np.uint8))
        ptrue.append(z["prob"][np.arange(len(yt)), yt].astype(np.float16))
    run_id = np.array([k.split("__")[0] for k in keys])
    condition = np.array([k.split("__")[1] for k in keys])
    out = OUT / f"{name}.npz"
    np.savez_compressed(out, sample_id=sample_id, y_true=y_true.astype(np.uint8), run_id=run_id, condition=condition,
                        y_pred=np.stack(preds), p_true=np.stack(ptrue))
    return out, len(keys)


def self_check():
    labels = list(range(43))
    rows = {}
    for path in (ROOT / "results_v2/aggregate/robustness.csv", ROOT / "results_v2/revision2/robustness_revision2.csv"):
        with open(path, encoding="utf8") as f:
            for r in csv.DictReader(f):
                rows[(r["run_id"], r["condition"])] = float(r["macro_f1"])
    checked, worst = 0, 0.0
    for name in SOURCES:
        z = np.load(OUT / f"{name}.npz")
        yt = z["y_true"].astype(np.int64)
        for i, (rid, cond) in enumerate(zip(z["run_id"], z["condition"])):
            ref = rows.get((str(rid), str(cond)))
            if ref is None:
                continue
            worst = max(worst, abs(macro_f1(yt, z["y_pred"][i].astype(np.int64), labels) - ref))
            checked += 1
    assert worst < 1e-12, worst
    return checked, worst


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    manifest = []
    for name, folder in SOURCES.items():
        out, n = pack(name, folder)
        manifest.append((out.name, n, hashlib.sha256(out.read_bytes()).hexdigest()))
        print(f"packed {n} run/condition arrays -> {out.relative_to(ROOT)}")
    checked, worst = self_check()
    with open(OUT / "MANIFEST.csv", "w", encoding="utf8", newline="") as f:
        w = csv.writer(f)
        w.writerow(["file", "arrays", "sha256"])
        w.writerows(manifest)
    print(f"self-check: {checked} arrays matched the CSV macro-F1 (max abs diff {worst:.2e})")


if __name__ == "__main__":
    main()

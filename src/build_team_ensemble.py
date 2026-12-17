"""Compare fold-safe team models and write checked Kaggle CSV files.

Run after the probability exporters.  This script never submits to Kaggle.
"""
from __future__ import annotations

import csv
import hashlib
import json
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "data/raw"
PROB = ROOT / "results/final/probabilities"
OUT = ROOT / "results/final"


def read_csv(path):
    with path.open(encoding="utf-8-sig", newline="") as handle:
        return list(csv.DictReader(handle))


def sha256(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def load(name, split, ids, truth=None):
    path = PROB / f"{name}_{split}.npz"
    with np.load(path) as archive:
        saved = archive["ids"].astype(str)
        if len(saved) != len(set(saved)) or set(saved) != set(ids):
            raise ValueError(f"ID mismatch: {path}")
        index = {item: i for i, item in enumerate(saved)}
        order = np.array([index[item] for item in ids])
        probability = archive["prob"][order].astype(np.float64)
        if truth is not None:
            labels = archive["truth"] if "truth" in archive.files else archive["target"]
            if not np.array_equal(labels[order], truth):
                raise ValueError(f"Target mismatch: {path}")
    if probability.shape != (len(ids), 30) or not np.isfinite(probability).all():
        raise ValueError(f"Invalid probabilities: {path}")
    if (probability < 0).any() or not np.allclose(probability.sum(1), 1, atol=1e-4):
        raise ValueError(f"Probabilities are not normalized: {path}")
    return probability


def ba(y, prediction):
    return float(np.mean([(prediction[y == cls] == cls).mean() for cls in range(30)]))


def paired_group_interval(y, base, candidate, groups, seed=1043):
    """Resample bouquets, not individual crops, when comparing predictions."""
    unique, inverse = np.unique(groups, return_inverse=True)
    rng = np.random.default_rng(seed)
    differences = []
    for _ in range(2000):
        weight = np.bincount(rng.integers(len(unique), size=len(unique)),
                             minlength=len(unique))[inverse]
        support = np.bincount(y, weights=weight, minlength=30)
        if (support == 0).any():
            continue
        def weighted_ba(prediction):
            correct = np.bincount(y, weights=weight * (prediction == y), minlength=30)
            return (correct / support).mean()
        differences.append(weighted_ba(candidate) - weighted_ba(base))
    return np.quantile(differences, [.025, .975]).tolist()


def write_submission(path, ids, probability):
    predicted = probability.argmax(1)
    if not (len(ids) == 676 and len(set(ids)) == 676 and
            np.all((0 <= predicted) & (predicted < 30))):
        raise ValueError("Invalid Kaggle submission")
    with path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.writer(handle, lineterminator="\n")
        writer.writerow(("Id", "Target"))
        writer.writerows(zip(ids, predicted))


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    val = [r for r in read_csv(DATA / "train.csv") if int(r["fold"]) == 0]
    val_ids = [r["Id"] for r in val]
    truth = np.array([int(r["Target"]) for r in val])
    template = read_csv(DATA / "sample_submission.csv")
    test_ids = [r["Id"] for r in template]
    if set(test_ids) != {r["Id"] for r in read_csv(DATA / "test.csv")}:
        raise ValueError("Test IDs differ from Kaggle template")
    names = ["resnet50", "resnet18", "anton", "vika"]
    available = [n for n in names if (PROB / f"{n}_validation.npz").exists()
                 and (PROB / f"{n}_test.npz").exists()]
    if available[:2] != names[:2]:
        raise ValueError("Both original scratch-trained models are required")
    val_prob = {name: load(name, "validation", val_ids, truth) for name in available}
    test_prob = {name: load(name, "test", test_ids) for name in available}
    recipes = {
        "sergey": ["resnet50", "resnet18"],
        **({"sergey_anton": ["resnet50", "resnet18", "anton"]} if "anton" in available else {}),
        **({"sergey_vika": ["resnet50", "resnet18", "vika"]} if "vika" in available else {}),
        **({"all_team": available} if len(available) == 4 else {}),
    }
    scores = {}
    files = {}
    for recipe, members in recipes.items():
        prob = np.mean([val_prob[name] for name in members], axis=0)
        scores[recipe] = {"balanced_accuracy": ba(truth, prob.argmax(1)),
                          "accuracy": float(np.mean(truth == prob.argmax(1))),
                          "members": members}
        output = OUT / f"submission_{recipe}.csv"
        write_submission(output, test_ids, np.mean([test_prob[name] for name in members], axis=0))
        files[recipe] = {"path": str(output.relative_to(ROOT)), "sha256": sha256(output)}
    # A tiny gain on a repeatedly used development fold is weak evidence.  A
    # teammate model must improve BA by at least 0.01 to replace the baseline.
    baseline_ba = scores["sergey"]["balanced_accuracy"]
    qualifying = [name for name in scores if scores[name]["balanced_accuracy"] >= baseline_ba + .01]
    best = max(qualifying, key=lambda name: scores[name]["balanced_accuracy"]) if qualifying else "sergey"
    bouquet = {r["Id"]: r["bouquet_id"] for r in read_csv(DATA / "train_crop_bouquets.csv")}
    groups = np.array([bouquet[item] for item in val_ids])
    base_prediction = np.mean([val_prob[name] for name in recipes["sergey"]], axis=0).argmax(1)
    for name, members in recipes.items():
        prediction = np.mean([val_prob[item] for item in members], axis=0).argmax(1)
        scores[name]["delta_vs_sergey"] = scores[name]["balanced_accuracy"] - baseline_ba
        scores[name]["delta_group_bootstrap_ci95"] = paired_group_interval(
            truth, base_prediction, prediction, groups)
    write_submission(OUT / "submission_best.csv", test_ids,
                     np.mean([test_prob[name] for name in recipes[best]], axis=0))
    weights = {p.name: sha256(p) for p in (ROOT / "weights/final").glob("*.pt")}
    report = {"held_out_fold": 0, "rows": len(val), "test_rows": len(test_ids),
              "selection": "Keep the validated ResNet-50 + ResNet-18 pair unless a fixed teammate recipe improves fold-0 BA by at least 0.01; then choose the best qualifying recipe",
              "best_recipe": best, "scores": scores, "submissions": files,
              "best_submission_sha256": sha256(OUT / "submission_best.csv"),
              "checkpoint_sha256": weights,
              "warning": "Fold 0 has been used for model selection; public/private Kaggle quality is unknown."}
    (OUT / "ensemble_report.json").write_text(json.dumps(report, ensure_ascii=False, indent=2) + "\n")
    print(json.dumps({"best": best, "scores": scores, "best_sha256": report["best_submission_sha256"]},
                     ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()

"""Evaluate Small CNN Objectness on audited, bouquet-held-out v4 reviews."""
from __future__ import annotations

import argparse
import json
from collections import Counter
from pathlib import Path

import numpy as np
import torch
from torch.utils.data import DataLoader

from core import DEFAULT_DB, ROOT, Lab, now
from train_models import ManifestDataset, SmallObjectness


def control_records(lab):
    rows = [r for r in lab.v4_reviews() if r["bouquet_id"] in lab.control
            and r["objectness_label"] in ("plant", "background")]
    records = [{"source_image": lab.composition[r["bouquet_id"]]["image_path"],
                "crop_path": None, "current_bbox": json.loads(r["bbox"])} for r in rows]
    labels = np.asarray([int(r["objectness_label"] == "plant") for r in rows], dtype=np.int64)
    return rows, records, labels


def metrics(labels, probabilities, threshold=.5):
    predictions = probabilities >= threshold
    tp = int(np.sum((labels == 1) & predictions))
    fp = int(np.sum((labels == 0) & predictions))
    tn = int(np.sum((labels == 0) & ~predictions))
    fn = int(np.sum((labels == 1) & ~predictions))
    tpr = tp / (tp + fn) if tp + fn else 0.
    tnr = tn / (tn + fp) if tn + fp else 0.
    return {"tp": tp, "fp": fp, "tn": tn, "fn": fn,
            "balanced_accuracy": (tpr + tnr) / 2,
            "precision": tp / (tp + fp) if tp + fp else 0.,
            "recall": tpr,
            "f1": 2 * tp / (2 * tp + fp + fn) if 2 * tp + fp + fn else 0.}


def evaluate_checkpoint(lab, path, records, labels, device):
    checkpoint = torch.load(path, map_location="cpu", weights_only=False)
    if checkpoint.get("metadata", {}).get("architecture") != "small_cnn":
        raise ValueError(f"Independent control evaluation requires small_cnn: {path}")
    model = SmallObjectness()
    model.load_state_dict(checkpoint["model"])
    model.to(device).eval()
    loader = DataLoader(ManifestDataset(lab, records, labels.tolist()), batch_size=48,
                        shuffle=False, num_workers=2)
    chunks = []
    with torch.inference_mode():
        for x, _ in loader:
            chunks.append(torch.sigmoid(model(x.to(device))).cpu().numpy())
    return np.concatenate(chunks)


def evaluate(lab, paths):
    rows, records, labels = control_records(lab)
    if not len(rows):
        raise ValueError("No audited control reviews")
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    results = []
    for path in paths:
        probabilities = evaluate_checkpoint(lab, path, records, labels, device)
        results.append({"checkpoint": str(path), **metrics(labels, probabilities)})
    return {"created_at": now(), "protocol": "Audited v4 binary labels on inner control bouquets; Small CNN trained from scratch; fixed threshold 0.5; no threshold tuning",
            "control_bouquets": len({r["bouquet_id"] for r in rows}),
            "control_samples": len(rows), "labels": dict(Counter(r["objectness_label"] for r in rows)),
            "models": results, "selection_warning": "Selected review proposals are not a representative localization test set."}


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--all", action="store_true", help="Evaluate all saved Small CNN checkpoints")
    parser.add_argument("--output", type=Path)
    args = parser.parse_args()
    lab = Lab(ROOT, DEFAULT_DB)
    directory = lab.db_path.parent / "models"
    paths = sorted(directory.glob("objectness_iteration_*.pt")) if args.all else sorted(directory.glob("objectness_iteration_*.pt"))[-1:]
    report = evaluate(lab, paths)
    if args.output:
        args.output.write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps(report, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()

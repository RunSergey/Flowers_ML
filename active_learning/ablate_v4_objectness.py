"""Paired first-pass test of the v4 binary labels in one dataset version."""
from __future__ import annotations

import argparse
import hashlib
import json
import random
import tempfile
from pathlib import Path

import numpy as np
import torch
from torch import nn

from core import DEFAULT_DB, ROOT, Lab, now
from evaluate_objectness import evaluate
from train_models import SmallObjectness, _fit, _loader


def train_and_evaluate(lab, manifest, include_v4, device, seed):
    torch.manual_seed(seed)
    random.seed(seed)
    np.random.seed(seed)
    records = [r for r in manifest if include_v4 or r.get("annotation_source") != "v4_reviewed.csv"]
    background = [r for r in records if r["review_status"] == "background"]
    plant = [r for r in records if r["label_source"] in
             ("original", "human_confirmed", "human_corrected", "human_new")
             and r["review_status"] != "background"]
    labels = [1.] * len(plant) + [0.] * len(background)
    model = SmallObjectness()
    weight = torch.tensor(min(20., len(plant) / max(1, len(background))), device=device)
    loss = _fit(model, _loader(lab, plant + background, labels, 32), device,
                lambda out, y: nn.functional.binary_cross_entropy_with_logits(
                    out, y.float(), pos_weight=1 / weight), epochs=1, lr=5e-4)
    with tempfile.TemporaryDirectory(prefix="flowers_lab_ablation_") as directory:
        path = Path(directory) / "model.pt"
        torch.save({"model": model.cpu().state_dict(), "metadata": {"architecture": "small_cnn"}}, path)
        control = evaluate(lab, [path])["models"][0]
    return {"positives": len(plant), "background": len(background), "train_loss": loss,
            "control": {k: v for k, v in control.items() if k != "checkpoint"}}


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--version", type=int, default=12)
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()
    lab = Lab(ROOT, DEFAULT_DB)
    path = lab.db_path.parent / f"dataset_v{args.version:04d}.jsonl"
    manifest = [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines()]
    torch.set_num_threads(3)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    without = train_and_evaluate(lab, manifest, False, device, args.seed)
    with_v4 = train_and_evaluate(lab, manifest, True, device, args.seed)
    report = {"created_at": now(), "dataset_version": args.version,
              "manifest_sha256": hashlib.sha256(path.read_bytes()).hexdigest(),
              "seed": args.seed, "protocol": "Same Small CNN, one epoch, same seed and training settings; audited v4 controls held out by bouquet",
              "v4_records": sum(r.get("annotation_source") == "v4_reviewed.csv" for r in manifest),
              "without_v4": without, "with_v4": with_v4,
              "balanced_accuracy_delta": with_v4["control"]["balanced_accuracy"] - without["control"]["balanced_accuracy"],
              "limitation": "81 actively selected control crops on 22 bouquets; result does not measure image-level detection or species classification"}
    output = lab.db_path.parent / f"v4_ablation_dataset_v{args.version:04d}_seed{args.seed}.json"
    output.write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps(report, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()

"""Train a non-active v4-augmented Objectness candidate from a DB snapshot."""
from __future__ import annotations

import json
import sqlite3
import tempfile
from pathlib import Path

import torch
from torch import nn

from core import DEFAULT_DB, ROOT, Lab, now
from evaluate_objectness import evaluate
from train_models import SmallObjectness, _fit, _loader


def main():
    torch.manual_seed(42)
    torch.set_num_threads(3)
    with tempfile.TemporaryDirectory(prefix="flowers_lab_v4_trial_") as directory:
        snapshot = Path(directory) / "lab.sqlite3"
        source = sqlite3.connect(DEFAULT_DB)
        destination = sqlite3.connect(snapshot)
        source.backup(destination)
        source.close()
        destination.close()
        lab = Lab(ROOT, snapshot)
        current = lab.active_iteration()
        version = lab.build_dataset(current["id"])
        manifest = [json.loads(line) for line in Path(version["manifest_path"]).read_text().splitlines()]
        background = [r for r in manifest if r["review_status"] == "background"]
        plant = [r for r in manifest if r["label_source"] in
                 ("original", "human_confirmed", "human_corrected", "human_new")
                 and r["review_status"] != "background"]
        records = plant + background
        labels = [1.] * len(plant) + [0.] * len(background)
        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        model = SmallObjectness()
        weight = torch.tensor(min(20., len(plant) / max(1, len(background))), device=device)
        loss = _fit(model, _loader(lab, records, labels, 32), device,
                    lambda out, y: nn.functional.binary_cross_entropy_with_logits(
                        out, y.float(), pos_weight=1 / weight), epochs=1, lr=5e-4)
        checkpoint = ROOT / "active_learning/state/models/objectness_v4_augmented_trial.pt"
        checkpoint.parent.mkdir(parents=True, exist_ok=True)
        metadata = {"architecture": "small_cnn", "trial": True, "promoted": False,
                    "source_iteration": current["id"] - 1, "positives": len(plant),
                    "confirmed_background": len(background), "loss": loss,
                    "v4_imported": sum(r.get("annotation_source") == "v4_reviewed.csv" for r in manifest)}
        torch.save({"model": model.cpu().state_dict(), "metadata": metadata}, checkpoint)
        report = evaluate(lab, [checkpoint])
        report["training"] = metadata
        report["snapshot_at"] = now()
        output = ROOT / "active_learning/state/objectness_v4_augmented_trial.json"
        output.write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
        print(json.dumps({"checkpoint": str(checkpoint), "report": str(output),
                          "training": metadata, "control": report["models"][0]}, ensure_ascii=False))


if __name__ == "__main__":
    main()

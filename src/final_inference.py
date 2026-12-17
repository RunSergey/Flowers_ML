"""Rebuild the two admissible PU model probabilities from saved checkpoints.

No external model weights or network calls are used.  The ResNet-50 correction
counts are frozen in results/final/inference_config.json for reproducibility.
"""
from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path

import numpy as np
import torch
from PIL import Image, ImageOps
from torch.utils.data import DataLoader, Dataset
from torchvision import transforms as T
from torchvision.models import resnet18, resnet50

ROOT = Path(__file__).resolve().parents[1]
PAD = (124, 116, 104)


def rows(path):
    with path.open(encoding="utf-8-sig", newline="") as handle:
        return list(csv.DictReader(handle))


class Flowers(Dataset):
    def __init__(self, data, entries, split, size, kind):
        self.data, self.entries, self.split, self.size, self.kind = data, entries, split, size, kind

    def __len__(self):
        return len(self.entries)

    def __getitem__(self, i):
        row = self.entries[i]
        with Image.open(self.data / self.split / f"{row['Id']}.jpg") as source:
            image = ImageOps.exif_transpose(source).convert("RGB")
            side = round(self.size * 1.15) if self.kind == "resnet50" else self.size
            image = ImageOps.pad(image, (side, side), method=Image.Resampling.BILINEAR, color=PAD)
            if self.kind == "resnet50":
                image = image.resize((self.size, self.size), Image.Resampling.BILINEAR)
            tensor = T.PILToTensor()(image)
        return tensor, int(row.get("Target", 0))


@torch.inference_mode()
def predict(model, loader, device, correction):
    model.eval()
    result = []
    for image, _ in loader:
        x = image.to(device=device, dtype=torch.float32,
                     memory_format=torch.channels_last, non_blocking=True).div_(127.5).sub_(1.)
        with torch.autocast(device_type=device.type, enabled=device.type == "cuda"):
            prob = (model(x).float().softmax(1) + model(x.flip(-1)).float().softmax(1)) / 2
        result.append(prob.cpu().numpy())
    p = np.concatenate(result).astype(np.float64) / correction[None, :]
    p /= p.sum(1, keepdims=True)
    return p


def main(args):
    torch.set_num_threads(4)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    data = args.data
    all_train = rows(data / "train.csv")
    val = [r for r in all_train if int(r["fold"]) == 0]
    test = rows(data / "test.csv")
    fit_counts = np.bincount([int(r["Target"]) for r in all_train if int(r["fold"]) != 0],
                             minlength=30)
    config = json.loads((ROOT / "results/final/inference_config.json").read_text())
    spec = {"resnet50": (resnet50, 240, np.array(config["resnet50_correction_counts"])),
            "resnet18": (resnet18, 160, fit_counts)}
    for name in args.models:
        constructor, size, counts = spec[name]
        checkpoint = ROOT / f"weights/final/{name}{'_240' if name == 'resnet50' else ''}_pu_fold0.pt"
        state = torch.load(checkpoint, map_location="cpu", weights_only=False)
        if name == "resnet50":
            assert state["fold"] == 0 and state["seed"] == 1043
        else:
            assert state["config"]["fold"] == 0 and state["config"]["weights"] is None
        model = constructor(weights=None, num_classes=30, zero_init_residual=True)
        model.load_state_dict(state["model"])
        model = model.to(device, memory_format=torch.channels_last)
        correction = counts.astype(np.float64) ** .25
        for split, entries in (("validation", val), ("test", test)):
            folder = "train" if split == "validation" else "test"
            loader = DataLoader(Flowers(data, entries, folder, size, name), batch_size=32,
                                num_workers=2, pin_memory=device.type == "cuda")
            prob = predict(model, loader, device, correction)
            output = {"ids": np.array([r["Id"] for r in entries]), "prob": prob}
            if split == "validation":
                output["target"] = np.array([int(r["Target"]) for r in entries])
            target = ROOT / f"results/final/probabilities/{name}_{split}.npz"
            if args.verify and target.exists():
                with np.load(target) as reference:
                    assert np.array_equal(output["ids"], reference["ids"])
                    difference = np.max(np.abs(prob - reference["prob"]))
                    changed = int(np.sum(prob.argmax(1) != reference["prob"].argmax(1)))
                    print(name, split, "max probability difference", difference,
                          "changed labels", changed)
                    if changed:
                        raise ValueError(f"Inference mismatch: {target}")
            else:
                np.savez_compressed(target, **output)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, default=ROOT / "data/raw")
    parser.add_argument("--models", choices=("resnet50", "resnet18"), nargs="+",
                        default=("resnet50", "resnet18"))
    parser.add_argument("--verify", action="store_true")
    main(parser.parse_args())

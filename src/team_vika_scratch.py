"""Reproduce Vika's ResNet-18 idea without forbidden pretrained weights.

The original notebook used ImageNet weights and a random crop-level split.  This
version starts randomly and uses the supplied bouquet-grouped fold instead.
"""
from __future__ import annotations

import argparse
import csv
import hashlib
import json
import random
from pathlib import Path

import numpy as np
import torch
from PIL import Image, ImageOps
from torch import nn
from torch.utils.data import DataLoader, Dataset
from torchvision import transforms as T
from torchvision.models import resnet18


def rows(path):
    with path.open(encoding="utf-8-sig", newline="") as handle:
        return list(csv.DictReader(handle))


class Flowers(Dataset):
    def __init__(self, root, entries, training=False, size=224):
        self.root, self.entries = root, entries
        self.transform = T.Compose([
            T.Resize((size, size)),
            *( [T.RandomHorizontalFlip(), T.RandomRotation(15),
                T.ColorJitter(brightness=.15, contrast=.15, saturation=.15)] if training else []),
            T.ToTensor(),
            T.Normalize((.485, .456, .406), (.229, .224, .225)),
        ])

    def __len__(self):
        return len(self.entries)

    def __getitem__(self, index):
        row = self.entries[index]
        with Image.open(self.root / f"{row['Id']}.jpg") as source:
            image = ImageOps.exif_transpose(source).convert("RGB")
            image = self.transform(image)
        return image, int(row.get("Target", 0))


@torch.inference_mode()
def predict(model, loader, device):
    model.eval()
    outputs = []
    for image, _ in loader:
        with torch.autocast(device_type="cuda", enabled=device.type == "cuda"):
            logits = model(image.to(device, non_blocking=True))
        outputs.append(logits.float().softmax(1).cpu().numpy())
    return np.concatenate(outputs)


def ba(target, prediction):
    return float(np.mean([(prediction[target == cls] == cls).mean() for cls in range(30)]))


def main(args):
    random.seed(args.seed)
    np.random.seed(args.seed)
    torch.manual_seed(args.seed)
    torch.set_num_threads(4)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    train = rows(args.data / "train.csv")
    fit = [r for r in train if int(r["fold"]) != 0]
    val = [r for r in train if int(r["fold"]) == 0]
    assert len(fit) == 2287 and len(val) == 1144
    val_y = np.array([int(r["Target"]) for r in val])
    val_loader = DataLoader(Flowers(args.data / "train", val, size=args.size),
                            batch_size=args.batch, num_workers=2, pin_memory=device.type == "cuda")
    test = rows(args.data / "test.csv")
    test_loader = DataLoader(Flowers(args.data / "test", test, size=args.size),
                             batch_size=args.batch, num_workers=2, pin_memory=device.type == "cuda")
    args.out.mkdir(parents=True, exist_ok=True)
    model = resnet18(weights=None, num_classes=30).to(device)
    config = {"author": "Vika", "architecture": "resnet18", "weights": None,
              "fold": 0, "seed": args.seed, "size": args.size, "batch": args.batch,
              "epochs": args.epochs, "train_csv_sha256": hashlib.sha256((args.data / "train.csv").read_bytes()).hexdigest(),
              "source_archive": "Flowers_ML-future-Vika-model (1).zip"}
    if not args.checkpoint:
        fit_loader = DataLoader(Flowers(args.data / "train", fit, training=True, size=args.size),
                                batch_size=args.batch, shuffle=True, num_workers=2,
                                pin_memory=device.type == "cuda")
        optimizer = torch.optim.Adam(model.parameters(), lr=.001)
        scaler = torch.amp.GradScaler("cuda", enabled=device.type == "cuda")
        loss_fn = nn.CrossEntropyLoss()
        best, history = -1., []
        for epoch in range(1, args.epochs + 1):
            model.train()
            total = 0.
            for image, target in fit_loader:
                optimizer.zero_grad(set_to_none=True)
                with torch.autocast(device_type="cuda", enabled=device.type == "cuda"):
                    loss = loss_fn(model(image.to(device, non_blocking=True)), target.to(device))
                scaler.scale(loss).backward()
                scaler.step(optimizer)
                scaler.update()
                total += loss.item()
            probability = predict(model, val_loader, device)
            current = {"epoch": epoch, "train_loss": total / len(fit_loader),
                       "val_balanced_accuracy": ba(val_y, probability.argmax(1)),
                       "val_accuracy": float((val_y == probability.argmax(1)).mean())}
            history.append(current)
            if current["val_balanced_accuracy"] > best:
                best = current["val_balanced_accuracy"]
                torch.save({"model": model.state_dict(), "config": config, "epoch": epoch}, args.out / "best.pt")
            (args.out / "history.json").write_text(json.dumps(history, ensure_ascii=False, indent=2) + "\n")
            print(json.dumps(current), flush=True)
        checkpoint = args.out / "best.pt"
    else:
        checkpoint = args.checkpoint
    state = torch.load(checkpoint, map_location="cpu", weights_only=False)
    assert state["config"]["weights"] is None and state["config"]["fold"] == 0
    model.load_state_dict(state["model"])
    val_prob = predict(model, val_loader, device)
    test_prob = predict(model, test_loader, device)
    np.savez_compressed(args.out / "validation.npz", ids=np.array([r["Id"] for r in val]), target=val_y, prob=val_prob)
    np.savez_compressed(args.out / "test.npz", ids=np.array([r["Id"] for r in test]), prob=test_prob)
    print(json.dumps({"best_epoch": state["epoch"], "val_ba": ba(val_y, val_prob.argmax(1))}), flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, default=Path("data/raw"))
    parser.add_argument("--out", type=Path, default=Path("results/team/vika_scratch_fold0"))
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--size", type=int, default=224)
    parser.add_argument("--batch", type=int, default=16)
    parser.add_argument("--epochs", type=int, default=20)
    parser.add_argument("--checkpoint", type=Path)
    main(parser.parse_args())

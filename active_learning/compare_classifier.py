"""Paired full-network fine-tuning of EXP-01 on raw vs active-learning crops."""
from __future__ import annotations

import argparse
import csv
import hashlib
import json
import math
import random
import time
from collections import Counter
from pathlib import Path

import numpy as np
import torch
from PIL import Image, ImageOps
from torch import nn
from torch.utils.data import DataLoader, Dataset, WeightedRandomSampler
from torchvision import transforms as T
from torchvision.models import resnet18

from core import DEFAULT_DB, ROOT, Lab, now

PAD = (124, 116, 104)
BASELINE = ROOT / "experiments/v2/GrayScale/runs/fold0/EXP-01/best.pt"


def read_csv(path):
    with path.open(encoding="utf-8-sig", newline="") as handle:
        return list(csv.DictReader(handle))


class Crops(Dataset):
    def __init__(self, rows, train):
        self.rows = rows
        self.train = train
        self.transform = T.Compose(([
            T.RandomResizedCrop(128, scale=(.65, 1.), ratio=(.8, 1.25)),
            T.RandomHorizontalFlip(), T.RandomVerticalFlip(.3),
            T.RandomRotation(35, interpolation=T.InterpolationMode.BILINEAR, fill=PAD),
            T.ColorJitter(.2, .2, .2, .02), T.RandomGrayscale(p=.2)] if train else [T.Resize((128, 128))])
            + [T.PILToTensor()])

    def __len__(self):
        return len(self.rows)

    def __getitem__(self, index):
        record = self.rows[index]
        with Image.open(record["path"]) as src:
            image = ImageOps.exif_transpose(src).convert("RGB")
            if record["bbox"] is not None:
                image = image.crop(record["bbox"])
        side = 147 if self.train else 128
        image = ImageOps.pad(image, (side, side), method=Image.Resampling.BILINEAR, color=PAD)
        return self.transform(image), record["target"]


def source_rows(lab, version, arm):
    raw = read_csv(lab.raw / "train.csv")
    validation = [{"path": lab.raw / "train" / f"{r['Id']}.jpg", "bbox": None,
                   "target": int(r["Target"]), "id": r["Id"]} for r in raw if int(r["fold"]) == 0]
    if arm == "original":
        pool_ids = {sid for bid in lab.pool for sid in lab.by_bouquet[bid]}
        training = [{"path": lab.raw / "train" / f"{r['Id']}.jpg", "bbox": None,
                     "target": int(r["Target"]), "id": r["Id"]} for r in raw if r["Id"] in pool_ids]
        manifest_sha = None
        label_sources = {"original": len(training)}
    else:
        path = lab.db_path.parent / f"dataset_v{version:04d}.jsonl"
        manifest_sha = hashlib.sha256(path.read_bytes()).hexdigest()
        manifest = [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines()]
        relevant = [r for r in manifest if r["current_target"] is not None and r["sample_weight"] > 0]
        if any(lab.fold[r["bouquet_id"]] == 0 for r in relevant):
            raise ValueError("Validation fold leaked into augmented training")
        training = [{"path": lab.raw / (r["crop_path"] or r["source_image"]),
                     "bbox": None if r["crop_path"] else r["current_bbox"],
                     "target": int(r["current_target"]), "id": r["sample_id"]} for r in relevant]
        label_sources = dict(Counter(r["label_source"] for r in relevant))
    if {r["id"] for r in training} & {r["id"] for r in validation}:
        raise ValueError("Train/validation ID overlap")
    return training, validation, manifest_sha, label_sources


def metrics(target, prediction):
    target, prediction = np.asarray(target), np.asarray(prediction)
    matrix = np.zeros((30, 30), dtype=np.int64)
    np.add.at(matrix, (target, prediction), 1)
    support = matrix.sum(1)
    recall = np.divide(matrix.diagonal(), support, out=np.zeros(30), where=support > 0)
    precision = np.divide(matrix.diagonal(), matrix.sum(0), out=np.zeros(30), where=matrix.sum(0) > 0)
    f1 = np.divide(2 * precision * recall, precision + recall, out=np.zeros(30), where=precision + recall > 0)
    return {"balanced_accuracy": float(recall.mean()), "accuracy": float(matrix.trace() / matrix.sum()),
            "macro_f1": float(f1.mean()), "per_class_recall": recall.tolist(), "support": support.tolist()}


@torch.inference_mode()
def evaluate(model, loader, device):
    model.eval()
    targets, predictions = [], []
    for image, label in loader:
        image = image.to(device, dtype=torch.float32, non_blocking=True,
                         memory_format=torch.channels_last).div_(127.5).sub_(1.)
        with torch.autocast(device_type=device.type, enabled=device.type == "cuda"):
            output = model(image)
        targets.extend(label.tolist())
        predictions.extend(output.argmax(1).cpu().tolist())
    return metrics(targets, predictions), targets, predictions


def run(args):
    random.seed(args.seed)
    np.random.seed(args.seed)
    torch.manual_seed(args.seed)
    torch.cuda.manual_seed_all(args.seed)
    torch.set_num_threads(2)
    torch.backends.cudnn.benchmark = False
    lab = Lab(ROOT, DEFAULT_DB)
    training, validation, manifest_sha, sources = source_rows(lab, args.version, args.arm)
    output = Path(args.out)
    output.mkdir(parents=True, exist_ok=False)
    labels = np.asarray([r["target"] for r in training])
    counts = np.bincount(labels, minlength=30)
    weights = np.maximum(counts, 1).astype(float) ** -.75
    sampler = WeightedRandomSampler(torch.as_tensor(weights[labels]), args.steps * args.batch,
                                    replacement=True, generator=torch.Generator().manual_seed(args.seed))
    train_loader = DataLoader(Crops(training, True), batch_size=args.batch, sampler=sampler,
                              num_workers=2, pin_memory=True)
    val_loader = DataLoader(Crops(validation, False), batch_size=48, shuffle=False,
                            num_workers=2, pin_memory=True)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    if device.type == "cuda":
        torch.cuda.set_per_process_memory_fraction(.43)
    state = torch.load(BASELINE, map_location="cpu", weights_only=False)
    model = resnet18(weights=None, num_classes=30, zero_init_residual=True)
    model.load_state_dict(state["model"])
    model.to(device=device, memory_format=torch.channels_last)
    optimizer = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=.02)
    scaler = torch.amp.GradScaler("cuda", enabled=device.type == "cuda")
    criterion = nn.CrossEntropyLoss(label_smoothing=.05)
    config = {"arm": args.arm, "version": args.version, "seed": args.seed, "epochs": args.epochs,
              "steps_per_epoch": args.steps, "batch_size": args.batch, "lr": args.lr,
              "baseline_checkpoint": str(BASELINE), "baseline_sha256": hashlib.sha256(BASELINE.read_bytes()).hexdigest(),
              "manifest_sha256": manifest_sha, "train_samples": len(training),
              "validation_samples": len(validation), "label_sources": sources,
              "protocol": "Full ResNet-18 fine-tuning from identical EXP-01 fold0 checkpoint; fixed final epoch; fold0 bouquet validation"}
    (output / "config.json").write_text(json.dumps(config, ensure_ascii=False, indent=2))
    initial, targets, initial_predictions = evaluate(model, val_loader, device)
    history = [{"epoch": 0, **{k: v for k, v in initial.items() if k not in ("per_class_recall", "support")}}]
    total_steps = args.epochs * args.steps
    for epoch in range(args.epochs):
        model.train()
        total_loss = 0.
        started = time.monotonic()
        for batch_index, (image, target) in enumerate(train_loader):
            if batch_index >= args.steps:
                break
            step = epoch * args.steps + batch_index
            lr = args.lr * (.1 + .9 * (1 + math.cos(math.pi * step / max(1, total_steps - 1))) / 2)
            optimizer.param_groups[0]["lr"] = lr
            image = image.to(device, dtype=torch.float32, non_blocking=True,
                             memory_format=torch.channels_last).div_(127.5).sub_(1.)
            target = target.to(device, non_blocking=True)
            optimizer.zero_grad(set_to_none=True)
            with torch.autocast(device_type=device.type, enabled=device.type == "cuda"):
                logits = model(image)
                loss = criterion(logits, target)
            scaler.scale(loss).backward()
            scaler.unscale_(optimizer)
            nn.utils.clip_grad_norm_(model.parameters(), 5.)
            scaler.step(optimizer)
            scaler.update()
            total_loss += float(loss.detach())
        score, targets, predictions = evaluate(model, val_loader, device)
        record = {"epoch": epoch + 1, "train_loss": total_loss / args.steps,
                  "seconds": round(time.monotonic() - started, 1),
                  **{k: v for k, v in score.items() if k not in ("per_class_recall", "support")}}
        history.append(record)
        (output / "history.json").write_text(json.dumps(history, ensure_ascii=False, indent=2))
        print(json.dumps({"arm": args.arm, **record}), flush=True)
    torch.save({"model": model.cpu().state_dict(), "config": config, "metrics": score}, output / "final.pt")
    report = {"created_at": now(), "config": config, "initial": initial, "final": score, "history": history,
              "validation_ids": [r["id"] for r in validation], "validation_targets": targets,
              "initial_predictions": initial_predictions, "final_predictions": predictions}
    (output / "result.json").write_text(json.dumps(report, ensure_ascii=False, indent=2))
    print(json.dumps({"arm": args.arm, "finished": True, "balanced_accuracy": score["balanced_accuracy"]}), flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--arm", choices=("original", "augmented"), required=True)
    parser.add_argument("--version", type=int, default=12)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--epochs", type=int, default=6)
    parser.add_argument("--steps", type=int, default=72)
    parser.add_argument("--batch", type=int, default=12)
    parser.add_argument("--lr", type=float, default=1e-4)
    parser.add_argument("--out", type=Path, required=True)
    run(parser.parse_args())

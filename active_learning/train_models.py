"""Conservative fast updates from in-repository weights and human decisions.

New checkpoints are candidates. They are never promoted using a control split
that the historical EXP-01 checkpoint has already seen.
"""
from __future__ import annotations

import json
import math
import os
import random
from collections import Counter
from pathlib import Path

import numpy as np
import torch
from PIL import Image, ImageOps
from torch import nn
from torch.utils.data import DataLoader, Dataset
from torchvision.models import resnet18

from cache import EmbeddingCache, file_sha256
from core import now

PAD = (124, 116, 104)


class SmallObjectness(nn.Module):
    def __init__(self):
        super().__init__()
        layers = []
        last = 3
        for channels in (32, 64, 128, 256):
            layers += [nn.Conv2d(last, channels, 3, padding=1), nn.BatchNorm2d(channels),
                       nn.ReLU(inplace=True), nn.MaxPool2d(2)]
            last = channels
        self.features = nn.Sequential(*layers)
        self.head = nn.Sequential(nn.AdaptiveAvgPool2d(1), nn.Flatten(), nn.Linear(256, 1))

    def forward(self, x):
        return self.head(self.features(x)).flatten()


class FrozenResNetObjectness(nn.Module):
    def __init__(self, backbone):
        super().__init__()
        self.backbone = backbone
        self.backbone.fc = nn.Identity()
        for p in self.backbone.parameters():
            p.requires_grad = False
        self.head = nn.Linear(512, 1)

    def forward(self, x):
        with torch.no_grad():
            features = self.backbone(x)
        return self.head(features).flatten()


class SiameseNetwork(nn.Module):
    def __init__(self, backbone):
        super().__init__()
        self.encoder = backbone
        self.encoder.fc = nn.Identity()
        self.projection = nn.Sequential(nn.Linear(512, 256), nn.ReLU(), nn.Linear(256, 128))

    def encode(self, x):
        return nn.functional.normalize(self.projection(self.encoder(x)), dim=1)

    def forward(self, left, right):
        return (self.encode(left) * self.encode(right)).sum(1)


class ManifestDataset(Dataset):
    def __init__(self, lab, records, labels, augment=False):
        self.lab, self.records, self.labels, self.augment = lab, records, labels, augment

    def __len__(self):
        return len(self.records)

    def __getitem__(self, index):
        r = self.records[index]
        path = self.lab.raw / r["source_image"] if not r["crop_path"] else self.lab.raw / r["crop_path"]
        with Image.open(path) as src:
            image = ImageOps.exif_transpose(src).convert("RGB")
            if not r["crop_path"]:
                image = image.crop(r["current_bbox"])
            image = ImageOps.pad(image, (128, 128), method=Image.Resampling.BILINEAR, color=PAD)
            if self.augment and random.random() < .5:
                image = ImageOps.mirror(image)
            if self.augment and random.random() < .2:
                image = ImageOps.grayscale(image).convert("RGB")
            arr = np.asarray(image, dtype=np.uint8).copy()
        tensor = torch.from_numpy(arr).permute(2, 0, 1).float().div_(127.5).sub_(1.)
        return tensor, self.labels[index]


class PairDataset(Dataset):
    def __init__(self, lab, decisions):
        self.lab, self.decisions = lab, decisions

    def __len__(self):
        return len(self.decisions)

    def __getitem__(self, index):
        d = self.decisions[index]
        item = json.loads(d["payload"])
        with Image.open(self.lab.raw / self.lab.composition[d["bouquet_id"]]["image_path"]) as src:
            candidate = ImageOps.exif_transpose(src).convert("RGB").crop(
                json.loads(d["bbox"]) if d["bbox"] else item["bbox"])
        with Image.open(self.lab.raw / "train" / f"{item['reference_id']}.jpg") as src:
            reference = src.convert("RGB")
        def tensor(image):
            image = ImageOps.pad(image, (128, 128), method=Image.Resampling.BILINEAR, color=PAD)
            return torch.from_numpy(np.asarray(image, dtype=np.uint8).copy()).permute(2, 0, 1).float().div_(127.5).sub_(1.)
        return tensor(candidate), tensor(reference), float(d["action"] == "same_species")


def baseline_backbone(lab):
    # Архивный scratch checkpoint EXP-01 нужен только для обновлений внутри Lab.
    path = lab.root / "active_learning/weights/exp01_resnet18_scratch.pt"
    checkpoint = torch.load(path, map_location="cpu", weights_only=True)
    model = resnet18(weights=None, num_classes=30, zero_init_residual=True)
    model.load_state_dict(checkpoint["model"])
    return model, path


def _fit(model, loader, device, loss_fn, epochs=1, lr=1e-3):
    model.to(device).train()
    optimizer = torch.optim.AdamW((p for p in model.parameters() if p.requires_grad), lr=lr)
    scaler = torch.amp.GradScaler("cuda", enabled=device.type == "cuda")
    losses = []
    for _ in range(epochs):
        for x, y in loader:
            x, y = x.to(device), y.to(device)
            optimizer.zero_grad(set_to_none=True)
            with torch.autocast(device.type, enabled=device.type == "cuda", dtype=torch.float16):
                loss = loss_fn(model(x), y)
            scaler.scale(loss).backward()
            scaler.step(optimizer)
            scaler.update()
            losses.append(float(loss.detach()))
    return sum(losses) / max(1, len(losses))


def _save(lab, component, iteration_id, model, metadata):
    directory = lab.db_path.parent / "models"
    directory.mkdir(parents=True, exist_ok=True)
    path = directory / f"{component}_iteration_{iteration_id:04d}.pt"
    tmp = path.with_suffix(".tmp")
    torch.save({"model": model.cpu().state_dict(), "metadata": metadata}, tmp)
    tmp.replace(path)
    with lab.db() as con:
        con.execute("""INSERT INTO model_versions(component,iteration_id,path,metadata,active,created_at)
            VALUES(?,?,?,?,0,?) ON CONFLICT(component,iteration_id) DO UPDATE SET
            path=excluded.path,metadata=excluded.metadata,active=0,created_at=excluded.created_at""",
            (component, iteration_id, str(path), json.dumps(metadata), now()))
    return str(path)


def _loader(lab, records, labels, batch_size=32):
    return DataLoader(ManifestDataset(lab, records, labels, augment=True), batch_size=batch_size,
                      shuffle=True, num_workers=2, pin_memory=torch.cuda.is_available())


def cached_embeddings(lab, records, model, baseline_path, device):
    cache = EmbeddingCache(lab.db_path.parent / "embedding_cache")
    cache.activate(file_sha256(baseline_path))
    features = np.zeros((len(records), 512), dtype=np.float32)
    missing = []
    for i, record in enumerate(records):
        value = cache.get(f"{record['sample_id']}:{record['current_bbox']}:{record['crop_path']}")
        if value is None:
            missing.append(i)
        else:
            features[i] = value
    head = model.fc
    model.fc = nn.Identity()
    model.to(device).eval()
    dataset = ManifestDataset(lab, records, [0] * len(records), augment=False)
    with torch.inference_mode():
        offset, batch_size = 0, 48
        while offset < len(missing):
            indices = missing[offset:offset+batch_size]
            try:
                batch = torch.stack([dataset[i][0] for i in indices]).to(device)
                with torch.autocast(device.type, enabled=device.type == "cuda", dtype=torch.float16):
                    encoded = model(batch).float().cpu().numpy()
            except RuntimeError as exc:
                if device.type != "cuda" or "out of memory" not in str(exc).lower() or batch_size <= 4:
                    raise
                torch.cuda.empty_cache()
                batch_size //= 2
                continue
            for i, vector in zip(indices, encoded):
                features[i] = vector
                cache.put(f"{records[i]['sample_id']}:{records[i]['current_bbox']}:{records[i]['crop_path']}", vector)
            offset += len(indices)
    model.fc = head
    return features, len(records) - len(missing)


def save_prototypes(lab, iteration_id, features, labels, baseline_path):
    classes = sorted(set(labels))
    centers = np.stack([features[np.asarray(labels) == c].mean(0) for c in classes])
    path = lab.db_path.parent / "models" / f"prototypes_iteration_{iteration_id:04d}.npz"
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("wb") as stream:
        np.savez_compressed(stream, classes=np.asarray(classes), centers=centers)
    metadata = {"backbone_sha256": file_sha256(baseline_path), "classes": len(classes), "promoted": False}
    with lab.db() as con:
        con.execute("""INSERT INTO model_versions(component,iteration_id,path,metadata,active,created_at)
            VALUES('prototypes',?,?,?,?,?) ON CONFLICT(component,iteration_id) DO UPDATE SET
            path=excluded.path,metadata=excluded.metadata,active=0,created_at=excluded.created_at""",
            (iteration_id, str(path), json.dumps(metadata), 0, now()))
    return str(path)


def fast_update(lab, iteration_id, version):
    torch.set_num_threads(3)
    manifest = [json.loads(line) for line in Path(version["manifest_path"]).read_text(encoding="utf-8").splitlines()]
    with lab.db() as con:
        active = lab._active_decisions(con, iteration_id)
        all_reviews = [dict(r) for r in con.execute("""SELECT d.*,q.payload,q.bouquet_id FROM decisions d
            JOIN queue q ON q.task_id=d.task_id WHERE d.iteration_id<=? AND d.undone_at IS NULL
            AND d.superseded_by IS NULL ORDER BY d.id""", (iteration_id,))]
    useful_class = sum(d["action"] in ("same_species", "other_species", "relabel", "recrop", "keep") for d in active)
    background_count = sum(r["review_status"] == "background" for r in manifest)
    positives = sum(d["action"] == "plant" for d in active)
    pairs = sum(d["action"] in ("same_species", "other_species") for d in active)
    result = {"iteration": iteration_id, "trained": [], "skipped": {}, "pseudo_labels": 0}
    if useful_class + background_count + positives + pairs == 0:
        result["skipped"]["all"] = "No useful human labels"
        return result
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    # The head uses every currently accepted train-pool crop, never fold 0 or the inner control bouquets.
    if useful_class:
        records = [r for r in manifest if r["current_target"] is not None and r["sample_weight"] > 0]
        labels = [int(r["current_target"]) for r in records]
        model, baseline = baseline_backbone(lab)
        features, cache_hits = cached_embeddings(lab, records, model, baseline, device)
        x = torch.from_numpy(features).to(device)
        y = torch.tensor(labels, dtype=torch.long, device=device)
        head = model.fc.to(device).train()
        optimizer = torch.optim.AdamW(head.parameters(), lr=3e-4)
        losses = []
        for _ in range(5):
            for indices in torch.randperm(len(records), device=device).split(128):
                optimizer.zero_grad(set_to_none=True)
                loss = nn.functional.cross_entropy(head(x[indices]), y[indices])
                loss.backward()
                optimizer.step()
                losses.append(float(loss.detach()))
        loss = sum(losses) / len(losses)
        model.fc = head.cpu()
        metadata = {"source": str(baseline), "train_samples": len(records), "loss": loss,
                    "embedding_cache_hits": cache_hits, "control_contaminated_initialization": True, "promoted": False}
        result["trained"].append({"component": "classifier_head", "path": _save(lab, "classifier_head", iteration_id, model, metadata)})
        result["trained"].append({"component": "prototypes", "path": save_prototypes(lab, iteration_id, features, labels, baseline)})
    else:
        result["skipped"]["classifier_head"] = "No new class or bbox review"

    if background_count >= 5:
        background = [r for r in manifest if r["review_status"] == "background"]
        plant = [r for r in manifest if r["label_source"] in ("original", "human_confirmed", "human_corrected", "human_new", "focus_human_new")
                 and r["review_status"] != "background"]
        # All available positives are used. Negative examples are only human-confirmed background.
        records = plant + background
        labels = [1.0] * len(plant) + [0.0] * len(background)
        architecture = os.environ.get("FLOWER_LAB_OBJECTNESS_ARCH", "small_cnn")
        if architecture == "frozen_resnet":
            backbone, _ = baseline_backbone(lab)
            model = FrozenResNetObjectness(backbone)
        elif architecture == "small_cnn":
            model = SmallObjectness()
        else:
            raise ValueError("FLOWER_LAB_OBJECTNESS_ARCH must be small_cnn or frozen_resnet")
        parent_checkpoint = None
        if architecture == "small_cnn":
            previous = lab.db_path.parent / "models" / f"objectness_iteration_{iteration_id - 1:04d}.pt"
            if previous.exists():
                checkpoint = torch.load(previous, map_location="cpu", weights_only=False)
                if checkpoint.get("metadata", {}).get("architecture") == architecture:
                    model.load_state_dict(checkpoint["model"])
                    parent_checkpoint = str(previous)
        weight = torch.tensor(min(20., len(plant) / max(1, len(background))), device=device)
        for batch_size in (32, 16, 8, 4):
            try:
                loss = _fit(model, _loader(lab, records, labels, batch_size), device,
                            lambda out, y: nn.functional.binary_cross_entropy_with_logits(out, y.float(), pos_weight=1 / weight),
                            epochs=1, lr=1e-4 if parent_checkpoint else 5e-4)
                break
            except RuntimeError as exc:
                if device.type != "cuda" or "out of memory" not in str(exc).lower() or batch_size == 4:
                    raise
                torch.cuda.empty_cache()
        metadata = {"positives": len(plant), "confirmed_background": len(background), "loss": loss,
                    "promoted": False, "architecture": architecture,
                    "parent_checkpoint": parent_checkpoint,
                    "control_contaminated_initialization": architecture == "frozen_resnet"}
        result["trained"].append({"component": "objectness", "path": _save(lab, "objectness", iteration_id, model, metadata)})
    else:
        result["skipped"]["objectness"] = f"Need 5 confirmed backgrounds; got {background_count} in the manifest"

    # Siamese architecture is available but updating it requires both positive and verified negative pairs.
    positive_pairs = [d for d in all_reviews if d["action"] == "same_species"]
    negative_pairs = [d for d in all_reviews if d["action"] == "other_species"]
    if len(positive_pairs) < 5 or len(negative_pairs) < 5:
        result["skipped"]["siamese"] = (f"Need 5 same-species and 5 different-species pairs; "
                                           f"got {len(positive_pairs)} and {len(negative_pairs)}")
    else:
        backbone, baseline = baseline_backbone(lab)
        model = SiameseNetwork(backbone)
        for p in model.encoder.parameters():
            p.requires_grad = False
        model.to(device).train()
        model.encoder.eval()
        optimizer = torch.optim.AdamW(model.projection.parameters(), lr=5e-4)
        scaler = torch.amp.GradScaler("cuda", enabled=device.type == "cuda")
        loader = DataLoader(PairDataset(lab, positive_pairs + negative_pairs), batch_size=16, shuffle=True,
                            num_workers=2, pin_memory=device.type == "cuda")
        losses = []
        for left, right, y in loader:
            left, right, y = left.to(device), right.to(device), y.to(device)
            optimizer.zero_grad(set_to_none=True)
            with torch.autocast(device.type, enabled=device.type == "cuda", dtype=torch.float16):
                sim = model(left, right)
                loss = nn.functional.binary_cross_entropy_with_logits(sim * 8, y)
            scaler.scale(loss).backward()
            scaler.step(optimizer)
            scaler.update()
            losses.append(float(loss.detach()))
        metadata = {"source": str(baseline), "positive_pairs": len(positive_pairs),
                    "negative_pairs": len(negative_pairs), "loss": sum(losses) / len(losses),
                    "control_contaminated_initialization": True, "promoted": False}
        result["trained"].append({"component": "siamese", "path": _save(lab, "siamese", iteration_id, model, metadata)})
    return result


def evaluate_versions(lab, iteration_id):
    with lab.db() as con:
        versions = [dict(r) for r in con.execute("SELECT component,path,metadata FROM model_versions WHERE iteration_id=?", (iteration_id,))]
    if not versions:
        return {"status": "no_model_update", "reason": "No useful labels or minimum training data not met"}
    result = {"status": "awaiting_fold_safe_control_evaluation", "candidate_versions": versions,
              "reason": "Historical EXP-01 fold0 saw the inner control bouquets during original training; no independent classifier comparison is claimed"}
    objectness = next((v for v in versions if v["component"] == "objectness"), None)
    if objectness and json.loads(objectness["metadata"]).get("architecture") == "small_cnn":
        from evaluate_objectness import evaluate
        report = evaluate(lab, [Path(objectness["path"])])
        result["objectness_control"] = report
        result["status"] = "objectness_control_evaluated"
    return result

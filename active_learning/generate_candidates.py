"""Generate bounded, human-review-only proposals for the next lab queue."""
from __future__ import annotations

import argparse
import json
import math
import random
from collections import defaultdict

import numpy as np
import torch
from PIL import Image, ImageOps

from core import DEFAULT_DB, ROOT, Lab, iou
from train_models import PAD, SiameseNetwork, SmallObjectness, baseline_backbone


def tensor(image):
    image = ImageOps.pad(image, (128, 128), method=Image.Resampling.BILINEAR, color=PAD)
    arr = np.asarray(image, dtype=np.uint8).copy()
    return torch.from_numpy(arr).permute(2, 0, 1).float().div_(127.5).sub_(1.)


def proposals(width, height):
    boxes = []
    for fraction in (.08, .12, .17, .23):
        for aspect in (.75, 1., 1.35):
            bw = max(24, min(width, round(width * fraction * math.sqrt(aspect))))
            bh = max(24, min(height, round(height * fraction / math.sqrt(aspect))))
            if bw >= width or bh >= height:
                continue
            sx, sy = max(16, round(bw * .7)), max(16, round(bh * .7))
            xs = list(range(0, width - bw + 1, sx)) + [width - bw]
            ys = list(range(0, height - bh + 1, sy)) + [height - bh]
            boxes.extend((x, y, x + bw, y + bh) for y in ys for x in xs)
    boxes = list(dict.fromkeys(boxes))
    return boxes


def load_models(lab, iteration_id, device):
    models = lab.db_path.parent / "models"
    objectness_path = models / f"objectness_iteration_{iteration_id:04d}.pt"
    objectness_ckpt = torch.load(objectness_path, map_location="cpu", weights_only=False)
    if objectness_ckpt["metadata"].get("architecture") != "small_cnn":
        raise ValueError("New proposals require an independently assessable Small CNN")
    objectness = SmallObjectness()
    objectness.load_state_dict(objectness_ckpt["model"])
    objectness.to(device).eval()
    siamese_path = models / f"siamese_iteration_{iteration_id:04d}.pt"
    siamese = None
    if siamese_path.exists():
        backbone, _ = baseline_backbone(lab)
        siamese = SiameseNetwork(backbone)
        siamese.load_state_dict(torch.load(siamese_path, map_location="cpu", weights_only=False)["model"])
        siamese.to(device).eval()
    return objectness, siamese, objectness_path, siamese_path if siamese else None


def score_image(lab, bid, boxes, objectness, siamese, device, reference_ids=None):
    with Image.open(lab.raw / lab.composition[bid]["image_path"]) as src:
        image = ImageOps.exif_transpose(src).convert("RGB")
    logits = []
    with torch.inference_mode():
        for start in range(0, len(boxes), 32):
            batch = torch.stack([tensor(image.crop(box)) for box in boxes[start:start + 32]]).to(device)
            logits.extend(objectness(batch).cpu().tolist())
    logits = np.asarray(logits)
    probabilities = torch.sigmoid(torch.from_numpy(logits)).numpy()
    if not siamese:
        return probabilities, None, None, logits, None
    # The small CNN can screen the dense grid cheaply. Compare only spatially
    # distinct, high-scoring crops with the reference encoder.
    selected = []
    for n in np.argsort(-logits, kind="stable"):
        if probabilities[n] < .4:
            break
        if all(iou(boxes[n], boxes[old]) < .7 for old in selected):
            selected.append(int(n))
        if len(selected) >= 160:
            break
    best = np.full(len(boxes), -1, dtype=int)
    similarity = np.full(len(boxes), np.nan, dtype=float)
    raw_similarity = np.full(len(boxes), np.nan, dtype=float)
    if not selected:
        return probabilities, best, similarity, logits, raw_similarity
    embeddings = []
    with torch.inference_mode():
        for start in range(0, len(selected), 32):
            indices = selected[start:start + 32]
            batch = torch.stack([tensor(image.crop(boxes[n])) for n in indices]).to(device)
            embeddings.append(siamese.encode(batch).cpu())
    refs = reference_ids if reference_ids is not None else lab.by_bouquet[bid]
    with torch.inference_mode():
        ref_tensors = []
        for sid in refs:
            with Image.open(lab.raw / "train" / f"{sid}.jpg") as src:
                ref_tensors.append(tensor(src.convert("RGB")))
        ref_vectors = siamese.encode(torch.stack(ref_tensors).to(device)).cpu()
    similarities = torch.cat(embeddings) @ ref_vectors.T
    best[selected] = similarities.argmax(1).numpy()
    raw_similarity[selected] = similarities.max(1).values.numpy()
    similarity[selected] = torch.sigmoid(similarities.max(1).values * 8).numpy()
    return probabilities, best, similarity, logits, raw_similarity


def generate(lab, model_iteration, next_iteration, bouquets=40):
    path = lab.db_path.parent / f"generated_candidates_{next_iteration:04d}.jsonl"
    if path.exists():
        previous = [json.loads(line) for line in path.read_text().splitlines()]
        if previous and all(r["generator_iteration"] == model_iteration for r in previous) \
                and len({r["bouquet_id"] for r in previous}) >= bouquets:
            return {"path": str(path), "reused": True, "count": len(previous)}
    torch.set_num_threads(3)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    objectness, siamese, objectness_path, siamese_path = load_models(lab, model_iteration, device)
    previously_generated = set()
    for prior in lab.db_path.parent.glob("generated_candidates_*.jsonl"):
        if prior == path:
            continue
        for line in prior.read_text(encoding="utf-8").splitlines():
            previously_generated.add(json.loads(line)["bouquet_id"])
    v4_boxes = defaultdict(list)
    for row in lab.v4_reviews():
        v4_boxes[row["bouquet_id"]].append(json.loads(row["bbox"]))
    with lab.db() as con:
        review_rows = con.execute("""SELECT q.bouquet_id,q.payload,d.bbox FROM decisions d JOIN queue q
            ON q.task_id=d.task_id WHERE d.undone_at IS NULL AND d.superseded_by IS NULL
            AND q.kind IN ('similarity','objectness')""").fetchall()
    for row in review_rows:
        v4_boxes[row["bouquet_id"]].append(json.loads(row["payload"])["bbox"])
        if row["bbox"]:
            v4_boxes[row["bouquet_id"]].append(json.loads(row["bbox"]))
    with lab.db() as con:
        has_focus = con.execute("SELECT 1 FROM sqlite_master WHERE type='table' AND name='focus_tasks'").fetchone()
        focus_rows = con.execute("""SELECT t.bouquet_id,t.payload,d.bbox FROM focus_tasks t
            LEFT JOIN focus_decisions d ON d.id=(SELECT MAX(id) FROM focus_decisions
                WHERE task_id=t.task_id AND undone_at IS NULL AND superseded_by IS NULL)""").fetchall() if has_focus else []
    for row in focus_rows:
        v4_boxes[row["bouquet_id"]].append(json.loads(row["payload"])["bbox"])
        if row["bbox"]:
            v4_boxes[row["bouquet_id"]].append(json.loads(row["bbox"]))
    eligible = sorted(lab.pool - previously_generated)
    rng = random.Random(97133 + next_iteration)
    rng.shuffle(eligible)
    chosen_bouquets = eligible[:bouquets]
    if not chosen_bouquets:
        return {"path": None, "count": 0, "reason": "All pool bouquets already have generated proposals"}
    output = []
    for bid in chosen_bouquets:
        comp = lab.composition[bid]
        known = [lab.boxes[sid] for sid in lab.by_bouquet[bid]]
        boxes = [list(box) for box in proposals(int(comp["width"]), int(comp["height"]))
                 if all(iou(box, old) < .15 for old in known)
                 and all(iou(box, old) < .5 for old in v4_boxes[bid])]
        if not boxes:
            continue
        probabilities, best_refs, similarities, logits, raw_similarities = score_image(
            lab, bid, boxes, objectness, siamese, device)
        ranked = []
        for n, (box, prob) in enumerate(zip(boxes, probabilities)):
            if prob < .9:
                continue
            # Review the most promising crops first. The model output is a
            # ranking signal, not a calibrated probability of a correct box.
            softened = float(torch.sigmoid(torch.tensor(logits[n] / 4)))
            ranked.append((softened, "objectness", n))
            if best_refs is not None and best_refs[n] >= 0:
                ranked.append((float(.55 * raw_similarities[n] + .45 * softened), "similarity", n))
        ranked.sort(reverse=True)
        used = []
        counts = defaultdict(int)
        for score, kind, n in ranked:
            if counts[kind] >= 5 or any(iou(boxes[n], old) >= .35 for old in used):
                continue
            box = boxes[n]
            ref = lab.by_bouquet[bid][int(best_refs[n])] if kind == "similarity" else None
            output.append({"bouquet_id": bid, "bbox": box, "kind": kind,
                           "source": f"lab-model-iteration-{model_iteration}", "score": score,
                           "confidence": float(similarities[n]) if kind == "similarity" else float(probabilities[n]),
                           "objectness_probability": float(probabilities[n]),
                           "objectness_logit": float(logits[n]),
                           "similarity": float(similarities[n]) if kind == "similarity" else None,
                           "similarity_cosine": float(raw_similarities[n]) if kind == "similarity" else None,
                           "reference_id": ref,
                           "reference_target": int(lab.train[ref]["Target"]) if ref else None,
                           "generator_iteration": model_iteration,
                           "objectness_checkpoint": str(objectness_path),
                           "siamese_checkpoint": str(siamese_path) if siamese_path else None})
            used.append(box)
            counts[kind] += 1
            if counts["objectness"] >= 5 and (not siamese or counts["similarity"] >= 5):
                break
    if not output:
        return {"path": None, "count": 0, "reason": "No valid proposals passed filtering"}
    temp = path.with_suffix(".tmp")
    temp.write_text("".join(json.dumps(r, ensure_ascii=False) + "\n" for r in output), encoding="utf-8")
    temp.replace(path)
    return {"path": str(path), "count": len(output), "bouquets": len(chosen_bouquets),
            "kinds": {kind: sum(r["kind"] == kind for r in output) for kind in ("objectness", "similarity")}}


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--model-iteration", type=int, required=True)
    parser.add_argument("--next-iteration", type=int, required=True)
    args = parser.parse_args()
    print(json.dumps(generate(Lab(ROOT, DEFAULT_DB), args.model_iteration, args.next_iteration), ensure_ascii=False))


if __name__ == "__main__":
    main()

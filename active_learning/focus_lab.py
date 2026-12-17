"""Class-focused human review cycles alongside the balanced lab queue.

Every accepted crop has a human decision. A negative comparison is a negative
pair only; it is never treated as background or assigned another class.
"""
from __future__ import annotations

import json
import math
import random
import hashlib
import re
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np
import torch
from PIL import Image, ImageOps

from core import digest, iou, now, valid_bbox
from generate_candidates import load_models, proposals, score_image


def init(lab):
    with lab.db() as con:
        con.executescript("""
            CREATE TABLE IF NOT EXISTS focus_cycles (
                id INTEGER PRIMARY KEY, target INTEGER NOT NULL, state TEXT NOT NULL,
                created_at TEXT NOT NULL, completed_at TEXT, model_source TEXT,
                dataset_version INTEGER, report_path TEXT, scanned INTEGER DEFAULT 0,
                auto_next INTEGER NOT NULL DEFAULT 1);
            CREATE TABLE IF NOT EXISTS focus_tasks (
                task_id TEXT PRIMARY KEY, cycle_id INTEGER NOT NULL, ordinal INTEGER NOT NULL,
                bouquet_id TEXT NOT NULL, payload TEXT NOT NULL,
                UNIQUE(cycle_id, ordinal));
            CREATE TABLE IF NOT EXISTS focus_decisions (
                id INTEGER PRIMARY KEY AUTOINCREMENT, task_id TEXT NOT NULL,
                action TEXT NOT NULL, bbox TEXT, reviewer TEXT NOT NULL,
                created_at TEXT NOT NULL, undone_at TEXT, superseded_by INTEGER);
            CREATE TABLE IF NOT EXISTS focus_jobs (
                id INTEGER PRIMARY KEY AUTOINCREMENT, cycle_id INTEGER NOT NULL,
                kind TEXT NOT NULL, status TEXT NOT NULL, message TEXT DEFAULT '',
                error TEXT, created_at TEXT NOT NULL, updated_at TEXT NOT NULL);
            CREATE UNIQUE INDEX IF NOT EXISTS one_focus_job ON focus_jobs(status)
                WHERE status IN ('pending','running');
            CREATE INDEX IF NOT EXISTS focus_decision_task ON focus_decisions(task_id,id);
        """)
        columns = {r[1] for r in con.execute("PRAGMA table_info(focus_cycles)")}
        if "auto_next" not in columns:
            con.execute("ALTER TABLE focus_cycles ADD COLUMN auto_next INTEGER NOT NULL DEFAULT 1")


def latest_cycle(lab):
    init(lab)
    with lab.db() as con:
        row = con.execute("SELECT * FROM focus_cycles ORDER BY id DESC LIMIT 1").fetchone()
    return dict(row) if row else None


def queue(lab, cycle_id=None):
    cycle = latest_cycle(lab)
    if cycle_id is None:
        if not cycle:
            return []
        cycle_id = cycle["id"]
    with lab.db() as con:
        rows = con.execute("""SELECT t.*,d.action,d.bbox AS corrected_bbox FROM focus_tasks t
            LEFT JOIN focus_decisions d ON d.id=(SELECT MAX(id) FROM focus_decisions
                WHERE task_id=t.task_id AND undone_at IS NULL AND superseded_by IS NULL)
            WHERE t.cycle_id=? ORDER BY t.ordinal""", (cycle_id,)).fetchall()
    return [dict(r) | json.loads(r["payload"]) | {"decision": r["action"],
            "corrected_bbox": json.loads(r["corrected_bbox"]) if r["corrected_bbox"] else None}
            for r in rows]


def status(lab):
    cycle = latest_cycle(lab)
    with lab.db() as con:
        accepted_total = con.execute("""SELECT COUNT(*) FROM focus_decisions d
            WHERE d.action='same' AND d.undone_at IS NULL AND d.superseded_by IS NULL""").fetchone()[0]
    if not cycle:
        return {"cycle": None, "done": 0, "accepted": 0, "accepted_total": accepted_total,
                "total": 0, "job": None,
                "classes": class_availability(lab)}
    with lab.db() as con:
        job = con.execute("SELECT * FROM focus_jobs WHERE cycle_id=? ORDER BY id DESC LIMIT 1",
                          (cycle["id"],)).fetchone()
    tasks = queue(lab, cycle["id"])
    return {"cycle": cycle, "done": sum(t["decision"] is not None for t in tasks),
            "accepted": sum(t["decision"] == "same" for t in tasks),
            "accepted_total": accepted_total,
            "total": len(tasks), "job": dict(job) if job else None,
            "classes": class_availability(lab)}


def class_availability(lab):
    names = {v: k for k, v in lab.class_names.items()}
    counts = {}
    for target, label in lab.classes.items():
        code = names.get(label)
        counts[target] = sum(code in lab.composition[bid]["catalog_mentions"].split("|")
                             for bid in lab.pool)
    return counts


def start(lab, target):
    init(lab)
    if target not in lab.classes:
        raise ValueError("Неизвестный класс")
    with lab.db() as con:
        con.execute("BEGIN IMMEDIATE")
        active = con.execute("SELECT id,state FROM focus_cycles ORDER BY id DESC LIMIT 1").fetchone()
        if active and active["state"] in ("generating", "review", "training"):
            raise ValueError("Сначала завершите текущий цикл по классу")
        cur = con.execute("INSERT INTO focus_cycles(target,state,created_at) VALUES(?,'generating',?)",
                          (target, now()))
        cid = cur.lastrowid
        con.execute("INSERT INTO focus_jobs(cycle_id,kind,status,created_at,updated_at) "
                    "VALUES(?,'generate','pending',?,?)", (cid, now(), now()))
    return {"cycle_id": cid, "state": "generating"}


def task(lab, task_id):
    init(lab)
    with lab.db() as con:
        row = con.execute("SELECT * FROM focus_tasks WHERE task_id=?", (task_id,)).fetchone()
    if not row:
        raise KeyError(task_id)
    return dict(row) | json.loads(row["payload"])


def decide(lab, task_id, action, reviewer, bbox=None):
    item = task(lab, task_id)
    if action not in ("same", "different"):
        raise ValueError("Выберите «Он» или «Не он»")
    if not reviewer or len(reviewer.strip()) > 80:
        raise ValueError("Введите имя проверяющего")
    comp = lab.composition[item["bouquet_id"]]
    if bbox is not None and not valid_bbox(bbox, int(comp["width"]), int(comp["height"])):
        raise ValueError("Рамка выходит за границы букета")
    with lab.db() as con:
        con.execute("BEGIN IMMEDIATE")
        state = con.execute("SELECT state FROM focus_cycles WHERE id=?", (item["cycle_id"],)).fetchone()
        if not state or state[0] != "review":
            raise ValueError("Цикл сейчас закрыт для разметки")
        prev = con.execute("SELECT id FROM focus_decisions WHERE task_id=? AND undone_at IS NULL "
                           "AND superseded_by IS NULL", (task_id,)).fetchone()
        cur = con.execute("""INSERT INTO focus_decisions(task_id,action,bbox,reviewer,created_at)
            VALUES(?,?,?,?,?)""", (task_id, action, json.dumps(bbox) if bbox else None,
                                     reviewer.strip(), now()))
        if prev:
            con.execute("UPDATE focus_decisions SET superseded_by=? WHERE id=?", (cur.lastrowid, prev[0]))
        done = con.execute("""SELECT COUNT(*) FROM focus_tasks t WHERE t.cycle_id=? AND EXISTS
            (SELECT 1 FROM focus_decisions d WHERE d.task_id=t.task_id AND d.undone_at IS NULL
             AND d.superseded_by IS NULL)""", (item["cycle_id"],)).fetchone()[0]
        total = con.execute("SELECT COUNT(*) FROM focus_tasks WHERE cycle_id=?",
                            (item["cycle_id"],)).fetchone()[0]
        if total and done == total:
            con.execute("UPDATE focus_cycles SET state='training',completed_at=? WHERE id=?",
                        (now(), item["cycle_id"]))
            con.execute("INSERT INTO focus_jobs(cycle_id,kind,status,created_at,updated_at) "
                        "VALUES(?,'train','pending',?,?)", (item["cycle_id"], now(), now()))
    return {"done": done, "total": total, "state": "training" if done == total else "review"}


def undo(lab, task_id=None):
    cycle = latest_cycle(lab)
    if not cycle or cycle["state"] not in ("review", "training"):
        raise ValueError("Нет открытого цикла")
    with lab.db() as con:
        con.execute("BEGIN IMMEDIATE")
        if cycle["state"] == "training":
            job = con.execute("SELECT id,status FROM focus_jobs WHERE cycle_id=? ORDER BY id DESC LIMIT 1",
                              (cycle["id"],)).fetchone()
            if not job or job["status"] != "pending":
                raise ValueError("Обучение уже началось")
            con.execute("DELETE FROM focus_jobs WHERE id=?", (job["id"],))
            con.execute("UPDATE focus_cycles SET state='review',completed_at=NULL WHERE id=?", (cycle["id"],))
        sql = """SELECT d.id FROM focus_decisions d JOIN focus_tasks t ON t.task_id=d.task_id
            WHERE t.cycle_id=? AND d.undone_at IS NULL AND d.superseded_by IS NULL"""
        params = [cycle["id"]]
        if task_id:
            sql += " AND d.task_id=?"
            params.append(task_id)
        row = con.execute(sql + " ORDER BY d.id DESC LIMIT 1", params).fetchone()
        if not row:
            raise ValueError("Нет решения для отмены")
        con.execute("UPDATE focus_decisions SET undone_at=? WHERE id=?", (now(), row[0]))
        con.execute("UPDATE focus_decisions SET superseded_by=NULL WHERE superseded_by=? AND undone_at IS NULL",
                    (row[0],))
    return {"undone_id": row[0]}


def retry(lab):
    cycle = latest_cycle(lab)
    if not cycle or cycle["state"] != "failed":
        raise ValueError("Нет неудавшегося цикла")
    with lab.db() as con:
        con.execute("BEGIN IMMEDIATE")
        job = con.execute("SELECT id,kind,status FROM focus_jobs WHERE cycle_id=? ORDER BY id DESC LIMIT 1",
                          (cycle["id"],)).fetchone()
        if not job or job["status"] != "failed":
            raise ValueError("Нет задачи для повтора")
        con.execute("UPDATE focus_cycles SET state=? WHERE id=?",
                    ("generating" if job["kind"] == "generate" else "training", cycle["id"]))
        con.execute("UPDATE focus_jobs SET status='pending',error=NULL,updated_at=? WHERE id=?",
                    (now(), job["id"]))
    return {"cycle_id": cycle["id"], "state": "pending"}


def set_auto_next(lab, enabled):
    cycle = latest_cycle(lab)
    if not cycle or cycle["state"] not in ("generating", "review"):
        raise ValueError("Нет открытого цикла")
    with lab.db() as con:
        con.execute("UPDATE focus_cycles SET auto_next=? WHERE id=?", (int(enabled), cycle["id"]))
    return {"cycle_id": cycle["id"], "auto_next": bool(enabled)}


def confirmed_records(lab, version_id, include_cycle=None):
    """Stable manifest rows for reviewed positives only."""
    init(lab)
    with lab.db() as con:
        rows = con.execute("""SELECT t.task_id,t.bouquet_id,t.payload,d.bbox,d.reviewer,d.created_at,
                c.id AS cycle_id,c.target FROM focus_tasks t JOIN focus_cycles c ON c.id=t.cycle_id
                JOIN focus_decisions d ON d.id=(SELECT MAX(id) FROM focus_decisions
                    WHERE task_id=t.task_id AND undone_at IS NULL AND superseded_by IS NULL)
                WHERE d.action='same' AND (c.state IN ('complete','exhausted') OR c.id=?)""",
                (include_cycle or -1,)).fetchall()
    output = []
    for row in rows:
        item = json.loads(row["payload"])
        box = json.loads(row["bbox"]) if row["bbox"] else item["bbox"]
        output.append({"sample_id": "focus_" + row["task_id"], "bouquet_id": row["bouquet_id"],
            "source_image": lab.composition[row["bouquet_id"]]["image_path"], "crop_path": None,
            "original_bbox": item["bbox"], "current_bbox": box, "original_target": None,
            "current_target": row["target"], "label_source": "focus_human_new",
            "reference_id": item["reference_id"], "confidence": item["confidence"],
            "objectness_score": item["objectness_probability"],
            "similarity_score": item["similarity"], "sample_weight": 1.0,
            "review_status": "same", "reviewer": row["reviewer"],
            "iteration_id": -row["cycle_id"], "dataset_version": version_id,
            "model_version": item["model_source"], "timestamp": row["created_at"]})
    return output


def _latest_models(lab, device):
    model_dir = lab.db_path.parent / "models"
    regular = sorted(model_dir.glob("objectness_iteration_*.pt"))
    if not regular:
        raise ValueError("Сначала нужна обученная модель Objectness из обычного цикла")
    regular_iteration = int(regular[-1].stem.rsplit("_", 1)[-1])
    objectness, siamese, objectness_path, siamese_path = load_models(lab, regular_iteration, device)
    focus_objectness = sorted(model_dir.glob("focus_objectness_cycle_*.pt"))
    focus_siamese = sorted(model_dir.glob("focus_siamese_cycle_*.pt"))
    if focus_objectness:
        path = focus_objectness[-1]
        objectness.load_state_dict(torch.load(path, map_location="cpu", weights_only=False)["model"])
        objectness_path = path
    if focus_siamese and siamese:
        path = focus_siamese[-1]
        siamese.load_state_dict(torch.load(path, map_location="cpu", weights_only=False)["model"])
        siamese_path = path
    objectness.to(device).eval()
    if siamese:
        siamese.to(device).eval()
    return objectness, siamese, str(objectness_path), str(siamese_path) if siamese_path else None


def same_region(a, b):
    intersection = max(0, min(a[2], b[2]) - max(a[0], b[0])) * max(
        0, min(a[3], b[3]) - max(a[1], b[1]))
    smaller = min((a[2] - a[0]) * (a[3] - a[1]),
                  (b[2] - b[0]) * (b[3] - b[1]))
    near_center = (abs(a[0] + a[2] - b[0] - b[2]) < 1.2 * min(a[2] - a[0], b[2] - b[0])
                   and abs(a[1] + a[3] - b[1] - b[3]) < 1.2 * min(a[3] - a[1], b[3] - b[1]))
    return iou(a, b) >= .2 or intersection / max(1, smaller) >= .4 or near_center


def catalog_count(description, label):
    for entry in description.split("|"):
        match = re.match(r"\s*(.*?)\s*[-–]\s*(\d+)\s*шт", entry, re.IGNORECASE)
        if match and match.group(1).strip().casefold() == label.casefold():
            return int(match.group(2))
    return None


def generate_cycle(lab, cycle_id, bouquet_limit=None, review_limit=100):
    init(lab)
    torch.set_num_threads(3)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    with lab.db() as con:
        cycle = con.execute("SELECT * FROM focus_cycles WHERE id=?", (cycle_id,)).fetchone()
        if not cycle or cycle["state"] != "generating":
            raise ValueError("Цикл не ожидает генерации")
        lab_reviews = con.execute("""SELECT q.bouquet_id,q.payload,d.bbox FROM decisions d JOIN queue q
            ON q.task_id=d.task_id WHERE d.undone_at IS NULL AND d.superseded_by IS NULL
            AND q.kind IN ('similarity','objectness')""").fetchall()
        focus_reviews = con.execute("""SELECT t.bouquet_id,t.payload,d.bbox FROM focus_tasks t
            LEFT JOIN focus_decisions d ON d.id=(SELECT MAX(id) FROM focus_decisions
                WHERE task_id=t.task_id AND undone_at IS NULL AND superseded_by IS NULL)""").fetchall()
    target = cycle["target"]
    names = {v: k for k, v in lab.class_names.items()}
    code = names.get(lab.classes[target])
    # A bouquet remains eligible while it has regions that were not reviewed.
    eligible = sorted(lab.pool)
    rng = random.Random(93841 + cycle_id + target * 1009)
    rng.shuffle(eligible)
    eligible.sort(key=lambda bid: code not in lab.composition[bid]["catalog_mentions"].split("|"))
    chosen = eligible[:bouquet_limit] if bouquet_limit is not None else eligible
    if not chosen:
        with lab.db() as con:
            con.execute("UPDATE focus_cycles SET state='exhausted',scanned=0 WHERE id=?", (cycle_id,))
        return {"cycle_id": cycle_id, "scanned": 0, "candidates": 0, "state": "exhausted"}
    objectness, siamese, objectness_path, siamese_path = _latest_models(lab, device)
    if siamese is None:
        raise ValueError("Для сравнения по классу нужна обученная Siamese модель")
    refiners = sorted((lab.db_path.parent / "models").glob("focus_box_refiner_cycle_*.npz"))
    refiner_path = refiners[-1] if refiners else None
    refiner_weights = np.load(refiner_path)["weights"] if refiner_path else None
    refs_by_bouquet = defaultdict(list)
    global_refs = []
    for bid in sorted(lab.pool):
        for sid in lab.by_bouquet[bid]:
            if int(lab.train[sid]["Target"]) == target:
                refs_by_bouquet[bid].append(sid)
                global_refs.append(sid)
    if not global_refs:
        raise ValueError("Для выбранного класса нет исходных эталонов")
    # Representative reference sizes avoid relying on a single atypical crop.
    global_refs.sort(key=lambda sid: (lab.boxes[sid][2] - lab.boxes[sid][0]) *
                     (lab.boxes[sid][3] - lab.boxes[sid][1]))
    global_refs = [global_refs[n] for n in np.linspace(0, len(global_refs) - 1,
                   min(5, len(global_refs)), dtype=int)]
    reviewed = defaultdict(list)
    for row in lab.v4_reviews():
        reviewed[row["bouquet_id"]].append(json.loads(row["bbox"]))
    for row in list(lab_reviews) + list(focus_reviews):
        reviewed[row["bouquet_id"]].append(json.loads(row["payload"])["bbox"])
        if row["bbox"]:
            reviewed[row["bouquet_id"]].append(json.loads(row["bbox"]))
    candidates = []
    scanned = 0
    for number, bid in enumerate(chosen, 1):
        scanned = number
        comp = lab.composition[bid]
        known = [lab.boxes[sid] for sid in lab.by_bouquet[bid]]
        boxes = [list(box) for box in proposals(int(comp["width"]), int(comp["height"]))
                 if all(iou(box, old) < .15 for old in known)
                 and not any(same_region(box, old) for old in reviewed[bid])]
        if boxes:
            refs = refs_by_bouquet[bid] or global_refs
            probabilities, best_refs, similarities, logits, raw_similarities = score_image(
                lab, bid, boxes, objectness, siamese, device, refs)
            ranked = []
            for n, probability in enumerate(probabilities):
                if probability < .9 or similarities[n] < .65 or best_refs[n] < 0:
                    continue
                softened = 1 / (1 + math.exp(-float(logits[n]) / 4))
                score = .55 * raw_similarities[n] + .45 * softened
                ranked.append((float(score), n))
            selected_boxes = []
            described_count = catalog_count(comp["composition_raw"], lab.classes[target])
            bouquet_cap = max(3, 2 * described_count) if described_count is not None else review_limit
            for score, n in sorted(ranked, reverse=True):
                if len(selected_boxes) >= bouquet_cap:
                    break
                box = boxes[n]
                if any(same_region(box, other) for other in selected_boxes):
                    continue
                original_box = box
                if refiner_weights is not None:
                    corrected = _apply_box_delta(box, _box_features(box, int(comp["width"]),
                        int(comp["height"])) @ refiner_weights,
                        int(comp["width"]), int(comp["height"]))
                    if all(iou(corrected, old) < .15 for old in known) and all(
                            not same_region(corrected, old) for old in reviewed[bid]) and all(
                            not same_region(corrected, other) for other in selected_boxes):
                        box = corrected
                selected_boxes.append(box)
                ref = refs[int(best_refs[n])]
                task_id = "focus_" + digest(f"{cycle_id}:{bid}:{box}:{target}")[:22]
                candidates.append({"task_id": task_id, "cycle_id": cycle_id,
                    "bouquet_id": bid, "bbox": box, "reference_id": ref,
                    "proposal_bbox": original_box,
                    "reference_target": target, "confidence": float(similarities[n]),
                    "objectness_probability": float(probabilities[n]),
                    "similarity": float(similarities[n]), "score": score,
                    "model_source": {"objectness": objectness_path, "siamese": siamese_path,
                                     "box_refiner": str(refiner_path) if refiner_path else None},
                    "reference_scope": "same_bouquet" if refs_by_bouquet[bid] else "class_examples"})
        if number % 10 == 0:
            with lab.db() as con:
                con.execute("UPDATE focus_cycles SET scanned=? WHERE id=?", (number, cycle_id))
                con.execute("UPDATE focus_jobs SET message=?,updated_at=? WHERE cycle_id=? AND status='running'",
                            (f"Просмотрено {number} букетов · найдено {len(candidates)} кандидатов", now(), cycle_id))
        # A surplus lets the final queue keep the highest scoring regions.
        if len(candidates) >= int(review_limit * 1.5):
            break
    candidates.sort(key=lambda item: item["score"], reverse=True)
    candidates = candidates[:review_limit]
    with lab.db() as con:
        con.execute("BEGIN IMMEDIATE")
        for ordinal, item in enumerate(candidates, 1):
            con.execute("INSERT INTO focus_tasks VALUES(?,?,?,?,?)",
                        (item["task_id"], cycle_id, ordinal, item["bouquet_id"],
                         json.dumps(item, ensure_ascii=False)))
        state = "review" if candidates else "exhausted"
        con.execute("UPDATE focus_cycles SET state=?,scanned=?,model_source=? WHERE id=?",
                    (state, scanned, json.dumps({"objectness": objectness_path,
                     "siamese": siamese_path}), cycle_id))
    return {"cycle_id": cycle_id, "scanned": scanned, "candidates": len(candidates),
            "state": state}


def _focus_reviews(lab, include_cycle):
    with lab.db() as con:
        rows = con.execute("""SELECT t.bouquet_id,t.payload,d.action,d.bbox FROM focus_tasks t
            JOIN focus_cycles c ON c.id=t.cycle_id JOIN focus_decisions d
            ON d.id=(SELECT MAX(id) FROM focus_decisions WHERE task_id=t.task_id
                AND undone_at IS NULL AND superseded_by IS NULL)
            WHERE c.state IN ('complete','exhausted') OR c.id=?""", (include_cycle,)).fetchall()
        regular = con.execute("""SELECT q.bouquet_id,q.payload,d.action,d.bbox FROM queue q
            JOIN decisions d ON d.id=(SELECT MAX(id) FROM decisions WHERE task_id=q.task_id
                AND undone_at IS NULL AND superseded_by IS NULL)
            WHERE q.kind='similarity' AND d.action IN ('same_species','other_species')""").fetchall()
    focus = [dict(r) | {"action": "same_species" if r["action"] == "same" else "other_species"}
             for r in rows if r["action"] in ("same", "different")]
    return [dict(r) for r in regular] + focus


def _save_focus_model(lab, component, cycle_id, model, metadata):
    model_dir = lab.db_path.parent / "models"
    model_dir.mkdir(parents=True, exist_ok=True)
    path = model_dir / f"focus_{component}_cycle_{cycle_id:04d}.pt"
    temporary = path.with_suffix(".tmp")
    torch.save({"model": model.cpu().state_dict(), "metadata": metadata}, temporary)
    temporary.replace(path)
    with lab.db() as con:
        con.execute("""INSERT INTO model_versions(component,iteration_id,path,metadata,active,created_at)
            VALUES(?,?,?,?,0,?) ON CONFLICT(component,iteration_id) DO UPDATE SET
            path=excluded.path,metadata=excluded.metadata,active=0,created_at=excluded.created_at""",
            ("focus_" + component, cycle_id, str(path), json.dumps(metadata), now()))
    return str(path)


def _build_focus_dataset(lab, cycle_id):
    with lab.db() as con:
        existing = con.execute("SELECT * FROM dataset_versions WHERE iteration_id=?", (-cycle_id,)).fetchone()
        if existing:
            return dict(existing)
        parent = con.execute("SELECT * FROM dataset_versions WHERE active=1 ORDER BY id DESC LIMIT 1").fetchone()
        if not parent:
            raise ValueError("Сначала нужна исходная версия датасета")
        version_id = con.execute("SELECT COALESCE(MAX(id),0)+1 FROM dataset_versions").fetchone()[0]
    records = [json.loads(line) for line in Path(parent["manifest_path"]).read_text(encoding="utf-8").splitlines()]
    existing_ids = {r["sample_id"] for r in records}
    records.extend(r for r in confirmed_records(lab, version_id, include_cycle=cycle_id)
                   if r["sample_id"] not in existing_ids)
    for record in records:
        record["dataset_version"] = version_id
    path = lab.db_path.parent / f"dataset_v{version_id:04d}.jsonl"
    content = "".join(json.dumps(r, ensure_ascii=False, sort_keys=True) + "\n" for r in records)
    temporary = path.with_suffix(".tmp")
    temporary.write_text(content, encoding="utf-8")
    temporary.replace(path)
    sha = hashlib.sha256(content.encode()).hexdigest()
    with lab.db() as con:
        con.execute("BEGIN IMMEDIATE")
        con.execute("UPDATE dataset_versions SET active=0")
        cur = con.execute("""INSERT INTO dataset_versions(iteration_id,parent_id,manifest_path,
            manifest_sha256,created_at,active) VALUES(?,?,?,?,?,1)""",
            (-cycle_id, parent["id"], str(path), sha, now()))
        con.execute("UPDATE focus_cycles SET dataset_version=? WHERE id=?", (cur.lastrowid, cycle_id))
    return {"id": cur.lastrowid, "manifest_path": str(path), "manifest_sha256": sha,
            "records": len(records)}


def _box_features(box, width, height):
    bw, bh = box[2] - box[0], box[3] - box[1]
    return np.asarray([1., bw / width, bh / height,
        (box[0] + box[2]) / (2 * width), (box[1] + box[3]) / (2 * height),
        math.log(max(1e-4, bw / bh))], dtype=np.float64)


def _apply_box_delta(box, delta, width, height):
    bw, bh = box[2] - box[0], box[3] - box[1]
    cx, cy = (box[0] + box[2]) / 2, (box[1] + box[3]) / 2
    cx += float(np.clip(delta[0], -.35, .35)) * bw
    cy += float(np.clip(delta[1], -.35, .35)) * bh
    bw *= math.exp(float(np.clip(delta[2], -.4, .4)))
    bh *= math.exp(float(np.clip(delta[3], -.4, .4)))
    x1, y1 = max(0, round(cx - bw / 2)), max(0, round(cy - bh / 2))
    x2, y2 = min(width, round(cx + bw / 2)), min(height, round(cy + bh / 2))
    return [x1, y1, x2, y2] if x2 > x1 and y2 > y1 else box


def _train_box_refiner(lab, cycle_id):
    with lab.db() as con:
        rows = con.execute("""SELECT t.bouquet_id,t.payload,d.bbox FROM focus_tasks t
            JOIN focus_cycles c ON c.id=t.cycle_id JOIN focus_decisions d
            ON d.id=(SELECT MAX(id) FROM focus_decisions WHERE task_id=t.task_id
                AND undone_at IS NULL AND superseded_by IS NULL)
            WHERE d.action='same' AND (c.state='complete' OR c.id=?)""", (cycle_id,)).fetchall()
    examples = []
    corrected = 0
    for row in rows:
        original = json.loads(row["payload"])["bbox"]
        target = json.loads(row["bbox"]) if row["bbox"] else original
        corrected += target != original
        comp = lab.composition[row["bouquet_id"]]
        width, height = int(comp["width"]), int(comp["height"])
        bw, bh = original[2] - original[0], original[3] - original[1]
        delta = np.asarray([((target[0] + target[2]) - (original[0] + original[2])) / (2 * bw),
                            ((target[1] + target[3]) - (original[1] + original[3])) / (2 * bh),
                            math.log((target[2] - target[0]) / bw),
                            math.log((target[3] - target[1]) / bh)], dtype=np.float64)
        examples.append((row["bouquet_id"], original, target, width, height,
                         _box_features(original, width, height), delta))
    report = {"same_reviews": len(examples), "corrected_boxes": corrected, "applied": False}
    if len(examples) < 40 or corrected < 15:
        report["reason"] = "Нужно минимум 40 подтверждений и 15 исправлений рамки"
        return report
    train = [e for e in examples if int(digest("box-val:" + e[0])[:8], 16) % 5 != 0]
    valid = [e for e in examples if int(digest("box-val:" + e[0])[:8], 16) % 5 == 0]
    if len(valid) < 8 or len(train) < 25:
        report["reason"] = "Недостаточно букетов в независимой проверке рамок"
        return report
    x = np.stack([e[5] for e in train])
    y = np.stack([e[6] for e in train])
    weights = np.linalg.solve(x.T @ x + np.eye(x.shape[1]) * 2., x.T @ y)
    before = np.mean([iou(e[1], e[2]) for e in valid])
    after = np.mean([iou(_apply_box_delta(e[1], e[5] @ weights, e[3], e[4]), e[2])
                     for e in valid])
    report.update({"validation_bouquets": len({e[0] for e in valid}),
                   "validation_mean_iou_before": float(before),
                   "validation_mean_iou_after": float(after)})
    if after <= before + .02:
        report["reason"] = "Исправление не улучшило IoU на отложенных букетах"
        return report
    all_x = np.stack([e[5] for e in examples])
    all_y = np.stack([e[6] for e in examples])
    weights = np.linalg.solve(all_x.T @ all_x + np.eye(all_x.shape[1]) * 2., all_x.T @ all_y)
    path = lab.db_path.parent / "models" / f"focus_box_refiner_cycle_{cycle_id:04d}.npz"
    np.savez_compressed(path, weights=weights)
    report.update({"applied": True, "path": str(path)})
    return report


def train_cycle(lab, cycle_id):
    from torch import nn
    from torch.utils.data import DataLoader
    from train_models import (_fit, _loader, PairDataset, SmallObjectness,
        baseline_backbone, cached_embeddings)
    from evaluate_objectness import control_records, evaluate_checkpoint, metrics

    torch.set_num_threads(3)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    dataset = _build_focus_dataset(lab, cycle_id)
    manifest = [json.loads(line) for line in Path(dataset["manifest_path"]).read_text(encoding="utf-8").splitlines()]
    with lab.db() as con:
        counts = Counter(r[0] for r in con.execute("""SELECT d.action FROM focus_tasks t
            JOIN focus_decisions d ON d.id=(SELECT MAX(id) FROM focus_decisions
                WHERE task_id=t.task_id AND undone_at IS NULL AND superseded_by IS NULL)
            WHERE t.cycle_id=?""", (cycle_id,)))
    report = {"cycle_id": cycle_id, "dataset_version": dataset["id"],
              "decisions": dict(counts), "models": {}, "box_refiner": None}
    objectness, siamese, objectness_parent, siamese_parent = _latest_models(lab, device)
    plant = [r for r in manifest if r["current_target"] is not None and r["sample_weight"] > 0]
    plant += [r for r in manifest if r["label_source"] == "human_confirmed" and r["current_target"] is None]
    background = [r for r in manifest if r["review_status"] == "background"]
    if counts["same"] and len(background) >= 5:
        records = plant + background
        labels = [1.] * len(plant) + [0.] * len(background)
        weight = torch.tensor(min(20., len(plant) / len(background)), device=device)
        loss = _fit(objectness, _loader(lab, records, labels, batch_size=16), device,
                    lambda out, y: nn.functional.binary_cross_entropy_with_logits(
                        out, y.float(), pos_weight=1 / weight), epochs=1, lr=1e-4)
        path = _save_focus_model(lab, "objectness", cycle_id, objectness,
            {"parent": objectness_parent, "positives": len(plant),
             "background": len(background), "loss": loss, "architecture": "small_cnn"})
        rows, control, truth = control_records(lab)
        probabilities = evaluate_checkpoint(lab, path, control, truth, device)
        report["models"]["objectness"] = {"path": path, "control": metrics(truth, probabilities),
            "control_samples": len(rows), "warning": "Контроль выбранных v4 кропов, не полнота поиска"}
    pairs = _focus_reviews(lab, cycle_id)
    positive = sum(p["action"] == "same_species" for p in pairs)
    negative = sum(p["action"] == "other_species" for p in pairs)
    if siamese and counts["same"] + counts["different"] and positive >= 5 and negative >= 5:
        for parameter in siamese.encoder.parameters():
            parameter.requires_grad = False
        siamese.to(device).train()
        siamese.encoder.eval()
        optimizer = torch.optim.AdamW(siamese.projection.parameters(), lr=1e-4)
        loader = DataLoader(PairDataset(lab, pairs), batch_size=16, shuffle=True,
                            num_workers=2, pin_memory=device.type == "cuda")
        losses = []
        for left, right, y in loader:
            left, right, y = left.to(device), right.to(device), y.to(device)
            optimizer.zero_grad(set_to_none=True)
            with torch.autocast(device.type, enabled=device.type == "cuda", dtype=torch.float16):
                loss = nn.functional.binary_cross_entropy_with_logits(siamese(left, right) * 8, y)
            loss.backward()
            optimizer.step()
            losses.append(float(loss.detach()))
        path = _save_focus_model(lab, "siamese", cycle_id, siamese,
            {"parent": siamese_parent, "positive_pairs": positive,
             "negative_pairs": negative, "loss": sum(losses) / len(losses)})
        report["models"]["siamese"] = {"path": path, "positive_pairs": positive,
                                         "negative_pairs": negative}
    if counts["same"]:
        classifier, baseline = baseline_backbone(lab)
        labeled = [r for r in manifest if r["current_target"] is not None and r["sample_weight"] > 0]
        labels = [int(r["current_target"]) for r in labeled]
        features, hits = cached_embeddings(lab, labeled, classifier, baseline, device)
        x = torch.from_numpy(features).to(device)
        y = torch.tensor(labels, dtype=torch.long, device=device)
        head = classifier.fc.to(device).train()
        optimizer = torch.optim.AdamW(head.parameters(), lr=3e-4)
        losses = []
        for _ in range(5):
            for indices in torch.randperm(len(labeled), device=device).split(128):
                optimizer.zero_grad(set_to_none=True)
                loss = nn.functional.cross_entropy(head(x[indices]), y[indices])
                loss.backward()
                optimizer.step()
                losses.append(float(loss.detach()))
        classifier.fc = head.cpu()
        path = _save_focus_model(lab, "classifier_head", cycle_id, classifier,
            {"baseline": str(baseline), "train_samples": len(labeled),
             "embedding_cache_hits": hits, "loss": sum(losses) / len(losses),
             "promoted": False})
        report["models"]["classifier_head"] = {"path": path, "train_samples": len(labeled),
            "warning": "Кандидат без независимой оценки основной CNN"}
    report["box_refiner"] = _train_box_refiner(lab, cycle_id)
    path = lab.db_path.parent / f"focus_cycle_{cycle_id:04d}_report.json"
    path.write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
    with lab.db() as con:
        con.execute("UPDATE focus_cycles SET state='complete',report_path=? WHERE id=?",
                    (str(path), cycle_id))
    return report


def run_once(lab):
    init(lab)
    with lab.db() as con:
        con.execute("BEGIN IMMEDIATE")
        job = con.execute("SELECT * FROM focus_jobs WHERE status='pending' ORDER BY id LIMIT 1").fetchone()
        if not job:
            return False
        job = dict(job)
        con.execute("UPDATE focus_jobs SET status='running',updated_at=? WHERE id=?", (now(), job["id"]))
    try:
        if job["kind"] == "generate":
            result = generate_cycle(lab, job["cycle_id"])
        elif job["kind"] == "train":
            result = train_cycle(lab, job["cycle_id"])
        else:
            raise ValueError("Unknown focus job")
        with lab.db() as con:
            con.execute("UPDATE focus_jobs SET status='done',message=?,updated_at=? WHERE id=?",
                        (json.dumps(result, ensure_ascii=False)[:500], now(), job["id"]))
        if job["kind"] == "train":
            with lab.db() as con:
                cycle = con.execute("SELECT target,auto_next FROM focus_cycles WHERE id=?",
                                    (job["cycle_id"],)).fetchone()
            if cycle["auto_next"]:
                start(lab, cycle["target"])
        return True
    except Exception as exc:
        with lab.db() as con:
            con.execute("UPDATE focus_jobs SET status='failed',error=?,updated_at=? WHERE id=?",
                        (repr(exc), now(), job["id"]))
            con.execute("UPDATE focus_cycles SET state='failed' WHERE id=?", (job["cycle_id"],))
        raise

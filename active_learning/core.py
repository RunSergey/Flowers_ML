"""Fold-safe active-learning queue, append-only reviews, and dataset versions."""
from __future__ import annotations

import csv
import hashlib
import json
import random
import sqlite3
import uuid
from collections import Counter, defaultdict
from datetime import datetime, timezone
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
HERE = Path(__file__).resolve().parent
RAW = ROOT / "data/raw"
DEFAULT_DB = HERE / "state/lab.sqlite3"
BOX_KEYS = ("x_min", "y_min", "x_max", "y_max")
DECISIONS = {
    "similarity": {"same_species", "other_species", "background", "same_object", "bad_bbox", "uncertain"},
    "objectness": {"plant", "background", "uninformative", "uncertain"},
    "label": {"keep", "relabel", "recrop", "uninformative", "uncertain"},
    "control": {"keep", "relabel", "recrop", "uninformative", "uncertain"},
}
QUOTAS = {"similarity": 35, "objectness": 5, "label": 5, "control": 5}


def now():
    return datetime.now(timezone.utc).isoformat()


def read_csv(path):
    with Path(path).open(encoding="utf-8-sig", newline="") as handle:
        return list(csv.DictReader(handle))


def digest(value):
    return hashlib.sha256(str(value).encode()).hexdigest()


def iou(a, b):
    x = max(0, min(a[2], b[2]) - max(a[0], b[0]))
    y = max(0, min(a[3], b[3]) - max(a[1], b[1]))
    inter = x * y
    area = (a[2] - a[0]) * (a[3] - a[1]) + (b[2] - b[0]) * (b[3] - b[1]) - inter
    return inter / max(1, area)


def valid_bbox(box, width, height):
    return (isinstance(box, list) and len(box) == 4 and all(isinstance(v, int) for v in box)
            and 0 <= box[0] < box[2] <= width and 0 <= box[1] < box[3] <= height)


class Lab:
    def __init__(self, root=ROOT, db_path=DEFAULT_DB):
        self.root = Path(root).resolve()
        self.raw = self.root / "data/raw"
        self.db_path = Path(db_path).resolve()
        self.db_path.parent.mkdir(parents=True, exist_ok=True)
        self.train = {r["Id"]: r for r in read_csv(self.raw / "train.csv")}
        self.composition = {r["bouquet_id"]: r for r in read_csv(self.raw / "train_bouquet_composition.csv")}
        class_rows = read_csv(self.raw / "classes.csv")
        self.classes = {int(r["Target"]): r["label_ru"] for r in class_rows}
        self.class_names = {r["label_id"]: r["label_ru"] for r in class_rows}
        self.boxes = {}
        self.by_bouquet = defaultdict(list)
        for r in read_csv(self.raw / "train_crop_bouquets.csv"):
            box = [int(r[k]) for k in BOX_KEYS]
            self.boxes[r["Id"]] = box
            self.by_bouquet[r["bouquet_id"]].append(r["Id"])
        self.fold = {bid: int(self.train[ids[0]]["fold"]) for bid, ids in self.by_bouquet.items()}
        if any(len({self.train[i]["fold"] for i in ids}) != 1 for ids in self.by_bouquet.values()):
            raise ValueError("A bouquet crosses folds")
        self.control = {bid for bid, fold in self.fold.items() if fold in (1, 2)
                        and int(digest("control-v1:" + bid)[:8], 16) % 10 == 0}
        self.pool = {bid for bid, fold in self.fold.items() if fold in (1, 2) and bid not in self.control}
        self._init_db()

    def db(self):
        con = sqlite3.connect(self.db_path, timeout=30)
        con.row_factory = sqlite3.Row
        con.execute("PRAGMA journal_mode=WAL")
        con.execute("PRAGMA foreign_keys=ON")
        return con

    def _init_db(self):
        with self.db() as con:
            con.executescript("""
                CREATE TABLE IF NOT EXISTS iterations (
                    id INTEGER PRIMARY KEY, state TEXT NOT NULL, created_at TEXT NOT NULL,
                    completed_at TEXT, dataset_version INTEGER NOT NULL DEFAULT 0,
                    mode TEXT NOT NULL DEFAULT 'balanced');
                CREATE TABLE IF NOT EXISTS queue (
                    iteration_id INTEGER NOT NULL, ordinal INTEGER NOT NULL, task_id TEXT NOT NULL UNIQUE,
                    kind TEXT NOT NULL, bouquet_id TEXT NOT NULL, sample_id TEXT, payload TEXT NOT NULL,
                    PRIMARY KEY(iteration_id,ordinal));
                CREATE TABLE IF NOT EXISTS decisions (
                    id INTEGER PRIMARY KEY AUTOINCREMENT, iteration_id INTEGER NOT NULL, task_id TEXT NOT NULL,
                    action TEXT NOT NULL, corrected_target INTEGER, bbox TEXT, reviewer TEXT NOT NULL,
                    created_at TEXT NOT NULL, undone_at TEXT, superseded_by INTEGER);
                CREATE INDEX IF NOT EXISTS decision_lookup ON decisions(task_id,id);
                CREATE TABLE IF NOT EXISTS jobs (
                    id INTEGER PRIMARY KEY AUTOINCREMENT, iteration_id INTEGER NOT NULL, status TEXT NOT NULL,
                    stage TEXT NOT NULL, progress REAL NOT NULL DEFAULT 0, message TEXT NOT NULL DEFAULT '',
                    created_at TEXT NOT NULL, updated_at TEXT NOT NULL, error TEXT);
                CREATE UNIQUE INDEX IF NOT EXISTS one_live_job ON jobs(status) WHERE status IN ('pending','running');
                CREATE TABLE IF NOT EXISTS dataset_versions (
                    id INTEGER PRIMARY KEY AUTOINCREMENT, iteration_id INTEGER NOT NULL UNIQUE,
                    parent_id INTEGER, manifest_path TEXT NOT NULL, manifest_sha256 TEXT NOT NULL,
                    created_at TEXT NOT NULL, active INTEGER NOT NULL DEFAULT 0);
                CREATE TABLE IF NOT EXISTS model_versions (
                    id INTEGER PRIMARY KEY AUTOINCREMENT, component TEXT NOT NULL, iteration_id INTEGER NOT NULL,
                    path TEXT NOT NULL, metadata TEXT NOT NULL, active INTEGER NOT NULL DEFAULT 0,
                    created_at TEXT NOT NULL);
                CREATE UNIQUE INDEX IF NOT EXISTS model_iter_unique ON model_versions(component,iteration_id);
                CREATE TABLE IF NOT EXISTS settings (key TEXT PRIMARY KEY, value TEXT NOT NULL);
            """)

    def _box(self, row):
        return json.loads(row["bbox"])

    def _candidate(self, bid, box, kind, source, score, ref=None, target=None, confidence=None, extra=None):
        comp = self.composition[bid]
        if not valid_bbox(box, int(comp["width"]), int(comp["height"])):
            return None
        if any(iou(box, self.boxes[i]) >= .15 for i in self.by_bouquet[bid]):
            return None
        task_id = "cand_" + digest(f"{bid}:{box}")[:22]
        return {"task_id": task_id, "kind": kind, "bouquet_id": bid, "sample_id": None,
                "bbox": box, "reference_id": ref, "reference_target": target,
                "confidence": confidence, "source": source, "score": score,
                "reason": ("Сходство с эталоном в том же букете" if kind == "similarity" else
                           "Неразмеченная область из Selective Search"), **(extra or {})}

    def candidate_pool(self):
        result = {"similarity": [], "objectness": [], "label": [], "control": []}
        focus_boxes = defaultdict(list)
        with self.db() as con:
            has_focus = con.execute("SELECT 1 FROM sqlite_master WHERE type='table' AND name='focus_tasks'").fetchone()
            focus_rows = con.execute("""SELECT bouquet_id,payload FROM focus_tasks""").fetchall() if has_focus else []
        for item in focus_rows:
            focus_boxes[item["bouquet_id"]].append(json.loads(item["payload"])["bbox"])

        def available(row):
            return row and all(iou(row["bbox"], old) < .5 for old in focus_boxes[row["bouquet_id"]])

        v5 = self.root / "experiments/v5/candidates/heldout_fold1_n20/EX-04-fusion.csv"
        if v5.exists():
            for r in read_csv(v5):
                bid = r["bouquet_id"]
                ref = r["reference_id"]
                if bid not in self.pool or ref not in self.by_bouquet[bid]:
                    continue
                row = self._candidate(bid, json.loads(r["bbox"]), "similarity", "EX-04-fusion",
                                      float(r["score"]), ref, int(self.train[ref]["Target"]),
                                      float(r["classifier_confidence"]),
                                      {"similarity": float(r["embedding_similarity"]),
                                       "color": float(r["color"]), "texture": float(r["lbp"])})
                if available(row):
                    result["similarity"].append(row)
        v4 = self.root / "experiments/v4/objectness/output/queue.csv"
        already_reviewed_v4 = {r["candidate_id"] for r in self.v4_reviews()}
        if v4.exists():
            for r in read_csv(v4):
                bid = r["bouquet_id"]
                if bid not in self.pool or r["candidate_id"] in already_reviewed_v4:
                    continue
                conf = float(r["teacher_confidence"])
                row = self._candidate(bid, json.loads(r["bbox"]), "objectness", "Selective Search",
                                      1 - abs(conf - .5), confidence=conf,
                                      extra={"teacher_target": int(r["teacher_class_id"]),
                                             "selection_slot": r["selection_slot"]})
                if available(row):
                    result["objectness"].append(row)
        for path in sorted(self.db_path.parent.glob("generated_candidates_*.jsonl")):
            for line in path.read_text(encoding="utf-8").splitlines():
                r = json.loads(line)
                bid = r["bouquet_id"]
                if bid not in self.pool or r["kind"] not in ("similarity", "objectness"):
                    continue
                row = self._candidate(bid, r["bbox"], r["kind"], r["source"], r["score"],
                                      r.get("reference_id"), r.get("reference_target"),
                                      r.get("confidence"), {"generator_iteration": r["generator_iteration"],
                                                              "objectness_probability": r["objectness_probability"],
                                                              "similarity": r.get("similarity"),
                                                              "reason": "Новая область, предложенная текущими моделями"})
                if available(row):
                    result[r["kind"]].append(row)
        # Raw-only label audit. No global OOF or Cleanlab signals enter this ranking.
        dims = defaultdict(list)
        for bid in sorted(self.pool):
            for sid in self.by_bouquet[bid]:
                b = self.boxes[sid]
                dims[int(self.train[sid]["Target"])].append((b[2] - b[0]) * (b[3] - b[1]))
        med = {t: sorted(v)[len(v)//2] for t, v in dims.items()}
        for bid in sorted(self.pool):
            for sid in self.by_bouquet[bid]:
                b = self.boxes[sid]
                target = int(self.train[sid]["Target"])
                area = (b[2] - b[0]) * (b[3] - b[1])
                ratio = max(area / med[target], med[target] / area)
                base = {"task_id": "raw_" + sid, "bouquet_id": bid, "sample_id": sid, "bbox": b,
                        "reference_id": None, "reference_target": target, "source": "raw",
                        "confidence": None, "score": ratio,
                        "reason": "Нетипичный размер рамки для класса"}
                result["label"].append({**base, "kind": "label"})
                result["control"].append({**base, "kind": "control", "score": 0,
                                          "reason": "Случайная проверка исходной разметки"})
        return result

    def _used(self, con):
        rows = con.execute("SELECT task_id FROM queue").fetchall()
        return {r[0] for r in rows}

    def _select_queue(self, pool, used, seed):
        rng = random.Random(seed)
        chosen, counts, boxes, targets = [], Counter(), defaultdict(list), Counter()
        groups = {}
        for kind, entries in pool.items():
            rng.shuffle(entries)
            if kind == "similarity":
                entries.sort(key=lambda x: (x.get("generator_iteration", -1), x["score"]), reverse=True)
            elif kind == "objectness":
                entries.sort(key=lambda x: (x.get("generator_iteration", -1), x["score"]), reverse=True)
            elif kind == "label":
                entries.sort(key=lambda x: x["score"], reverse=True)
            groups[kind] = entries

        def add(kind, limit):
            for x in groups[kind]:
                if len(chosen) >= limit:
                    break
                bid, tid = x["bouquet_id"], x["task_id"]
                if tid in used or counts[bid] >= 2:
                    continue
                if any(iou(x["bbox"], b) >= .35 for b in boxes[bid]):
                    continue
                target = x.get("reference_target")
                if target is not None and targets[target] >= 4:
                    continue
                chosen.append(x)
                used.add(tid)
                counts[bid] += 1
                boxes[bid].append(x["bbox"])
                if target is not None:
                    targets[target] += 1

        for kind, count in QUOTAS.items():
            add(kind, len(chosen) + count)
        if len(chosen) < 50:
            for kind in ("objectness", "label", "similarity", "control"):
                add(kind, 50)
        return chosen

    def initialize(self):
        with self.db() as con:
            row = con.execute("SELECT * FROM iterations ORDER BY id DESC LIMIT 1").fetchone()
            if row:
                return int(row["id"])
            con.execute("INSERT INTO iterations(id,state,created_at) VALUES(1,'INITIALIZE',?)", (now(),))
        return self.generate_queue(1)

    def generate_queue(self, iteration_id):
        pool = self.candidate_pool()
        with self.db() as con:
            con.execute("BEGIN IMMEDIATE")
            row = con.execute("SELECT state FROM iterations WHERE id=?", (iteration_id,)).fetchone()
            if not row:
                raise ValueError("Unknown iteration")
            if con.execute("SELECT COUNT(*) FROM queue WHERE iteration_id=?", (iteration_id,)).fetchone()[0]:
                return iteration_id
            con.execute("UPDATE iterations SET state='GENERATE_CANDIDATES' WHERE id=?", (iteration_id,))
            chosen = self._select_queue(pool, self._used(con), 8100 + iteration_id)
            if not chosen:
                raise RuntimeError("No unused candidates remain")
            for n, x in enumerate(chosen, 1):
                con.execute("INSERT INTO queue VALUES(?,?,?,?,?,?,?)",
                            (iteration_id, n, x["task_id"], x["kind"], x["bouquet_id"], x["sample_id"], json.dumps(x)))
            con.execute("UPDATE iterations SET state='REVIEW_QUEUE' WHERE id=?", (iteration_id,))
        sources = [self.raw / "train.csv", self.raw / "train_crop_bouquets.csv",
                   self.raw / "train_bouquet_composition.csv",
                   self.root / "experiments/v4/objectness/output/queue.csv",
                   self.root / "experiments/v5/candidates/heldout_fold1_n20/EX-04-fusion.csv"]
        sources.extend(sorted(self.db_path.parent.glob("generated_candidates_*.jsonl")))
        metadata = {"seed": 8100 + iteration_id, "control_split": "sha256(control-v1:bouquet_id) mod 10 = 0",
                    "sources": {str(p.relative_to(self.root)): hashlib.sha256(p.read_bytes()).hexdigest()
                                for p in sources if p.exists()}, "created_at": now()}
        (self.db_path.parent / f"queue_{iteration_id:04d}_meta.json").write_text(
            json.dumps(metadata, ensure_ascii=False, indent=2), encoding="utf-8")
        return iteration_id

    def active_iteration(self):
        with self.db() as con:
            row = con.execute("SELECT * FROM iterations ORDER BY id DESC LIMIT 1").fetchone()
        return dict(row) if row else None

    def queue(self, iteration_id=None):
        iteration_id = iteration_id or self.active_iteration()["id"]
        with self.db() as con:
            rows = con.execute("""SELECT q.*,d.action,d.corrected_target,d.bbox AS corrected_bbox,d.reviewer
                FROM queue q LEFT JOIN decisions d ON d.id=(SELECT MAX(id) FROM decisions WHERE task_id=q.task_id
                AND undone_at IS NULL AND superseded_by IS NULL) WHERE q.iteration_id=? ORDER BY q.ordinal""",
                (iteration_id,)).fetchall()
        return [dict(r) | json.loads(r["payload"]) | {"ordinal": r["ordinal"],
                "decision": r["action"], "corrected_bbox": json.loads(r["corrected_bbox"]) if r["corrected_bbox"] else None}
                for r in rows]

    def task(self, task_id):
        with self.db() as con:
            row = con.execute("SELECT * FROM queue WHERE task_id=?", (task_id,)).fetchone()
        if not row:
            raise KeyError(task_id)
        return dict(row) | json.loads(row["payload"])

    def save_decision(self, task_id, action, reviewer, corrected_target=None, bbox=None):
        item = self.task(task_id)
        iteration = self.active_iteration()
        if item["iteration_id"] != iteration["id"] or iteration["state"] != "REVIEW_QUEUE":
            raise ValueError("Queue is not open for review")
        if action not in DECISIONS[item["kind"]]:
            raise ValueError("Action is unavailable for this task")
        if not reviewer or len(reviewer.strip()) > 80:
            raise ValueError("Reviewer is required")
        if corrected_target is not None and corrected_target not in self.classes:
            raise ValueError("Unknown class")
        if action == "relabel" and corrected_target is None:
            raise ValueError("Choose a corrected class")
        if action == "other_species" and corrected_target is None:
            raise ValueError("Choose a class or mark uncertain")
        if action == "same_species":
            ref = item["reference_id"]
            with self.db() as con:
                suspect = con.execute("""SELECT action FROM decisions d JOIN queue q ON d.task_id=q.task_id
                    WHERE q.sample_id=? AND d.undone_at IS NULL AND d.superseded_by IS NULL
                    ORDER BY d.id DESC LIMIT 1""", (ref,)).fetchone()
            if suspect and suspect[0] in ("relabel", "uninformative", "uncertain") and corrected_target is None:
                raise ValueError("Reference label was questioned; choose a class explicitly")
            corrected_target = corrected_target if corrected_target is not None else item["reference_target"]
        if bbox is not None and not valid_bbox(bbox, int(self.composition[item["bouquet_id"]]["width"]),
                                               int(self.composition[item["bouquet_id"]]["height"])):
            raise ValueError("BBox is outside the bouquet")
        if action == "bad_bbox" and bbox is not None:
            raise ValueError("Рамка исправлена: выберите «Тот же вид» или «Другой вид». Чтобы отметить невозможность выделить цветок, восстановите исходную рамку.")
        if action == "recrop" and bbox is None:
            raise ValueError("Draw or enter a corrected bbox")
        with self.db() as con:
            con.execute("BEGIN IMMEDIATE")
            prev = con.execute("SELECT id FROM decisions WHERE task_id=? AND undone_at IS NULL AND superseded_by IS NULL",
                               (task_id,)).fetchone()
            cur = con.execute("""INSERT INTO decisions(iteration_id,task_id,action,corrected_target,bbox,reviewer,created_at)
                VALUES(?,?,?,?,?,?,?)""", (iteration["id"], task_id, action, corrected_target,
                                              json.dumps(bbox) if bbox is not None else None, reviewer.strip(), now()))
            if prev:
                con.execute("UPDATE decisions SET superseded_by=? WHERE id=?", (cur.lastrowid, prev[0]))
            done = con.execute("""SELECT COUNT(*) FROM queue q WHERE q.iteration_id=? AND EXISTS
                (SELECT 1 FROM decisions d WHERE d.task_id=q.task_id AND d.undone_at IS NULL AND d.superseded_by IS NULL)""",
                (iteration["id"],)).fetchone()[0]
            total = con.execute("SELECT COUNT(*) FROM queue WHERE iteration_id=?", (iteration["id"],)).fetchone()[0]
            if done == total:
                con.execute("UPDATE iterations SET state='SAVE_DECISIONS',completed_at=? WHERE id=?", (now(), iteration["id"]))
                con.execute("INSERT INTO jobs(iteration_id,status,stage,created_at,updated_at) VALUES(?,'pending','SAVE_DECISIONS',?,?)",
                            (iteration["id"], now(), now()))
        return {"done": done, "total": total, "state": "SAVE_DECISIONS" if done == total else "REVIEW_QUEUE"}

    def undo(self, task_id=None):
        iteration = self.active_iteration()
        if iteration["state"] not in ("REVIEW_QUEUE", "SAVE_DECISIONS"):
            raise ValueError("The review queue is closed")
        with self.db() as con:
            con.execute("BEGIN IMMEDIATE")
            if iteration["state"] == "SAVE_DECISIONS":
                job = con.execute("SELECT id,status FROM jobs WHERE iteration_id=? ORDER BY id DESC LIMIT 1",
                                  (iteration["id"],)).fetchone()
                if not job or job["status"] != "pending":
                    raise ValueError("Worker already started this iteration")
                con.execute("DELETE FROM jobs WHERE id=?", (job["id"],))
                con.execute("UPDATE iterations SET state='REVIEW_QUEUE',completed_at=NULL WHERE id=?", (iteration["id"],))
            if task_id:
                row = con.execute("SELECT id FROM decisions WHERE task_id=? AND undone_at IS NULL ORDER BY id DESC LIMIT 1",
                                  (task_id,)).fetchone()
            else:
                row = con.execute("SELECT id FROM decisions WHERE iteration_id=? AND undone_at IS NULL ORDER BY id DESC LIMIT 1",
                                  (iteration["id"],)).fetchone()
            if not row:
                raise ValueError("Nothing to undo")
            con.execute("UPDATE decisions SET undone_at=? WHERE id=?", (now(), row[0]))
            con.execute("UPDATE decisions SET superseded_by=NULL WHERE superseded_by=? AND undone_at IS NULL", (row[0],))
        return {"undone_id": row[0]}

    def _active_decisions(self, con, iteration_id):
        return [dict(r) for r in con.execute("""SELECT d.*,q.kind,q.sample_id,q.bouquet_id,q.payload FROM decisions d
            JOIN queue q ON q.task_id=d.task_id WHERE d.iteration_id=? AND d.undone_at IS NULL
            AND d.superseded_by IS NULL ORDER BY d.id""", (iteration_id,))]

    def v4_reviews(self):
        """Audited binary reviews; control bouquets and uncertain labels stay out of training."""
        output = self.root / "experiments/v4/objectness/output"
        reviewed = output / "reviewed.csv"
        audit = output / "label_audit.json"
        if not reviewed.is_file() or not audit.is_file():
            return []
        metadata = json.loads(audit.read_text(encoding="utf-8"))
        if metadata.get("status") != "passed" or hashlib.sha256(reviewed.read_bytes()).hexdigest() != metadata["sha256"]["reviewed.csv"]:
            raise ValueError("v4 reviewed.csv does not match its audit")
        rows = read_csv(reviewed)
        if len(rows) != metadata["reviewed"] or len({r["candidate_id"] for r in rows}) != len(rows):
            raise ValueError("v4 review count or candidate IDs changed")
        for r in rows:
            if r["objectness_label"] not in ("plant", "background", "uncertain"):
                raise ValueError("Invalid v4 objectness label")
            bid = r["bouquet_id"]
            if bid not in self.composition or bid not in self.fold or int(r["fold"]) != self.fold[bid]:
                raise ValueError("Invalid v4 bouquet fold")
            if not valid_bbox(json.loads(r["bbox"]), int(self.composition[bid]["width"]),
                              int(self.composition[bid]["height"])):
                raise ValueError("Invalid v4 bbox")
        return rows

    def build_dataset(self, iteration_id):
        with self.db() as con:
            existing = con.execute("SELECT * FROM dataset_versions WHERE iteration_id=?", (iteration_id,)).fetchone()
            if existing:
                return dict(existing)
            parent = con.execute("SELECT * FROM dataset_versions WHERE active=1 ORDER BY id DESC LIMIT 1").fetchone()
            decisions = self._active_decisions(con, iteration_id)
        # Replay every active human decision, including earlier iterations. Model rollback never drops reviews.
        with self.db() as con:
            all_decisions = [dict(r) for r in con.execute("""SELECT d.*,q.kind,q.sample_id,q.bouquet_id,q.payload
                FROM decisions d JOIN queue q ON q.task_id=d.task_id
                WHERE d.iteration_id<=? AND d.undone_at IS NULL AND d.superseded_by IS NULL ORDER BY d.id""",
                (iteration_id,))]
            next_version = con.execute("SELECT COALESCE(MAX(id),0)+1 FROM dataset_versions").fetchone()[0]
        overrides = {d["sample_id"]: d for d in all_decisions if d["sample_id"]}
        records = []
        version_id = int(next_version)
        for bid in sorted(self.pool):
            comp = self.composition[bid]
            for sid in self.by_bouquet[bid]:
                original = self.boxes[sid]
                target = int(self.train[sid]["Target"])
                d = overrides.get(sid)
                action = d["action"] if d else None
                if action == "uninformative":
                    source, weight = "rejected", 0.0
                elif action == "uncertain":
                    source, weight = "uncertain", 0.0
                elif action in ("relabel", "recrop"):
                    source, weight = "human_corrected", 1.0
                elif action == "keep":
                    source, weight = "human_confirmed", 1.0
                else:
                    source, weight = "original", 1.0
                records.append({"sample_id": sid, "bouquet_id": bid, "source_image": comp["image_path"],
                    "crop_path": None if action == "recrop" else f"train/{sid}.jpg", "original_bbox": original,
                    "current_bbox": json.loads(d["bbox"]) if d and d["bbox"] else original,
                    "original_target": target, "current_target": d["corrected_target"] if d and d["action"] == "relabel" else target,
                    "label_source": source, "reference_id": None, "confidence": None, "objectness_score": None,
                    "similarity_score": None, "sample_weight": weight, "review_status": action or "unreviewed",
                    "reviewer": d["reviewer"] if d else None, "iteration_id": iteration_id if d else None,
                    "dataset_version": version_id, "model_version": None, "timestamp": d["created_at"] if d else None})
        seen_new = defaultdict(list)
        reviewed_boxes = defaultdict(list)
        for d in all_decisions:
            if d["kind"] not in ("similarity", "objectness"):
                continue
            item = json.loads(d["payload"])
            reviewed_boxes[d["bouquet_id"]].append(item["bbox"])
            if d["bbox"]:
                reviewed_boxes[d["bouquet_id"]].append(json.loads(d["bbox"]))
            action = d["action"]
            if action not in ("same_species", "other_species", "plant", "background"):
                continue
            box = json.loads(d["bbox"]) if d["bbox"] else item["bbox"]
            bid = d["bouquet_id"]
            if any(iou(box, old) >= .5 for old in seen_new[bid]):
                continue
            seen_new[bid].append(box)
            target = d["corrected_target"] if action in ("same_species", "other_species") else None
            records.append({"sample_id": d["task_id"], "bouquet_id": bid,
                "source_image": self.composition[bid]["image_path"], "crop_path": None,
                "original_bbox": None, "current_bbox": box, "original_target": None,
                "current_target": target, "label_source": "human_new" if target is not None else "human_confirmed" if action == "plant" else "rejected",
                "reference_id": item.get("reference_id"), "confidence": item.get("confidence"),
                "objectness_score": None, "similarity_score": item.get("similarity"),
                "sample_weight": 1.0 if target is not None else 0.0, "review_status": action,
                "reviewer": d["reviewer"], "iteration_id": iteration_id, "dataset_version": version_id,
                "model_version": None, "timestamp": d["created_at"]})
        for r in self.v4_reviews():
            bid = r["bouquet_id"]
            action = r["objectness_label"]
            if bid not in self.pool or action == "uncertain":
                continue
            box = json.loads(r["bbox"])
            if any(iou(box, old) >= .5 for old in reviewed_boxes[bid] + seen_new[bid]):
                continue
            seen_new[bid].append(box)
            records.append({"sample_id": "v4_" + r["candidate_id"], "bouquet_id": bid,
                "source_image": self.composition[bid]["image_path"], "crop_path": None,
                "original_bbox": None, "current_bbox": box, "original_target": None,
                "current_target": None, "label_source": "human_confirmed" if action == "plant" else "rejected",
                "reference_id": None, "confidence": float(r["teacher_confidence"]),
                "objectness_score": None, "similarity_score": None,
                "sample_weight": 1.0 if action == "plant" else 0.0, "review_status": action,
                "reviewer": r["reviewer"], "iteration_id": None, "dataset_version": version_id,
                "model_version": None, "timestamp": r["timestamp"], "annotation_source": "v4_reviewed.csv"})
        # Completed class-focused reviews remain part of later balanced versions.
        from focus_lab import confirmed_records
        records.extend(confirmed_records(self, version_id))
        path = self.db_path.parent / f"dataset_v{version_id:04d}.jsonl"
        content = "".join(json.dumps(r, ensure_ascii=False, sort_keys=True) + "\n" for r in records)
        temp = path.with_suffix(".tmp")
        temp.write_text(content, encoding="utf-8")
        temp.replace(path)
        sha = hashlib.sha256(content.encode()).hexdigest()
        with self.db() as con:
            con.execute("BEGIN IMMEDIATE")
            con.execute("UPDATE dataset_versions SET active=0")
            cur = con.execute("""INSERT INTO dataset_versions(iteration_id,parent_id,manifest_path,manifest_sha256,created_at,active)
                VALUES(?,?,?,?,?,1)""", (iteration_id, parent["id"] if parent else None, str(path), sha, now()))
            con.execute("UPDATE iterations SET dataset_version=? WHERE id=?", (cur.lastrowid, iteration_id))
        return {"id": cur.lastrowid, "manifest_path": str(path), "manifest_sha256": sha, "records": len(records)}

    def rollback_dataset(self, version_id):
        with self.db() as con:
            con.execute("BEGIN IMMEDIATE")
            if not con.execute("SELECT 1 FROM dataset_versions WHERE id=?", (version_id,)).fetchone():
                raise ValueError("Unknown dataset version")
            con.execute("UPDATE dataset_versions SET active=0")
            con.execute("UPDATE dataset_versions SET active=1 WHERE id=?", (version_id,))
        return version_id

    def summary(self):
        iteration = self.active_iteration()
        with self.db() as con:
            active = con.execute("SELECT * FROM dataset_versions WHERE active=1").fetchone()
            job = con.execute("SELECT * FROM jobs ORDER BY id DESC LIMIT 1").fetchone()
            counts = {r[0]: r[1] for r in con.execute("""SELECT d.action,COUNT(*) FROM decisions d
                WHERE d.undone_at IS NULL AND d.superseded_by IS NULL GROUP BY d.action""")}
            history = [dict(r) for r in con.execute("SELECT * FROM iterations ORDER BY id DESC LIMIT 20")]
            models = [dict(r) for r in con.execute("SELECT component,iteration_id,path,active FROM model_versions ORDER BY id DESC")]
        queue = self.queue(iteration["id"]) if iteration else []
        return {"iteration": iteration, "done": sum(bool(q["decision"]) for q in queue), "total": len(queue),
                "dataset_version": dict(active) if active else None, "job": dict(job) if job else None,
                "counts": counts, "history": history, "control_bouquets": len(self.control),
                "pool_bouquets": len(self.pool), "original_crops": len(self.train),
                "model_versions": models, "pseudo_labels_enabled": False}

    def compare_versions(self, left, right):
        with self.db() as con:
            rows = con.execute("SELECT id,manifest_path FROM dataset_versions WHERE id IN (?,?)", (left, right)).fetchall()
        paths = {r["id"]: Path(r["manifest_path"]) for r in rows}
        if left not in paths or right not in paths:
            raise ValueError("Unknown dataset version")
        def load(path):
            return {r["sample_id"]: r for r in (json.loads(line) for line in path.read_text().splitlines())}
        a, b = load(paths[left]), load(paths[right])
        changed = []
        for sid in sorted(a.keys() | b.keys()):
            before, after = a.get(sid), b.get(sid)
            if before is None or after is None or any(before[k] != after[k] for k in
                ("current_bbox", "current_target", "label_source", "review_status")):
                changed.append({"sample_id": sid, "before": before, "after": after})
        return {"left": left, "right": right, "changed_count": len(changed), "changes": changed}

"""Isolated checks. Synthetic decisions never enter the production SQLite file."""
from __future__ import annotations

import json
import sqlite3
import sys
import tempfile
import unittest
from collections import Counter
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from core import Lab, iou, valid_bbox  # noqa: E402
from worker import run_once  # noqa: E402
from cache import EmbeddingCache  # noqa: E402
import numpy as np  # noqa: E402


class LabTests(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        self.db = Path(self.tmp.name) / "lab.sqlite3"
        self.lab = Lab(db_path=self.db)
        self.lab.initialize()

    def test_data_and_split(self):
        self.assertEqual(len(self.lab.train), 3431)
        self.assertEqual(len(self.lab.by_bouquet), 1331)
        self.assertFalse(self.lab.pool & self.lab.control)
        self.assertTrue(all(self.lab.fold[b] in (1, 2) for b in self.lab.pool | self.lab.control))
        for task in self.lab.queue():
            comp = self.lab.composition[task["bouquet_id"]]
            self.assertTrue(valid_bbox(task["bbox"], int(comp["width"]), int(comp["height"])))
            self.assertIn(task["bouquet_id"], self.lab.pool)

    def test_queue_unique_and_diverse(self):
        queue = self.lab.queue()
        self.assertEqual(len(queue), 50)
        self.assertEqual(len({t["task_id"] for t in queue}), 50)
        # A fresh isolated DB has no generated proposals; all audited v4 crops are excluded.
        # A fresh DB has fewer than 35 available v5 comparisons, so the
        # remaining slots are filled by label audits.
        self.assertEqual(Counter(t["kind"] for t in queue),
                         Counter({"similarity": 32, "label": 13, "control": 5}))
        self.assertLessEqual(max(Counter(t["bouquet_id"] for t in queue).values()), 2)
        for t in queue:
            if t["kind"] in ("similarity", "objectness"):
                self.assertLess(max(iou(t["bbox"], self.lab.boxes[s])
                                    for s in self.lab.by_bouquet[t["bouquet_id"]]), .15)

    def test_save_undo_resume_and_validation(self):
        task = self.lab.queue()[0]
        self.lab.save_decision(task["task_id"], "uncertain", "test reviewer")
        self.assertEqual(Lab(db_path=self.db).queue()[0]["decision"], "uncertain")
        self.lab.undo()
        self.assertIsNone(self.lab.queue()[0]["decision"])
        with self.assertRaises(ValueError):
            self.lab.save_decision(task["task_id"], "same_species", "test reviewer", bbox=[-1, 0, 20, 20])
        comparison = next(t for t in self.lab.queue() if t["kind"] == "similarity")
        with self.assertRaisesRegex(ValueError, "Рамка исправлена"):
            self.lab.save_decision(comparison["task_id"], "bad_bbox", "test reviewer", bbox=comparison["bbox"])
        with self.assertRaises(ValueError):
            self.lab.save_decision(task["task_id"], "nonsense", "test reviewer")

    def test_embedding_cache_invalidation(self):
        cache = EmbeddingCache(Path(self.tmp.name) / "cache")
        self.assertTrue(cache.activate("backbone-a"))
        cache.put("sample-1", np.ones(512))
        self.assertIsNotNone(cache.get("sample-1"))
        self.assertFalse(cache.activate("backbone-a"))
        self.assertTrue(cache.activate("backbone-b"))
        self.assertIsNone(cache.get("sample-1"))

    def test_v4_reviews_enter_training_pool_only(self):
        version = self.lab.build_dataset(1)
        records = [json.loads(line) for line in Path(version["manifest_path"]).read_text().splitlines()]
        imported = [r for r in records if r.get("annotation_source") == "v4_reviewed.csv"]
        self.assertEqual(len(imported), 823)
        self.assertTrue(all(r["bouquet_id"] in self.lab.pool for r in imported))
        self.assertEqual(Counter(r["review_status"] for r in imported),
                         Counter({"plant": 440, "background": 383}))
        self.assertTrue(all(r["current_target"] is None for r in imported))

    def test_newer_decision_overrides_v4_review(self):
        row = next(r for r in self.lab.v4_reviews() if r["bouquet_id"] in self.lab.pool
                   and r["objectness_label"] != "uncertain")
        box = json.loads(row["bbox"])
        task = self.lab._candidate(row["bouquet_id"], box, "objectness", "test", .5)
        with self.lab.db() as con:
            con.execute("INSERT INTO queue VALUES(?,?,?,?,?,?,?)",
                        (1, 51, task["task_id"], "objectness", row["bouquet_id"], None, json.dumps(task)))
        self.lab.save_decision(task["task_id"], "uncertain", "test reviewer")
        version = self.lab.build_dataset(1)
        records = [json.loads(line) for line in Path(version["manifest_path"]).read_text().splitlines()]
        self.assertFalse(any(r["sample_id"] == "v4_" + row["candidate_id"] for r in records))

    def test_full_cycle_worker_version_rollback(self):
        queue = self.lab.queue()
        raw = next(t for t in queue if t["kind"] == "label")
        self.lab.save_decision(raw["task_id"], "keep", "isolated smoke")
        for task in queue:
            if task["task_id"] != raw["task_id"]:
                self.lab.save_decision(task["task_id"], "uncertain", "isolated smoke")
        self.assertEqual(self.lab.active_iteration()["state"], "SAVE_DECISIONS")
        with self.lab.db() as con:
            self.assertEqual(con.execute("SELECT COUNT(*) FROM jobs WHERE status='pending'").fetchone()[0], 1)
            with self.assertRaises(sqlite3.IntegrityError):
                con.execute("INSERT INTO jobs(iteration_id,status,stage,created_at,updated_at) VALUES(1,'pending','TRAIN_MODELS','x','x')")
        # The final decision remains undoable until the worker claims the job.
        self.lab.undo()
        self.assertEqual(self.lab.active_iteration()["state"], "REVIEW_QUEUE")
        self.lab.save_decision(queue[-1]["task_id"], "uncertain", "isolated smoke")
        self.assertTrue(run_once(self.lab, training=False))
        self.assertFalse(run_once(self.lab, training=False))
        self.assertEqual(self.lab.active_iteration()["id"], 2)
        self.assertEqual(self.lab.active_iteration()["state"], "REVIEW_QUEUE")
        with self.lab.db() as con:
            versions = con.execute("SELECT * FROM dataset_versions").fetchall()
            self.assertEqual(len(versions), 1)
            self.assertEqual(con.execute("SELECT COUNT(*) FROM jobs WHERE status='done'").fetchone()[0], 1)
        manifest = [json.loads(x) for x in Path(versions[0]["manifest_path"]).read_text().splitlines()]
        confirmed = next(r for r in manifest if r["sample_id"] == raw["sample_id"])
        self.assertEqual(confirmed["label_source"], "human_confirmed")
        self.assertEqual(sum(r["label_source"] == "pseudo_label" for r in manifest), 0)
        v2 = self.lab.build_dataset(2)
        second = [json.loads(x) for x in Path(v2["manifest_path"]).read_text().splitlines()]
        self.assertEqual(next(r for r in second if r["sample_id"] == raw["sample_id"])["label_source"], "human_confirmed")
        self.assertEqual(self.lab.compare_versions(1, 2)["changed_count"], 0)
        self.lab.rollback_dataset(1)
        with self.lab.db() as con:
            self.assertEqual(con.execute("SELECT id FROM dataset_versions WHERE active=1").fetchone()[0], 1)
            self.assertEqual(con.execute("SELECT COUNT(*) FROM decisions WHERE undone_at IS NULL AND superseded_by IS NULL").fetchone()[0], 50)


if __name__ == "__main__":
    unittest.main()

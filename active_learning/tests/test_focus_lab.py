"""Focus decisions are isolated from the balanced queue and only positives add labels."""
from __future__ import annotations

import json
import sys
import tempfile
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from core import Lab  # noqa: E402
from focus_lab import (start, decide, queue, confirmed_records, _build_focus_dataset,
                       same_region, catalog_count)  # noqa: E402


class FocusTests(unittest.TestCase):
    def test_distinct_regions_and_catalog_quantity(self):
        self.assertTrue(same_region([100, 100, 200, 200], [120, 110, 180, 190]))
        self.assertFalse(same_region([100, 100, 180, 180], [210, 100, 290, 180]))
        self.assertEqual(catalog_count("Роза - 8 шт. | Эрингиум - 5 шт.", "Эрингиум"), 5)
        self.assertIsNone(catalog_count("Роза - 8 шт.", "Эрингиум"))

    def test_binary_review_and_dataset(self):
        with tempfile.TemporaryDirectory() as directory:
            lab = Lab(db_path=Path(directory) / "lab.sqlite3")
            lab.initialize()
            lab.build_dataset(1)
            bid = sorted(lab.pool)[0]
            ref = lab.by_bouquet[bid][0]
            target = int(lab.train[ref]["Target"])
            start(lab, target)
            original = lab.boxes[ref]
            comp = lab.composition[bid]
            correction = [max(0, original[0] - 2), max(0, original[1] - 2),
                          min(int(comp["width"]), original[2] + 2),
                          min(int(comp["height"]), original[3] + 2)]
            with lab.db() as con:
                con.execute("UPDATE focus_cycles SET state='review' WHERE id=1")
                con.execute("UPDATE focus_jobs SET status='done' WHERE cycle_id=1")
                for ordinal in (1, 2):
                    payload = {"bbox": original, "reference_id": ref, "reference_target": target,
                               "confidence": .9, "objectness_probability": .9,
                               "similarity": .9, "model_source": {}}
                    con.execute("INSERT INTO focus_tasks VALUES(?,?,?,?,?)",
                                (f"focus_test_{ordinal}", 1, ordinal, bid, json.dumps(payload)))
            self.assertEqual(len(queue(lab)), 2)
            decide(lab, "focus_test_1", "same", "test", correction)
            result = decide(lab, "focus_test_2", "different", "test")
            self.assertEqual(result["state"], "training")
            positives = confirmed_records(lab, 2, include_cycle=1)
            self.assertEqual(len(positives), 1)
            self.assertEqual(positives[0]["current_bbox"], correction)
            self.assertEqual(positives[0]["current_target"], target)
            version = _build_focus_dataset(lab, 1)
            records = [json.loads(line) for line in Path(version["manifest_path"]).read_text().splitlines()]
            self.assertEqual(sum(r["sample_id"].startswith("focus_") for r in records), 1)
            self.assertFalse(any(r["sample_id"] == "focus_focus_test_2" for r in records))
            with lab.db() as con:
                con.execute("UPDATE focus_cycles SET state='complete' WHERE id=1")
            balanced = lab.build_dataset(2)
            later = [json.loads(line) for line in Path(balanced["manifest_path"]).read_text().splitlines()]
            self.assertEqual(sum(r["sample_id"] == "focus_focus_test_1" for r in later), 1)


if __name__ == "__main__":
    unittest.main()

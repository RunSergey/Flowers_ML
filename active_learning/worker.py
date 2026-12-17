"""Single-process worker; SQLite journal makes each stage resumable."""
from __future__ import annotations

import argparse
import fcntl
import json
import os
import time
from pathlib import Path

from core import DEFAULT_DB, ROOT, Lab, now


def setting(lab, key, default="0"):
    with lab.db() as con:
        row = con.execute("SELECT value FROM settings WHERE key=?", (key,)).fetchone()
    return row[0] if row else default


def set_setting(lab, key, value):
    with lab.db() as con:
        con.execute("INSERT INTO settings(key,value) VALUES(?,?) ON CONFLICT(key) DO UPDATE SET value=excluded.value",
                    (key, str(value)))


def control_job(lab, action):
    if action == "pause":
        set_setting(lab, "pause", "1")
    elif action == "resume":
        set_setting(lab, "pause", "0")
        with lab.db() as con:
            row = con.execute("SELECT id,state FROM iterations ORDER BY id DESC LIMIT 1").fetchone()
            if row and row["state"] == "PAUSED":
                con.execute("UPDATE iterations SET state='REGENERATE_CANDIDATES' WHERE id=?", (row["id"],))
                con.execute("INSERT INTO jobs(iteration_id,status,stage,created_at,updated_at) VALUES(?,'pending','REGENERATE_CANDIDATES',?,?)",
                            (row["id"], now(), now()))
    elif action == "stop_after_iteration":
        set_setting(lab, "stop_after", "1")
    elif action == "retry":
        with lab.db() as con:
            row = con.execute("SELECT id FROM jobs WHERE status='failed' ORDER BY id DESC LIMIT 1").fetchone()
            if not row:
                raise ValueError("No failed task")
            con.execute("UPDATE jobs SET status='pending',error=NULL,updated_at=? WHERE id=?", (now(), row[0]))
    elif action == "train_now":
        iteration = lab.active_iteration()
        if iteration["state"] != "SAVE_DECISIONS":
            raise ValueError("Finish the review queue before training")
        with lab.db() as con:
            if con.execute("SELECT 1 FROM jobs WHERE status IN ('pending','running')").fetchone():
                return {"status": "already_queued"}
            con.execute("INSERT INTO jobs(iteration_id,status,stage,created_at,updated_at) VALUES(?,'pending','BUILD_DATASET',?,?)",
                        (iteration["id"], now(), now()))
    return {"status": "ok"}


def update(lab, job_id, stage, progress, message=""):
    with lab.db() as con:
        con.execute("UPDATE jobs SET stage=?,progress=?,message=?,updated_at=? WHERE id=?",
                    (stage, progress, message, now(), job_id))
        if stage in ("BUILD_DATASET", "TRAIN_MODELS", "EVALUATE", "ACCEPT_OR_ROLLBACK", "REGENERATE_CANDIDATES"):
            con.execute("UPDATE iterations SET state=? WHERE id=(SELECT iteration_id FROM jobs WHERE id=?)",
                        (stage, job_id))


def run_once(lab, training=True):
    with lab.db() as con:
        con.execute("BEGIN IMMEDIATE")
        job = con.execute("SELECT * FROM jobs WHERE status='pending' ORDER BY id LIMIT 1").fetchone()
        if not job:
            return False
        con.execute("UPDATE jobs SET status='running',updated_at=? WHERE id=?", (now(), job["id"]))
        job = dict(job)
    jid, iid = job["id"], job["iteration_id"]
    try:
        if job["stage"] in ("SAVE_DECISIONS", "BUILD_DATASET"):
            update(lab, jid, "BUILD_DATASET", .15, "Создаётся версия датасета")
            version = lab.build_dataset(iid)
        else:
            with lab.db() as con:
                version = dict(con.execute("SELECT * FROM dataset_versions WHERE iteration_id=?", (iid,)).fetchone())
        while setting(lab, "pause") == "1":
            time.sleep(.5)
        if job["stage"] in ("SAVE_DECISIONS", "BUILD_DATASET", "TRAIN_MODELS"):
            update(lab, jid, "TRAIN_MODELS", .35, "Обновляются модели при наличии полезных меток")
            if training:
                from train_models import fast_update
                results = fast_update(lab, iid, version)
            else:
                results = {"mode": "isolated_smoke", "trained": []}
            result_path = lab.db_path.parent / f"iteration_{iid:04d}_training.json"
            result_path.write_text(json.dumps(results, ensure_ascii=False, indent=2), encoding="utf-8")
        while setting(lab, "pause") == "1":
            time.sleep(.5)
        update(lab, jid, "EVALUATE", .70, "Проверяются доступные контрольные метрики")
        from train_models import evaluate_versions
        evaluation = evaluate_versions(lab, iid) if training else {"status": "isolated_smoke"}
        (lab.db_path.parent / f"iteration_{iid:04d}_evaluation.json").write_text(
            json.dumps(evaluation, ensure_ascii=False, indent=2), encoding="utf-8")
        evaluation_message = {"no_model_update": "Новые модели не обучались",
                              "awaiting_fold_safe_control_evaluation": "Кандидаты моделей ожидают независимой оценки",
                              "objectness_control_evaluated": "Objectness проверен на контрольных букетах v4",
                              "isolated_smoke": "Изолированная проверка"}.get(evaluation.get("status"), "Проверка завершена")
        update(lab, jid, "ACCEPT_OR_ROLLBACK", .85, evaluation_message)
        # Candidate model versions remain inactive unless evaluation has independent evidence.
        if setting(lab, "stop_after") == "1":
            with lab.db() as con:
                con.execute("UPDATE iterations SET state='PAUSED' WHERE id=?", (iid,))
                con.execute("UPDATE jobs SET status='done',stage='PAUSED',progress=1,updated_at=? WHERE id=?", (now(), jid))
            set_setting(lab, "stop_after", "0")
            return True
        update(lab, jid, "REGENERATE_CANDIDATES", .95, "Составляется следующая очередь")
        if training and evaluation.get("objectness_control"):
            from generate_candidates import generate
            generate(lab, iid, iid + 1)
        with lab.db() as con:
            con.execute("INSERT OR IGNORE INTO iterations(id,state,created_at,dataset_version) VALUES(?,'INITIALIZE',?,?)",
                        (iid + 1, now(), version["id"]))
        lab.generate_queue(iid + 1)
        with lab.db() as con:
            con.execute("UPDATE jobs SET status='done',stage='REVIEW_QUEUE',progress=1,message='Следующая очередь готова',updated_at=? WHERE id=?",
                        (now(), jid))
        return True
    except Exception as exc:
        with lab.db() as con:
            con.execute("UPDATE jobs SET status='failed',error=?,message=?,updated_at=? WHERE id=?",
                        (repr(exc), str(exc), now(), jid))
        raise


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--once", action="store_true")
    args = parser.parse_args()
    lab = Lab(Path(os.environ.get("FLOWER_LAB_ROOT", ROOT)), Path(os.environ.get("FLOWER_LAB_DB", DEFAULT_DB)))
    from focus_lab import init as init_focus, run_once as run_focus_once
    init_focus(lab)
    lock_path = lab.db_path.parent / "worker.lock"
    with lock_path.open("w") as lock:
        try:
            fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError:
            raise SystemExit("Another worker is already running")
        # The file lock proves that any prior running process has exited.
        with lab.db() as con:
            con.execute("UPDATE jobs SET status='pending',updated_at=? WHERE status='running'", (now(),))
            con.execute("UPDATE focus_jobs SET status='pending',updated_at=? WHERE status='running'", (now(),))
        while True:
            worked = run_once(lab)
            if not worked:
                worked = run_focus_once(lab)
            if args.once:
                break
            if not worked:
                time.sleep(2)


if __name__ == "__main__":
    main()

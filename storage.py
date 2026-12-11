"""Структура базы SQLite и операции каталога и журнала."""

import hashlib
import json
import sqlite3
from contextlib import closing
from pathlib import Path

from engine import MAX_ITER, SEED, TEST_SIZE, Experiment

SCHEMA = """
CREATE TABLE IF NOT EXISTS datasets (
    id INTEGER PRIMARY KEY,
    name TEXT NOT NULL,
    sha256 TEXT NOT NULL,
    data BLOB NOT NULL,
    encoding TEXT NOT NULL,
    delimiter TEXT NOT NULL,
    row_count INTEGER NOT NULL,
    column_count INTEGER NOT NULL,
    UNIQUE(name, sha256, encoding, delimiter)
);
CREATE TABLE IF NOT EXISTS experiments (
    id INTEGER PRIMARY KEY,
    dataset_id INTEGER NOT NULL REFERENCES datasets(id),
    target TEXT NOT NULL,
    features TEXT NOT NULL,
    folds INTEGER NOT NULL,
    test_rows INTEGER NOT NULL,
    test_accuracy REAL NOT NULL,
    test_f1 REAL NOT NULL,
    test_warning INTEGER NOT NULL,
    seed INTEGER NOT NULL,
    max_iterations INTEGER NOT NULL,
    test_fraction REAL NOT NULL,
    created_at TEXT NOT NULL DEFAULT CURRENT_TIMESTAMP
);
CREATE TABLE IF NOT EXISTS results (
    experiment_id INTEGER NOT NULL REFERENCES experiments(id),
    rank INTEGER NOT NULL,
    layers TEXT NOT NULL,
    rate REAL NOT NULL,
    parameters INTEGER NOT NULL,
    accuracy REAL NOT NULL,
    f1 REAL NOT NULL,
    f1_std REAL NOT NULL,
    seconds REAL NOT NULL,
    warnings INTEGER NOT NULL,
    PRIMARY KEY (experiment_id, rank)
);
"""


class Storage:
    def __init__(self, path: Path):
        self.path = path
        path.parent.mkdir(parents=True, exist_ok=True)
        with closing(self.connect()) as db:
            db.executescript(SCHEMA)

    def connect(self):
        db = sqlite3.connect(self.path, timeout=10)
        db.row_factory = sqlite3.Row
        db.execute("PRAGMA foreign_keys = ON")
        return db

    def add_dataset(self, name, raw, encoding, delimiter, rows, columns):
        key = (name, hashlib.sha256(raw).hexdigest(), encoding, delimiter)
        with closing(self.connect()) as db, db:
            db.execute("""
                INSERT INTO datasets (name, sha256, encoding, delimiter, data, row_count, column_count)
                VALUES (?, ?, ?, ?, ?, ?, ?)
                ON CONFLICT(name, sha256, encoding, delimiter) DO NOTHING
            """, (*key, raw, rows, columns))
            return db.execute("""
                SELECT id FROM datasets WHERE name=? AND sha256=? AND encoding=? AND delimiter=?
            """, key).fetchone()["id"]

    def dataset(self, dataset_id):
        with closing(self.connect()) as db:
            return db.execute("SELECT * FROM datasets WHERE id=?", (dataset_id,)).fetchone()

    def datasets(self):
        with closing(self.connect()) as db:
            return db.execute("""
                SELECT id, name, row_count, column_count FROM datasets ORDER BY id DESC
            """).fetchall()

    def save(self, dataset_id, target, features, experiment: Experiment):
        with closing(self.connect()) as db, db:
            cursor = db.execute("""
                INSERT INTO experiments (dataset_id, target, features, folds, test_rows, test_accuracy,
                                         test_f1, test_warning, seed, max_iterations, test_fraction)
                VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
            """, (dataset_id, target, json.dumps(features, ensure_ascii=False), experiment.folds,
                  experiment.test_rows, experiment.test_accuracy, experiment.test_f1,
                  int(experiment.test_warning), SEED, MAX_ITER, TEST_SIZE))
            experiment_id = cursor.lastrowid
            db.executemany("""
                INSERT INTO results (experiment_id, rank, layers, rate, parameters, accuracy,
                                     f1, f1_std, seconds, warnings)
                VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
            """, [
                (experiment_id, rank, json.dumps(row.layers), row.rate, row.parameters, row.accuracy,
                 row.f1, row.f1_std, row.seconds, row.warnings)
                for rank, row in enumerate(experiment.candidates, 1)
            ])
        return experiment_id

    def history(self):
        with closing(self.connect()) as db:
            return db.execute("""
                SELECT e.*, d.name, r.layers, r.rate, r.f1
                FROM experiments e JOIN datasets d ON d.id=e.dataset_id
                JOIN results r ON r.experiment_id=e.id AND r.rank=1
                ORDER BY e.id DESC
            """).fetchall()

    def result(self, experiment_id):
        with closing(self.connect()) as db:
            experiment = db.execute("""
                SELECT e.*, d.name, d.sha256, d.row_count FROM experiments e
                JOIN datasets d ON d.id=e.dataset_id WHERE e.id=?
            """, (experiment_id,)).fetchone()
            rows = db.execute("""
                SELECT * FROM results WHERE experiment_id=? ORDER BY rank
            """, (experiment_id,)).fetchall()
        return experiment, rows

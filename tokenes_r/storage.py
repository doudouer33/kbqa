"""Durable run identity, retrieval/generation attempts, and audit exports."""

import fcntl
import hashlib
import json
import sqlite3
from contextlib import closing, contextmanager


def canonical_json(value):
    return json.dumps(value, sort_keys=True, ensure_ascii=False, allow_nan=False, separators=(",", ":"))


def config_id(config):
    return hashlib.sha256(canonical_json(config).encode()).hexdigest()


class Journal:
    def __init__(self, db):
        self.db = db

    def append(self, kind, key, row):
        key = canonical_json(key)
        with self.db:
            self.db.execute(
                """INSERT INTO attempts (kind, key, attempt, record)
                   SELECT ?, ?, coalesce(max(attempt), 0) + 1, ? FROM attempts
                   WHERE kind = ? AND key = ?""",
                (kind, key, canonical_json(row), kind, key),
            )

    def latest(self, kind):
        rows = self.db.execute(
            """SELECT attempt.key, attempt.record, attempt.attempt
               FROM attempts AS attempt
               JOIN (SELECT key, max(attempt) AS last FROM attempts WHERE kind = ? GROUP BY key) AS latest
               ON attempt.key = latest.key AND attempt.attempt = latest.last
               WHERE attempt.kind = ? ORDER BY attempt.key""",
            (kind, kind),
        )
        return {
            tuple(json.loads(key)): dict(json.loads(record), attempt=attempt)
            for key, record, attempt in rows
        }

    def history(self, kind):
        return [
            json.loads(record) for (record,) in self.db.execute(
                "SELECT record FROM attempts WHERE kind = ?", (kind,),
            )
        ]


@contextmanager
def open_run(output, manifest, resume):
    database = output / "run.sqlite3"
    if resume:
        if not database.is_file():
            raise ValueError(f"no run database to resume in {output}")
    else:
        output.mkdir(parents=True, exist_ok=False)
    with (output / ".lock").open("a") as lock:
        try:
            fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError as error:
            raise ValueError(f"run directory is locked by another process: {output}") from error

        with closing(sqlite3.connect(database)) as db:
            db.executescript("""
                CREATE TABLE IF NOT EXISTS run (
                    singleton INTEGER PRIMARY KEY CHECK (singleton = 1), manifest TEXT NOT NULL
                );
                CREATE TABLE IF NOT EXISTS attempts (
                    kind TEXT NOT NULL, key TEXT NOT NULL, attempt INTEGER NOT NULL, record TEXT NOT NULL,
                    PRIMARY KEY (kind, key, attempt)
                );
            """)
            existing = db.execute("SELECT manifest FROM run").fetchone()
            if existing:
                saved = json.loads(existing[0])
                if config_id(saved["config"]) != saved["config_id"]:
                    raise ValueError("saved run configuration does not match its fingerprint")
                if not resume or saved["config_id"] != manifest["config_id"]:
                    raise ValueError("run configuration differs; use a new output directory")
                manifest = saved
            else:
                if resume:
                    raise ValueError("run database has no saved manifest")
                with db:
                    db.execute("INSERT INTO run VALUES (1, ?)", (canonical_json(manifest),))
            yield Journal(db), manifest


def export_json(path, data, *, lines=False):
    temporary = path.with_suffix(path.suffix + ".tmp")
    with temporary.open("w", encoding="utf-8") as handle:
        if lines:
            for row in data:
                handle.write(canonical_json(row) + "\n")
        else:
            json.dump(data, handle, ensure_ascii=False, allow_nan=False, indent=2)
            handle.write("\n")
    temporary.replace(path)

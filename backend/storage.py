"""One SQLite transaction stores each case and all of its evidence assets."""
import json
import sqlite3
from contextlib import contextmanager
from pathlib import Path


def history_entry(analysis):
    history = {k: analysis[k] for k in ("id", "filename", "created_at", "width", "height", "elapsed_ms")}
    history.update(score=analysis["fusion"]["score"], status=analysis["fusion"]["status"],
                   thumbnail_url=f"/api/analysis/{analysis['id']}/assets/thumbnail")
    return history


class Store:
    def __init__(self, directory: Path):
        directory.mkdir(parents=True, exist_ok=True)
        self.path = directory / "veripixel.sqlite3"
        with self.connection() as db:
            db.execute("PRAGMA journal_mode=WAL")
            db.executescript("""
                CREATE TABLE IF NOT EXISTS analyses (
                    id TEXT PRIMARY KEY, created TEXT NOT NULL,
                    summary TEXT NOT NULL, history TEXT NOT NULL);
                CREATE INDEX IF NOT EXISTS analyses_created ON analyses(created DESC);
                CREATE TABLE IF NOT EXISTS assets (
                    analysis_id TEXT REFERENCES analyses(id) ON DELETE CASCADE,
                    name TEXT, mime TEXT NOT NULL, content BLOB NOT NULL,
                    PRIMARY KEY (analysis_id, name));
                CREATE TABLE IF NOT EXISTS jobs (
                    id TEXT PRIMARY KEY, created TEXT NOT NULL, state TEXT NOT NULL);
                CREATE TABLE IF NOT EXISTS ai_examples (
                    sha256 TEXT PRIMARY KEY,
                    analysis_id TEXT NOT NULL REFERENCES analyses(id) ON DELETE CASCADE,
                    label TEXT NOT NULL CHECK(label IN ('real','ai')),
                    aspect REAL NOT NULL,
                    fingerprint BLOB NOT NULL);
                CREATE INDEX IF NOT EXISTS ai_examples_aspect ON ai_examples(aspect);
            """)

    @contextmanager
    def connection(self):
        db = sqlite3.connect(self.path, timeout=30)
        db.execute("PRAGMA foreign_keys=ON")
        try:
            with db:
                yield db
        finally:
            db.close()

    def save(self, analysis, assets):
        history = history_entry(analysis)
        with self.connection() as db:
            db.execute("INSERT INTO analyses VALUES (?,?,?,?)", (
                analysis["id"], analysis["created_at"], json.dumps(analysis, allow_nan=False), json.dumps(history)))
            db.executemany("INSERT INTO assets VALUES (?,?,?,?)", (
                (analysis["id"], name, mime, content) for name, (mime, content) in assets.items()))

    def history(self):
        with self.connection() as db:
            return [json.loads(row[0]) for row in db.execute("SELECT history FROM analyses ORDER BY created DESC")]

    def get(self, analysis_id):
        with self.connection() as db:
            row = db.execute("SELECT summary FROM analyses WHERE id=?", (analysis_id,)).fetchone()
        return json.loads(row[0]) if row else None

    def asset(self, analysis_id, name):
        with self.connection() as db:
            return db.execute("SELECT mime,content FROM assets WHERE analysis_id=? AND name=?",
                              (analysis_id, name)).fetchone()

    def example_label(self, digest):
        with self.connection() as db:
            row = db.execute("SELECT label FROM ai_examples WHERE sha256=?", (digest,)).fetchone()
        return row[0] if row else None

    def has_examples(self):
        with self.connection() as db:
            return db.execute("SELECT 1 FROM ai_examples LIMIT 1").fetchone() is not None

    def nearby_examples(self, aspect):
        with self.connection() as db:
            return db.execute("SELECT label,fingerprint FROM ai_examples WHERE aspect BETWEEN ? AND ?",
                              (aspect * .98, aspect * 1.02)).fetchall()

    def set_example(self, analysis_id, digest, label, aspect, fingerprint):
        with self.connection() as db:
            return db.execute("""
                INSERT INTO ai_examples (sha256, analysis_id, label, aspect, fingerprint)
                SELECT ?, id, ?, ?, ? FROM analyses WHERE id=?
                ON CONFLICT(sha256) DO UPDATE SET analysis_id=excluded.analysis_id,
                    label=excluded.label, aspect=excluded.aspect, fingerprint=excluded.fingerprint
            """, (digest, label, aspect, fingerprint, analysis_id)).rowcount > 0

    def remove_example(self, digest):
        with self.connection() as db:
            db.execute("DELETE FROM ai_examples WHERE sha256=?", (digest,))

    def report_snapshot(self, analysis_id):
        """Read the case and its report images from one SQLite read snapshot."""
        with self.connection() as db:
            db.execute("BEGIN")
            row = db.execute("SELECT summary FROM analyses WHERE id=?", (analysis_id,)).fetchone()
            if row is None:
                return None
            assets = dict(db.execute("""
                SELECT name,content FROM assets WHERE analysis_id=? AND name IN
                ('preview','fusion','sift','orb','sift_lines','orb_lines','ela','dct',
                 'noise','before','truth','comparison')
            """, (analysis_id,)))
        return json.loads(row[0]), assets

    def delete(self, analysis_id):
        with self.connection() as db:
            return db.execute("DELETE FROM analyses WHERE id=?", (analysis_id,)).rowcount > 0

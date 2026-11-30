"""Persist benchmark progress while the local, single-worker web server stays responsive."""
import argparse
import json
import shutil
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime, timezone
from pathlib import Path
from threading import Lock
from uuid import uuid4

from .config import Settings
from .schemas import Job
from .storage import Store


def now():
    return datetime.now(timezone.utc).isoformat(timespec="milliseconds")


class Benchmarks:
    def __init__(self, store: Store):
        self.store = store
        self.root = store.path.parent / "benchmarks"
        self.lock = Lock()
        self.executor = ThreadPoolExecutor(max_workers=1, thread_name_prefix="veripixel-benchmark")

    def recover(self):
        with self.store.connection() as db:
            for job_id, state in db.execute("SELECT id,state FROM jobs").fetchall():
                job = json.loads(state)
                if job["status"] in ("running", "queued"):
                    job.update(status="failed", message="The previous server stopped during this run.")
                    db.execute("UPDATE jobs SET state=? WHERE id=?", (json.dumps(job), job_id))

    def write(self, job):
        with self.store.connection() as db:
            db.execute("""INSERT INTO jobs(id,created,state) VALUES(?,?,?)
                        ON CONFLICT(id) DO UPDATE SET state=excluded.state""",
                       (job["id"], now(), json.dumps(job, allow_nan=False)))

    def get(self, job_id=None):
        with self.store.connection() as db:
            if job_id is None:
                row = db.execute("SELECT state FROM jobs ORDER BY created DESC,rowid DESC LIMIT 1").fetchone()
            else:
                row = db.execute("SELECT state FROM jobs WHERE id=?", (job_id,)).fetchone()
        return json.loads(row[0]) if row else None

    def finish(self, job, result):
        job_id = job["id"]
        names = [name for name in result["artifacts"] if Path(name).name == name
                 and Path(name).suffix.lower() in {".json", ".jsonl", ".csv", ".png"}
                 and (self.root / job_id / name).is_file()]
        job.update(status="completed", progress=1., result=result, message="Benchmark complete.",
                   downloads={name: f"/api/benchmark/{job_id}/files/{name}" for name in names})
        self.write(job)

    def start(self, request):
        with self.lock:
            previous = self.get()
            if previous and previous["status"] in ("queued", "running"):
                return previous
            job = Job(id=uuid4().hex, status="queued", progress=0, message="Queued.").model_dump()
            self.write(job)
            self.executor.submit(self.run, job.copy(), request)
            return job

    def run(self, job, request):
        try:
            from .experiments.benchmark import run_benchmark
            def progress(done, total):
                job.update(status="running", progress=done / max(1, total), message=f"Processed {done} of {total} images.")
                self.write(job)
            progress(0, 1)
            result = run_benchmark(self.root / job["id"], profile=request.profile, seed=request.seed,
                                   train_models=request.train_models, progress=progress)
            self.finish(job, result)
        except Exception:
            import logging
            logging.getLogger(__name__).exception("Benchmark execution failed")
            job.update(status="failed", message="Benchmark failed. See the local server console for details.")
            self.write(job)

    def import_summary(self, path):
        result = json.loads(path.read_text(encoding="utf-8"))
        if not isinstance(result.get("metrics"), dict) or not isinstance(result.get("artifacts"), list):
            raise ValueError("Expected an exported VeriPixel benchmark summary.")
        job = Job(id=uuid4().hex, status="completed", progress=1, message="Imported.").model_dump()
        destination = self.root / job["id"]
        destination.mkdir(parents=True)
        for name in result["artifacts"]:
            if Path(name).name != name:
                raise ValueError("Expected flat artifact names.")
            if (path.parent / name).is_file():
                shutil.copy2(path.parent / name, destination / name)
        self.finish(job, result)
        return job["id"]


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Import an existing benchmark summary into this local workspace.")
    parser.add_argument("summary", type=Path)
    args = parser.parse_args()
    print(Benchmarks(Store(Settings().data_dir)).import_summary(args.summary))

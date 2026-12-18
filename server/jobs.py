"""A tiny render queue: one worker thread runs jobs one after another."""
from __future__ import annotations

import queue
import threading
import time
import traceback
import uuid
from dataclasses import dataclass, field
from typing import Callable


@dataclass
class Job:
    id: str
    project_id: str
    kind: str                          # preview | render
    state: str = "pending"             # pending | rendering | completed | failed | cancelled
    progress: float = 0.0
    error: str | None = None
    result: str | None = None          # output file name
    created: float = field(default_factory=time.time)
    cancel: threading.Event = field(default_factory=threading.Event, repr=False)

    def public(self) -> dict:
        return {"id": self.id, "project_id": self.project_id, "kind": self.kind, "state": self.state,
                "progress": round(self.progress, 3), "error": self.error, "result": self.result}


class JobQueue:
    def __init__(self) -> None:
        self.jobs: dict[str, Job] = {}
        self._q: queue.Queue[tuple[Job, Callable[[Job], str]]] = queue.Queue()
        threading.Thread(target=self._worker, daemon=True).start()

    def submit(self, project_id: str, kind: str, fn: Callable[[Job], str]) -> Job:
        job = Job(uuid.uuid4().hex[:10], project_id, kind)
        self.jobs[job.id] = job
        self._q.put((job, fn))
        return job

    def get(self, job_id: str) -> Job:
        return self.jobs[job_id]

    def _worker(self) -> None:
        from inkmotion import Cancelled
        while True:
            job, fn = self._q.get()
            if job.cancel.is_set():
                job.state = "cancelled"
                continue
            job.state = "rendering"
            try:
                job.result = fn(job)
                job.state, job.progress = "completed", 1.0
            except Cancelled:
                job.state = "cancelled"
            except Exception as e:  # report the reason to the UI
                traceback.print_exc()
                job.state, job.error = "failed", str(e) or type(e).__name__

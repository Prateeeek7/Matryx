"""Background job execution on a process pool, with per-task timeouts.

Independent algorithm runs (comparison configs, rate-distortion points) are
submitted as separate pool tasks and therefore execute in parallel processes.
A task that exceeds its timeout is recorded as failed; because a running
process cannot be interrupted cooperatively, the pool is then recycled
(workers terminated and restarted), which also fails any other in-flight task.
"""

from __future__ import annotations

import asyncio
import json
import multiprocessing as mp
import os
import time
import traceback
from concurrent.futures import ProcessPoolExecutor
from concurrent.futures.process import BrokenProcessPool
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any, Callable

from .store import new_id
from .workers import _init_worker

TASK_TIMEOUT = float(os.environ.get("E2I_TASK_TIMEOUT", 180))
WORKERS = int(os.environ.get("E2I_WORKERS", max(1, min(4, (os.cpu_count() or 2) - 1))))


class TaskTimeout(Exception):
    pass


@dataclass
class Job:
    id: str
    kind: str
    request: dict
    status: str = "queued"
    progress: float = 0.0
    message: str = ""
    created: float = field(default_factory=time.time)
    started: float | None = None
    finished: float | None = None
    total: int = 0
    completed: int = 0
    result: Any = None
    error: str | None = None
    progress_path: str | None = None

    def view(self, include_result=True):
        d = asdict(self)
        d.pop("progress_path")
        if self.progress_path and self.status == "running" and os.path.exists(self.progress_path):
            try:
                p = json.loads(Path(self.progress_path).read_text())
                d["progress"], d["message"] = p["progress"], p["message"]
            except (ValueError, OSError):
                pass
        if not include_result:
            d.pop("result")
        return d


class JobManager:
    def __init__(self, workers: int = WORKERS, progress_dir: Path | None = None):
        self.workers = workers
        self.jobs: dict[str, Job] = {}
        self._tasks: dict[str, asyncio.Task] = {}
        self.progress_dir = progress_dir
        self._new_pool()

    def _new_pool(self):
        self.pool = ProcessPoolExecutor(max_workers=self.workers, mp_context=mp.get_context("spawn"), initializer=_init_worker)

    def _recycle(self):
        for p in list(getattr(self.pool, "_processes", {}).values()):
            try:
                p.terminate()
            except Exception:
                pass
        self.pool.shutdown(wait=False, cancel_futures=True)
        self._new_pool()

    async def run(self, fn: Callable, *args, timeout: float = TASK_TIMEOUT):
        loop = asyncio.get_running_loop()
        try:
            fut = loop.run_in_executor(self.pool, fn, *args)
        except (BrokenProcessPool, RuntimeError):
            self._new_pool()
            fut = loop.run_in_executor(self.pool, fn, *args)
        try:
            return await asyncio.wait_for(fut, timeout)
        except asyncio.TimeoutError:
            self._recycle()
            raise TaskTimeout(f"task exceeded {timeout:.0f}s timeout")
        except BrokenProcessPool:
            self._new_pool()
            raise

    def submit(self, kind: str, request: dict, tasks: list[tuple[Callable, tuple]], combine: Callable[[list], Any], timeout: float = TASK_TIMEOUT, on_done: Callable | None = None, progress_file: bool = False) -> Job:
        job = Job(id=new_id(), kind=kind, request=request, total=len(tasks))
        if progress_file and self.progress_dir:
            self.progress_dir.mkdir(parents=True, exist_ok=True)
            job.progress_path = str(self.progress_dir / f"{job.id}.json")
            tasks = [(fn, args + (job.progress_path,)) for fn, args in tasks]
        self.jobs[job.id] = job
        self._tasks[job.id] = asyncio.get_running_loop().create_task(self._drive(job, tasks, combine, timeout, on_done))
        return job

    async def _drive(self, job: Job, tasks, combine, timeout, on_done):
        job.status, job.started = "running", time.time()
        results: list = [None] * len(tasks)

        async def one(i, fn, args):
            try:
                results[i] = await self.run(fn, *args, timeout=timeout)
            except asyncio.CancelledError:
                raise
            except Exception as e:  # recorded per item; never fabricated
                results[i] = {"error": f"{type(e).__name__}: {e}", "traceback": traceback.format_exc(limit=3)}
            job.completed += 1
            job.progress = job.completed / max(job.total, 1)
            job.message = f"{job.completed}/{job.total} tasks"

        try:
            await asyncio.gather(*(one(i, fn, a) for i, (fn, a) in enumerate(tasks)))
            job.result = combine(results)
            job.status = "done"
            if on_done:
                on_done(job)
        except asyncio.CancelledError:
            job.status = "cancelled"
        except Exception as e:
            job.status, job.error = "error", f"{type(e).__name__}: {e}"
        finally:
            job.finished = time.time()
            job.progress = 1.0 if job.status == "done" else job.progress

    def cancel(self, jid: str) -> bool:
        t = self._tasks.get(jid)
        if t and not t.done():
            t.cancel()
            return True
        return False

    def shutdown(self):
        self.pool.shutdown(wait=False, cancel_futures=True)

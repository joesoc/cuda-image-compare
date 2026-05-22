"""
Job queue manager for GPU/CPU-parallel image comparison work.

Concurrency is capped by ``max_concurrent_threads`` from config.json (or the
MAX_CONCURRENT_THREADS env-var override).  When every slot is occupied and a
new job arrives, a *thread exhaustion* event is recorded:

  logs/perf_counters.jsonl   – append-only event log (one JSON line per event)
  logs/perf_summary.json     – rolling summary updated after every event

All completed/failed jobs are appended to logs/jobs.jsonl.
"""

import asyncio
import json
import logging
import os
import uuid
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Coroutine, Dict, List, Optional

logger = logging.getLogger(__name__)

LOGS_DIR = Path(__file__).parent / "logs"
JOBS_LOG = LOGS_DIR / "jobs.jsonl"
PERF_COUNTERS_LOG = LOGS_DIR / "perf_counters.jsonl"
PERF_SUMMARY_FILE = LOGS_DIR / "perf_summary.json"

# Fallback used only when neither config.json nor env-var is present.
DEFAULT_MAX_CONCURRENT = 1


class JobStatus:
    QUEUED = "queued"
    PROCESSING = "processing"
    COMPLETED = "completed"
    FAILED = "failed"


class Job:
    """Tracks the full lifecycle of a single comparison request."""

    def __init__(
        self,
        job_number: int,
        image1_filename: str,
        image2_filename: str,
        queue_position_at_submit: int,
    ) -> None:
        self.job_id: str = str(uuid.uuid4())
        self.job_number: int = job_number
        self.status: str = JobStatus.QUEUED
        self.image1_filename: str = image1_filename
        self.image2_filename: str = image2_filename
        self.queue_position_at_submit: int = queue_position_at_submit

        self.created_at: datetime = datetime.now(timezone.utc)
        self.started_at: Optional[datetime] = None
        self.finished_at: Optional[datetime] = None

        self.result: Optional[Dict[str, Any]] = None
        self.error: Optional[str] = None

    # ── Derived timing fields ────────────────────────────────────────────────

    @property
    def queue_wait_seconds(self) -> Optional[float]:
        """Seconds spent waiting in the queue before processing began."""
        if self.started_at is None:
            return None
        return round((self.started_at - self.created_at).total_seconds(), 3)

    @property
    def processing_seconds(self) -> Optional[float]:
        """Seconds actually spent running the CUDA binary."""
        if self.started_at is None or self.finished_at is None:
            return None
        return round((self.finished_at - self.started_at).total_seconds(), 3)

    @property
    def total_seconds(self) -> Optional[float]:
        """Wall-clock seconds from submission to completion."""
        if self.finished_at is None:
            return None
        return round((self.finished_at - self.created_at).total_seconds(), 3)

    def to_dict(self) -> Dict[str, Any]:
        return {
            "job_id": self.job_id,
            "job_number": self.job_number,
            "status": self.status,
            "image1_filename": self.image1_filename,
            "image2_filename": self.image2_filename,
            "queue_position_at_submit": self.queue_position_at_submit,
            "created_at": self.created_at.isoformat(),
            "started_at": self.started_at.isoformat() if self.started_at else None,
            "finished_at": self.finished_at.isoformat() if self.finished_at else None,
            "queue_wait_seconds": self.queue_wait_seconds,
            "processing_seconds": self.processing_seconds,
            "total_seconds": self.total_seconds,
            "result": self.result,
            "error": self.error,
        }


class JobQueue:
    """
    Limits concurrency via an asyncio.Semaphore sized to ``max_concurrent``.

    FastAPI keeps accepting requests while jobs wait; once a slot is free
    the longest-waiting coroutine is resumed automatically.

    Thread-exhaustion events (all slots busy at submission time) are
    written to disk and exposed via ``perf_summary()``.
    """

    def __init__(self, max_concurrent: int) -> None:
        self._semaphore = asyncio.Semaphore(max_concurrent)
        self.max_concurrent: int = max_concurrent

        self._jobs: Dict[str, Job] = {}
        self._job_counter: int = 0

        # Active-thread accounting (asyncio is single-threaded: no locks needed)
        self._active_count: int = 0

        # In-memory performance counters
        self._exhaustion_count: int = 0
        self._peak_active: int = 0
        self._peak_queue_depth: int = 0

        LOGS_DIR.mkdir(parents=True, exist_ok=True)
        self._flush_perf_summary()   # write initial summary on startup

    # ── Job creation ─────────────────────────────────────────────────────────

    def create_job(self, image1_filename: str, image2_filename: str) -> Job:
        """Register a new job and return it in QUEUED state."""
        self._job_counter += 1
        position = self._count(JobStatus.QUEUED) + self._count(JobStatus.PROCESSING)
        self._peak_queue_depth = max(self._peak_queue_depth, position)
        job = Job(self._job_counter, image1_filename, image2_filename, position)
        self._jobs[job.job_id] = job
        return job

    # ── Job execution ─────────────────────────────────────────────────────────

    async def run_job(self, job: Job, work: Coroutine) -> Job:
        """
        Await a free thread slot then run *work*.

        If all ``max_concurrent`` slots are occupied at submission time a
        thread-exhaustion event is logged to disk before we suspend on the
        semaphore.  Any exception from *work* is re-raised after the job is
        marked FAILED so callers can map it to the right HTTP response.
        """
        # ── Exhaustion check ──────────────────────────────────────────────────
        # asyncio is single-threaded; no await between here and the acquire, so
        # _active_count cannot change underneath us — this check is race-free.
        if self._active_count >= self.max_concurrent:
            self._record_exhaustion(job)

        await self._semaphore.acquire()
        self._active_count += 1
        self._peak_active = max(self._peak_active, self._active_count)
        try:
            job.status = JobStatus.PROCESSING
            job.started_at = datetime.now(timezone.utc)
            try:
                job.result = await work
                job.status = JobStatus.COMPLETED
            except Exception as exc:
                job.status = JobStatus.FAILED
                job.error = str(exc)
                raise
            finally:
                job.finished_at = datetime.now(timezone.utc)
                self._persist(job)
        finally:
            self._active_count -= 1
            self._semaphore.release()
        return job

    # ── Persistence ──────────────────────────────────────────────────────────

    def _persist(self, job: Job) -> None:
        """Append one JSON line to the on-disk job log (best-effort)."""
        try:
            with open(JOBS_LOG, "a") as fh:
                fh.write(json.dumps(job.to_dict()) + "\n")
        except OSError:
            pass  # Never let a logging failure break the API response

    # ── Performance / exhaustion tracking ────────────────────────────────────

    def _record_exhaustion(self, job: Job) -> None:
        """
        Called synchronously (no awaits) when all thread slots are busy.
        Writes an event line to perf_counters.jsonl and refreshes
        perf_summary.json, then emits a WARNING via the standard logger.
        """
        self._exhaustion_count += 1
        now = datetime.now(timezone.utc).isoformat()
        queued_depth = self._count(JobStatus.QUEUED)

        event: Dict[str, Any] = {
            "event": "thread_exhaustion",
            "timestamp": now,
            "exhaustion_count": self._exhaustion_count,
            "active_threads": self._active_count,
            "max_threads": self.max_concurrent,
            "queued_jobs": queued_depth,
            "triggering_job_id": job.job_id,
            "triggering_job_number": job.job_number,
        }

        logger.warning(
            "THREAD EXHAUSTION #%d — all %d/%d thread slots occupied, "
            "%d job(s) waiting in queue. Triggered by job #%d (%s).",
            self._exhaustion_count,
            self._active_count,
            self.max_concurrent,
            queued_depth,
            job.job_number,
            job.job_id,
        )

        try:
            with open(PERF_COUNTERS_LOG, "a") as fh:
                fh.write(json.dumps(event) + "\n")
        except OSError as exc:
            logger.error("Could not write perf_counters.jsonl: %s", exc)

        self._flush_perf_summary()

    def _flush_perf_summary(self) -> None:
        """Overwrite perf_summary.json with the current in-memory counters."""
        summary: Dict[str, Any] = {
            "last_updated": datetime.now(timezone.utc).isoformat(),
            "max_concurrent_threads": self.max_concurrent,
            "total_jobs_submitted": self._job_counter,
            "total_jobs_completed": self._count(JobStatus.COMPLETED),
            "total_jobs_failed": self._count(JobStatus.FAILED),
            "currently_active": self._active_count,
            "currently_queued": self._count(JobStatus.QUEUED),
            "peak_active_threads": self._peak_active,
            "peak_queue_depth": self._peak_queue_depth,
            "thread_exhaustion_count": self._exhaustion_count,
        }
        try:
            # Write to a temp file then rename for atomic replacement
            tmp = PERF_SUMMARY_FILE.with_suffix(".tmp")
            tmp.write_text(json.dumps(summary, indent=2))
            tmp.replace(PERF_SUMMARY_FILE)
        except OSError as exc:
            logger.error("Could not write perf_summary.json: %s", exc)

    def _count(self, status: str) -> int:
        return sum(1 for j in self._jobs.values() if j.status == status)

    def _by_status(self, status: str) -> List[Job]:
        return [j for j in self._jobs.values() if j.status == status]

    def queue_status(self) -> Dict[str, Any]:
        """Live snapshot of what the queue is doing right now."""
        active = self._by_status(JobStatus.PROCESSING)
        queued = self._by_status(JobStatus.QUEUED)
        return {
            "active_jobs": len(active),
            "queued_jobs": len(queued),
            "max_concurrent_threads": self.max_concurrent,
            "threads_in_use": self._active_count,
            "threads_available": self.max_concurrent - self._active_count,
            "total_submitted": self._job_counter,
            "total_completed": self._count(JobStatus.COMPLETED),
            "total_failed": self._count(JobStatus.FAILED),
            "active_job_ids": [j.job_id for j in active],
            "queued_job_ids": [j.job_id for j in queued],
        }

    def all_jobs(self) -> List[Dict[str, Any]]:
        """All in-memory jobs, newest first."""
        return [
            j.to_dict()
            for j in sorted(self._jobs.values(), key=lambda j: j.job_number, reverse=True)
        ]

    def get_job(self, job_id: str) -> Optional[Dict[str, Any]]:
        job = self._jobs.get(job_id)
        return job.to_dict() if job else None

    def stats(self) -> Dict[str, Any]:
        """Aggregate timing and throughput statistics."""
        completed = self._by_status(JobStatus.COMPLETED)
        failed = self._by_status(JobStatus.FAILED)
        all_done = completed + failed

        proc_times = [j.processing_seconds for j in completed if j.processing_seconds is not None]
        wait_times = [j.queue_wait_seconds for j in all_done if j.queue_wait_seconds is not None]

        def _agg(lst: List[float]) -> Dict[str, Optional[float]]:
            if not lst:
                return {"avg": None, "min": None, "max": None}
            return {
                "avg": round(sum(lst) / len(lst), 3),
                "min": round(min(lst), 3),
                "max": round(max(lst), 3),
            }

        return {
            "total_jobs": len(self._jobs),
            "completed": len(completed),
            "failed": len(failed),
            "active": self._count(JobStatus.PROCESSING),
            "queued": self._count(JobStatus.QUEUED),
            "processing_seconds": _agg(proc_times),
            "queue_wait_seconds": _agg(wait_times),
        }

    def perf_summary(self) -> Dict[str, Any]:
        """In-memory performance counters; mirrors what is written to perf_summary.json."""
        return {
            "max_concurrent_threads": self.max_concurrent,
            "total_jobs_submitted": self._job_counter,
            "total_jobs_completed": self._count(JobStatus.COMPLETED),
            "total_jobs_failed": self._count(JobStatus.FAILED),
            "currently_active": self._active_count,
            "currently_queued": self._count(JobStatus.QUEUED),
            "peak_active_threads": self._peak_active,
            "peak_queue_depth": self._peak_queue_depth,
            "thread_exhaustion_count": self._exhaustion_count,
            "perf_counters_log": str(PERF_COUNTERS_LOG),
            "perf_summary_file": str(PERF_SUMMARY_FILE),
        }

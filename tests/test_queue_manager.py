"""
Unit tests for queue_manager.py — JobQueue and Job classes.

These tests exercise the queue logic directly without going through HTTP.
"""

import asyncio
import json
from datetime import datetime, timezone
from pathlib import Path
from unittest.mock import patch

import pytest

import sys, os
sys.path.insert(0, str(Path(__file__).parent.parent / "api"))

import queue_manager
from queue_manager import Job, JobQueue, JobStatus


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

def _make_queue(tmp_path: Path, max_concurrent: int = 2) -> JobQueue:
    """Create a JobQueue whose disk I/O is redirected to tmp_path."""
    logs_dir = tmp_path / "logs"
    with (
        patch.object(queue_manager, "LOGS_DIR", logs_dir),
        patch.object(queue_manager, "JOBS_LOG", logs_dir / "jobs.jsonl"),
        patch.object(queue_manager, "PERF_COUNTERS_LOG", logs_dir / "perf_counters.jsonl"),
        patch.object(queue_manager, "PERF_SUMMARY_FILE", logs_dir / "perf_summary.json"),
    ):
        # The patches need to stay active for the lifetime of the queue because
        # later method calls also reference the module-level constants.
        # We return both the queue and the patch context so callers can keep them alive.
        raise RuntimeError("use _queue_ctx instead")


class _QueueCtx:
    """Context manager that starts patches, creates a JobQueue, and tears down."""

    def __init__(self, tmp_path: Path, max_concurrent: int = 2):
        self.tmp_path = tmp_path
        self.max_concurrent = max_concurrent
        self._patches = []
        self.queue: JobQueue = None  # type: ignore

    def __enter__(self):
        logs_dir = self.tmp_path / "logs"
        self._patches = [
            patch.object(queue_manager, "LOGS_DIR", logs_dir),
            patch.object(queue_manager, "JOBS_LOG", logs_dir / "jobs.jsonl"),
            patch.object(queue_manager, "PERF_COUNTERS_LOG", logs_dir / "perf_counters.jsonl"),
            patch.object(queue_manager, "PERF_SUMMARY_FILE", logs_dir / "perf_summary.json"),
        ]
        for p in self._patches:
            p.start()
        self.queue = JobQueue(max_concurrent=self.max_concurrent)
        return self.queue

    def __exit__(self, *args):
        for p in self._patches:
            p.stop()


# ---------------------------------------------------------------------------
# Job class — timing properties
# ---------------------------------------------------------------------------

class TestJobTimingProperties:
    def test_queue_wait_seconds_none_before_started(self):
        job = Job(1, "a.png", "b.png", 0)
        assert job.queue_wait_seconds is None

    def test_processing_seconds_none_before_finished(self):
        job = Job(1, "a.png", "b.png", 0)
        job.started_at = datetime.now(timezone.utc)
        assert job.processing_seconds is None

    def test_total_seconds_none_before_finished(self):
        job = Job(1, "a.png", "b.png", 0)
        assert job.total_seconds is None

    def test_queue_wait_seconds_positive_after_start(self):
        job = Job(1, "a.png", "b.png", 0)
        job.started_at = datetime.now(timezone.utc)
        assert job.queue_wait_seconds >= 0.0

    def test_processing_seconds_positive_after_finish(self):
        job = Job(1, "a.png", "b.png", 0)
        job.started_at = datetime.now(timezone.utc)
        job.finished_at = datetime.now(timezone.utc)
        assert job.processing_seconds >= 0.0

    def test_total_seconds_positive_after_finish(self):
        job = Job(1, "a.png", "b.png", 0)
        job.finished_at = datetime.now(timezone.utc)
        assert job.total_seconds >= 0.0

    def test_to_dict_has_all_fields(self):
        job = Job(1, "a.png", "b.png", 0)
        d = job.to_dict()
        for field in (
            "job_id", "job_number", "status", "image1_filename", "image2_filename",
            "queue_position_at_submit", "created_at", "started_at", "finished_at",
            "queue_wait_seconds", "processing_seconds", "total_seconds",
            "result", "error",
        ):
            assert field in d, f"Missing field: {field}"

    def test_initial_status_is_queued(self):
        job = Job(1, "a.png", "b.png", 0)
        assert job.status == JobStatus.QUEUED

    def test_job_id_is_unique(self):
        jobs = [Job(i, "a.png", "b.png", 0) for i in range(10)]
        ids = {j.job_id for j in jobs}
        assert len(ids) == 10


# ---------------------------------------------------------------------------
# JobQueue — create_job
# ---------------------------------------------------------------------------

class TestCreateJob:
    def test_create_job_increments_counter(self, tmp_path):
        with _QueueCtx(tmp_path) as q:
            j1 = q.create_job("a.png", "b.png")
            j2 = q.create_job("c.png", "d.png")
            assert j2.job_number == j1.job_number + 1

    def test_create_job_sets_queued_status(self, tmp_path):
        with _QueueCtx(tmp_path) as q:
            job = q.create_job("a.png", "b.png")
            assert job.status == JobStatus.QUEUED

    def test_create_job_stores_filenames(self, tmp_path):
        with _QueueCtx(tmp_path) as q:
            job = q.create_job("img1.png", "img2.png")
            assert job.image1_filename == "img1.png"
            assert job.image2_filename == "img2.png"

    def test_create_job_registers_in_internal_dict(self, tmp_path):
        with _QueueCtx(tmp_path) as q:
            job = q.create_job("a.png", "b.png")
            assert q.get_job(job.job_id) is not None

    def test_queue_position_at_submit_is_zero_when_idle(self, tmp_path):
        with _QueueCtx(tmp_path) as q:
            job = q.create_job("a.png", "b.png")
            assert job.queue_position_at_submit == 0


# ---------------------------------------------------------------------------
# JobQueue — run_job (success path)
# ---------------------------------------------------------------------------

class TestRunJobSuccess:
    def test_job_status_is_completed_after_run(self, tmp_path):
        async def _run():
            with _QueueCtx(tmp_path) as q:
                job = q.create_job("a.png", "b.png")

                async def _work():
                    return {"mse": 0.0}

                await q.run_job(job, _work())
                assert job.status == JobStatus.COMPLETED

        asyncio.run(_run())

    def test_job_result_is_set(self, tmp_path):
        expected = {"mse": 0.01, "ssim": 0.99}

        async def _run():
            with _QueueCtx(tmp_path) as q:
                job = q.create_job("a.png", "b.png")

                async def _work():
                    return expected

                await q.run_job(job, _work())
                assert job.result == expected

        asyncio.run(_run())

    def test_timing_fields_set_after_success(self, tmp_path):
        async def _run():
            with _QueueCtx(tmp_path) as q:
                job = q.create_job("a.png", "b.png")

                async def _work():
                    return {}

                await q.run_job(job, _work())
                assert job.started_at is not None
                assert job.finished_at is not None
                assert job.queue_wait_seconds is not None
                assert job.processing_seconds is not None

        asyncio.run(_run())

    def test_completed_job_is_persisted_to_log(self, tmp_path):
        logs_dir = tmp_path / "logs"
        jobs_log = logs_dir / "jobs.jsonl"

        async def _run():
            with _QueueCtx(tmp_path) as q:
                job = q.create_job("a.png", "b.png")

                async def _work():
                    return {"mse": 0.0}

                await q.run_job(job, _work())

        asyncio.run(_run())

        assert jobs_log.exists()
        line = jobs_log.read_text().strip().splitlines()[-1]
        entry = json.loads(line)
        assert entry["status"] == "completed"


# ---------------------------------------------------------------------------
# JobQueue — run_job (failure path)
# ---------------------------------------------------------------------------

class TestRunJobFailure:
    def test_job_status_is_failed_on_exception(self, tmp_path):
        async def _run():
            with _QueueCtx(tmp_path) as q:
                job = q.create_job("a.png", "b.png")

                async def _boom():
                    raise ValueError("intentional error")

                with pytest.raises(ValueError):
                    await q.run_job(job, _boom())

                assert job.status == JobStatus.FAILED

        asyncio.run(_run())

    def test_job_error_field_set_on_exception(self, tmp_path):
        async def _run():
            with _QueueCtx(tmp_path) as q:
                job = q.create_job("a.png", "b.png")

                async def _boom():
                    raise RuntimeError("cuda oops")

                with pytest.raises(RuntimeError):
                    await q.run_job(job, _boom())

                assert "cuda oops" in job.error

        asyncio.run(_run())

    def test_failed_job_is_persisted(self, tmp_path):
        logs_dir = tmp_path / "logs"
        jobs_log = logs_dir / "jobs.jsonl"

        async def _run():
            with _QueueCtx(tmp_path) as q:
                job = q.create_job("a.png", "b.png")

                async def _boom():
                    raise RuntimeError("fail")

                with pytest.raises(RuntimeError):
                    await q.run_job(job, _boom())

        asyncio.run(_run())

        assert jobs_log.exists()
        entry = json.loads(jobs_log.read_text().strip().splitlines()[-1])
        assert entry["status"] == "failed"


# ---------------------------------------------------------------------------
# JobQueue — queue_status
# ---------------------------------------------------------------------------

class TestQueueStatus:
    def test_initial_state_is_idle(self, tmp_path):
        with _QueueCtx(tmp_path) as q:
            status = q.queue_status()
            assert status["active_jobs"] == 0
            assert status["queued_jobs"] == 0
            assert status["total_submitted"] == 0

    def test_max_concurrent_threads_reflects_construction(self, tmp_path):
        with _QueueCtx(tmp_path, max_concurrent=3) as q:
            assert q.queue_status()["max_concurrent_threads"] == 3

    def test_threads_available_equals_max_when_idle(self, tmp_path):
        with _QueueCtx(tmp_path, max_concurrent=4) as q:
            s = q.queue_status()
            assert s["threads_available"] == 4

    def test_total_completed_increments(self, tmp_path):
        async def _run():
            with _QueueCtx(tmp_path) as q:
                job = q.create_job("a.png", "b.png")

                async def _work():
                    return {}

                await q.run_job(job, _work())
                assert q.queue_status()["total_completed"] == 1

        asyncio.run(_run())

    def test_total_failed_increments_on_error(self, tmp_path):
        async def _run():
            with _QueueCtx(tmp_path) as q:
                job = q.create_job("a.png", "b.png")

                async def _boom():
                    raise RuntimeError("fail")

                with pytest.raises(RuntimeError):
                    await q.run_job(job, _boom())

                assert q.queue_status()["total_failed"] == 1

        asyncio.run(_run())


# ---------------------------------------------------------------------------
# JobQueue — all_jobs / get_job
# ---------------------------------------------------------------------------

class TestJobRetrieval:
    def test_all_jobs_returns_empty_initially(self, tmp_path):
        with _QueueCtx(tmp_path) as q:
            assert q.all_jobs() == []

    def test_all_jobs_newest_first(self, tmp_path):
        with _QueueCtx(tmp_path) as q:
            j1 = q.create_job("a.png", "b.png")
            j2 = q.create_job("c.png", "d.png")
            jobs = q.all_jobs()
            assert jobs[0]["job_number"] > jobs[1]["job_number"]

    def test_get_job_returns_none_for_unknown_id(self, tmp_path):
        with _QueueCtx(tmp_path) as q:
            assert q.get_job("nonexistent-id") is None

    def test_get_job_returns_dict(self, tmp_path):
        with _QueueCtx(tmp_path) as q:
            job = q.create_job("a.png", "b.png")
            result = q.get_job(job.job_id)
            assert isinstance(result, dict)
            assert result["job_id"] == job.job_id


# ---------------------------------------------------------------------------
# JobQueue — stats
# ---------------------------------------------------------------------------

class TestStats:
    def test_empty_stats_have_null_timings(self, tmp_path):
        with _QueueCtx(tmp_path) as q:
            s = q.stats()
            assert s["processing_seconds"] == {"avg": None, "min": None, "max": None}
            assert s["queue_wait_seconds"] == {"avg": None, "min": None, "max": None}

    def test_stats_after_one_completed_job(self, tmp_path):
        async def _run():
            with _QueueCtx(tmp_path) as q:
                job = q.create_job("a.png", "b.png")

                async def _work():
                    return {}

                await q.run_job(job, _work())
                s = q.stats()
                assert s["completed"] == 1
                assert s["failed"] == 0
                assert s["processing_seconds"]["avg"] is not None

        asyncio.run(_run())

    def test_stats_after_one_failed_job(self, tmp_path):
        async def _run():
            with _QueueCtx(tmp_path) as q:
                job = q.create_job("a.png", "b.png")

                async def _boom():
                    raise RuntimeError("fail")

                with pytest.raises(RuntimeError):
                    await q.run_job(job, _boom())

                s = q.stats()
                assert s["failed"] == 1

        asyncio.run(_run())


# ---------------------------------------------------------------------------
# JobQueue — perf_summary
# ---------------------------------------------------------------------------

class TestPerfSummary:
    def test_initial_exhaustion_count_is_zero(self, tmp_path):
        with _QueueCtx(tmp_path) as q:
            assert q.perf_summary()["thread_exhaustion_count"] == 0

    def test_max_concurrent_matches_construction(self, tmp_path):
        with _QueueCtx(tmp_path, max_concurrent=5) as q:
            assert q.perf_summary()["max_concurrent_threads"] == 5

    def test_exhaustion_recorded_when_all_slots_busy(self, tmp_path):
        """
        With max_concurrent=1, submitting a second job while the first is
        processing should trigger a thread-exhaustion event.
        """
        logs_dir = tmp_path / "logs"
        perf_log = logs_dir / "perf_counters.jsonl"

        barrier = asyncio.Event()

        async def _run():
            with _QueueCtx(tmp_path, max_concurrent=1) as q:
                job1 = q.create_job("a.png", "b.png")
                job2 = q.create_job("c.png", "d.png")

                async def _slow():
                    await barrier.wait()
                    return {}

                async def _fast():
                    return {}

                # Start job1 (occupies the only slot) without awaiting yet
                task1 = asyncio.ensure_future(q.run_job(job1, _slow()))
                # Give the event loop a chance to start task1 so _active_count == 1
                await asyncio.sleep(0)

                # job2 submission should detect exhaustion synchronously
                task2 = asyncio.ensure_future(q.run_job(job2, _fast()))
                await asyncio.sleep(0)

                # Release job1
                barrier.set()
                await task1
                await task2

                assert q.perf_summary()["thread_exhaustion_count"] >= 1

        asyncio.run(_run())

    def test_perf_summary_file_written_on_exhaustion(self, tmp_path):
        logs_dir = tmp_path / "logs"
        perf_summary_file = logs_dir / "perf_summary.json"
        barrier = asyncio.Event()

        async def _run():
            with _QueueCtx(tmp_path, max_concurrent=1) as q:
                job1 = q.create_job("a.png", "b.png")
                job2 = q.create_job("c.png", "d.png")

                async def _slow():
                    await barrier.wait()
                    return {}

                async def _fast():
                    return {}

                task1 = asyncio.ensure_future(q.run_job(job1, _slow()))
                await asyncio.sleep(0)
                task2 = asyncio.ensure_future(q.run_job(job2, _fast()))
                await asyncio.sleep(0)
                barrier.set()
                await task1
                await task2

        asyncio.run(_run())

        assert perf_summary_file.exists()
        data = json.loads(perf_summary_file.read_text())
        assert data["thread_exhaustion_count"] >= 1

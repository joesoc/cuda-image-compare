from contextlib import asynccontextmanager
from fastapi import FastAPI, UploadFile, File, HTTPException, Query
from fastapi.responses import JSONResponse
import asyncio
import subprocess
import tempfile
import os
import json
from pathlib import Path
import pynvml
from typing import Any, Dict, List, Optional

from queue_manager import JobQueue, JOBS_LOG, PERF_COUNTERS_LOG

# Path to compiled CUDA binary (built from kernels/image_compare_v4.cu)
EXECUTABLE = str(Path(__file__).parent.parent / "image_compare_v4")

CONFIG_FILE = Path(__file__).parent / "config.json"


def _load_max_concurrent() -> int:
    """
    Resolution order (highest priority first):
      1. MAX_CONCURRENT_THREADS environment variable
      2. max_concurrent_threads field in config.json
      3. Hard-coded default of 1
    """
    env_val = os.environ.get("MAX_CONCURRENT_THREADS")
    if env_val is not None:
        try:
            v = int(env_val)
            if v < 1:
                raise ValueError
            return v
        except ValueError:
            pass  # fall through to config file

    if CONFIG_FILE.exists():
        try:
            cfg = json.loads(CONFIG_FILE.read_text())
            v = int(cfg.get("max_concurrent_threads", 1))
            if v >= 1:
                return v
        except (json.JSONDecodeError, ValueError):
            pass

    return 1  # safe default


# ── Application lifespan ──────────────────────────────────────────────────────

job_queue: Optional[JobQueue] = None


@asynccontextmanager
async def lifespan(app: FastAPI):
    global job_queue
    max_threads = _load_max_concurrent()
    # Semaphore must be created inside the running event loop
    job_queue = JobQueue(max_concurrent=max_threads)
    pynvml.nvmlInit()
    yield
    pynvml.nvmlShutdown()


app = FastAPI(title="Image MSE Comparison API", lifespan=lifespan)


# ── Health / GPU info ─────────────────────────────────────────────────────────

@app.get("/health")
async def health() -> Dict[str, Any]:
    return {"status": "healthy", "gpu_available": True}


@app.get("/gpu-specs")
async def get_gpu_specs() -> Dict[str, Any]:
    try:
        device_count = pynvml.nvmlDeviceGetCount()
        gpus = []
        for i in range(device_count):
            handle = pynvml.nvmlDeviceGetHandleByIndex(i)

            name = pynvml.nvmlDeviceGetName(handle)
            if isinstance(name, bytes):
                name = name.decode("utf-8")

            memory = pynvml.nvmlDeviceGetMemoryInfo(handle)
            utilization = pynvml.nvmlDeviceGetUtilizationRates(handle)

            gpus.append({
                "id": i,
                "name": name,
                "memory_total_mb": memory.total // (1024 * 1024),
                "memory_free_mb": memory.free // (1024 * 1024),
                "memory_used_mb": memory.used // (1024 * 1024),
                "gpu_utilization_pct": utilization.gpu,
                "memory_utilization_pct": utilization.memory,
            })
        return {"gpu_count": device_count, "gpus": gpus}
    except Exception as e:
        raise HTTPException(status_code=500, detail=f"Failed to query GPU: {str(e)}")


# ── Image comparison (queued) ─────────────────────────────────────────────────

@app.post("/compare")
async def compare_images(
    image1: UploadFile = File(..., description="First image"),
    image2: UploadFile = File(..., description="Second image"),
) -> Dict[str, Any]:
    """
    Submit an image comparison job.  If the GPU is busy the request will
    wait in the queue and return once processing is complete.  The response
    includes the comparison result plus queue/timing metadata.
    """
    if not image1.content_type or not image1.content_type.startswith("image/"):
        raise HTTPException(400, "image1 must be an image file")
    if not image2.content_type or not image2.content_type.startswith("image/"):
        raise HTTPException(400, "image2 must be an image file")

    MAX_SIZE = 20 * 1024 * 1024
    content1 = await image1.read()
    content2 = await image2.read()
    if len(content1) > MAX_SIZE or len(content2) > MAX_SIZE:
        raise HTTPException(400, "Each image must be < 20 MB")

    job = job_queue.create_job(
        image1.filename or "image1",
        image2.filename or "image2",
    )

    # Keep temp directory alive for the duration of the queue wait + processing
    with tempfile.TemporaryDirectory() as tmp:
        path1 = os.path.join(tmp, f"img1_{image1.filename or 'img1'}")
        path2 = os.path.join(tmp, f"img2_{image2.filename or 'img2'}")
        Path(path1).write_bytes(content1)
        Path(path2).write_bytes(content2)

        async def _run_cuda() -> Dict[str, Any]:
            proc = await asyncio.to_thread(
                subprocess.run,
                [EXECUTABLE, path1, path2],
                capture_output=True,
                text=True,
                timeout=60,
                check=True,
            )
            output = proc.stdout
            start = output.find("===JSON_RESULT_BEGIN===")
            end = output.find("===JSON_RESULT_END===")
            if start == -1 or end == -1:
                raise RuntimeError(
                    f"Could not parse result from CUDA binary. Raw output: {output}"
                )
            json_str = output[start + len("===JSON_RESULT_BEGIN===\n") : end].strip()
            return json.loads(json_str)

        try:
            await job_queue.run_job(job, _run_cuda())
        except subprocess.CalledProcessError as e:
            raise HTTPException(500, f"CUDA program failed: {e.stderr}")
        except subprocess.TimeoutExpired:
            raise HTTPException(504, "Image comparison timed out after 60 s")
        except json.JSONDecodeError:
            raise HTTPException(500, "Failed to parse JSON output from CUDA binary")
        except RuntimeError as e:
            raise HTTPException(500, str(e))

    # job.result is set if status == COMPLETED; otherwise run_job re-raised above
    return {
        **job.result,
        "job": {
            "job_id": job.job_id,
            "job_number": job.job_number,
            "queue_position_at_submit": job.queue_position_at_submit,
            "queue_wait_seconds": job.queue_wait_seconds,
            "processing_seconds": job.processing_seconds,
            "total_seconds": job.total_seconds,
        },
    }


# ── Queue endpoints ───────────────────────────────────────────────────────────

@app.get("/queue/status", summary="Live queue snapshot")
async def queue_status() -> Dict[str, Any]:
    """
    Returns how many jobs are currently active / waiting, the maximum
    concurrency, and running totals for completed and failed jobs.
    """
    return job_queue.queue_status()


@app.get("/queue/stats", summary="Aggregate timing statistics")
async def queue_stats() -> Dict[str, Any]:
    """
    Returns aggregate statistics: avg / min / max processing time and
    queue-wait time across all in-memory jobs.
    """
    return job_queue.stats()


@app.get("/queue/jobs", summary="List all in-memory jobs")
async def list_jobs(
    status: Optional[str] = Query(
        None,
        description="Filter by status: queued | processing | completed | failed",
    )
) -> List[Dict[str, Any]]:
    """
    Returns all jobs tracked since the server started, newest first.
    Use ``?status=queued`` etc. to filter.
    """
    jobs = job_queue.all_jobs()
    if status:
        jobs = [j for j in jobs if j["status"] == status]
    return jobs


@app.get("/queue/jobs/{job_id}", summary="Get a single job by ID")
async def get_job(job_id: str) -> Dict[str, Any]:
    job = job_queue.get_job(job_id)
    if job is None:
        raise HTTPException(404, f"Job '{job_id}' not found")
    return job


@app.get("/queue/log", summary="Read persisted job log from disk")
async def get_job_log(
    limit: int = Query(100, ge=1, le=10_000, description="Maximum number of entries to return"),
) -> List[Dict[str, Any]]:
    """
    Returns the last *limit* entries from ``logs/jobs.jsonl``.
    This file persists across server restarts, unlike the in-memory job list.
    """
    if not JOBS_LOG.exists():
        return []
    lines = JOBS_LOG.read_text().splitlines()
    return [json.loads(line) for line in lines[-limit:] if line.strip()]


@app.get("/queue/perf", summary="In-memory performance counters")
async def get_perf_summary() -> Dict[str, Any]:
    """
    Returns live performance counters including thread exhaustion events,
    peak concurrency, and peak queue depth since the server started.
    The same data is written to ``logs/perf_summary.json`` after every
    exhaustion event and is available on disk between restarts.
    """
    return job_queue.perf_summary()


@app.get("/queue/perf/log", summary="Persisted thread-exhaustion event log")
async def get_perf_log(
    limit: int = Query(100, ge=1, le=10_000, description="Maximum number of events to return"),
) -> List[Dict[str, Any]]:
    """
    Returns the last *limit* thread-exhaustion events from
    ``logs/perf_counters.jsonl``.  Each entry records when all thread
    slots were occupied at job submission time.
    """
    if not PERF_COUNTERS_LOG.exists():
        return []
    lines = PERF_COUNTERS_LOG.read_text().splitlines()
    return [json.loads(line) for line in lines[-limit:] if line.strip()]


if __name__ == "__main__":
    import uvicorn
    uvicorn.run(app, host="0.0.0.0", port=8000)
# Configuration Reference

The API server is configured through **`api/config.json`**.  Settings can
also be overridden at runtime with environment variables, which take
precedence over the file.

---

## config.json

Location: `api/config.json`

```json
{
  "max_concurrent_threads": 2
}
```

The file is read once at server startup inside the FastAPI lifespan handler.
To apply a change, restart the server.

---

## Parameters

### `max_concurrent_threads`

| Attribute | Value |
|-----------|-------|
| Type | integer |
| Minimum | 1 |
| Default (if omitted) | 1 |
| Environment variable override | `MAX_CONCURRENT_THREADS` |

Controls the maximum number of image comparison jobs that may **execute
simultaneously**.  Internally this is the size of the `asyncio.Semaphore`
used by `JobQueue`.

**When to increase this value**

- You have multiple physical GPUs and want to run one CUDA job per device.
- You are running the CPU fallback path and have enough CPU cores / memory
  to saturate multiple parallel processes.

**When to leave it at 1**

- A single GPU is present.  The CUDA kernel already parallelises internally
  across all SM cores; running two CUDA kernels simultaneously on the same
  GPU causes resource contention and typically lowers overall throughput.

**Thread exhaustion**

When a new job arrives and all `max_concurrent_threads` slots are occupied,
a *thread exhaustion* event is fired:

1. A `WARNING` line is emitted via the Python logger (visible in the
   server terminal / systemd journal).
2. One JSON line is appended to `api/logs/perf_counters.jsonl`.
3. `api/logs/perf_summary.json` is overwritten with updated counters.

The job is **not rejected** — it waits in the queue and is processed as
soon as a slot is free.

---

## Environment Variable Override

Setting `MAX_CONCURRENT_THREADS` in the process environment overrides the
`config.json` value entirely.  This is useful for container deployments
where config files may not be convenient to mount.

```bash
# Override to 4 threads for a multi-GPU machine
MAX_CONCURRENT_THREADS=4 uvicorn api.main:app --host 0.0.0.0 --port 8000
```

Or in a Docker Compose file:
```yaml
services:
  api:
    environment:
      - MAX_CONCURRENT_THREADS=4
```

---

## Resolution Order

The value is resolved at startup in this order (highest priority first):

1. `MAX_CONCURRENT_THREADS` environment variable
2. `max_concurrent_threads` field in `api/config.json`
3. Hard-coded default of **1**

If the environment variable is set to a non-integer or a value less than 1,
it is silently ignored and the next source is tried.

---

## Log Files

All log files are written to `api/logs/` (created automatically on first
startup).

| File | Format | Written when |
|------|--------|--------------|
| `logs/jobs.jsonl` | Append-only JSONL | After every job completes or fails |
| `logs/perf_counters.jsonl` | Append-only JSONL | On every thread-exhaustion event |
| `logs/perf_summary.json` | Overwritten atomically | On every thread-exhaustion event and at server startup |

### jobs.jsonl schema

One JSON object per line.  See the [Job Object](api-reference.md#job-object)
section of the API reference for the full field list.

```jsonc
// Example line
{
  "job_id": "3fa85f64-5717-4562-b3fc-2c963f66afa6",
  "job_number": 7,
  "status": "completed",
  "image1_filename": "photo_a.jpg",
  "image2_filename": "photo_b.png",
  "queue_position_at_submit": 2,
  "created_at": "2026-05-22T14:00:05.123456+00:00",
  "started_at": "2026-05-22T14:00:09.944370+00:00",
  "finished_at": "2026-05-22T14:00:10.978370+00:00",
  "queue_wait_seconds": 4.821,
  "processing_seconds": 1.034,
  "total_seconds": 5.855,
  "result": { "mse": 312.45, "gpu_time_ms": 1.034, "..." : "..." },
  "error": null
}
```

### perf_counters.jsonl schema

One JSON object per line per thread-exhaustion event.

```jsonc
{
  "event": "thread_exhaustion",
  "timestamp": "2026-05-22T14:03:11.482910+00:00",
  "exhaustion_count": 15,
  "active_threads": 2,
  "max_threads": 2,
  "queued_jobs": 4,
  "triggering_job_id": "3fa85f64-5717-4562-b3fc-2c963f66afa6",
  "triggering_job_number": 23
}
```

### perf_summary.json schema

Overwritten after every exhaustion event; safe to read at any time (atomic
write via temp-file rename).

```json
{
  "last_updated": "2026-05-22T14:03:11.490000+00:00",
  "max_concurrent_threads": 2,
  "total_jobs_submitted": 42,
  "total_jobs_completed": 38,
  "total_jobs_failed": 1,
  "currently_active": 1,
  "currently_queued": 2,
  "peak_active_threads": 2,
  "peak_queue_depth": 7,
  "thread_exhaustion_count": 15
}
```

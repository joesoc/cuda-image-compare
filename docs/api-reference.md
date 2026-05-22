# API Reference

Base URL: `http://<host>:8000`

Interactive Swagger UI is served at `/docs` when the server is running.
The machine-readable OpenAPI 3.1 spec lives at [openapi.yaml](openapi.yaml).

---

## Table of Contents

- [Health](#health)
  - [GET /health](#get-health)
  - [GET /gpu-specs](#get-gpu-specs)
- [Comparison](#comparison)
  - [POST /compare](#post-compare)
- [Queue](#queue)
  - [GET /queue/status](#get-queuestatus)
  - [GET /queue/stats](#get-queuestats)
  - [GET /queue/jobs](#get-queuejobs)
  - [GET /queue/jobs/{job_id}](#get-queuejobsjob_id)
  - [GET /queue/log](#get-queuelog)
- [Performance](#performance)
  - [GET /queue/perf](#get-queueperf)
  - [GET /queue/perf/log](#get-queueperflog)

---

## Health

### GET /health

Liveness probe. Returns immediately; suitable for load-balancer health checks.

**Response 200**
```json
{
  "status": "healthy",
  "gpu_available": true
}
```

**Example**
```bash
curl http://localhost:8000/health
```

---

### GET /gpu-specs

Returns NVML hardware information for every GPU visible to the process.

**Response 200**
```json
{
  "gpu_count": 1,
  "gpus": [
    {
      "id": 0,
      "name": "NVIDIA GeForce RTX 4090",
      "memory_total_mb": 24564,
      "memory_free_mb": 22100,
      "memory_used_mb": 2464,
      "gpu_utilization_pct": 12,
      "memory_utilization_pct": 8
    }
  ]
}
```

**Error 500** — NVML query failed (driver not loaded, no GPU present).

**Example**
```bash
curl http://localhost:8000/gpu-specs
```

---

## Comparison

### POST /compare

Uploads two images, queues a GPU comparison job, and **blocks until the result
is ready**.  If all thread slots are occupied the HTTP connection is held open
until a slot becomes free — no polling required by the client.

#### Request

`Content-Type: multipart/form-data`

| Field | Type | Required | Description |
|-------|------|----------|-------------|
| `image1` | binary | Yes | First image. Any format supported by stb_image (JPEG, PNG, BMP, TGA, GIF, PSD, HDR). Max 20 MB. |
| `image2` | binary | Yes | Second image. Same constraints. |

If the two images differ in resolution the CUDA binary auto-resizes both to
the smaller of the two dimensions before comparison.

#### Response 200

```json
{
  "mse": 312.45678900,
  "cpu_time_ms": 48.271,
  "gpu_time_ms": 1.034,
  "speedup": 46.68,
  "width": 1920,
  "height": 1080,
  "channels": 3,
  "job": {
    "job_id": "3fa85f64-5717-4562-b3fc-2c963f66afa6",
    "job_number": 7,
    "queue_position_at_submit": 2,
    "queue_wait_seconds": 4.821,
    "processing_seconds": 1.034,
    "total_seconds": 5.855
  }
}
```

| Field | Description |
|-------|-------------|
| `mse` | Mean Squared Error (GPU). Lower = more similar; 0 = identical. |
| `cpu_time_ms` | Reference CPU calculation time in milliseconds. |
| `gpu_time_ms` | GPU kernel execution time in milliseconds. |
| `speedup` | `cpu_time_ms / gpu_time_ms`. |
| `width` / `height` | Dimensions of the compared images (post-resize). |
| `channels` | Colour channels (3 = RGB, 4 = RGBA). |
| `job.queue_position_at_submit` | Jobs ahead when this request arrived (0 = ran immediately). |
| `job.queue_wait_seconds` | Seconds spent waiting for a free thread slot. |
| `job.processing_seconds` | Seconds the CUDA binary ran. |
| `job.total_seconds` | Total wall-clock time from submission to response. |

#### Errors

| Status | Cause |
|--------|-------|
| 400 | Non-image MIME type or file > 20 MB. |
| 500 | CUDA binary crashed or output could not be parsed. |
| 504 | CUDA binary did not respond within 60 seconds. |

#### Examples

**curl**
```bash
curl -X POST http://localhost:8000/compare \
  -F "image1=@samples/image1.jpg" \
  -F "image2=@samples/image2.png"
```

**Python (requests)**
```python
import requests

with open("samples/image1.jpg", "rb") as f1, open("samples/image2.png", "rb") as f2:
    r = requests.post(
        "http://localhost:8000/compare",
        files={"image1": f1, "image2": f2},
        timeout=120,
    )
r.raise_for_status()
print(r.json())
```

---

## Queue

All queue endpoints are read-only and return data from the current server
session only, unless otherwise noted.

### GET /queue/status

Real-time snapshot of the job queue.

**Response 200**
```json
{
  "active_jobs": 1,
  "queued_jobs": 3,
  "max_concurrent_threads": 2,
  "threads_in_use": 1,
  "threads_available": 1,
  "total_submitted": 42,
  "total_completed": 38,
  "total_failed": 0,
  "active_job_ids": ["3fa85f64-5717-4562-b3fc-2c963f66afa6"],
  "queued_job_ids": [
    "b94f07b2-...",
    "c3e12a88-...",
    "d09f1234-..."
  ]
}
```

| Field | Description |
|-------|-------------|
| `threads_in_use` | Slots currently executing a CUDA job. |
| `threads_available` | `max_concurrent_threads − threads_in_use`. |
| `active_job_ids` | UUIDs of jobs currently executing. |
| `queued_job_ids` | UUIDs of jobs waiting for a slot, oldest first. |

**Example**
```bash
curl http://localhost:8000/queue/status
```

---

### GET /queue/stats

Aggregate timing statistics over all in-memory jobs.

**Response 200**
```json
{
  "total_jobs": 42,
  "completed": 38,
  "failed": 1,
  "active": 1,
  "queued": 2,
  "processing_seconds": {
    "avg": 1.204,
    "min": 0.871,
    "max": 3.102
  },
  "queue_wait_seconds": {
    "avg": 2.341,
    "min": 0.000,
    "max": 9.887
  }
}
```

All `avg / min / max` values are `null` if no jobs have completed yet.

**Example**
```bash
curl http://localhost:8000/queue/stats
```

---

### GET /queue/jobs

Lists all jobs tracked in the current server session, newest first.

**Query Parameters**

| Parameter | Type | Default | Description |
|-----------|------|---------|-------------|
| `status` | string | — | Filter: `queued` \| `processing` \| `completed` \| `failed` |

**Response 200** — array of [Job objects](#job-object).

**Examples**
```bash
# All jobs
curl http://localhost:8000/queue/jobs

# Only jobs currently waiting
curl "http://localhost:8000/queue/jobs?status=queued"

# Only failed jobs
curl "http://localhost:8000/queue/jobs?status=failed"
```

---

### GET /queue/jobs/{job_id}

Returns a single job by its UUID.

**Path Parameters**

| Parameter | Description |
|-----------|-------------|
| `job_id` | UUID v4 of the job, as returned by `/compare`. |

**Response 200** — [Job object](#job-object).

**Response 404** — job not found (may have been from a previous server session; use `/queue/log` instead).

**Example**
```bash
curl http://localhost:8000/queue/jobs/3fa85f64-5717-4562-b3fc-2c963f66afa6
```

---

### GET /queue/log

Reads entries from the on-disk `api/logs/jobs.jsonl` file.  Unlike
`/queue/jobs`, this persists across server restarts.

**Query Parameters**

| Parameter | Type | Default | Max | Description |
|-----------|------|---------|-----|-------------|
| `limit` | integer | 100 | 10000 | Number of most-recent entries to return. |

**Response 200** — array of [Job objects](#job-object).

**Example**
```bash
# Last 50 completed entries
curl "http://localhost:8000/queue/log?limit=50"
```

---

## Performance

### GET /queue/perf

Returns in-memory performance counters.  The same data is written to
`api/logs/perf_summary.json` after every thread-exhaustion event.

A **thread exhaustion** occurs when a job is submitted and all
`max_concurrent_threads` slots are already occupied.  Each occurrence is
written to `api/logs/perf_counters.jsonl` and emits a `WARNING` in the
server log.

**Response 200**
```json
{
  "max_concurrent_threads": 2,
  "total_jobs_submitted": 42,
  "total_jobs_completed": 38,
  "total_jobs_failed": 1,
  "currently_active": 1,
  "currently_queued": 2,
  "peak_active_threads": 2,
  "peak_queue_depth": 7,
  "thread_exhaustion_count": 15,
  "perf_counters_log": "/home/ubuntu/code/cuda/api/logs/perf_counters.jsonl",
  "perf_summary_file": "/home/ubuntu/code/cuda/api/logs/perf_summary.json"
}
```

| Field | Description |
|-------|-------------|
| `thread_exhaustion_count` | Times all slots were busy at job submission. |
| `peak_active_threads` | Highest number of simultaneous active jobs ever observed. |
| `peak_queue_depth` | Deepest the waiting queue has ever been. |

**Example**
```bash
curl http://localhost:8000/queue/perf
```

---

### GET /queue/perf/log

Returns the most recent thread-exhaustion events from
`api/logs/perf_counters.jsonl`.

**Query Parameters**

| Parameter | Type | Default | Max | Description |
|-----------|------|---------|-----|-------------|
| `limit` | integer | 100 | 10000 | Number of most-recent events to return. |

**Response 200**
```json
[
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
]
```

| Field | Description |
|-------|-------------|
| `exhaustion_count` | Cumulative counter at the time this event was recorded. |
| `active_threads` | Slots occupied when the event was detected. |
| `queued_jobs` | Jobs already waiting when the event was detected. |
| `triggering_job_id` | UUID of the job that triggered this exhaustion event. |

**Example**
```bash
# Last 20 exhaustion events
curl "http://localhost:8000/queue/perf/log?limit=20"
```

---

## Job Object

All queue endpoints return jobs in this structure.

```json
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
  "result": { ... },
  "error": null
}
```

| Field | Description |
|-------|-------------|
| `job_number` | Monotonically increasing integer (1-based, resets on restart). |
| `status` | `queued` → `processing` → `completed` or `failed`. |
| `queue_position_at_submit` | Jobs active+queued when this job was registered. |
| `result` | Populated when `status == "completed"`. Contains the full comparison result. |
| `error` | Populated when `status == "failed"`. Contains the exception message. |

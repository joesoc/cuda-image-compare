"""
Tests for all HTTP endpoints in api/main.py.

All tests use the `client` fixture from conftest.py which:
  - Mocks pynvml so no real GPU is needed
  - Redirects log/config disk I/O to a temporary directory
"""

import io
import json
import subprocess
from pathlib import Path
from unittest.mock import AsyncMock, MagicMock, patch

import pytest


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

def _png_bytes() -> bytes:
    """Minimal 1x1 white PNG (valid image that passes content-type check)."""
    import base64
    return base64.b64decode(
        "iVBORw0KGgoAAAANSUhEUgAAAAEAAAABCAYAAAAfFcSJAAAADUlEQVR42mP8z8BQDwADhQGAWjR9awAAAABJRU5ErkJggg=="
    )


def _image_file(filename: str = "test.png"):
    data = _png_bytes()
    return (filename, io.BytesIO(data), "image/png")


def _cuda_stdout(mse: float = 0.05, ssim: float = 0.97, width: int = 100, height: int = 100) -> str:
    result = {
        "mse": mse,
        "ssim": ssim,
        "width": width,
        "height": height,
        "match": mse < 0.01,
    }
    return f"===JSON_RESULT_BEGIN===\n{json.dumps(result)}\n===JSON_RESULT_END===\n"


# ---------------------------------------------------------------------------
# GET /health
# ---------------------------------------------------------------------------

class TestHealth:
    def test_returns_200(self, client):
        resp = client.get("/health")
        assert resp.status_code == 200

    def test_status_is_healthy(self, client):
        body = client.get("/health").json()
        assert body["status"] == "healthy"

    def test_gpu_available_field_present(self, client):
        body = client.get("/health").json()
        assert "gpu_available" in body


# ---------------------------------------------------------------------------
# GET /gpu-specs
# ---------------------------------------------------------------------------

class TestGpuSpecs:
    def test_returns_200(self, client):
        resp = client.get("/gpu-specs")
        assert resp.status_code == 200

    def test_gpu_count_matches_mock(self, client):
        body = client.get("/gpu-specs").json()
        assert body["gpu_count"] == 1

    def test_gpus_list_has_one_entry(self, client):
        body = client.get("/gpu-specs").json()
        assert len(body["gpus"]) == 1

    def test_gpu_entry_has_required_fields(self, client):
        gpu = client.get("/gpu-specs").json()["gpus"][0]
        for field in ("id", "name", "memory_total_mb", "memory_free_mb",
                      "memory_used_mb", "gpu_utilization_pct", "memory_utilization_pct"):
            assert field in gpu, f"Missing field: {field}"

    def test_gpu_name_from_mock(self, client):
        gpu = client.get("/gpu-specs").json()["gpus"][0]
        assert gpu["name"] == "NVIDIA Test GPU"

    def test_memory_values_are_non_negative(self, client):
        gpu = client.get("/gpu-specs").json()["gpus"][0]
        assert gpu["memory_total_mb"] >= 0
        assert gpu["memory_free_mb"] >= 0
        assert gpu["memory_used_mb"] >= 0

    def test_nvml_error_returns_500(self, client):
        with patch("pynvml.nvmlDeviceGetCount", side_effect=Exception("nvml boom")):
            resp = client.get("/gpu-specs")
        assert resp.status_code == 500
        assert "Failed to query GPU" in resp.json()["detail"]


# ---------------------------------------------------------------------------
# POST /compare
# ---------------------------------------------------------------------------

class TestCompare:
    def _post(self, client, img1=None, img2=None):
        img1 = img1 or _image_file("a.png")
        img2 = img2 or _image_file("b.png")
        return client.post(
            "/compare",
            files={"image1": img1, "image2": img2},
        )

    def _patched_run(self, stdout: str):
        """Return a mock subprocess.run result with the given stdout."""
        result = MagicMock(spec=subprocess.CompletedProcess)
        result.stdout = stdout
        result.returncode = 0
        return result

    def test_success_returns_200(self, client):
        with patch("asyncio.to_thread", return_value=self._patched_run(_cuda_stdout())):
            resp = self._post(client)
        assert resp.status_code == 200

    def test_response_includes_job_metadata(self, client):
        with patch("asyncio.to_thread", return_value=self._patched_run(_cuda_stdout())):
            body = self._post(client).json()
        assert "job" in body
        job = body["job"]
        for field in ("job_id", "job_number", "queue_position_at_submit",
                      "queue_wait_seconds", "processing_seconds", "total_seconds"):
            assert field in job, f"Missing job field: {field}"

    def test_response_includes_cuda_result_fields(self, client):
        with patch("asyncio.to_thread", return_value=self._patched_run(_cuda_stdout(mse=0.123, ssim=0.88))):
            body = self._post(client).json()
        assert body["mse"] == pytest.approx(0.123)
        assert body["ssim"] == pytest.approx(0.88)

    def test_non_image_content_type_returns_400(self, client):
        bad_file = ("doc.pdf", io.BytesIO(b"PDF content"), "application/pdf")
        resp = client.post(
            "/compare",
            files={"image1": bad_file, "image2": _image_file()},
        )
        assert resp.status_code == 400

    def test_second_non_image_returns_400(self, client):
        bad_file = ("doc.txt", io.BytesIO(b"text"), "text/plain")
        resp = client.post(
            "/compare",
            files={"image1": _image_file(), "image2": bad_file},
        )
        assert resp.status_code == 400

    def test_cuda_process_failure_returns_500(self, client):
        with patch(
            "asyncio.to_thread",
            side_effect=subprocess.CalledProcessError(1, "image_compare_v4", stderr="CUDA error"),
        ):
            resp = self._post(client)
        assert resp.status_code == 500

    def test_cuda_timeout_returns_504(self, client):
        with patch(
            "asyncio.to_thread",
            side_effect=subprocess.TimeoutExpired("image_compare_v4", 60),
        ):
            resp = self._post(client)
        assert resp.status_code == 504

    def test_malformed_json_from_binary_returns_500(self, client):
        bad_result = MagicMock(spec=subprocess.CompletedProcess)
        bad_result.stdout = "===JSON_RESULT_BEGIN===\n{bad json\n===JSON_RESULT_END===\n"
        bad_result.returncode = 0
        with patch("asyncio.to_thread", return_value=bad_result):
            resp = self._post(client)
        assert resp.status_code == 500

    def test_missing_json_sentinels_returns_500(self, client):
        bad_result = MagicMock(spec=subprocess.CompletedProcess)
        bad_result.stdout = "Some output without sentinels"
        bad_result.returncode = 0
        with patch("asyncio.to_thread", return_value=bad_result):
            resp = self._post(client)
        assert resp.status_code == 500


# ---------------------------------------------------------------------------
# GET /queue/status
# ---------------------------------------------------------------------------

class TestQueueStatus:
    def test_returns_200(self, client):
        assert client.get("/queue/status").status_code == 200

    def test_required_fields_present(self, client):
        body = client.get("/queue/status").json()
        for field in ("active_jobs", "queued_jobs", "max_concurrent_threads",
                      "threads_in_use", "threads_available", "total_submitted",
                      "total_completed", "total_failed"):
            assert field in body, f"Missing field: {field}"

    def test_initial_state_is_idle(self, client):
        body = client.get("/queue/status").json()
        assert body["active_jobs"] == 0
        assert body["queued_jobs"] == 0
        assert body["total_submitted"] == 0


# ---------------------------------------------------------------------------
# GET /queue/stats
# ---------------------------------------------------------------------------

class TestQueueStats:
    def test_returns_200(self, client):
        assert client.get("/queue/stats").status_code == 200

    def test_required_fields_present(self, client):
        body = client.get("/queue/stats").json()
        for field in ("total_jobs", "completed", "failed", "active", "queued",
                      "processing_seconds", "queue_wait_seconds"):
            assert field in body, f"Missing field: {field}"

    def test_timing_nulls_when_no_jobs(self, client):
        body = client.get("/queue/stats").json()
        assert body["processing_seconds"] == {"avg": None, "min": None, "max": None}
        assert body["queue_wait_seconds"] == {"avg": None, "min": None, "max": None}

    def test_stats_reflect_completed_job(self, client):
        result_stdout = _cuda_stdout()
        completed_proc = MagicMock(spec=subprocess.CompletedProcess)
        completed_proc.stdout = result_stdout

        with patch("asyncio.to_thread", return_value=completed_proc):
            client.post("/compare", files={
                "image1": _image_file("a.png"),
                "image2": _image_file("b.png"),
            })

        body = client.get("/queue/stats").json()
        assert body["total_jobs"] == 1
        assert body["completed"] == 1


# ---------------------------------------------------------------------------
# GET /queue/jobs
# ---------------------------------------------------------------------------

class TestListJobs:
    def test_returns_200_empty_list(self, client):
        resp = client.get("/queue/jobs")
        assert resp.status_code == 200
        assert resp.json() == []

    def test_completed_job_appears_in_list(self, client):
        completed_proc = MagicMock(spec=subprocess.CompletedProcess)
        completed_proc.stdout = _cuda_stdout()
        with patch("asyncio.to_thread", return_value=completed_proc):
            client.post("/compare", files={
                "image1": _image_file("x.png"),
                "image2": _image_file("y.png"),
            })

        jobs = client.get("/queue/jobs").json()
        assert len(jobs) == 1
        assert jobs[0]["status"] == "completed"

    def test_filter_by_completed_status(self, client):
        completed_proc = MagicMock(spec=subprocess.CompletedProcess)
        completed_proc.stdout = _cuda_stdout()
        with patch("asyncio.to_thread", return_value=completed_proc):
            client.post("/compare", files={
                "image1": _image_file("x.png"),
                "image2": _image_file("y.png"),
            })

        jobs = client.get("/queue/jobs?status=completed").json()
        assert all(j["status"] == "completed" for j in jobs)

    def test_filter_by_unknown_status_returns_empty(self, client):
        completed_proc = MagicMock(spec=subprocess.CompletedProcess)
        completed_proc.stdout = _cuda_stdout()
        with patch("asyncio.to_thread", return_value=completed_proc):
            client.post("/compare", files={
                "image1": _image_file("x.png"),
                "image2": _image_file("y.png"),
            })

        jobs = client.get("/queue/jobs?status=nonexistent").json()
        assert jobs == []


# ---------------------------------------------------------------------------
# GET /queue/jobs/{job_id}
# ---------------------------------------------------------------------------

class TestGetJob:
    def test_existing_job_returns_200(self, client):
        completed_proc = MagicMock(spec=subprocess.CompletedProcess)
        completed_proc.stdout = _cuda_stdout()
        with patch("asyncio.to_thread", return_value=completed_proc):
            client.post("/compare", files={
                "image1": _image_file("a.png"),
                "image2": _image_file("b.png"),
            })

        jobs = client.get("/queue/jobs").json()
        job_id = jobs[0]["job_id"]

        resp = client.get(f"/queue/jobs/{job_id}")
        assert resp.status_code == 200
        assert resp.json()["job_id"] == job_id

    def test_unknown_job_id_returns_404(self, client):
        resp = client.get("/queue/jobs/does-not-exist-12345")
        assert resp.status_code == 404

    def test_job_fields_are_complete(self, client):
        completed_proc = MagicMock(spec=subprocess.CompletedProcess)
        completed_proc.stdout = _cuda_stdout()
        with patch("asyncio.to_thread", return_value=completed_proc):
            client.post("/compare", files={
                "image1": _image_file("i1.png"),
                "image2": _image_file("i2.png"),
            })

        job_id = client.get("/queue/jobs").json()[0]["job_id"]
        job = client.get(f"/queue/jobs/{job_id}").json()

        for field in ("job_id", "job_number", "status", "image1_filename",
                      "image2_filename", "created_at", "started_at",
                      "finished_at", "queue_wait_seconds", "processing_seconds",
                      "total_seconds"):
            assert field in job, f"Missing field: {field}"


# ---------------------------------------------------------------------------
# GET /queue/log
# ---------------------------------------------------------------------------

class TestJobLog:
    def test_returns_empty_list_when_no_log_file(self, client):
        resp = client.get("/queue/log")
        assert resp.status_code == 200
        assert resp.json() == []

    def test_completed_job_is_persisted_to_log(self, client):
        completed_proc = MagicMock(spec=subprocess.CompletedProcess)
        completed_proc.stdout = _cuda_stdout()
        with patch("asyncio.to_thread", return_value=completed_proc):
            client.post("/compare", files={
                "image1": _image_file("p.png"),
                "image2": _image_file("q.png"),
            })

        entries = client.get("/queue/log").json()
        assert len(entries) >= 1
        assert entries[-1]["status"] == "completed"

    def test_limit_parameter_restricts_results(self, client):
        completed_proc = MagicMock(spec=subprocess.CompletedProcess)
        completed_proc.stdout = _cuda_stdout()
        # Submit 3 jobs
        for _ in range(3):
            with patch("asyncio.to_thread", return_value=completed_proc):
                client.post("/compare", files={
                    "image1": _image_file("p.png"),
                    "image2": _image_file("q.png"),
                })

        entries = client.get("/queue/log?limit=2").json()
        assert len(entries) <= 2

    def test_limit_below_minimum_returns_422(self, client):
        resp = client.get("/queue/log?limit=0")
        assert resp.status_code == 422

    def test_limit_above_maximum_returns_422(self, client):
        resp = client.get("/queue/log?limit=99999")
        assert resp.status_code == 422


# ---------------------------------------------------------------------------
# GET /queue/perf
# ---------------------------------------------------------------------------

class TestPerfSummary:
    def test_returns_200(self, client):
        assert client.get("/queue/perf").status_code == 200

    def test_required_fields_present(self, client):
        body = client.get("/queue/perf").json()
        for field in ("max_concurrent_threads", "total_jobs_submitted",
                      "total_jobs_completed", "total_jobs_failed",
                      "currently_active", "currently_queued",
                      "peak_active_threads", "peak_queue_depth",
                      "thread_exhaustion_count"):
            assert field in body, f"Missing field: {field}"

    def test_initial_counters_are_zero(self, client):
        body = client.get("/queue/perf").json()
        assert body["total_jobs_submitted"] == 0
        assert body["thread_exhaustion_count"] == 0

    def test_submitted_counter_increments(self, client):
        completed_proc = MagicMock(spec=subprocess.CompletedProcess)
        completed_proc.stdout = _cuda_stdout()
        with patch("asyncio.to_thread", return_value=completed_proc):
            client.post("/compare", files={
                "image1": _image_file("a.png"),
                "image2": _image_file("b.png"),
            })

        body = client.get("/queue/perf").json()
        assert body["total_jobs_submitted"] == 1
        assert body["total_jobs_completed"] == 1


# ---------------------------------------------------------------------------
# GET /queue/perf/log
# ---------------------------------------------------------------------------

class TestPerfLog:
    def test_returns_empty_list_when_no_exhaustion(self, client):
        resp = client.get("/queue/perf/log")
        assert resp.status_code == 200
        assert resp.json() == []

    def test_limit_below_minimum_returns_422(self, client):
        resp = client.get("/queue/perf/log?limit=0")
        assert resp.status_code == 422

    def test_limit_above_maximum_returns_422(self, client):
        resp = client.get("/queue/perf/log?limit=99999")
        assert resp.status_code == 422

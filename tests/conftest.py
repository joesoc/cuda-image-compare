"""
Shared pytest fixtures for the Image MSE Comparison API test suite.
"""

import json
import sys
import os
from pathlib import Path
from unittest.mock import MagicMock, patch

import pytest
from fastapi.testclient import TestClient

# Make the api/ package importable without installation
sys.path.insert(0, str(Path(__file__).parent.parent / "api"))


# ---------------------------------------------------------------------------
# pynvml mock helpers
# ---------------------------------------------------------------------------

def _make_nvml_patches():
    """Return a list of patch objects that stub out all pynvml calls."""
    mem_info = MagicMock()
    mem_info.total = 8 * 1024 * 1024 * 1024  # 8 GB
    mem_info.free = 6 * 1024 * 1024 * 1024   # 6 GB
    mem_info.used = 2 * 1024 * 1024 * 1024   # 2 GB

    util_rates = MagicMock()
    util_rates.gpu = 10
    util_rates.memory = 25

    return [
        patch("pynvml.nvmlInit"),
        patch("pynvml.nvmlShutdown"),
        patch("pynvml.nvmlDeviceGetCount", return_value=1),
        patch("pynvml.nvmlDeviceGetHandleByIndex", return_value=MagicMock()),
        patch("pynvml.nvmlDeviceGetName", return_value="NVIDIA Test GPU"),
        patch("pynvml.nvmlDeviceGetMemoryInfo", return_value=mem_info),
        patch("pynvml.nvmlDeviceGetUtilizationRates", return_value=util_rates),
    ]


@pytest.fixture()
def nvml_mocks():
    """Activate all pynvml stubs for a single test."""
    patches = _make_nvml_patches()
    mocks = [p.start() for p in patches]
    yield mocks
    for p in patches:
        p.stop()


# ---------------------------------------------------------------------------
# TestClient fixture
# ---------------------------------------------------------------------------

@pytest.fixture()
def client(tmp_path, nvml_mocks):
    """
    A FastAPI TestClient with:
      - pynvml fully mocked (no real GPU needed)
      - all disk I/O (logs, config) redirected to a tmp_path
    """
    import queue_manager
    import main

    logs_dir = tmp_path / "logs"

    nvml_patches = _make_nvml_patches()

    with (
        patch.object(queue_manager, "LOGS_DIR", logs_dir),
        patch.object(queue_manager, "JOBS_LOG", logs_dir / "jobs.jsonl"),
        patch.object(queue_manager, "PERF_COUNTERS_LOG", logs_dir / "perf_counters.jsonl"),
        patch.object(queue_manager, "PERF_SUMMARY_FILE", logs_dir / "perf_summary.json"),
        # main.py imports JOBS_LOG / PERF_COUNTERS_LOG directly, so patch both modules
        patch.object(main, "JOBS_LOG", logs_dir / "jobs.jsonl"),
        patch.object(main, "PERF_COUNTERS_LOG", logs_dir / "perf_counters.jsonl"),
        patch.object(main, "CONFIG_FILE", tmp_path / "config.json"),
    ):
        with TestClient(main.app) as c:
            yield c


@pytest.fixture()
def client_with_config(tmp_path, nvml_mocks):
    """
    Like ``client`` but also writes a config.json so tests can verify
    config-file loading behaviour.
    """
    import queue_manager
    import main

    logs_dir = tmp_path / "logs"
    config_path = tmp_path / "config.json"

    def _factory(max_concurrent: int = 2):
        config_path.write_text(json.dumps({"max_concurrent_threads": max_concurrent}))

        with (
            patch.object(queue_manager, "LOGS_DIR", logs_dir),
            patch.object(queue_manager, "JOBS_LOG", logs_dir / "jobs.jsonl"),
            patch.object(queue_manager, "PERF_COUNTERS_LOG", logs_dir / "perf_counters.jsonl"),
            patch.object(queue_manager, "PERF_SUMMARY_FILE", logs_dir / "perf_summary.json"),
            patch.object(main, "CONFIG_FILE", config_path),
        ):
            with TestClient(main.app) as c:
                return c

    yield _factory

"""
Tests for the _load_max_concurrent() configuration function in api/main.py.

Resolution order:
  1. MAX_CONCURRENT_THREADS env var  (highest priority)
  2. max_concurrent_threads in config.json
  3. Hard-coded default of 1
"""

import json
import os
from pathlib import Path
from unittest.mock import patch

import pytest

# api/ is on sys.path via conftest.py
import main
from main import _load_max_concurrent


# ---------------------------------------------------------------------------
# Default (no env var, no config file)
# ---------------------------------------------------------------------------

class TestDefaultValue:
    def test_returns_1_when_no_env_and_no_config(self, tmp_path):
        missing = tmp_path / "nonexistent_config.json"
        with patch.object(main, "CONFIG_FILE", missing):
            with patch.dict(os.environ, {}, clear=False):
                os.environ.pop("MAX_CONCURRENT_THREADS", None)
                assert _load_max_concurrent() == 1


# ---------------------------------------------------------------------------
# Environment variable
# ---------------------------------------------------------------------------

class TestEnvVar:
    def test_valid_positive_integer(self, tmp_path):
        missing = tmp_path / "no_config.json"
        with patch.object(main, "CONFIG_FILE", missing):
            with patch.dict(os.environ, {"MAX_CONCURRENT_THREADS": "4"}):
                assert _load_max_concurrent() == 4

    def test_env_var_overrides_config_file(self, tmp_path):
        cfg = tmp_path / "config.json"
        cfg.write_text(json.dumps({"max_concurrent_threads": 8}))
        with patch.object(main, "CONFIG_FILE", cfg):
            with patch.dict(os.environ, {"MAX_CONCURRENT_THREADS": "3"}):
                assert _load_max_concurrent() == 3

    def test_invalid_string_falls_through_to_config(self, tmp_path):
        cfg = tmp_path / "config.json"
        cfg.write_text(json.dumps({"max_concurrent_threads": 5}))
        with patch.object(main, "CONFIG_FILE", cfg):
            with patch.dict(os.environ, {"MAX_CONCURRENT_THREADS": "not_a_number"}):
                assert _load_max_concurrent() == 5

    def test_zero_falls_through_to_config(self, tmp_path):
        cfg = tmp_path / "config.json"
        cfg.write_text(json.dumps({"max_concurrent_threads": 2}))
        with patch.object(main, "CONFIG_FILE", cfg):
            with patch.dict(os.environ, {"MAX_CONCURRENT_THREADS": "0"}):
                assert _load_max_concurrent() == 2

    def test_negative_falls_through_to_default(self, tmp_path):
        missing = tmp_path / "no_config.json"
        with patch.object(main, "CONFIG_FILE", missing):
            with patch.dict(os.environ, {"MAX_CONCURRENT_THREADS": "-5"}):
                assert _load_max_concurrent() == 1

    def test_env_var_string_1(self, tmp_path):
        missing = tmp_path / "no_config.json"
        with patch.object(main, "CONFIG_FILE", missing):
            with patch.dict(os.environ, {"MAX_CONCURRENT_THREADS": "1"}):
                assert _load_max_concurrent() == 1


# ---------------------------------------------------------------------------
# Config file
# ---------------------------------------------------------------------------

class TestConfigFile:
    def test_reads_value_from_config(self, tmp_path):
        cfg = tmp_path / "config.json"
        cfg.write_text(json.dumps({"max_concurrent_threads": 6}))
        with patch.object(main, "CONFIG_FILE", cfg):
            with patch.dict(os.environ, {}, clear=False):
                os.environ.pop("MAX_CONCURRENT_THREADS", None)
                assert _load_max_concurrent() == 6

    def test_missing_key_in_config_returns_default(self, tmp_path):
        cfg = tmp_path / "config.json"
        cfg.write_text(json.dumps({"some_other_key": 99}))
        with patch.object(main, "CONFIG_FILE", cfg):
            with patch.dict(os.environ, {}, clear=False):
                os.environ.pop("MAX_CONCURRENT_THREADS", None)
                # get() default is 1, which is >= 1, so returns 1
                assert _load_max_concurrent() == 1

    def test_invalid_json_falls_through_to_default(self, tmp_path):
        cfg = tmp_path / "config.json"
        cfg.write_text("{ not valid json }")
        with patch.object(main, "CONFIG_FILE", cfg):
            with patch.dict(os.environ, {}, clear=False):
                os.environ.pop("MAX_CONCURRENT_THREADS", None)
                assert _load_max_concurrent() == 1

    def test_zero_value_in_config_falls_through_to_default(self, tmp_path):
        cfg = tmp_path / "config.json"
        cfg.write_text(json.dumps({"max_concurrent_threads": 0}))
        with patch.object(main, "CONFIG_FILE", cfg):
            with patch.dict(os.environ, {}, clear=False):
                os.environ.pop("MAX_CONCURRENT_THREADS", None)
                assert _load_max_concurrent() == 1

    def test_non_integer_value_in_config_falls_through_to_default(self, tmp_path):
        cfg = tmp_path / "config.json"
        cfg.write_text(json.dumps({"max_concurrent_threads": "abc"}))
        with patch.object(main, "CONFIG_FILE", cfg):
            with patch.dict(os.environ, {}, clear=False):
                os.environ.pop("MAX_CONCURRENT_THREADS", None)
                assert _load_max_concurrent() == 1

"""Automated tests for Week 4 (Module 5: 3-panel dashboard)."""

from __future__ import annotations

import json
from pathlib import Path

import pytest
from PIL import Image

from src.dashboard import (
    DEFAULT_ATTENTION_PATH,
    DEFAULT_ML_EVAL_PATH,
    DEFAULT_RAG_EVAL_PATH,
    build_dashboard,
)


def test_dashboard_fails_fast_when_artifact_missing(tmp_path: Path):
    with pytest.raises(FileNotFoundError, match="Required upstream artifact missing"):
        build_dashboard(
            ml_eval_path=tmp_path / "missing.json",
            attention_path=DEFAULT_ATTENTION_PATH,
            rag_eval_path=DEFAULT_RAG_EVAL_PATH,
            save_path=tmp_path / "dashboard.png",
        )


def test_dashboard_rejects_low_dpi(tmp_path: Path):
    with pytest.raises(ValueError, match="DPI must be >= 150"):
        build_dashboard(save_path=tmp_path / "dashboard.png", dpi=100)


def test_dashboard_generates_150_dpi_image_from_real_artifacts(tmp_path: Path):
    llm_lat = tmp_path / "llm_latency.json"
    llm_lat.write_text(json.dumps({"llm_generation_latency_s": 0.85}), encoding="utf-8")

    out_png = tmp_path / "dashboard.png"
    summary = build_dashboard(
        ml_eval_path=DEFAULT_ML_EVAL_PATH,
        attention_path=DEFAULT_ATTENTION_PATH,
        rag_eval_path=DEFAULT_RAG_EVAL_PATH,
        llm_latency_path=llm_lat,
        save_path=out_png,
        dpi=150,
    )
    assert out_png.exists()
    assert "LLM Report\nGeneration" in summary["latencies_s"]

    with Image.open(out_png) as img:
        assert img.size[0] > 0 and img.size[1] > 0
        dpi_info = img.info.get("dpi")
        assert dpi_info is not None
        assert dpi_info[0] >= 150 and dpi_info[1] >= 150

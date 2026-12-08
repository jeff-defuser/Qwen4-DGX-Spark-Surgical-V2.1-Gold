"""Shared pytest fixtures for clean checkouts without pre-generated assets/."""

from __future__ import annotations

import tempfile
from pathlib import Path

import pytest

import bench.cli as bench_cli
import bench.prompts_round4 as prompts_r4
import bench.quality_runner as quality_runner
import bench.quality_suites as quality_suites
import bench.runner as bench_runner
import scripts.generate_round4_assets as gen_r4
import scripts.generate_suite4_assets as gen_s4

REPO_ROOT = Path(__file__).resolve().parent.parent
ASSETS_DIR = REPO_ROOT / "assets"


@pytest.fixture(scope="session", autouse=True)
def _ensure_temp_synthetic_assets() -> None:
    """Generate deterministic Round 4 & Suite 4 assets in a tempdir if not present on disk."""
    if (ASSETS_DIR / "manifest.json").is_file() and (ASSETS_DIR / "suite4" / "manifest.json").is_file():
        yield
        return

    with tempfile.TemporaryDirectory(prefix="spark_test_assets_") as tmpdir:
        tmp = Path(tmpdir)
        tmp_s4 = tmp / "suite4"

        orig_r4 = gen_r4.ASSETS_DIR
        orig_s4 = gen_s4.SUITE4_DIR
        try:
            gen_r4.ASSETS_DIR = tmp
            gen_r4.main()
            gen_s4.SUITE4_DIR = tmp_s4
            gen_s4.main()
        finally:
            gen_r4.ASSETS_DIR = orig_r4
            gen_s4.SUITE4_DIR = orig_s4

        saved = (
            prompts_r4.ASSETS_DIR,
            bench_cli.ASSETS_DIR,
            bench_runner.ASSETS_DIR,
            quality_runner.ASSETS_DIR,
            quality_suites.ASSETS_DIR,
            quality_suites.SUITE4_ASSETS_DIR,
        )
        prompts_r4.ASSETS_DIR = tmp
        bench_cli.ASSETS_DIR = tmp
        bench_runner.ASSETS_DIR = tmp
        quality_runner.ASSETS_DIR = tmp
        quality_suites.ASSETS_DIR = tmp
        quality_suites.SUITE4_ASSETS_DIR = tmp_s4
        try:
            yield
        finally:
            (
                prompts_r4.ASSETS_DIR,
                bench_cli.ASSETS_DIR,
                bench_runner.ASSETS_DIR,
                quality_runner.ASSETS_DIR,
                quality_suites.ASSETS_DIR,
                quality_suites.SUITE4_ASSETS_DIR,
            ) = saved

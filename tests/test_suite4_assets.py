"""Black-box integrity and determinism tests for Suite 4 multimodal office assets."""

from __future__ import annotations

import hashlib
import json
import tempfile
from pathlib import Path

import pymupdf
import pytest
from PIL import Image

import scripts.generate_round4_assets as gen_r4
import scripts.generate_suite4_assets as gen_s4

REPO_ROOT = Path(__file__).resolve().parent.parent
ASSETS_DIR = REPO_ROOT / "assets"
SUITE4_DIR = ASSETS_DIR / "suite4"


def _sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


@pytest.fixture(scope="module")
def round4_assets_dir() -> Path:
    if (ASSETS_DIR / "manifest.json").is_file():
        yield ASSETS_DIR
        return
    with tempfile.TemporaryDirectory() as tmpdir:
        tmp = Path(tmpdir)
        orig = gen_r4.ASSETS_DIR
        try:
            gen_r4.ASSETS_DIR = tmp
            gen_r4.main()
        finally:
            gen_r4.ASSETS_DIR = orig
        yield tmp


@pytest.fixture(scope="module")
def suite4_assets_dir() -> Path:
    if (SUITE4_DIR / "manifest.json").is_file():
        yield SUITE4_DIR
        return
    with tempfile.TemporaryDirectory() as tmpdir:
        tmp = Path(tmpdir) / "suite4"
        orig = gen_s4.SUITE4_DIR
        try:
            gen_s4.SUITE4_DIR = tmp
            gen_s4.main()
        finally:
            gen_s4.SUITE4_DIR = orig
        yield tmp


def test_round4_manifest_untouched_and_valid(round4_assets_dir: Path) -> None:
    manifest_path = round4_assets_dir / "manifest.json"
    assert manifest_path.is_file(), "assets/manifest.json must remain present"
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    for name in (
        "ocr_chart.png",
        "ocr_chart.jpg",
        "ocr_chart.webp",
        "multipage_audit.pdf",
        "sample_clip.mp4",
    ):
        asset_path = round4_assets_dir / name
        assert asset_path.is_file(), f"Missing Round 4 asset: {asset_path}"
        assert _sha256(asset_path) == manifest["sha256"][name]


def test_suite4_manifest_exists_and_all_sha256_match(suite4_assets_dir: Path) -> None:
    manifest_path = suite4_assets_dir / "manifest.json"
    assert manifest_path.is_file(), "assets/suite4/manifest.json must exist"
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))

    assert len(manifest["invoices"]) == 5
    assert len(manifest["charts"]) == 4
    assert set(manifest["pdfs"].keys()) == {
        "contract_schedule_4p",
        "quarterly_pnl_6p",
        "bilingual_spec_3p",
    }

    sha_map = manifest["sha256"]
    # 5 invoices + 4 charts + 3 PDFs + (4 + 6 + 3 = 13) rendered pages = 25 files
    assert len(sha_map) == 25

    for rel_path, expected_hash in sha_map.items():
        fpath = suite4_assets_dir / rel_path
        assert fpath.is_file(), f"Missing Suite 4 asset: {fpath}"
        assert fpath.stat().st_size > 0, f"Empty Suite 4 asset: {fpath}"
        assert _sha256(fpath) == expected_hash, f"SHA-256 mismatch for {rel_path}"


def test_suite4_invoice_and_chart_image_dimensions_and_modes(suite4_assets_dir: Path) -> None:
    manifest = json.loads((suite4_assets_dir / "manifest.json").read_text(encoding="utf-8"))

    for entry in manifest["invoices"]:
        assert entry["dimensions"] == [1600, 1100]
        with Image.open(suite4_assets_dir / entry["file"]) as img:
            img.load()
            assert img.format == "PNG"
            assert img.size == (1600, 1100)
            assert img.mode == "RGB"

    for entry in manifest["charts"]:
        assert entry["dimensions"] == [1600, 1000]
        with Image.open(suite4_assets_dir / entry["file"]) as img:
            img.load()
            assert img.format == "PNG"
            assert img.size == (1600, 1000)
            assert img.mode == "RGB"


def test_suite4_pdfs_page_counts_ground_truth_and_rendered_pages(suite4_assets_dir: Path) -> None:
    manifest = json.loads((suite4_assets_dir / "manifest.json").read_text(encoding="utf-8"))
    expected_pages = {
        "contract_schedule_4p": 4,
        "quarterly_pnl_6p": 6,
        "bilingual_spec_3p": 3,
    }

    for stem, exp_count in expected_pages.items():
        pdf_meta = manifest["pdfs"][stem]
        assert pdf_meta["pages"] == exp_count
        assert pdf_meta["dpi"] == 150
        assert len(pdf_meta["rendered_pages"]) == exp_count

        doc = pymupdf.open(str(suite4_assets_dir / pdf_meta["file"]))
        try:
            assert len(doc) == exp_count
            full_text = "\n".join(page.get_text("text") for page in doc)
        finally:
            doc.close()

        gt = pdf_meta["ground_truth"]
        if stem == "contract_schedule_4p":
            assert gt["contract_id"] in full_text
            assert gt["amended_liability_cap"] in full_text
            assert gt["signoff_code"] in full_text
        elif stem == "quarterly_pnl_6p":
            assert gt["fy_total_revenue_k"] in full_text
            assert gt["fy_adjusted_ebitda_k"] in full_text
            assert gt["cfo_signoff_token"] in full_text
        elif stem == "bilingual_spec_3p":
            assert gt["model"] in full_text
            assert gt["ccc_certificate"] in full_text
            assert gt["release_seal"] in full_text

        for rel_page in pdf_meta["rendered_pages"]:
            with Image.open(suite4_assets_dir / rel_page) as img:
                img.load()
                assert img.format == "PNG"
                assert img.mode == "RGB"
                # US Letter landscape 792x612 pt at 150 DPI -> 1650x1275 px
                assert img.size == (1650, 1275)


def test_suite4_generator_deterministic_in_tempdir(suite4_assets_dir: Path, monkeypatch) -> None:
    orig_manifest = json.loads((suite4_assets_dir / "manifest.json").read_text(encoding="utf-8"))

    with tempfile.TemporaryDirectory() as tmpdir:
        tmp_out = Path(tmpdir) / "suite4"
        monkeypatch.setattr(gen_s4, "SUITE4_DIR", tmp_out)
        gen_s4.main()

        regen_manifest = json.loads((tmp_out / "manifest.json").read_text(encoding="utf-8"))
        assert regen_manifest["invoices"] == orig_manifest["invoices"]
        assert regen_manifest["charts"] == orig_manifest["charts"]
        assert regen_manifest["pdfs"] == orig_manifest["pdfs"]

        # Verify all PNGs and rendered PDFs match original SHA-256 bit-for-bit
        for rel_path, expected_hash in orig_manifest["sha256"].items():
            regen_file = tmp_out / rel_path
            assert regen_file.is_file(), f"Missing regenerated file: {rel_path}"
            assert _sha256(regen_file) == expected_hash, f"Non-deterministic output for {rel_path}"

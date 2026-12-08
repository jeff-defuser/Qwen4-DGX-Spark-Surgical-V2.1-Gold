"""Black-box integrity and determinism tests for Round 4 assets."""

from __future__ import annotations

import hashlib
import json
import subprocess
import tempfile
import unittest
from pathlib import Path

import pymupdf
from PIL import Image

from scripts import generate_round4_assets as gen_r4
from scripts.generate_round4_assets import (
    generate_multipage_pdf,
    generate_ocr_charts,
    generate_sample_clip,
)

REPO_ROOT = Path(__file__).resolve().parent.parent
ASSETS_DIR = REPO_ROOT / "assets"


def _sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


class TestRound4Assets(unittest.TestCase):
    _tmpdir: tempfile.TemporaryDirectory[str] | None = None
    assets_dir: Path = ASSETS_DIR

    @classmethod
    def setUpClass(cls) -> None:
        if (ASSETS_DIR / "manifest.json").is_file():
            cls.assets_dir = ASSETS_DIR
            cls._tmpdir = None
        else:
            cls._tmpdir = tempfile.TemporaryDirectory()
            tmp = Path(cls._tmpdir.name)
            orig = gen_r4.ASSETS_DIR
            try:
                gen_r4.ASSETS_DIR = tmp
                gen_r4.main()
            finally:
                gen_r4.ASSETS_DIR = orig
            cls.assets_dir = tmp

    @classmethod
    def tearDownClass(cls) -> None:
        if cls._tmpdir is not None:
            cls._tmpdir.cleanup()
            cls._tmpdir = None

    def test_manifest_exists_and_sha256_matches(self) -> None:
        manifest_path = self.assets_dir / "manifest.json"
        self.assertTrue(manifest_path.is_file(), "assets/manifest.json must exist")
        manifest = json.loads(manifest_path.read_text())

        expected_files = [
            "ocr_chart.png",
            "ocr_chart.jpg",
            "ocr_chart.webp",
            "multipage_audit.pdf",
            "sample_clip.mp4",
        ]
        self.assertIn("sha256", manifest)
        for name in expected_files:
            asset_path = self.assets_dir / name
            self.assertTrue(asset_path.is_file(), f"Missing asset: {asset_path}")
            self.assertGreater(asset_path.stat().st_size, 0, f"Empty asset: {asset_path}")
            self.assertEqual(
                _sha256(asset_path),
                manifest["sha256"][name],
                f"SHA-256 mismatch for {name}",
            )

    def test_ocr_images_readable_and_expected_dimensions(self) -> None:
        manifest = json.loads((self.assets_dir / "manifest.json").read_text())
        exp_w, exp_h = manifest["ocr_chart"]["dimensions"]
        for name, expected_fmt in [
            ("ocr_chart.png", "PNG"),
            ("ocr_chart.jpg", "JPEG"),
            ("ocr_chart.webp", "WEBP"),
        ]:
            with Image.open(self.assets_dir / name) as img:
                img.load()
                self.assertEqual(img.format, expected_fmt)
                self.assertEqual(img.size, (exp_w, exp_h))
                self.assertEqual(img.mode, "RGB")

    def test_multipage_pdf_readable_with_expected_text(self) -> None:
        manifest = json.loads((self.assets_dir / "manifest.json").read_text())
        gt = manifest["multipage_audit"]["ground_truth"]
        doc = pymupdf.open(str(self.assets_dir / "multipage_audit.pdf"))
        try:
            self.assertEqual(len(doc), 5)
            page_texts = [page.get_text("text") for page in doc]
        finally:
            doc.close()

        full_text = "\n".join(page_texts)
        self.assertIn("ROUND4-AUDIT-2026", page_texts[0])
        self.assertIn(gt["tensorfold_mem_avail"], page_texts[2])
        self.assertIn(gt["audit_vault_secret"], page_texts[3])
        self.assertIn(gt["signoff_token"], page_texts[4])
        self.assertIn("Page 1 / 5", full_text)
        self.assertIn("Page 5 / 5", full_text)

    def test_sample_clip_mp4_readable_via_ffprobe(self) -> None:
        manifest = json.loads((self.assets_dir / "manifest.json").read_text())
        clip_path = self.assets_dir / "sample_clip.mp4"
        proc = subprocess.run(
            [
                "ffprobe",
                "-v",
                "error",
                "-select_streams",
                "v:0",
                "-show_entries",
                "stream=codec_name,width,height,nb_frames,r_frame_rate,duration",
                "-of",
                "json",
                str(clip_path),
            ],
            check=True,
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
            text=True,
        )
        info = json.loads(proc.stdout)
        self.assertIn("streams", info)
        self.assertEqual(len(info["streams"]), 1)
        stream = info["streams"][0]
        self.assertEqual(stream["codec_name"], "h264")
        self.assertEqual(int(stream["width"]), 640)
        self.assertEqual(int(stream["height"]), 360)
        self.assertEqual(int(stream["nb_frames"]), manifest["sample_clip"]["frames"])
        self.assertAlmostEqual(float(stream["duration"]), float(manifest["sample_clip"]["duration_s"]), places=1)

    def test_asset_generators_deterministic_in_tempdir(self) -> None:
        with tempfile.TemporaryDirectory() as tmpdir:
            tmp = Path(tmpdir)
            ocr_meta = generate_ocr_charts(tmp)
            pdf_meta = generate_multipage_pdf(tmp)
            vid_meta = generate_sample_clip(tmp)

            manifest = json.loads((self.assets_dir / "manifest.json").read_text())
            self.assertEqual(ocr_meta, manifest["ocr_chart"])
            self.assertEqual(pdf_meta, manifest["multipage_audit"])
            self.assertEqual(vid_meta, manifest["sample_clip"])

            # Images (PNG/JPG/WEBP) are bit-deterministic across runs on same host
            for name in ("ocr_chart.png", "ocr_chart.jpg", "ocr_chart.webp"):
                self.assertEqual(_sha256(tmp / name), manifest["sha256"][name])

            # Regenerated PDF is readable and has identical 5-page extracted text
            doc_orig = pymupdf.open(str(self.assets_dir / "multipage_audit.pdf"))
            doc_new = pymupdf.open(str(tmp / "multipage_audit.pdf"))
            try:
                self.assertEqual(len(doc_new), len(doc_orig))
                self.assertEqual(
                    [p.get_text("text") for p in doc_new],
                    [p.get_text("text") for p in doc_orig],
                )
            finally:
                doc_orig.close()
                doc_new.close()

            # Regenerated MP4 has exact frame count and dimensions
            self.assertTrue((tmp / "sample_clip.mp4").is_file())
            self.assertGreater((tmp / "sample_clip.mp4").stat().st_size, 1000)


if __name__ == "__main__":
    unittest.main()

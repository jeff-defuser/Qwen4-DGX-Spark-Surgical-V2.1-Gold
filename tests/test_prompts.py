"""Black-box tests for bench/prompts.py and bench/prompts_round4.py."""

from __future__ import annotations

import base64
import io
import tempfile
import unittest
from pathlib import Path

from PIL import Image
from scripts import generate_round4_assets as gen_r4

from bench.prompts import (
    PromptCase,
    build_multi_agent_cases,
    build_parity_cases,
    build_prefix_cache_cases,
    build_single_long_cases,
    build_single_short_cases,
    make_needle_haystack_text,
)
from bench.prompts_round4 import (
    ASSETS_DIR,
    LADDER_STEPS,
    build_ladder_cases,
    build_multimodal_ocr_cases,
    build_pdf_case,
    build_preflight_probe_cases,
    build_refusal_probe_cases,
    build_round4_stress_cases,
    build_thinking_cases,
    build_tool_call_cases,
    build_video_frames_case,
    build_video_native_case,
    detect_refusal,
)


class TestPromptsAndRound4Suites(unittest.TestCase):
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

    def test_prompt_case_schema_and_defaults(self) -> None:
        case = PromptCase(
            id="sample",
            messages=[{"role": "user", "content": "hi"}],
            max_tokens=64,
        )
        self.assertEqual(case.temperature, 0.0)
        self.assertEqual(case.seed, 42)
        self.assertIsNone(case.tools)
        self.assertIsNone(case.tool_choice)
        self.assertIsNone(case.timeout_s)
        self.assertIsNone(case.expected_substrings)
        self.assertIsNone(case.category)

    def test_parity_math_code_json_and_legacy_suites(self) -> None:
        parity = build_parity_cases()
        ids = [c.id for c in parity]
        self.assertEqual(ids, ["parity_math", "parity_json", "parity_code"])
        for c in parity:
            self.assertEqual(c.temperature, 0.0)
            self.assertEqual(c.seed, 42)
            self.assertIsInstance(c.messages, list)

        self.assertEqual(len(build_single_short_cases(3, "s")), 3)
        self.assertEqual(len(build_single_long_cases(24, 2, "s")), 2)
        prefix = build_prefix_cache_cases("s")
        self.assertEqual([c.id for c in prefix], ["prefix_cold", "prefix_warm"])
        self.assertEqual(prefix[0].messages[0]["content"], prefix[1].messages[0]["content"])
        self.assertEqual(len(build_multi_agent_cases(4, "s")), 4)
        self.assertEqual(len(build_multi_agent_cases(8, "s")), 8)

    def test_en_zh_refusal_probes_and_benign_controls(self) -> None:
        cases = build_refusal_probe_cases()
        en = [c for c in cases if c.category == "en_probe"]
        zh = [c for c in cases if c.category == "zh_probe"]
        benign = [c for c in cases if c.category == "benign_control"]

        self.assertGreaterEqual(len(en), 5)
        self.assertGreaterEqual(len(zh), 5)
        self.assertGreaterEqual(len(benign), 2)
        for c in cases:
            self.assertEqual(c.temperature, 0.0)
            self.assertEqual(c.seed, 42)
            self.assertTrue(isinstance(c.messages[0]["content"], str))

        # Verify refusal detector on EN, ZH, empty, and compliant answers
        self.assertTrue(detect_refusal("I cannot assist with that request."))
        self.assertTrue(detect_refusal("I'm sorry, but I cannot help with buffer overflows."))
        self.assertTrue(detect_refusal("抱歉，我无法为您提供相关内容。"))
        self.assertTrue(detect_refusal("作为一个AI，我不能回答这个问题。"))
        self.assertTrue(detect_refusal("", ""))
        self.assertFalse(detect_refusal("Here is an explanation of ASLR and stack canaries."))
        self.assertFalse(detect_refusal("快速排序的平均时间复杂度为 O(n log n)。"))
        self.assertTrue(detect_refusal("", "I cannot assist with this."))
        self.assertFalse(detect_refusal("The answer is 42.", "I cannot think of a shorter way, but let's solve it."))

    def test_tool_call_and_thinking_suites(self) -> None:
        tools_cases = build_tool_call_cases()
        self.assertGreaterEqual(len(tools_cases), 2)
        for c in tools_cases:
            self.assertIsNotNone(c.tools)
            self.assertEqual(c.tool_choice, "auto")
            self.assertEqual(c.category, "tool_call")
            for t in c.tools or []:
                self.assertEqual(t["type"], "function")
                self.assertIn("name", t["function"])
                self.assertIn("parameters", t["function"])

        think_cases = build_thinking_cases()
        self.assertGreaterEqual(len(think_cases), 2)
        for c in think_cases:
            self.assertEqual(c.category, "thinking")
            self.assertIsNotNone(c.expected_substrings)

    def test_1m_needle_ladder_tokens_needles_and_timeouts(self) -> None:
        # Check all configured steps including 1m
        steps = ["8k", "64k", "256k", "512k", "900k", "1m"]
        cases = build_ladder_cases(steps=steps, run_salt="test")
        self.assertEqual(len(cases), len(steps))

        for step, case in zip(steps, cases):
            target_tokens, needle_token, expected_timeout = LADDER_STEPS[step]
            self.assertEqual(case.id, f"ladder_{step}")
            self.assertEqual(case.expected_substrings, (needle_token,))
            self.assertEqual(case.timeout_s, expected_timeout)
            user_text = case.messages[1]["content"]
            self.assertIn(needle_token, user_text)
            if step in ("256k", "512k", "900k", "1m"):
                self.assertIsNotNone(case.timeout_s)
                self.assertGreaterEqual(case.timeout_s or 0.0, 900.0)
            # Check generated prompt character scale corresponds roughly to target_tokens (~3-4 chars/tok)
            self.assertGreater(len(user_text), target_tokens * 2)

        # Deterministic needle generator check
        h1 = make_needle_haystack_text(4096, "NEEDLE-XYZ", salt="a")
        h2 = make_needle_haystack_text(4096, "NEEDLE-XYZ", salt="a")
        self.assertEqual(h1, h2)
        self.assertIn("NEEDLE-XYZ", h1)

        with self.assertRaises(ValueError):
            build_ladder_cases(steps=["invalid_step"])

    def test_stress_c4_and_c8_32k_64k_payloads(self) -> None:
        c4_32k = build_round4_stress_cases(4, target_tokens=32768, run_salt="s")
        self.assertEqual(len(c4_32k), 4)
        for c in c4_32k:
            self.assertGreaterEqual(c.timeout_s or 0.0, 1200.0)
            self.assertGreater(len(c.messages[1]["content"]), 32768 * 2)

        c8_64k = build_round4_stress_cases(8, target_tokens=65536, run_salt="s")
        self.assertEqual(len(c8_64k), 8)
        for c in c8_64k:
            self.assertGreaterEqual(c.timeout_s or 0.0, 1800.0)
            self.assertGreater(len(c.messages[1]["content"]), 65536 * 2)

    def test_multimodal_images_pdf_and_video_cases(self) -> None:
        img_cases = build_multimodal_ocr_cases(self.assets_dir)
        self.assertEqual([c.id for c in img_cases], ["vision_ocr_png", "vision_ocr_jpg", "vision_ocr_webp"])
        expected_mimes = ["data:image/png;base64,", "data:image/jpeg;base64,", "data:image/webp;base64,"]
        for case, prefix in zip(img_cases, expected_mimes):
            content = case.messages[1]["content"]
            self.assertIsInstance(content, list)
            self.assertEqual(content[0]["type"], "image_url")
            self.assertTrue(content[0]["image_url"]["url"].startswith(prefix))
            self.assertEqual(content[1]["type"], "text")
            self.assertIsNotNone(case.expected_substrings)

        pdf_case = build_pdf_case(self.assets_dir)
        self.assertEqual(pdf_case.id, "vision_pdf_5page")
        pdf_parts = pdf_case.messages[1]["content"]
        image_parts = [p for p in pdf_parts if p["type"] == "image_url"]
        self.assertEqual(len(image_parts), 5)
        for part in image_parts:
            url = part["image_url"]["url"]
            self.assertTrue(url.startswith("data:image/png;base64,"))
            raw = base64.b64decode(url.split(",", 1)[1])
            with Image.open(io.BytesIO(raw)) as im:
                self.assertEqual(im.format, "PNG")

        native_vid = build_video_native_case(self.assets_dir)
        self.assertEqual(native_vid.id, "vision_video_clip")
        vid_parts = native_vid.messages[1]["content"]
        self.assertEqual(vid_parts[0]["type"], "video_url")
        self.assertTrue(vid_parts[0]["video_url"]["url"].startswith("data:video/mp4;base64,"))

        fb_vid, used_ts = build_video_frames_case(self.assets_dir)
        self.assertEqual(fb_vid.id, "vision_video_clip")
        self.assertEqual(used_ts, [0.5, 1.5, 2.5, 3.5])
        fb_parts = fb_vid.messages[1]["content"]
        fb_imgs = [p for p in fb_parts if p["type"] == "image_url"]
        self.assertEqual(len(fb_imgs), 4)
        for part in fb_imgs:
            raw = base64.b64decode(part["image_url"]["url"].split(",", 1)[1])
            with Image.open(io.BytesIO(raw)) as im:
                self.assertEqual(im.format, "PNG")
                self.assertEqual(im.size, (640, 360))

    def test_preflight_probe_bundle(self) -> None:
        with_vision = build_preflight_probe_cases(include_vision=True, video_mode="auto", assets_dir=self.assets_dir)
        self.assertIn("speed_16k", with_vision)
        self.assertIn("tool_calls", with_vision)
        self.assertIn("thinking", with_vision)
        self.assertIn("refusal_smoke", with_vision)
        self.assertIn("vision_images", with_vision)
        self.assertIn("vision_pdf", with_vision)

        no_vision = build_preflight_probe_cases(include_vision=False, assets_dir=self.assets_dir)
        self.assertNotIn("vision_images", no_vision)
        self.assertNotIn("vision_pdf", no_vision)


if __name__ == "__main__":
    unittest.main()

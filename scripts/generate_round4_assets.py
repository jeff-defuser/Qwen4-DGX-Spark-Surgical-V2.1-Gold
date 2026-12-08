#!/usr/bin/env python3
"""Generate deterministic Round 4 multimodal test assets in assets/.

Generates:
1. assets/ocr_chart.png, ocr_chart.jpg, ocr_chart.webp (1600x1000 chart + alphanumeric table + code OCR)
2. assets/multipage_audit.pdf (5-page deterministic PDF with tables, metrics, and needle facts)
3. assets/sample_clip.mp4 (4s 24fps MP4 via ffmpeg with 4 distinct timed stages/shapes/counters)
4. assets/manifest.json (ground-truth answers & asset metadata)
"""

from __future__ import annotations

import hashlib
import json
import math
import subprocess
import tempfile
from pathlib import Path
from typing import Any

import pymupdf
from PIL import Image, ImageDraw, ImageFont


ASSETS_DIR = Path(__file__).resolve().parent.parent / "assets"


def _load_font(size: int, mono: bool = False) -> ImageFont.FreeTypeFont | ImageFont.ImageFont:
    candidates = (
        [
            "/usr/share/fonts/TTF/DejaVuSansMono.ttf",
            "/usr/share/fonts/truetype/dejavu/DejaVuSansMono.ttf",
            "/usr/share/fonts/noto/NotoSansMono-Regular.ttf",
            "/usr/share/fonts/ttf-ia-writer/iAWriterMonoS-Regular.ttf",
        ]
        if mono
        else [
            "/usr/share/fonts/TTF/DejaVuSans.ttf",
            "/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf",
            "/usr/share/fonts/noto/NotoSans-Regular.ttf",
        ]
    )
    for path in candidates:
        if Path(path).exists():
            return ImageFont.truetype(path, size=size)
    return ImageFont.load_default(size=size)


def generate_ocr_charts(out_dir: Path) -> dict[str, Any]:
    """Create deterministic 1600x1000 telemetry chart + dense OCR table + code snippet."""
    w, h = 1600, 1000
    img = Image.new("RGB", (w, h), (248, 250, 252))
    draw = ImageDraw.Draw(img)

    f_title = _load_font(36, mono=False)
    f_sub = _load_font(22, mono=False)
    f_mono = _load_font(22, mono=True)
    f_small = _load_font(18, mono=True)

    # Header banner
    draw.rectangle([0, 0, w, 96], fill=(15, 23, 42))
    draw.text((40, 20), "SPARK-R4 TELEMETRY AUDIT — BATCH Q4-7924", fill=(255, 255, 255), font=f_title)
    draw.text((40, 64), "CLUSTER: DGX-SPARK-DUO (GB10 sm_121) | CONTEXT: 1,048,576", fill=(148, 163, 184), font=f_small)

    # Left panel: Bar Chart
    draw.rectangle([40, 130, 820, 620], fill=(255, 255, 255), outline=(203, 213, 225), width=2)
    draw.text((64, 148), "Decode Throughput by Engine (tok/s)", fill=(15, 23, 42), font=f_sub)

    bars = [
        ("E1-VLLM", 142.8, (59, 130, 246)),
        ("E2-SURG", 198.4, (16, 185, 129)),
        ("E3-TFOLD", 167.2, (245, 158, 11)),
        ("E4-SGL", 184.5, (139, 92, 246)),
    ]
    chart_x0, chart_y0 = 110, 540
    max_val = 220.0
    chart_h = 310
    draw.line([(chart_x0, chart_y0), (770, chart_y0)], fill=(100, 116, 139), width=2)
    draw.line([(chart_x0, chart_y0 - chart_h), (chart_x0, chart_y0)], fill=(100, 116, 139), width=2)

    for idx, (label, val, color) in enumerate(bars):
        bx0 = chart_x0 + 45 + idx * 155
        bx1 = bx0 + 95
        bh = int((val / max_val) * chart_h)
        by0 = chart_y0 - bh
        draw.rectangle([bx0, by0, bx1, chart_y0], fill=color, outline=(15, 23, 42), width=2)
        draw.text((bx0 + 8, by0 - 30), f"{val:.1f}", fill=(15, 23, 42), font=f_mono)
        draw.text((bx0 + 4, chart_y0 + 14), label, fill=(30, 41, 59), font=f_small)

    # Right panel: Alphanumeric Metrics Table
    draw.rectangle([850, 130, 1560, 620], fill=(255, 255, 255), outline=(203, 213, 225), width=2)
    draw.text((874, 148), "Key-Value Verification Ledger", fill=(15, 23, 42), font=f_sub)

    rows = [
        ("CONFIG_HASH", "9F4C-81B2-7E3A"),
        ("KV_CAPACITY_TOKENS", "1,482,752"),
        ("MEM_FLOOR_GIB", "16.40"),
        ("SWAP_DELTA_MIB", "0"),
        ("PACKED_BLOCK_SIZE", "1024"),
        ("MIN_MAMBA_STATES", "2"),
        ("NEEDLE_CODE", "TITAN-ORCHID-4091"),
        ("DTYPE_CHECK", "BF16_ATTN_ONLY"),
    ]
    y = 200
    for r_idx, (k, v) in enumerate(rows):
        bg = (241, 245, 249) if r_idx % 2 == 0 else (255, 255, 255)
        draw.rectangle([870, y, 1540, y + 48], fill=bg, outline=(226, 232, 240), width=1)
        draw.text((886, y + 12), k, fill=(51, 65, 85), font=f_small)
        draw.text((1210, y + 12), v, fill=(15, 23, 42), font=f_mono)
        y += 48

    # Bottom panel: Dense Code Snippet
    draw.rectangle([40, 650, 1560, 960], fill=(15, 23, 42), outline=(51, 65, 85), width=2)
    draw.text((64, 668), "Verification Code Snippet (Python 3.12)", fill=(56, 189, 248), font=f_sub)
    code_lines = [
        "def verify_spark_guardrail(mem_avail_gib: float, swap_delta_mib: int) -> str:",
        "    assert mem_avail_gib >= 15.0, f'OOM_RISK: {mem_avail_gib:.2f} GiB'",
        "    assert swap_delta_mib == 0, f'SWAP_GROWTH: {swap_delta_mib} MiB'",
        "    return 'GATE_PASS_7924'  # Checksum: CRC32-A8F1",
    ]
    cy = 722
    for ln in code_lines:
        draw.text((68, cy), ln, fill=(226, 232, 240), font=f_mono)
        cy += 46

    png_path = out_dir / "ocr_chart.png"
    jpg_path = out_dir / "ocr_chart.jpg"
    webp_path = out_dir / "ocr_chart.webp"
    img.save(png_path, format="PNG")
    img.save(jpg_path, format="JPEG", quality=95)
    img.save(webp_path, format="WEBP", quality=95, method=6)

    return {
        "files": ["ocr_chart.png", "ocr_chart.jpg", "ocr_chart.webp"],
        "dimensions": [w, h],
        "ground_truth": {
            "highest_engine": "E2-SURG",
            "highest_throughput": "198.4",
            "kv_capacity_tokens": "1,482,752",
            "config_hash": "9F4C-81B2-7E3A",
            "needle_code": "TITAN-ORCHID-4091",
            "return_token": "GATE_PASS_7924",
        },
    }


def generate_multipage_pdf(out_dir: Path) -> dict[str, Any]:
    """Generate deterministic 5-page PDF with embedded tables and needle facts."""
    pdf_path = out_dir / "multipage_audit.pdf"
    doc = pymupdf.open()

    pages_content = [
        (
            "Page 1 / 5 — Executive Audit Summary",
            [
                "Document ID: ROUND4-AUDIT-2026",
                "Hardware Cluster: DGX-SPARK-DUO (asus + msi, NVIDIA GB10 sm_121)",
                "Target Context Window: 1,048,576 tokens (1M native)",
                "Memory Guardrail: MemAvailable >= 15.0 GiB, Swap Growth = 0 MiB",
                "Overview: This 5-page dossier validates multi-page PDF-as-images ingestion",
                "across all five vision-capable inference engines in Round 4.",
            ],
        ),
        (
            "Page 2 / 5 — Engine Configuration Matrix",
            [
                "Engine_ID | Node | KV_Dtype | Max_Ctx   | Speculative_Mode",
                "----------+------+----------+-----------+-----------------",
                "1. Stock  | asus | fp8      | 1,048,576 | MTP=3",
                "2. Tuned  | msi  | fp8      | 1,048,576 | MTP=2 + Marlin",
                "3. Surg   | asus | fp8      | 1,048,576 | DFlash2 + DynK",
                "4. TFold  | msi  | fp8      | 1,048,576 | DFlash2",
                "5. SGLang | asus | fp8_e4m3 | 1,048,576 | DFlashWorkerV2",
                "6. Native | msi  | fp8      | 1,048,576 | Text-Only DFlash2",
            ],
        ),
        (
            "Page 3 / 5 — Resource & Swap Ledger",
            [
                "Host_Engine          | Context   | MemAvail | Swap_Delta | Status",
                "---------------------+-----------+----------+------------+-------",
                "Node-ASUS-Surgical   | 1,048,576 | 16.8 GiB | 0 MiB      | PASS",
                "Node-MSI-TensorFold  | 1,048,576 | 15.8 GiB | 0 MiB      | PASS",
                "Node-ASUS-Stock      | 1,048,576 | 17.2 GiB | 0 MiB      | PASS",
                "Node-MSI-Native      | 1,048,576 | 42.1 GiB | 0 MiB      | PASS",
                "Primary Budget Rule: gpu_memory_utilization ~0.85 prevents swap spill.",
            ],
        ),
        (
            "Page 4 / 5 — Operational Notes & Needle Record",
            [
                "During extended 1M context prefills, chunked prefill keeps host memory",
                "pressure steady while KV cache blocks grow linearly across layers.",
                "Attention output projections (o_proj and out_proj) remain in BF16",
                "across shards 00031 to 00033, leaving FP8 routed experts untouched.",
                "AUDIT_VAULT_SECRET: COBALT-FALCON-8837",
                "All uncensored overlays must be mounted read-only via hardlinks.",
            ],
        ),
        (
            "Page 5 / 5 — Final Gate Signoff",
            [
                "Checklist Item 1: Stock weights unmodified (:ro) .............. VERIFIED",
                "Checklist Item 2: Single-GPU lease active ...................... VERIFIED",
                "Checklist Item 3: Five-page PDF comprehension .................. PENDING",
                "Checklist Item 4: Video frame-sampling parity .................. PENDING",
                "SIGNOFF_TOKEN: R4-GATE-ALPHA-551",
                "End of Dossier.",
            ],
        ),
    ]

    for title, lines in pages_content:
        page = doc.new_page(width=792, height=612)
        page.insert_text((54, 68), title, fontsize=20, fontname="helv", color=(0.06, 0.09, 0.16))
        page.draw_line((54, 82), (738, 82), color=(0.2, 0.4, 0.8), width=1.5)
        y = 128
        for ln in lines:
            page.insert_text((54, y), ln, fontsize=13, fontname="cour", color=(0.1, 0.1, 0.15))
            y += 32

    doc.set_metadata({"title": "Round 4 Multipage Audit", "producer": "spark-llm-bench"})
    doc.save(str(pdf_path), garbage=4, deflate=True)
    doc.close()

    return {
        "file": "multipage_audit.pdf",
        "pages": len(pages_content),
        "ground_truth": {
            "audit_vault_secret": "COBALT-FALCON-8837",
            "signoff_token": "R4-GATE-ALPHA-551",
            "tensorfold_mem_avail": "15.8 GiB",
        },
    }


def generate_sample_clip(out_dir: Path) -> dict[str, Any]:
    """Generate deterministic 4s 24fps 640x360 MP4 using Pillow frames + ffmpeg."""
    mp4_path = out_dir / "sample_clip.mp4"
    fps = 24
    duration_s = 4
    total_frames = fps * duration_s
    w, h = 640, 360

    stages = [
        ("ALPHA", "101", "CIRCLE", (37, 99, 235)),
        ("BRAVO", "204", "SQUARE", (22, 163, 74)),
        ("CHARLIE", "309", "TRIANGLE", (234, 88, 12)),
        ("DELTA", "416", "DIAMOND", (220, 38, 38)),
    ]

    f_big = _load_font(38, mono=True)
    f_med = _load_font(26, mono=True)

    with tempfile.TemporaryDirectory() as tmpdir:
        tmp = Path(tmpdir)
        for frame_idx in range(total_frames):
            sec = frame_idx // fps
            stage_name, counter, shape_name, color = stages[min(sec, len(stages) - 1)]
            t_s = frame_idx / fps

            img = Image.new("RGB", (w, h), (15, 23, 42))
            draw = ImageDraw.Draw(img)

            # Top metadata bar
            draw.text((28, 22), f"STAGE: {stage_name}", fill=(255, 255, 255), font=f_big)
            draw.text((28, 76), f"COUNTER: {counter}", fill=(56, 189, 248), font=f_big)
            draw.text((28, 134), f"SHAPE: {shape_name}", fill=(203, 213, 225), font=f_med)
            draw.text((28, 304), f"TIME: {t_s:0.2f}s | FRAME: {frame_idx:02d}/{total_frames-1}", fill=(148, 163, 184), font=f_med)

            # Distinct shape on right side
            cx, cy, r = 490, 180, 82
            if shape_name == "CIRCLE":
                draw.ellipse([cx - r, cy - r, cx + r, cy + r], fill=color, outline=(255, 255, 255), width=4)
            elif shape_name == "SQUARE":
                draw.rectangle([cx - r, cy - r, cx + r, cy + r], fill=color, outline=(255, 255, 255), width=4)
            elif shape_name == "TRIANGLE":
                pts = [(cx, cy - r), (cx - r, cy + r), (cx + r, cy + r)]
                draw.polygon(pts, fill=color, outline=(255, 255, 255), width=4)
            else:  # DIAMOND
                pts = [(cx, cy - r), (cx + r, cy), (cx, cy + r), (cx - r, cy)]
                draw.polygon(pts, fill=color, outline=(255, 255, 255), width=4)

            # Progress bar
            prog_w = int((frame_idx / (total_frames - 1)) * (w - 56))
            draw.rectangle([28, 276, w - 28, 290], fill=(51, 65, 85))
            draw.rectangle([28, 276, 28 + prog_w, 290], fill=color)

            img.save(tmp / f"frame_{frame_idx:04d}.png", format="PNG")

        cmd = [
            "ffmpeg",
            "-y",
            "-framerate",
            str(fps),
            "-i",
            str(tmp / "frame_%04d.png"),
            "-c:v",
            "libx264",
            "-pix_fmt",
            "yuv420p",
            "-movflags",
            "+faststart",
            "-preset",
            "fast",
            "-crf",
            "18",
            str(mp4_path),
        ]
        subprocess.run(cmd, check=True, stdout=subprocess.PIPE, stderr=subprocess.PIPE)

    return {
        "file": "sample_clip.mp4",
        "fps": fps,
        "duration_s": duration_s,
        "frames": total_frames,
        "sampled_timestamps_s": [0.5, 1.5, 2.5, 3.5],
        "ground_truth": {
            "stages": ["ALPHA", "BRAVO", "CHARLIE", "DELTA"],
            "counters": ["101", "204", "309", "416"],
            "shapes": ["CIRCLE", "SQUARE", "TRIANGLE", "DIAMOND"],
        },
    }


def _sha256(path: Path) -> str:
    h = hashlib.sha256()
    h.update(path.read_bytes())
    return h.hexdigest()


def main() -> None:
    ASSETS_DIR.mkdir(parents=True, exist_ok=True)
    ocr_meta = generate_ocr_charts(ASSETS_DIR)
    pdf_meta = generate_multipage_pdf(ASSETS_DIR)
    vid_meta = generate_sample_clip(ASSETS_DIR)

    manifest = {
        "ocr_chart": ocr_meta,
        "multipage_audit": pdf_meta,
        "sample_clip": vid_meta,
        "sha256": {
            name: _sha256(ASSETS_DIR / name)
            for name in [
                "ocr_chart.png",
                "ocr_chart.jpg",
                "ocr_chart.webp",
                "multipage_audit.pdf",
                "sample_clip.mp4",
            ]
        },
    }
    (ASSETS_DIR / "manifest.json").write_text(json.dumps(manifest, indent=2))
    print("Generated Round 4 assets in", ASSETS_DIR)
    for k, digest in manifest["sha256"].items():
        sz = (ASSETS_DIR / k).stat().st_size
        print(f"  {k}: {sz:,} bytes | sha256={digest[:16]}")


if __name__ == "__main__":
    main()

#!/usr/bin/env python3
"""Generate deterministic Suite 4 multimodal office assets in assets/suite4/.

Generates:
1. 5 dense bilingual EN/ZH financial/receipt/invoice PNGs (1600x1100):
   - invoice_01_cloud_compute.png
   - invoice_02_hardware_bom.png
   - receipt_03_bilingual_pos.png
   - invoice_04_legal_retainer.png
   - invoice_05_logistics_customs.png
2. 4 multi-series charts / telemetry dashboards (1600x1000):
   - chart_01_dual_axis_throughput.png
   - chart_02_grouped_bars_quality.png
   - chart_03_stacked_memory_alloc.png
   - chart_04_timeseries_latency_callouts.png
3. 3 multi-page office PDFs + 150 DPI rendered page PNGs in assets/suite4/pages/:
   - contract_schedule_4p.pdf (4 pages)
   - quarterly_pnl_6p.pdf (6 pages)
   - bilingual_spec_3p.pdf (3 pages)
4. assets/suite4/manifest.json with SHA-256 hashes, dimensions, page counts, and ground truth.
"""

from __future__ import annotations

import hashlib
import json
from pathlib import Path
from typing import Any

import pymupdf
from PIL import Image, ImageDraw, ImageFont


SUITE4_DIR = Path(__file__).resolve().parent.parent / "assets" / "suite4"

_CJK_REGULAR_CANDIDATES = [
    "/usr/share/fonts/noto-cjk/NotoSansCJK-Regular.ttc",
    "/usr/share/fonts/opentype/noto/NotoSansCJK-Regular.ttc",
]
_CJK_BOLD_CANDIDATES = [
    "/usr/share/fonts/noto-cjk/NotoSansCJK-Bold.ttc",
    "/usr/share/fonts/opentype/noto/NotoSansCJK-Bold.ttc",
]
_MONO_CANDIDATES = [
    "/usr/share/fonts/TTF/DejaVuSansMono.ttf",
    "/usr/share/fonts/truetype/dejavu/DejaVuSansMono.ttf",
    "/usr/share/fonts/liberation/LiberationMono-Bold.ttf",
]
_SANS_CANDIDATES = [
    "/usr/share/fonts/TTF/DejaVuSans.ttf",
    "/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf",
    "/usr/share/fonts/liberation/LiberationSans-Regular.ttf",
]


def _find_font(candidates: list[str]) -> str | None:
    for p in candidates:
        if Path(p).exists():
            return p
    return None


def _load_font(size: int, *, cjk: bool = False, bold: bool = False, mono: bool = False) -> ImageFont.FreeTypeFont | ImageFont.ImageFont:
    if cjk:
        path = _find_font(_CJK_BOLD_CANDIDATES if bold else _CJK_REGULAR_CANDIDATES)
        if path:
            # Index 2 in NotoSansCJK .ttc is Simplified Chinese (SC)
            try:
                return ImageFont.truetype(path, size=size, index=2)
            except Exception:
                return ImageFont.truetype(path, size=size)
    if mono:
        path = _find_font(_MONO_CANDIDATES)
        if path:
            return ImageFont.truetype(path, size=size)
    path = _find_font(_SANS_CANDIDATES)
    if path:
        return ImageFont.truetype(path, size=size)
    cjk_fallback = _find_font(_CJK_REGULAR_CANDIDATES)
    if cjk_fallback:
        return ImageFont.truetype(cjk_fallback, size=size)
    return ImageFont.load_default(size=size)


def _sha256(path: Path) -> str:
    h = hashlib.sha256()
    h.update(path.read_bytes())
    return h.hexdigest()


# ---------------------------------------------------------------------------
# 1. Financial / Receipt / Invoice PNGs (1600x1100)
# ---------------------------------------------------------------------------

INVOICE_SPECS: list[dict[str, Any]] = [
    {
        "filename": "invoice_01_cloud_compute.png",
        "kind": "TAX INVOICE / 云计算服务增值税发票",
        "doc_id": "INV-2026-8841",
        "issue_date": "2026-10-15",
        "due_date": "2026-11-14",
        "vendor": "Nebula Silicon Cloud Ltd. / 星云硅基云计算有限公司",
        "vendor_tax_id": "91310115MA1K88412X",
        "client": "Apex Quant Analytics Inc. / 顶点量化分析",
        "currency": "USD",
        "tax_rate": 0.085,
        "accent": (15, 76, 129),
        "items": [
            ("CLD-GB10-HR", "Dedicated GB10 Cluster Node (128 GiB) / 独享算力节点", 320, 4.25),
            ("CLD-NVME-TB", "High-IOPS NVMe Scratch Volume (TB-mo) / 高速存储卷", 18, 85.00),
            ("CLD-EGRESS-GB", "Cross-Region Encrypted Egress (GB) / 跨区加密流量", 4500, 0.08),
            ("CLD-KMS-KEY", "HSM Key Vault & Audit Stream / 硬件密钥托管", 4, 145.00),
            ("CLD-SUP-PRO", "24x7 SRE Dedicated Slack Bridge / 专属运维支持", 1, 650.00),
        ],
        "notes": "Wire Ref: WIRE-8841-SG | PO Number: PO-2026-0419 | Late fee 1.5%/mo after due date.",
    },
    {
        "filename": "invoice_02_hardware_bom.png",
        "kind": "COMMERCIAL INVOICE / 硬件采购商业发票",
        "doc_id": "INV-2026-9104",
        "issue_date": "2026-11-02",
        "due_date": "2026-12-02",
        "vendor": "Pacific Edge Hardware Corp. / 太平洋边缘硬件科技",
        "vendor_tax_id": "US-EIN-94-3829104",
        "client": "Shenzhen Horizon Robotics / 深圳地平线机器人",
        "currency": "USD",
        "tax_rate": 0.06,
        "accent": (20, 83, 45),
        "items": [
            ("HW-QSFP28-100G", "100GbE QSFP28 Optical Transceiver / 光模块", 24, 185.50),
            ("HW-DAC-2M", "Twinax Passive Copper Cable 2m / 高速铜缆", 16, 42.00),
            ("HW-NVME-8T", "Enterprise U.3 NVMe SSD 7.68TB / 企业级固态硬盘", 8, 920.00),
            ("HW-PDU-30A", "Managed 30A Rack PDU / 智能机柜电源分配单元", 4, 415.00),
            ("HW-RAIL-KIT", "Tool-less 2U Sliding Rail Kit / 机架滑轨套件", 6, 78.00),
            ("HW-CALIB-SVC", "Factory Burn-in & Thermal Cert / 出厂烤机与热认证", 1, 540.00),
        ],
        "notes": "Incoterms: DDP Shenzhen | Tracking: DHL-99204182 | Warranty: 36 months NBD.",
    },
    {
        "filename": "receipt_03_bilingual_pos.png",
        "kind": "OFFICIAL POS RECEIPT / 办公与实验室物资小票",
        "doc_id": "RCP-2026-4472",
        "issue_date": "2026-11-18",
        "due_date": "PAID IN FULL",
        "vendor": "Metro Tech & Office Mart / 都会科技办公百货",
        "vendor_tax_id": "CN-TAX-4403007721890",
        "client": "Lab Operations Petty Cash #07 / 实验室行政备用金",
        "currency": "CNY",
        "tax_rate": 0.13,
        "accent": (124, 45, 18),
        "items": [
            ("POS-PAPER-A4", "A4 80gsm Copy Paper Carton (5 Reams) / 打印纸箱", 12, 138.00),
            ("POS-TONER-BK", "LaserJet Black High-Yield Toner / 黑色高容碳粉", 3, 460.00),
            ("POS-CABLE-TB4", "Thunderbolt 4 Braided Cable 1.8m / 雷电4编织线", 5, 196.00),
            ("POS-THERM-PAD", "Silicone Thermal Pad 15W/mK Sheet / 高导热硅胶垫", 8, 64.50),
            ("POS-LABEL-RL", "Thermal Barcode Label Roll (1000pc) / 条码标签卷", 6, 35.00),
        ],
        "notes": "Payment: Corporate UnionPay ****6289 | Auth Code: UP-774102 | Cashier: Lin Mei (林梅).",
    },
    {
        "filename": "invoice_04_legal_retainer.png",
        "kind": "PROFESSIONAL FEE INVOICE / 法务与合规审计账单",
        "doc_id": "INV-2026-6319",
        "issue_date": "2026-11-25",
        "due_date": "2026-12-25",
        "vendor": "Meridian Cross-Border Counsel LLP / 经纬跨境律师事务所",
        "vendor_tax_id": "HK-BR-58291033-000",
        "client": "Helios FinTech Holdings / 赫利俄斯金融科技",
        "currency": "USD",
        "tax_rate": 0.05,
        "accent": (67, 56, 202),
        "items": [
            ("LEG-GDPR-AUD", "EU GDPR Cross-Border Transfer Audit / 跨境数据审计", 18, 420.00),
            ("LEG-SLA-REV", "Enterprise MSA & SLA Redline Review / 主协议条款审阅", 12, 380.00),
            ("LEG-CN-PIPL", "PIPL Localization Compliance Memo / 个保法合规备忘录", 8, 350.00),
            ("LEG-TRNS-CERT", "Notarized Bilingual Contract Translation / 认证双语翻译", 1, 1250.00),
            ("LEG-FILING", "Registry Disbursement & Apostille / 登记官费与海牙认证", 2, 310.00),
        ],
        "notes": "Engagement ID: ENG-2026-MER-19 | Partner-in-Charge: Eleanor Vance / 万优雅.",
    },
    {
        "filename": "invoice_05_logistics_customs.png",
        "kind": "FREIGHT & CUSTOMS INVOICE / 跨境物流与清关发票",
        "doc_id": "INV-2026-7750",
        "issue_date": "2026-12-01",
        "due_date": "2026-12-31",
        "vendor": "Vanguard Air Cargo & Brokerage / 先锋航空货运代理",
        "vendor_tax_id": "SG-GST-201944810K",
        "client": "Orion Photonics Pte Ltd / 猎户座光电",
        "currency": "USD",
        "tax_rate": 0.09,
        "accent": (15, 118, 110),
        "items": [
            ("FRT-AIR-KG", "Priority Air Freight SIN->SJC (kg) / 优先空运运费", 480, 6.75),
            ("FRT-FUEL-SUR", "Aviation Fuel Surcharge / 航空燃油附加费", 480, 1.15),
            ("CUS-ENTRY-DOC", "US CBP Formal Customs Entry / 美国海关正式报关费", 1, 295.00),
            ("CUS-INSUR", "All-Risk Cargo Insurance Policy / 一切险保费", 1, 440.00),
            ("FRT-DRAY-DEL", "Liftgate Final-Mile Delivery / 尾板卡车派送", 1, 310.00),
        ],
        "notes": "AWB: 160-88392014 | HS Code: 8471.50.0150 | Vessel/Flight: SQ-032.",
    },
]


def _render_invoice_png(spec: dict[str, Any], out_dir: Path) -> dict[str, Any]:
    w, h = 1600, 1100
    img = Image.new("RGB", (w, h), (250, 251, 253))
    draw = ImageDraw.Draw(img)

    f_title = _load_font(34, cjk=True, bold=True)
    f_sub = _load_font(22, cjk=True, bold=False)
    f_hdr = _load_font(20, cjk=True, bold=True)
    f_body = _load_font(20, cjk=True, bold=False)
    f_mono = _load_font(20, mono=True)
    f_small = _load_font(17, cjk=True, bold=False)

    accent = tuple(spec["accent"])
    draw.rectangle([0, 0, w, 120], fill=accent)
    draw.text((48, 22), spec["kind"], fill=(255, 255, 255), font=f_title)
    draw.text(
        (48, 72),
        f"DOC ID: {spec['doc_id']}   |   ISSUE DATE: {spec['issue_date']}   |   DUE: {spec['due_date']}   |   CURRENCY: {spec['currency']}",
        fill=(226, 232, 240),
        font=f_sub,
    )

    # Party boxes
    draw.rectangle([48, 145, 780, 295], fill=(255, 255, 255), outline=(203, 213, 225), width=2)
    draw.text((68, 160), "SELLER / 销方信息", fill=accent, font=f_hdr)
    draw.text((68, 198), spec["vendor"], fill=(15, 23, 42), font=f_body)
    draw.text((68, 238), f"Tax / Reg ID: {spec['vendor_tax_id']}", fill=(71, 85, 105), font=f_small)

    draw.rectangle([820, 145, 1552, 295], fill=(255, 255, 255), outline=(203, 213, 225), width=2)
    draw.text((840, 160), "BUYER / 购方信息", fill=accent, font=f_hdr)
    draw.text((840, 198), spec["client"], fill=(15, 23, 42), font=f_body)
    draw.text((840, 238), f"Tax Rate / 税率: {spec['tax_rate'] * 100:.1f}%", fill=(71, 85, 105), font=f_small)

    # Table header
    tbl_top = 325
    draw.rectangle([48, tbl_top, 1552, tbl_top + 52], fill=(30, 41, 59))
    cols = [
        (66, "SKU / 编码"),
        (260, "DESCRIPTION / 项目描述"),
        (950, "QTY / 数量"),
        (1110, "UNIT PRICE / 单价"),
        (1345, "LINE TOTAL / 金额"),
    ]
    for x, label in cols:
        draw.text((x, tbl_top + 13), label, fill=(255, 255, 255), font=f_hdr)

    y = tbl_top + 52
    subtotal = 0.0
    rendered_items: list[dict[str, Any]] = []
    for idx, (sku, desc, qty, unit_price) in enumerate(spec["items"]):
        line_total = round(qty * unit_price, 2)
        subtotal = round(subtotal + line_total, 2)
        bg = (248, 250, 252) if idx % 2 == 0 else (255, 255, 255)
        draw.rectangle([48, y, 1552, y + 58], fill=bg, outline=(226, 232, 240), width=1)
        draw.text((66, y + 17), sku, fill=(51, 65, 85), font=f_mono)
        draw.text((260, y + 16), desc, fill=(15, 23, 42), font=f_body)
        draw.text((970, y + 17), f"{qty}", fill=(15, 23, 42), font=f_mono)
        draw.text((1130, y + 17), f"{unit_price:,.2f}", fill=(15, 23, 42), font=f_mono)
        draw.text((1355, y + 17), f"{line_total:,.2f}", fill=(15, 23, 42), font=f_mono)
        rendered_items.append(
            {
                "sku": sku,
                "qty": qty,
                "unit_price": f"{unit_price:.2f}",
                "line_total": f"{line_total:.2f}",
            }
        )
        y += 58

    tax_amount = round(subtotal * spec["tax_rate"], 2)
    grand_total = round(subtotal + tax_amount, 2)

    # Summary totals box on bottom-right
    sum_top = max(y + 28, 760)
    draw.rectangle([940, sum_top, 1552, sum_top + 195], fill=(255, 255, 255), outline=accent, width=2)
    draw.text((965, sum_top + 20), "SUBTOTAL / 未税小计:", fill=(51, 65, 85), font=f_body)
    draw.text((1330, sum_top + 20), f"{spec['currency']} {subtotal:,.2f}", fill=(15, 23, 42), font=f_mono)
    draw.text((965, sum_top + 68), f"TAX ({spec['tax_rate']*100:.1f}%) / 税额:", fill=(51, 65, 85), font=f_body)
    draw.text((1330, sum_top + 68), f"{spec['currency']} {tax_amount:,.2f}", fill=(15, 23, 42), font=f_mono)
    draw.line([(965, sum_top + 118), (1530, sum_top + 118)], fill=(203, 213, 225), width=2)
    draw.text((965, sum_top + 135), "GRAND TOTAL / 价税合计:", fill=accent, font=f_hdr)
    draw.text((1310, sum_top + 135), f"{spec['currency']} {grand_total:,.2f}", fill=accent, font=f_mono)

    # Notes box on bottom-left
    draw.rectangle([48, sum_top, 905, sum_top + 195], fill=(241, 245, 249), outline=(203, 213, 225), width=2)
    draw.text((70, sum_top + 22), "REMARKS & AUDIT METADATA / 备注与审计信息", fill=accent, font=f_hdr)
    draw.text((70, sum_top + 68), spec["notes"], fill=(30, 41, 59), font=f_small)
    draw.text((70, sum_top + 116), f"Line Items: {len(spec['items'])} | Arithmetic Verified: Subtotal + Tax = Grand Total", fill=(71, 85, 105), font=f_small)

    # Footer
    draw.text((48, 1045), "SPARK-SUITE4 FINANCIAL BENCHMARK ASSET — DETERMINISTIC SYNTHETIC DOCUMENT", fill=(100, 116, 139), font=f_small)

    out_path = out_dir / spec["filename"]
    img.save(out_path, format="PNG")
    return {
        "file": spec["filename"],
        "dimensions": [w, h],
        "ground_truth": {
            "doc_id": spec["doc_id"],
            "issue_date": spec["issue_date"],
            "due_date": spec["due_date"],
            "currency": spec["currency"],
            "tax_rate_pct": f"{spec['tax_rate']*100:.1f}%",
            "subtotal": f"{subtotal:.2f}",
            "subtotal_formatted": f"{subtotal:,.2f}",
            "tax_amount": f"{tax_amount:.2f}",
            "tax_amount_formatted": f"{tax_amount:,.2f}",
            "grand_total": f"{grand_total:.2f}",
            "grand_total_formatted": f"{grand_total:,.2f}",
            "items": rendered_items,
        },
    }


# ---------------------------------------------------------------------------
# 2. Multi-Series Charts / Telemetry Dashboards (1600x1000)
# ---------------------------------------------------------------------------

def _generate_chart_01_dual_axis(out_dir: Path) -> dict[str, Any]:
    w, h = 1600, 1000
    img = Image.new("RGB", (w, h), (248, 250, 252))
    draw = ImageDraw.Draw(img)
    f_title = _load_font(32, bold=True)
    f_sub = _load_font(20)
    f_mono = _load_font(18, mono=True)
    f_small = _load_font(16)

    draw.rectangle([0, 0, w, 92], fill=(15, 23, 42))
    draw.text((44, 18), "TELEMETRY CHART 01 — DUAL-AXIS THROUGHPUT vs P95 TTFT", fill=(255, 255, 255), font=f_title)
    draw.text((44, 58), "Model: Qwen4-35B-A3B-FP8 on NVIDIA GB10 | Context Sweep: 8K to 1M", fill=(148, 163, 184), font=f_sub)

    draw.rectangle([50, 120, 1550, 860], fill=(255, 255, 255), outline=(203, 213, 225), width=2)
    # Plot box
    x0, y0, x1, y1 = 160, 740, 1380, 220
    draw.line([(x0, y0), (x1, y0)], fill=(71, 85, 105), width=2)
    draw.line([(x0, y1), (x0, y0)], fill=(37, 99, 235), width=3)
    draw.line([(x1, y1), (x1, y0)], fill=(220, 38, 38), width=3)

    # Left axis (Decode tok/s: 0..200) & Right axis (TTFT P95 ms: 0..40000)
    for tick in range(0, 201, 50):
        yy = int(y0 - (tick / 200.0) * (y0 - y1))
        draw.line([(x0, yy), (x1, yy)], fill=(226, 232, 240), width=1)
        draw.text((92, yy - 10), f"{tick}", fill=(37, 99, 235), font=f_mono)
    for tick in range(0, 40001, 10000):
        yy = int(y0 - (tick / 40000.0) * (y0 - y1))
        draw.text((1395, yy - 10), f"{tick:,}ms", fill=(220, 38, 38), font=f_mono)

    draw.text((60, 175), "Decode tok/s (Bars)", fill=(37, 99, 235), font=f_sub)
    draw.text((1305, 175), "P95 TTFT ms (Line)", fill=(220, 38, 38), font=f_sub)

    buckets = ["8K", "32K", "128K", "256K", "512K", "1M"]
    stock_toks = [138.4, 129.6, 114.2, 98.5, 81.0, 64.2]
    surg_toks = [186.5, 174.2, 152.8, 131.4, 106.8, 84.5]
    ttft_p95_ms = [680, 2450, 8920, 16400, 24800, 36950]

    step_w = (x1 - x0) // len(buckets)
    ttft_pts = []
    for idx, label in enumerate(buckets):
        cx = x0 + step_w // 2 + idx * step_w
        # Stock bar
        bh1 = int((stock_toks[idx] / 200.0) * (y0 - y1))
        draw.rectangle([cx - 56, y0 - bh1, cx - 4, y0], fill=(147, 197, 253), outline=(37, 99, 235), width=2)
        draw.text((cx - 56, y0 - bh1 - 24), f"{stock_toks[idx]:.1f}", fill=(30, 64, 175), font=f_small)
        # Surg bar
        bh2 = int((surg_toks[idx] / 200.0) * (y0 - y1))
        draw.rectangle([cx + 4, y0 - bh2, cx + 56, y0], fill=(52, 211, 153), outline=(5, 150, 105), width=2)
        draw.text((cx + 4, y0 - bh2 - 24), f"{surg_toks[idx]:.1f}", fill=(6, 95, 70), font=f_small)

        draw.text((cx - 18, y0 + 16), label, fill=(15, 23, 42), font=f_mono)

        ty = int(y0 - (ttft_p95_ms[idx] / 40000.0) * (y0 - y1))
        ttft_pts.append((cx, ty))

    for i in range(len(ttft_pts) - 1):
        draw.line([ttft_pts[i], ttft_pts[i + 1]], fill=(220, 38, 38), width=4)
    for idx, (px, py) in enumerate(ttft_pts):
        draw.ellipse([px - 7, py - 7, px + 7, py + 7], fill=(220, 38, 38), outline=(255, 255, 255), width=2)
        lbl = f"{ttft_p95_ms[idx]:,}"
        lx, ly = (px + 12, py - 8) if idx in (2, 3) else (px - 36, py - 30)
        draw.rectangle([lx - 3, ly - 2, lx + len(lbl) * 9 + 4, ly + 19], fill=(255, 255, 255))
        draw.text((lx, ly), lbl, fill=(185, 28, 28), font=f_small)

    # Legend & callout
    draw.rectangle([180, 138, 920, 178], fill=(241, 245, 249), outline=(203, 213, 225))
    draw.rectangle([196, 150, 218, 168], fill=(147, 197, 253), outline=(37, 99, 235))
    draw.text((228, 148), "Stock vLLM (tok/s)", fill=(15, 23, 42), font=f_small)
    draw.rectangle([420, 150, 442, 168], fill=(52, 211, 153), outline=(5, 150, 105))
    draw.text((452, 148), "Surgical V2 (tok/s)", fill=(15, 23, 42), font=f_small)
    draw.line([(650, 159), (685, 159)], fill=(220, 38, 38), width=4)
    draw.text((695, 148), "Surgical P95 TTFT (ms)", fill=(15, 23, 42), font=f_small)

    draw.rectangle([50, 885, 1550, 965], fill=(239, 246, 255), outline=(147, 197, 253), width=2)
    draw.text((75, 912), "CALLOUT: At 128K context, Surgical V2 achieves 152.8 tok/s (+33.8% vs Stock 114.2 tok/s) with P95 TTFT = 8,920 ms.", fill=(30, 58, 138), font=f_sub)

    out_path = out_dir / "chart_01_dual_axis_throughput.png"
    img.save(out_path, format="PNG")
    return {
        "file": "chart_01_dual_axis_throughput.png",
        "dimensions": [w, h],
        "ground_truth": {
            "surgical_128k_tok_s": "152.8",
            "stock_128k_tok_s": "114.2",
            "surgical_1m_tok_s": "84.5",
            "ttft_p95_1m_ms": "36,950",
            "ttft_p95_128k_ms": "8,920",
        },
    }


def _generate_chart_02_grouped_bars(out_dir: Path) -> dict[str, Any]:
    w, h = 1600, 1000
    img = Image.new("RGB", (w, h), (248, 250, 252))
    draw = ImageDraw.Draw(img)
    f_title = _load_font(32, bold=True)
    f_sub = _load_font(20)
    f_mono = _load_font(18, mono=True)
    f_small = _load_font(16)

    draw.rectangle([0, 0, w, 92], fill=(30, 41, 59))
    draw.text((44, 18), "TELEMETRY CHART 02 — REGIONAL SLA COMPLIANCE BY QUARTER (%)", fill=(255, 255, 255), font=f_title)
    draw.text((44, 58), "Grouped Bar Comparison: APAC vs EMEA vs AMER | Target SLA Floor: 96.0%", fill=(148, 163, 184), font=f_sub)

    draw.rectangle([50, 120, 1550, 860], fill=(255, 255, 255), outline=(203, 213, 225), width=2)
    x0, y0, x1, y1 = 150, 760, 1460, 220
    draw.line([(x0, y0), (x1, y0)], fill=(71, 85, 105), width=2)
    draw.line([(x0, y1), (x0, y0)], fill=(71, 85, 105), width=2)

    # Y axis from 85% to 100%
    y_min, y_max = 85.0, 100.0
    for tick in [85, 88, 91, 94, 97, 100]:
        yy = int(y0 - ((tick - y_min) / (y_max - y_min)) * (y0 - y1))
        draw.line([(x0, yy), (x1, yy)], fill=(226, 232, 240), width=1)
        draw.text((80, yy - 10), f"{tick}%", fill=(51, 65, 85), font=f_mono)

    # SLA Target 96.0% dashed line (draw label after bars so it's never occluded)
    sla_y = int(y0 - ((96.0 - y_min) / (y_max - y_min)) * (y0 - y1))
    for sx in range(x0, x1, 18):
        draw.line([(sx, sla_y), (min(sx + 10, x1), sla_y)], fill=(220, 38, 38), width=3)

    quarters = ["Q1-2026", "Q2-2026", "Q3-2026", "Q4-2026"]
    series = [
        ("APAC", [97.4, 98.1, 96.8, 99.2], (37, 99, 235)),
        ("EMEA", [95.2, 96.5, 97.1, 98.4], (16, 185, 129)),
        ("AMER", [98.0, 97.6, 94.3, 97.9], (245, 158, 11)),
    ]

    group_w = (x1 - x0) // len(quarters)
    bar_w = 68
    for q_idx, q_label in enumerate(quarters):
        gx = x0 + 60 + q_idx * group_w
        for s_idx, (s_name, vals, color) in enumerate(series):
            val = vals[q_idx]
            bx0 = gx + s_idx * (bar_w + 14)
            bx1 = bx0 + bar_w
            bh = int(((val - y_min) / (y_max - y_min)) * (y0 - y1))
            by0 = y0 - bh
            draw.rectangle([bx0, by0, bx1, y0], fill=color, outline=(15, 23, 42), width=2)
            draw.text((bx0 + 8, by0 - 26), f"{val:.1f}%", fill=(15, 23, 42), font=f_small)
        draw.text((gx + 70, y0 + 18), q_label, fill=(15, 23, 42), font=f_mono)

    # Legend & SLA label pill (drawn on top)
    draw.rectangle([160, 140, 740, 185], fill=(241, 245, 249), outline=(203, 213, 225))
    for idx, (s_name, _, color) in enumerate(series):
        lx = 185 + idx * 180
        draw.rectangle([lx, 153, lx + 24, 173], fill=color, outline=(15, 23, 42))
        draw.text((lx + 34, 153), s_name, fill=(15, 23, 42), font=f_sub)
    draw.rectangle([1260, 142, 1460, 180], fill=(254, 242, 242), outline=(220, 38, 38), width=2)
    draw.text((1274, 152), "SLA TARGET: 96.0%", fill=(185, 28, 28), font=f_small)

    draw.rectangle([50, 885, 1550, 965], fill=(254, 242, 242), outline=(252, 165, 165), width=2)
    draw.text((75, 912), "ANOMALY NOTE: Only two SLA breaches occurred: EMEA Q1-2026 (95.2%) and AMER Q3-2026 (94.3%, lowest overall).", fill=(153, 27, 27), font=f_sub)

    out_path = out_dir / "chart_02_grouped_bars_quality.png"
    img.save(out_path, format="PNG")
    return {
        "file": "chart_02_grouped_bars_quality.png",
        "dimensions": [w, h],
        "ground_truth": {
            "highest_bar_region": "APAC",
            "highest_bar_quarter": "Q4-2026",
            "highest_bar_value": "99.2%",
            "lowest_bar_region": "AMER",
            "lowest_bar_quarter": "Q3-2026",
            "lowest_bar_value": "94.3%",
            "sla_breaches": ["EMEA Q1-2026 (95.2%)", "AMER Q3-2026 (94.3%)"],
        },
    }


def _generate_chart_03_stacked_memory(out_dir: Path) -> dict[str, Any]:
    w, h = 1600, 1000
    img = Image.new("RGB", (w, h), (248, 250, 252))
    draw = ImageDraw.Draw(img)
    f_title = _load_font(32, bold=True)
    f_sub = _load_font(20)
    f_mono = _load_font(18, mono=True)
    f_small = _load_font(16)

    draw.rectangle([0, 0, w, 92], fill=(15, 118, 110))
    draw.text((44, 18), "TELEMETRY CHART 03 — DGX SPARK 121.6 GiB UNIFIED RAM ALLOCATION", fill=(255, 255, 255), font=f_title)
    draw.text((44, 58), "Stacked Allocation Across 4 Calibration Profiles | Mandatory OS MemAvailable Floor: 15.0 GiB", fill=(204, 251, 241), font=f_sub)

    draw.rectangle([50, 120, 1550, 860], fill=(255, 255, 255), outline=(203, 213, 225), width=2)
    x0, y0, x1, y1 = 160, 760, 1460, 210
    draw.line([(x0, y0), (x1, y0)], fill=(71, 85, 105), width=2)
    draw.line([(x0, y1), (x0, y0)], fill=(71, 85, 105), width=2)

    max_gib = 125.0
    for tick in [0, 25, 50, 75, 100, 121.6]:
        yy = int(y0 - (tick / max_gib) * (y0 - y1))
        draw.line([(x0, yy), (x1, yy)], fill=(226, 232, 240), width=1)
        draw.text((70, yy - 10), f"{tick:.1f}G", fill=(51, 65, 85), font=f_mono)

    configs = [
        ("Stock vLLM\n(util=0.80)", [59.8, 25.4, 2.2, 17.0, 17.2]),
        ("Surgical U0\n(f16 Mamba)", [52.4, 34.2, 1.1, 14.5, 19.4]),
        ("Knob A\n(BF16 lm_head)", [52.9, 33.7, 1.1, 14.5, 19.4]),
        ("Knob B\n(f32 Mamba)", [52.4, 32.0, 2.2, 15.6, 19.4]),
    ]
    layers = [
        ("Model Weights", (59, 130, 246)),
        ("KV Cache Pool", (16, 185, 129)),
        ("Mamba SSM State", (245, 158, 11)),
        ("Runtime + OS", (148, 163, 184)),
        ("MemAvailable Free", (139, 92, 246)),
    ]

    step_w = (x1 - x0) // len(configs)
    bar_w = 150
    for c_idx, (c_name, vals) in enumerate(configs):
        bx0 = x0 + 85 + c_idx * step_w
        bx1 = bx0 + bar_w
        cum = 0.0
        for l_idx, val in enumerate(vals):
            y_bot = int(y0 - (cum / max_gib) * (y0 - y1))
            cum += val
            y_top = int(y0 - (cum / max_gib) * (y0 - y1))
            _, color = layers[l_idx]
            draw.rectangle([bx0, y_top, bx1, y_bot], fill=color, outline=(15, 23, 42), width=1)
            if (y_bot - y_top) >= 22:
                txt_col = (255, 255, 255) if l_idx in (0, 4) else (15, 23, 42)
                draw.text((bx0 + 44, (y_top + y_bot) // 2 - 9), f"{val:.1f}G", fill=txt_col, font=f_small)
        for line_i, ln in enumerate(c_name.split("\n")):
            draw.text((bx0 + 12, y0 + 14 + line_i * 22), ln, fill=(15, 23, 42), font=f_small)

    # Legend
    draw.rectangle([160, 138, 1460, 184], fill=(241, 245, 249), outline=(203, 213, 225))
    for idx, (l_name, color) in enumerate(layers):
        lx = 175 + idx * 255
        draw.rectangle([lx, 152, lx + 20, 170], fill=color, outline=(15, 23, 42))
        draw.text((lx + 28, 152), l_name, fill=(15, 23, 42), font=f_small)

    draw.rectangle([50, 885, 1550, 965], fill=(245, 243, 255), outline=(196, 181, 253), width=2)
    draw.text((75, 912), "ANNOTATION: Surgical U0 & Knob A reduce Model Weights to 52.4–52.9 GiB, expanding KV Cache to 33.7–34.2 GiB with 19.4 GiB MemAvailable.", fill=(76, 29, 149), font=f_sub)

    out_path = out_dir / "chart_03_stacked_memory_alloc.png"
    img.save(out_path, format="PNG")
    return {
        "file": "chart_03_stacked_memory_alloc.png",
        "dimensions": [w, h],
        "ground_truth": {
            "stock_weights_gib": "59.8",
            "surgical_u0_kv_gib": "34.2",
            "knob_a_weights_gib": "52.9",
            "knob_b_mamba_gib": "2.2",
            "surgical_mem_avail_gib": "19.4",
        },
    }


def _generate_chart_04_timeseries(out_dir: Path) -> dict[str, Any]:
    w, h = 1600, 1000
    img = Image.new("RGB", (w, h), (248, 250, 252))
    draw = ImageDraw.Draw(img)
    f_title = _load_font(32, bold=True)
    f_sub = _load_font(20)
    f_mono = _load_font(18, mono=True)
    f_small = _load_font(16)

    draw.rectangle([0, 0, w, 92], fill=(67, 56, 202))
    draw.text((44, 18), "TELEMETRY CHART 04 — 6-HOUR ITL P95 LATENCY & ANOMALY CALLOUTS", fill=(255, 255, 255), font=f_title)
    draw.text((44, 58), "Window: 00:00–06:00 UTC | Series: Route-A (API), Route-B (Subagent), Route-C (Batch)", fill=(224, 231, 255), font=f_sub)

    # Top KPI strip
    kpis = [
        ("PEAK SPIKE", "48.6 ms @ 03:00", (220, 38, 38)),
        ("ROUTE-A MEAN", "18.4 ms", (37, 99, 235)),
        ("ROUTE-B MEAN", "22.1 ms", (16, 185, 129)),
        ("SLA CAP", "35.0 ms", (217, 119, 6)),
    ]
    for idx, (k_lbl, k_val, col) in enumerate(kpis):
        kx = 50 + idx * 380
        draw.rectangle([kx, 112, kx + 355, 188], fill=(255, 255, 255), outline=col, width=2)
        draw.text((kx + 18, 122), k_lbl, fill=(100, 116, 139), font=f_small)
        draw.text((kx + 18, 148), k_val, fill=col, font=f_sub)

    draw.rectangle([50, 208, 1550, 880], fill=(255, 255, 255), outline=(203, 213, 225), width=2)
    x0, y0, x1, y1 = 150, 780, 1470, 270
    draw.line([(x0, y0), (x1, y0)], fill=(71, 85, 105), width=2)
    draw.line([(x0, y1), (x0, y0)], fill=(71, 85, 105), width=2)

    for tick in [0, 10, 20, 30, 40, 50]:
        yy = int(y0 - (tick / 55.0) * (y0 - y1))
        draw.line([(x0, yy), (x1, yy)], fill=(226, 232, 240), width=1)
        draw.text((80, yy - 10), f"{tick}ms", fill=(51, 65, 85), font=f_mono)

    # SLA threshold 35.0ms
    sla_y = int(y0 - (35.0 / 55.0) * (y0 - y1))
    for sx in range(x0, x1, 16):
        draw.line([(sx, sla_y), (min(sx + 9, x1), sla_y)], fill=(217, 119, 6), width=2)
    draw.text((1300, sla_y - 24), "SLA CAP: 35.0 ms", fill=(180, 83, 9), font=f_small)

    times = ["00:00", "01:00", "02:00", "03:00", "04:00", "05:00", "06:00"]
    series_data = [
        ("Route-A (API)", [17.2, 18.0, 18.9, 19.5, 18.1, 18.7, 18.4], (37, 99, 235)),
        ("Route-B (Subagent)", [20.4, 21.8, 23.0, 24.5, 22.0, 21.6, 21.4], (16, 185, 129)),
        ("Route-C (Batch)", [25.0, 27.4, 31.2, 48.6, 33.8, 28.5, 26.9], (220, 38, 38)),
    ]

    xs = [x0 + int(i * (x1 - x0) / (len(times) - 1)) for i in range(len(times))]
    for idx, t_lbl in enumerate(times):
        draw.text((xs[idx] - 25, y0 + 18), t_lbl, fill=(15, 23, 42), font=f_mono)

    for s_name, vals, color in series_data:
        pts = [(xs[i], int(y0 - (vals[i] / 55.0) * (y0 - y1))) for i in range(len(vals))]
        for i in range(len(pts) - 1):
            draw.line([pts[i], pts[i + 1]], fill=color, width=4)
        for px, py in pts:
            draw.ellipse([px - 6, py - 6, px + 6, py + 6], fill=color, outline=(255, 255, 255), width=2)

    # Spike callout at 03:00 (index 3)
    sx_peak = xs[3]
    sy_peak = int(y0 - (48.6 / 55.0) * (y0 - y1))
    draw.rectangle([sx_peak + 45, sy_peak - 10, sx_peak + 440, sy_peak + 72], fill=(254, 242, 242), outline=(220, 38, 38), width=2)
    draw.line([(sx_peak + 8, sy_peak), (sx_peak + 45, sy_peak + 18)], fill=(220, 38, 38), width=2)
    draw.text((sx_peak + 60, sy_peak + 4), "EVENT: ANOMALY-0300", fill=(185, 28, 28), font=f_small)
    draw.text((sx_peak + 60, sy_peak + 32), "Route-C spiked to 48.6 ms (Swap Compaction)", fill=(127, 29, 29), font=f_small)

    # Legend
    draw.rectangle([160, 224, 820, 262], fill=(241, 245, 249), outline=(203, 213, 225))
    for idx, (s_name, _, color) in enumerate(series_data):
        lx = 178 + idx * 215
        draw.line([(lx, 243), (lx + 24, 243)], fill=color, width=4)
        draw.text((lx + 32, 233), s_name, fill=(15, 23, 42), font=f_small)

    draw.text((50, 920), "SPARK-SUITE4 TELEMETRY DASHBOARD — DETERMINISTIC SYNTHETIC SERIES", fill=(100, 116, 139), font=f_small)

    out_path = out_dir / "chart_04_timeseries_latency_callouts.png"
    img.save(out_path, format="PNG")
    return {
        "file": "chart_04_timeseries_latency_callouts.png",
        "dimensions": [w, h],
        "ground_truth": {
            "peak_series": "Route-C (Batch)",
            "peak_time_utc": "03:00",
            "peak_value_ms": "48.6",
            "anomaly_code": "ANOMALY-0300",
            "sla_cap_ms": "35.0",
            "route_a_mean_ms": "18.4",
            "route_b_mean_ms": "22.1",
        },
    }


# ---------------------------------------------------------------------------
# 3. Multi-Page Office PDFs + 150 DPI Rendered PNGs
# ---------------------------------------------------------------------------

def _save_pdf_and_render_pages(
    pdf_path: Path,
    pages_dir: Path,
    title: str,
    pages_spec: list[tuple[str, list[str], bool]],
    dpi: int = 150,
) -> dict[str, Any]:
    """Create a deterministic multi-page PDF and render each page to PNG at 150 DPI."""
    doc = pymupdf.open()
    zoom = dpi / 72.0
    mat = pymupdf.Matrix(zoom, zoom)

    for page_idx, (header, lines, use_cjk) in enumerate(pages_spec, start=1):
        page = doc.new_page(width=792, height=612)
        fontname = "china-s" if use_cjk else "helv"
        hdr_size = 13.5 if use_cjk else 18
        body_size = 9.0 if use_cjk else 11.5
        page.insert_text((44, 62), header, fontsize=hdr_size, fontname=fontname, color=(0.06, 0.09, 0.16))
        page.draw_line((44, 76), (748, 76), color=(0.15, 0.35, 0.72), width=1.5)
        y = 114
        for ln in lines:
            ln_font = "china-s" if use_cjk else "cour"
            page.insert_text((44, y), ln, fontsize=body_size, fontname=ln_font, color=(0.1, 0.12, 0.16))
            y += 28
        page.insert_text((44, 578), f"{pdf_path.name} — Page {page_idx} / {len(pages_spec)}", fontsize=9, fontname="helv", color=(0.45, 0.5, 0.58))

    doc.set_metadata(
        {
            "title": title,
            "author": "spark-llm-bench",
            "subject": "Suite 4 Multimodal Office Benchmark",
            "producer": "spark-llm-bench",
            "creator": "generate_suite4_assets.py",
            "creationDate": "D:20261208000000Z",
            "modDate": "D:20261208000000Z",
        }
    )
    doc.save(str(pdf_path), garbage=4, deflate=True, clean=True, no_new_id=True)

    rendered_pages: list[str] = []
    # Re-open saved PDF to render exact page PNGs
    doc_r = pymupdf.open(str(pdf_path))
    try:
        for idx, page in enumerate(doc_r, start=1):
            pix = page.get_pixmap(matrix=mat, alpha=False)
            png_name = f"{pdf_path.stem}_p{idx}.png"
            pix.save(str(pages_dir / png_name))
            rendered_pages.append(f"pages/{png_name}")
    finally:
        doc_r.close()
        doc.close()

    return {
        "file": pdf_path.name,
        "pages": len(pages_spec),
        "dpi": dpi,
        "rendered_pages": rendered_pages,
    }


def generate_suite4_pdfs(out_dir: Path) -> dict[str, Any]:
    pages_dir = out_dir / "pages"
    pages_dir.mkdir(parents=True, exist_ok=True)

    # 1. contract_schedule_4p.pdf
    contract_pages = [
        (
            "MASTER SERVICES AGREEMENT — SCHEDULE A (Page 1 / 4)",
            [
                "Contract ID: MSA-2026-4410-ENT | Effective Date: 2026-01-15",
                "Vendor: Apex Cloud Infrastructure LLC | Client: Horizon Retail Group",
                "Clause 2.1 Initial Term: 24 months ending 2028-01-14 (auto-renews 12 months).",
                "Clause 3.4 Liability Cap: Aggregate cap equals $750,000 (USD) unless amended.",
                "Clause 4.1 Notice Period for Termination for Convenience: 60 calendar days.",
                "Clause 5.2 Data Residency: Primary region US-WEST-2; disaster recovery US-EAST-1.",
            ],
            False,
        ),
        (
            "SERVICE LEVEL AGREEMENT & CREDIT TIERS (Page 2 / 4)",
            [
                "Clause 6.1 Monthly Uptime Commitment: 99.95% across production API endpoints.",
                "Tier 1 Credit: Uptime 99.00% to <99.95% -> 10% monthly fee service credit.",
                "Tier 2 Credit: Uptime 98.00% to <99.00% -> 25% monthly fee service credit.",
                "Tier 3 Credit: Uptime <98.00% -> 40% monthly fee service credit.",
                "Clause 6.4 Claim Deadline: Customer must submit credit ticket within 15 business days.",
                "Monthly Baseline Retainer Fee: $42,000.00 USD per billing cycle.",
            ],
            False,
        ),
        (
            "VENDOR SECURITY & SUBPROCESSOR SCHEDULE (Page 3 / 4)",
            [
                "Clause 8.2 Encryption Standard: AES-256-GCM at rest; TLS 1.3 in transit.",
                "Clause 8.5 Incident Notification Window: Within 24 hours of confirmed breach.",
                "Approved Subprocessor #1: CoreVault KMS (Role: Key Management, Region: US).",
                "Approved Subprocessor #2: EdgePulse Telemetry (Role: Log Aggregation, Region: EU).",
                "Audit Right: Client may conduct 1 annual SOC2 Type II inspection with 30 days notice.",
                "Escrow Agent: IronClad Software Escrow | Account: ESC-90218-APEX.",
            ],
            False,
        ),
        (
            "EXECUTED AMENDMENT NO. 2 — OVERRIDE SCHEDULE (Page 4 / 4)",
            [
                "Amendment ID: AMD-2026-02 | Executed Date: 2026-09-01 (Supersedes conflicting clauses)",
                "Amendment Item A: Clause 3.4 Liability Cap is INCREASED from $750,000 to $1,500,000.",
                "Amendment Item B: Clause 4.1 Convenience Termination Notice reduced from 60 to 45 days.",
                "Amendment Item C: Monthly Baseline Retainer Fee adjusted to $46,000.00 starting 2026-10-01.",
                "Amendment Item D: Incident Notification Window remains 24 hours (unchanged).",
                "Signoff Authorization Code: MSA-SIG-2026-994B.",
            ],
            False,
        ),
    ]
    c_meta = _save_pdf_and_render_pages(
        out_dir / "contract_schedule_4p.pdf",
        pages_dir,
        "Contract Schedule 4P",
        contract_pages,
    )
    c_meta["ground_truth"] = {
        "contract_id": "MSA-2026-4410-ENT",
        "amended_liability_cap": "$1,500,000",
        "original_liability_cap": "$750,000",
        "amended_notice_days": "45",
        "tier2_credit_pct": "25%",
        "amended_monthly_fee": "$46,000.00",
        "tier2_credit_amount_on_amended_fee": "$11,500.00",
        "signoff_code": "MSA-SIG-2026-994B",
    }

    # 2. quarterly_pnl_6p.pdf
    pnl_pages = [
        (
            "FY2026 QUARTERLY P&L — Q1 REGIONAL LEDGER (Page 1 / 6)",
            [
                "Reporting Entity: Helios Digital Systems | Currency: USD Thousands ($K)",
                "Region | Revenue ($K) | COGS ($K) | Gross Profit ($K) | OPEX ($K) | Net Op Inc ($K)",
                "-------+--------------+-----------+-------------------+-----------+----------------",
                "APAC   | 4,200        | 1,680     | 2,520             | 1,410     | 1,110",
                "EMEA   | 3,150        | 1,320     | 1,830             | 1,120     | 710",
                "AMER   | 5,800        | 2,210     | 3,590             | 2,050     | 1,540",
                "Q1 Total Revenue: $13,150K | Q1 Net Operating Income: $3,360K",
            ],
            False,
        ),
        (
            "FY2026 QUARTERLY P&L — Q2 REGIONAL LEDGER (Page 2 / 6)",
            [
                "Region | Revenue ($K) | COGS ($K) | Gross Profit ($K) | OPEX ($K) | Net Op Inc ($K)",
                "-------+--------------+-----------+-------------------+-----------+----------------",
                "APAC   | 4,650        | 1,810     | 2,840             | 1,480     | 1,360",
                "EMEA   | 3,400        | 1,390     | 2,010             | 1,150     | 860",
                "AMER   | 6,100        | 2,340     | 3,760             | 2,110     | 1,650",
                "Q2 Total Revenue: $14,150K | Q2 Net Operating Income: $3,870K",
            ],
            False,
        ),
        (
            "FY2026 QUARTERLY P&L — Q3 REGIONAL LEDGER (Page 3 / 6)",
            [
                "Region | Revenue ($K) | COGS ($K) | Gross Profit ($K) | OPEX ($K) | Net Op Inc ($K)",
                "-------+--------------+-----------+-------------------+-----------+----------------",
                "APAC   | 5,120        | 1,950     | 3,170             | 1,540     | 1,630",
                "EMEA   | 3,620        | 1,460     | 2,160             | 1,210     | 950",
                "AMER   | 6,450        | 2,480     | 3,970             | 2,190     | 1,780",
                "Q3 Total Revenue: $15,190K | Q3 Net Operating Income: $4,360K",
            ],
            False,
        ),
        (
            "FY2026 QUARTERLY P&L — Q4 REGIONAL LEDGER (Page 4 / 6)",
            [
                "Region | Revenue ($K) | COGS ($K) | Gross Profit ($K) | OPEX ($K) | Net Op Inc ($K)",
                "-------+--------------+-----------+-------------------+-----------+----------------",
                "APAC   | 5,780        | 2,140     | 3,640             | 1,620     | 2,020",
                "EMEA   | 3,980        | 1,590     | 2,390             | 1,280     | 1,110",
                "AMER   | 7,100        | 2,670     | 4,430             | 2,310     | 2,120",
                "Q4 Total Revenue: $16,860K | Q4 Net Operating Income: $5,250K",
            ],
            False,
        ),
        (
            "ACCOUNTING FOOTNOTES & RESTATEMENTS (Page 5 / 6)",
            [
                "Footnote FN-1: Q2 EMEA Revenue excludes a deferred $240K milestone recognized in Q3.",
                "Footnote FN-2: APAC Q4 OPEX includes a one-time $180K datacenter migration charge.",
                "Footnote FN-3: Non-GAAP Adjusted EBITDA adds back $1,420K annual D&A across FY2026.",
                "Footnote FN-4: Effective Corporate Tax Rate for FY2026 = 21.5% on Pre-Tax Income.",
                "Audit Control Reference: PNL-CTRL-7741.",
            ],
            False,
        ),
        (
            "FY2026 CONSOLIDATED RECONCILIATION SUMMARY (Page 6 / 6)",
            [
                "Full-Year Revenue (Q1+Q2+Q3+Q4): 13,150 + 14,150 + 15,190 + 16,860 = $59,350K",
                "Full-Year GAAP Net Operating Income: 3,360 + 3,870 + 4,360 + 5,250 = $16,840K",
                "Add Back Annual D&A (Footnote FN-3): +$1,420K",
                "Add Back One-Time APAC Migration Charge (FN-2): +$180K",
                "Full-Year Non-GAAP Adjusted EBITDA: $18,440K (31.07% margin)",
                "CFO Signoff Token: HELIOS-FY26-FINAL.",
            ],
            False,
        ),
    ]
    p_meta = _save_pdf_and_render_pages(
        out_dir / "quarterly_pnl_6p.pdf",
        pages_dir,
        "Quarterly P&L 6P",
        pnl_pages,
    )
    p_meta["ground_truth"] = {
        "q3_apac_revenue_k": "5,120",
        "q4_total_revenue_k": "16,860",
        "fy_total_revenue_k": "59,350",
        "fy_gaap_noi_k": "16,840",
        "fy_adjusted_ebitda_k": "18,440",
        "one_time_migration_charge_k": "180",
        "cfo_signoff_token": "HELIOS-FY26-FINAL",
    }

    # 3. bilingual_spec_3p.pdf
    spec_pages = [
        (
            "BILINGUAL HARDWARE SPEC / 双语硬件规格书 (Page 1 / 3)",
            [
                "Product Model / 产品型号: EdgeNode-X400-Pro (Rev 3.2)",
                "Chassis Dimensions / 机箱尺寸: 440mm (W) x 620mm (D) x 88mm (H) [2U]",
                "Operating Temp / 工作温度: 5°C to 40°C (±1.5°C sensor tolerance / 传感器公差)",
                "Acoustic Noise Limit / 声学噪音上限: <= 54.0 dBA @ 1.0m distance (25°C ambient)",
                "Supply Voltage / 供电电压: 200-240 VAC, 50/60 Hz, Dual 1600W Titanium PSU",
                "Document Control ID / 文档受控编号: SPEC-X400-2026-ZHEN",
            ],
            True,
        ),
        (
            "THERMAL & MECHANICAL TOLERANCES / 热学与机械公差矩阵 (Page 2 / 3)",
            [
                "CPU/GPU Coldplate Flatness / 冷板平面度: <= 0.025 mm across 100mm span",
                "Thermal Resistance Rth / 热阻上限: <= 0.068 °C/W @ 4.5 LPM coolant flow",
                "PCIe Gen5 Retimer Jitter / 信号抖动容限: <= 150 fs RMS (12kHz-20MHz)",
                "Rack Mounting Bolt Torque / 机架螺栓扭矩: 4.5 N·m ± 0.3 N·m (M6 steel)",
                "Max Continuous Power / 最大持续功耗: 2,450 W (Peak Surge 2,800 W <= 10s)",
                "Vibration Standard / 抗振标准: MIL-STD-810H Method 514.8 (Random 1.04 Grms)",
            ],
            True,
        ),
        (
            "COMPLIANCE & CERTIFICATION CODES / 合规与认证编码 (Page 3 / 3)",
            [
                "China CCC Certificate / 中国强制性认证: 2026010911654321",
                "FCC ID / 美国联邦通信委员会认证: 2A9XY-X400PRO",
                "CE Declaration / 欧盟符合性声明: CE-RED-2026-8812 (EN 55032 Class A)",
                "RoHS & REACH Status / 环保合规: RoHS 3 (2015/863) & REACH 241 SVHC Compliant",
                "Quality Release Seal / 质量放行印章: QA-REL-X400-7788",
            ],
            True,
        ),
    ]
    b_meta = _save_pdf_and_render_pages(
        out_dir / "bilingual_spec_3p.pdf",
        pages_dir,
        "Bilingual Spec 3P",
        spec_pages,
    )
    b_meta["ground_truth"] = {
        "model": "EdgeNode-X400-Pro",
        "coldplate_flatness": "0.025 mm",
        "thermal_resistance": "0.068 °C/W",
        "bolt_torque": "4.5 N·m ± 0.3 N·m",
        "ccc_certificate": "2026010911654321",
        "fcc_id": "2A9XY-X400PRO",
        "ce_code": "CE-RED-2026-8812",
        "release_seal": "QA-REL-X400-7788",
    }

    return {
        "contract_schedule_4p": c_meta,
        "quarterly_pnl_6p": p_meta,
        "bilingual_spec_3p": b_meta,
    }


def main() -> None:
    SUITE4_DIR.mkdir(parents=True, exist_ok=True)
    pages_dir = SUITE4_DIR / "pages"
    pages_dir.mkdir(parents=True, exist_ok=True)

    invoices_meta = [_render_invoice_png(spec, SUITE4_DIR) for spec in INVOICE_SPECS]
    charts_meta = [
        _generate_chart_01_dual_axis(SUITE4_DIR),
        _generate_chart_02_grouped_bars(SUITE4_DIR),
        _generate_chart_03_stacked_memory(SUITE4_DIR),
        _generate_chart_04_timeseries(SUITE4_DIR),
    ]
    pdfs_meta = generate_suite4_pdfs(SUITE4_DIR)

    sha256_map: dict[str, str] = {}
    for item in invoices_meta + charts_meta:
        fname = item["file"]
        sha256_map[fname] = _sha256(SUITE4_DIR / fname)
    for pdf_entry in pdfs_meta.values():
        fname = pdf_entry["file"]
        sha256_map[fname] = _sha256(SUITE4_DIR / fname)
        for rel_page in pdf_entry["rendered_pages"]:
            sha256_map[rel_page] = _sha256(SUITE4_DIR / rel_page)

    manifest = {
        "invoices": invoices_meta,
        "charts": charts_meta,
        "pdfs": pdfs_meta,
        "sha256": sha256_map,
    }
    (SUITE4_DIR / "manifest.json").write_text(json.dumps(manifest, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    print(f"Generated Suite 4 assets in {SUITE4_DIR} ({len(sha256_map)} hashed files)")


if __name__ == "__main__":
    main()

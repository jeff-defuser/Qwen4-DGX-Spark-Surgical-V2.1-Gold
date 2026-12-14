# Surgical 26-Tensor Uncensored BF16 Attention Splice (`splice/`)

<p><strong>English</strong> | <a href="README.zh-CN.md">简体中文</a> | <a href="README.zh-TW.md">繁體中文</a> | <a href="../README.md">← Back to Main README</a> | <a href="../docs/roadmap-v1-to-v231.md">Full V1→V2.31 Roadmap</a></p>

An optional, zero-copy weight overlay for [`Qwen/Qwen4-35B-A3B-FP8`](https://huggingface.co/Qwen/Qwen4-35B-A3B-FP8) built on [`yanauto/Qwen4-35B-A3B-Heretic`](https://huggingface.co/yanauto/Qwen4-35B-A3B-Heretic) (Apache-2.0) — designed so you can toggle between 100% stock weights (`UNCENSORED=0`) and the spliced overlay (`UNCENSORED=1`) with a single environment variable, **without duplicating 35 GB of model files or introducing a single bit of FP8 re-quantization noise**.

---

## Why This Surgical Overlay Exists (In Plain English)

Normally, if you want to apply a weight edit (like abliteration or fine-tuning) to a `35 GB` compressed `FP8` model, people do it the heavy, lossy way:
1. Decompress the entire `35 GB` model back into `70 GB` of `BF16` weights.
2. Apply the math edit across hundreds of matrices.
3. Re-compress everything back to `FP8` (which adds fresh rounding blur) and save a **second full `35 GB` copy** on your SSD.

When we inspected `Qwen/Qwen4-35B-A3B-FP8` shard by shard from first principles, we noticed a crucial architectural split across its 33 `.safetensors` files:

- **Shards `00001..00030` (`FP8` Experts):** The 256 routed Mixture-of-Experts (`MoE`) specialists (`mlp.experts.down_proj`) are compressed into `FP8` (`float8_e4m3fn` + scale tensors). Touching these would risk rounding loss and eat ~27 GB of disk space.
- **Shards `00031..00033` (Clean `BF16` Attention):** All 41 attention output projection matrices (`linear_attn.out_proj.weight` and `self_attn.o_proj.weight`, each `shape=[2048, 4096]`) are **not compressed at all**—they sit inside the final 3 shards in full, pristine **`BF16`** precision!

That meant we didn't need to re-quantize or duplicate the whole model. Instead, we combined **filesystem hardlinks (`Hardlinks`)** with a **26-tensor surgical splice**:

> **What is a filesystem hardlink (`Hardlink`)?**  
> A hardlink is simply two directory entries pointing to the exact same read-only file data already on your disk — it uses **0 extra bytes** of storage and carries **0 risk** of modifying or corrupting your original stock weights.

---

## How `build_uncensored_shards.py` Works ( vs. Upstream `apply_edit_basis.py`)

### Upstream Provenance (Apache-2.0)
- **Source Repository:** [`yanauto/Qwen4-35B-A3B-Heretic`](https://huggingface.co/yanauto/Qwen4-35B-A3B-Heretic) (Apache-2.0, `reproduce/` & `yanauto/qwen4-heretic`)
- **Included Artifacts:**
  - `edit_basis.safetensors` (`655 KB`): Rank-3 bilingual (English + Chinese) refusal subspace spanning layers `8..33` (`alpha_attn=1.6`, `alpha_shared=0.0`, `norm_mode="col"`, `layer_taper=0.18`).
  - `apply_edit_basis.py` (`7.5 KB`): Upstream reference `BF16` reconstruction script, kept intact for provenance and contract verification.

### What Our Surgical Builder (`build_uncensored_shards.py`) Does Differently
Instead of rewriting a full `BF16` checkpoint like stock `apply_edit_basis.py`, `build_uncensored_shards.py` enforces strict surgical boundaries:

1. **Edits strictly 26 `BF16` tensors:** Filters exclusively to 2D `BF16` `*.linear_attn.out_proj.weight` and `*.self_attn.o_proj.weight` tensors inside layers `8..33` across shards `model-00031-of-00033.safetensors` .. `model-00033-of-00033.safetensors` (`~8.14 GB` total written to disk instead of `~35 GB`).
2. **Leaves 100% of other weights untouched:** **Never touches** `FP8` tensors, `FP8` scale factors, routed or shared MoE experts, `visual.*` multimodal vision weights, token embeddings, layer norms, `lm_head`, or `mtp.*` heads.
3. **Bit-exact header & tensor verification:** Preserves the exact `safetensors` JSON header (`__metadata__`, dtypes, shapes, `data_offsets`) and verifies bit-for-bit identity on every untouched tensor. If any target tensor is not 2D `BF16` attention, the script immediately aborts (permanently locked in regression test `B13`).

### Conservative Rank-1 Fallback (`fallback_biproject_ablation.py`)
Before auditing quality, we also wrote `fallback_biproject_ablation.py` as an insurance policy. It implements a milder, conservative **Rank-1 norm-preserving biprojected ablation** (`alpha=1.0`, orthogonalizing against optional benign capability directions) targeting only those exact same `BF16` attention projections in shards `00031..00033`, ready in case the primary Rank-3 (`alpha_attn=1.6`) splice degraded reasoning or formatting quality.

---

## Quality-First Verification (`U0` Stock vs. `U1` Splice)

In keeping with our project's core rule (**Quality comes first**), we never ship a weight modification without putting it under our audit ruler.

During our Round 2 (`R2`) quality audit on DGX Spark, we tested the stock checkpoint (`U0`, `UNCENSORED=0`) head-to-head against the 26-tensor Rank-3 spliced overlay (`U1`, `UNCENSORED=1`) across bilingual daily reasoning, factual tracking, and strict formatting tasks:
- **Everyday Accuracy & Instruction Following:** Zero measurable quality loss between `U0` and `U1` (paired McNemar statistical test: **`p = 1.0`**).
- Because the primary Rank-3 (`alpha_attn=1.6`) splice passed with zero everyday degradation, the Rank-1 fallback script was never needed in production—though it remains included for anyone experimenting with custom subspaces.

---

## Disk Layout on DGX Spark

Your original Hugging Face download stays 100% untouched and mounted read-only (`:ro`) inside Docker:

```text
${MODELS_DIR:-$HOME/models}/
├── Qwen4-35B-A3B-FP8/                      # Original stock weights (35 GB, untouched, mounted :ro)
└── Qwen4-35B-A3B-FP8-uncensored/           # Surgical overlay (~8.14 GB actual disk usage)
    ├── model-00001..00030-of-00033.safetensors   # Hardlinks to stock files (0 extra bytes!)
    ├── config.json, tokenizer*, tokenizer-compat # Hardlinks to stock files (0 extra bytes!)
    └── model-00031..00033-of-00033.safetensors   # Standalone copies with 26 spliced BF16 tensors (~8.14 GB)
```

> **Same-filesystem note:** Because `Hardlinks` share underlying disk inodes, keep `Qwen4-35B-A3B-FP8` and `Qwen4-35B-A3B-FP8-uncensored` on the **same filesystem/partition** (e.g., both inside `${HOME}/models`).

---

## How to Build, Run & Verify

### 1. Build the Surgical Overlay
Run `build_uncensored_shards.py` once on the host (check `--help` if your models live in a custom path):

```bash
export MODELS_DIR="${HOME}/models"

# Inspect CLI options (defaults to ${MODELS_DIR}/Qwen4-35B-A3B-FP8 -> ${MODELS_DIR}/Qwen4-35B-A3B-FP8-uncensored)
uv run python splice/build_uncensored_shards.py --help

# Build the hardlinked overlay + 26-tensor BF16 splice (~8.14 GB written, bit-exact verified)
MODELS_DIR="${MODELS_DIR}" uv run python splice/build_uncensored_shards.py
```

### 2. Launch with `UNCENSORED=1` (or Switch Back Anytime)
No Docker rebuild is required—`scripts/launch.sh` selects which read-only directory to mount at startup:

```bash
# Launch Surgical V2.31 Golden with the 26-tensor uncensored overlay
UNCENSORED=1 MODELS_DIR="${HOME}/models" ./scripts/launch.sh

# Switch back to 100% stock Qwen4 weights anytime (default: UNCENSORED=0)
MODELS_DIR="${HOME}/models" ./scripts/launch.sh
```

### 3. Run the Automated Splice & `B13` Safety Tests
```bash
uv run --with pytest --with hypothesis pytest tests/test_splice.py tests/test_historical_bugs.py -v
```

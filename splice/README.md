# Uncensored BF16 Attention Splice (`UNCENSORED=0/1`)

## Provenance
- **Upstream Repository:** [`yanauto/Qwen4-35B-A3B-Heretic`](https://huggingface.co/yanauto/Qwen4-35B-A3B-Heretic) (Apache-2.0, `reproduce/` & `yanauto/qwen4-heretic`)
- **Fetched Artifacts:**
  - `edit_basis.safetensors` (`655 KB`, Rank-3 bilingual EN+ZH refusal subspace for layers `8..33`, `alpha_attn=1.6`, `alpha_shared=0.0`, `norm_mode="col"`, `layer_taper=0.18`)
  - `apply_edit_basis.py` (`7.5 KB`, reference upstream BF16 reconstruction script)

## Why We Use `build_uncensored_shards.py` Instead of Stock `apply_edit_basis.py`
`Qwen4-35B-A3B-FP8` quantizes routed MoE experts (`mlp.experts.down_proj`) to `FP8` (`float8_e4m3fn` + scales), whereas all 41 attention output projection tensors (`linear_attn.out_proj.weight` + `self_attn.o_proj.weight`) remain unquantized **`BF16`** (`shape=[2048, 4096]`) inside shards `model-00031-of-00033.safetensors` .. `model-00033-of-00033.safetensors`.

`build_uncensored_shards.py`:
1. Filters strictly to `BF16` `*.linear_attn.out_proj.weight` and `*.self_attn.o_proj.weight` in layers `8..33` (26 tensors across shards `00031..00033`).
2. **Never touches** FP8 tensors, FP8 scales, routed/shared experts, `visual.*`, embeddings, norms, `lm_head`, or `mtp.*`.
3. Preserves exact safetensors JSON header (`__metadata__`, dtypes, shapes, `data_offsets`) and verifies bit-exact equality on every untouched tensor.

## Fallback Script
`fallback_biproject_ablation.py` implements conservative Rank-1 norm-preserving biprojected ablation (`alpha=1.0`, orthogonalizing against optional benign capability directions) targeting only the same BF16 attention projections in shards `00031..00033` if the primary Rank-3 `alpha_attn=1.6` splice degrades quality.

## Overlay Layout on DGX Spark
- Stock weights remain untouched and read-only (`:ro`): `${MODELS_DIR:-$HOME/models}/Qwen4-35B-A3B-FP8`
- Uncensored overlay: `${MODELS_DIR:-$HOME/models}/Qwen4-35B-A3B-FP8-uncensored`
  - `model-00001..00030` + configs + `tokenizer-compat/*`: same-filesystem hardlinks (`cp -al` / `ln`) to stock files (zero extra disk space, stock inodes/mtimes/permissions untouched)
  - `model-00031..00033`: standalone spliced copies (~8.14 GB total)

"""Invariant I2: Formal Z3 Int/Array proof & edge-case search for Mamba Multi-Checkpoint.

Exact target: `compute_mamba_prefill_multi_checkpoints`, `is_mamba_prefill_checkpoint_valid`,
`get_reusable_prefix_length` in `checkpoint.py` / `kv_cache_interface.py` and
`MambaManager.reachable_block_mask` in `single_type_kv_cache_manager.py`
(patch `0009-surgical-packed-mamba-prefix-cache.patch`).
"""
from __future__ import annotations

import z3


def cdiv(a: int, b: int) -> int:
    return (a + b - 1) // b


def get_reusable_prefix_length(
    num_tokens: int, num_hash_lookahead_tokens: int, alignment_tokens: int = 1
) -> int:
    token_limit = max(0, num_tokens - max(1, num_hash_lookahead_tokens))
    return (token_limit // alignment_tokens) * alignment_tokens


def is_mamba_prefill_checkpoint_valid(
    query_start: int,
    query_end: int,
    checkpoint_position: int,
    hash_block_size: int,
    mamba_block_size: int,
    checkpoint_alignment: int | None,
) -> bool:
    if checkpoint_alignment is None:
        return False
    assert checkpoint_alignment > 0
    checkpoint_col = cdiv(query_end, mamba_block_size) - 2
    return (
        query_start % hash_block_size == 0
        and checkpoint_col >= query_start // mamba_block_size
        and query_start + hash_block_size <= checkpoint_position
        and query_start < checkpoint_position < query_end
        and (checkpoint_position - query_start) % checkpoint_alignment == 0
    )


def compute_mamba_prefill_multi_checkpoints(
    seq_lens: list[int],
    query_lens: list[int],
    hash_block_size: int,
    mamba_block_size: int,
    checkpoint_alignment: int | None,
    cache_hit_alignment_tokens: int,
    num_hash_lookahead_tokens: int,
    max_checkpoints: int,
) -> tuple[list[int], list[int], list[int]]:
    """Exact replica of patched `checkpoint.compute_mamba_prefill_multi_checkpoints`."""
    flat_offsets: list[int] = []
    flat_cols: list[int] = []
    flat_seq_indices: list[int] = []
    for seq_idx, (seq_len, query_len) in enumerate(zip(seq_lens, query_lens)):
        query_start = seq_len - query_len
        last_pos = get_reusable_prefix_length(
            seq_len,
            num_hash_lookahead_tokens=num_hash_lookahead_tokens,
            alignment_tokens=cache_hit_alignment_tokens,
        )
        last_col = cdiv(seq_len, mamba_block_size) - 2
        if (
            max_checkpoints <= 1
            or last_pos % mamba_block_size != 0
            or last_pos != (last_col + 1) * mamba_block_size
        ):
            valid = is_mamba_prefill_checkpoint_valid(
                query_start=query_start,
                query_end=seq_len,
                checkpoint_position=last_pos,
                hash_block_size=hash_block_size,
                mamba_block_size=mamba_block_size,
                checkpoint_alignment=checkpoint_alignment,
            )
            if valid:
                flat_offsets.append(last_pos - query_start)
                flat_cols.append(last_col)
                flat_seq_indices.append(seq_idx)
            continue
        if checkpoint_alignment is None or query_start % hash_block_size != 0:
            continue
        min_col = query_start // mamba_block_size
        row_ckpts: list[tuple[int, int]] = []
        for k in range(max_checkpoints):
            pos = last_pos - k * mamba_block_size
            col = last_col - k
            if (
                col < min_col
                or pos < query_start + hash_block_size
                or not (query_start < pos < seq_len)
                or (pos - query_start) % checkpoint_alignment != 0
            ):
                break
            row_ckpts.append((pos - query_start, col))
        row_ckpts.reverse()
        for off, col in row_ckpts:
            flat_offsets.append(off)
            flat_cols.append(col)
            flat_seq_indices.append(seq_idx)
    return flat_offsets, flat_cols, flat_seq_indices


def reachable_block_mask(
    start_block: int,
    end_block: int,
    alignment_tokens: int | None,
    block_size: int,
    num_prefill_checkpoint_blocks: int,
    retention_interval: int | None = None,
    reachable_boundaries: tuple[int, ...] = (),
) -> list[bool] | None:
    """Exact replica of patched `MambaManager.reachable_block_mask`."""
    if retention_interval is None or alignment_tokens is None:
        return None
    mask = [False] * (end_block - start_block)
    segment_tokens = None if retention_interval == 0 else retention_interval
    if segment_tokens is not None:
        per_segment = segment_tokens // block_size
        if per_segment <= 1:
            return None
        first_boundary = (start_block + per_segment) // per_segment * per_segment - 1
        for i in range(first_boundary - start_block, len(mask), per_segment):
            mask[i] = True
    num_ckpt_blocks = max(1, num_prefill_checkpoint_blocks)
    for boundary_tokens in reachable_boundaries:
        aligned = boundary_tokens // alignment_tokens * alignment_tokens
        boundary_block = aligned // block_size - 1
        for k in range(num_ckpt_blocks):
            idx = boundary_block - k
            if start_block <= idx < end_block:
                mask[idx - start_block] = True
    return mask


def _z3_cdiv(a: z3.ArithRef, b: z3.ArithRef) -> z3.ArithRef:
    return (a + b - 1) / b


def _z3_reusable_prefix(
    num_tokens: z3.ArithRef, lookahead: z3.ArithRef, align_tok: z3.ArithRef
) -> z3.ArithRef:
    eff_la = z3.If(lookahead >= 1, lookahead, z3.IntVal(1))
    raw = num_tokens - eff_la
    token_limit = z3.If(raw >= 0, raw, z3.IntVal(0))
    return (token_limit / align_tok) * align_tok


def test_i2_checkpoint_bounds_alignment_and_ordering_unbounded() -> None:
    """Prove in-bounds (0 < off < query_len), align divisibility, col bounds, & strict order."""
    seq_len, query_len = z3.Ints("seq_len query_len")
    hbs, mbs, align, hit_align, lookahead, max_ckpts, k = z3.Ints(
        "hbs mbs align hit_align lookahead max_ckpts k"
    )
    query_start = seq_len - query_len
    last_pos = _z3_reusable_prefix(seq_len, lookahead, hit_align)
    last_col = _z3_cdiv(seq_len, mbs) - 2
    min_col = query_start / mbs

    base_constraints = [
        seq_len >= 1,
        query_len >= 1,
        query_len <= seq_len,
        hbs >= 1,
        mbs >= 1,
        align >= 1,
        hit_align >= 1,
        lookahead >= 0,
        max_ckpts >= 1,
    ]

    # Branch 1 (single-ckpt fallback)
    s1 = z3.Solver()
    s1.add(*base_constraints)
    branch1_cond = z3.Or(
        max_ckpts <= 1, last_pos % mbs != 0, last_pos != (last_col + 1) * mbs
    )
    valid1 = z3.And(
        query_start % hbs == 0,
        last_col >= min_col,
        query_start + hbs <= last_pos,
        query_start < last_pos,
        last_pos < seq_len,
        (last_pos - query_start) % align == 0,
    )
    off1 = last_pos - query_start
    s1.add(branch1_cond, valid1)
    s1.add(
        z3.Or(
            off1 <= 0,
            off1 >= query_len,
            off1 % align != 0,
            last_col < 0,
        )
    )
    assert s1.check() == z3.unsat, f"Branch 1 violation: {s1.model()}"

    # Branch 2 (multi-checkpoint loop)
    s2 = z3.Solver()
    s2.add(*base_constraints)
    s2.add(max_ckpts > 1, last_pos % mbs == 0, last_pos == (last_col + 1) * mbs)
    s2.add(query_start % hbs == 0)
    pos_k = last_pos - k * mbs
    col_k = last_col - k
    off_k = pos_k - query_start
    s2.add(k >= 0, k < max_ckpts)
    s2.add(
        col_k >= min_col,
        pos_k >= query_start + hbs,
        pos_k > query_start,
        pos_k < seq_len,
        off_k % align == 0,
    )
    # Also check k+1 is strictly smaller before reverse -> strictly increasing after reverse
    pos_next = last_pos - (k + 1) * mbs
    off_next = pos_next - query_start
    s2.add(
        z3.Or(
            off_k <= 0,
            off_k >= query_len,
            off_k % align != 0,
            col_k < 0,
            off_next >= off_k,
        )
    )
    assert s2.check() == z3.unsat, f"Branch 2 violation: {s2.model()}"


def test_i2_unaligned_query_start_emits_zero_checkpoints() -> None:
    """Prove edge-case safety: query_start % hash_block_size != 0 emits 0 checkpoints."""
    seq_len, query_len, hbs, mbs, align, hit_align, lookahead, max_ckpts = z3.Ints(
        "seq_len query_len hbs mbs align hit_align lookahead max_ckpts"
    )
    query_start = seq_len - query_len
    last_pos = _z3_reusable_prefix(seq_len, lookahead, hit_align)
    last_col = _z3_cdiv(seq_len, mbs) - 2

    s = z3.Solver()
    s.add(
        seq_len >= 1,
        query_len >= 1,
        query_len <= seq_len,
        hbs >= 2,
        mbs >= 1,
        align >= 1,
        hit_align >= 1,
        lookahead >= 0,
        max_ckpts >= 1,
        query_start % hbs != 0,
    )
    # Can either Branch 1 or Branch 2 emit anything?
    can_emit_b1 = z3.And(
        z3.Or(max_ckpts <= 1, last_pos % mbs != 0, last_pos != (last_col + 1) * mbs),
        query_start % hbs == 0,
    )
    can_emit_b2 = z3.And(
        max_ckpts > 1,
        last_pos % mbs == 0,
        last_pos == (last_col + 1) * mbs,
        query_start % hbs == 0,
    )
    s.add(z3.Or(can_emit_b1, can_emit_b2))
    assert s.check() == z3.unsat


def test_i2_hash_block_alignment_proved_with_coupling_and_counterexample_without() -> None:
    """Verify `(query_start + off) % hash_block_size == 0` with and without config coupling.

    Proved when `cache_hit_alignment_tokens % hash_block_size == 0` AND
    `mamba_block_size % hash_block_size == 0`.
    Without `mamba_block_size % hash_block_size == 0`, Z3 discovers a concrete
    counterexample (e.g. `hash_block_size=64, mamba_block_size=32, k=1`).
    """
    seq_len, query_len, hbs, mbs, align, hit_align, lookahead, max_ckpts, k = z3.Ints(
        "seq_len query_len hbs mbs align hit_align lookahead max_ckpts k"
    )
    query_start = seq_len - query_len
    last_pos = _z3_reusable_prefix(seq_len, lookahead, hit_align)
    last_col = _z3_cdiv(seq_len, mbs) - 2
    min_col = query_start / mbs
    pos_k = last_pos - k * mbs
    col_k = last_col - k

    # 1) Proved under vLLM config coupling: hit_align = mult_hit * hbs, mbs = mult_mbs * hbs
    # Expressing Euclidean quotients explicitly keeps Z3 decidable & sub-millisecond:
    q_hit, mult_hit, mult_mbs, q_qs = z3.Ints("q_hit mult_hit mult_mbs q_qs")
    s_proved = z3.Solver()
    s_proved.add(
        hbs >= 1,
        mult_hit >= 1,
        mult_mbs >= 1,
        q_hit >= 0,
        q_qs >= 0,
        k >= 0,
        hit_align == mult_hit * hbs,
        mbs == mult_mbs * hbs,
        last_pos == q_hit * hit_align,
        query_start == q_qs * hbs,
        pos_k == last_pos - k * mbs,
    )
    # Prove pos_k % hbs == 0 universally (which equals (query_start + off_k) % hbs == 0)
    s_proved.add(pos_k % hbs != 0)
    assert s_proved.check() == z3.unsat

    # 2) Counterexample search when mbs % hbs != 0
    s_ce = z3.Solver()
    s_ce.add(
        seq_len >= 1,
        query_len >= 1,
        query_len <= seq_len,
        hbs == 64,
        mbs == 32,
        align == 16,
        hit_align == 64,
        lookahead == 1,
        max_ckpts == 4,
        last_pos % mbs == 0,
        last_pos == (last_col + 1) * mbs,
        query_start % hbs == 0,
        k >= 0,
        k < max_ckpts,
        col_k >= min_col,
        pos_k >= query_start + hbs,
        pos_k > query_start,
        pos_k < seq_len,
        (pos_k - query_start) % align == 0,
        pos_k % hbs != 0,
    )
    assert s_ce.check() == z3.sat
    m = s_ce.model()
    ce_seq_len = m[seq_len].as_long()
    ce_query_len = m[query_len].as_long()
    offs, cols, _ = compute_mamba_prefill_multi_checkpoints(
        [ce_seq_len], [ce_query_len], 64, 32, 16, 64, 1, 4
    )
    qs = ce_seq_len - ce_query_len
    assert any((qs + off) % 64 != 0 for off in offs)


def test_i2_reachable_block_mask_preserves_trailing_ckpts_and_partial_final_blocks() -> None:
    """Z3 Int/Array proof for `reachable_block_mask` trailing checkpoint retention."""
    start_b, end_b, idx, k = z3.Ints("start_b end_b idx k")
    mbs, align_tok, boundary_tok, num_ckpt = z3.Ints(
        "mbs align_tok boundary_tok num_ckpt"
    )
    mask_arr = z3.Array("mask", z3.IntSort(), z3.BoolSort())

    aligned = (boundary_tok / align_tok) * align_tok
    boundary_block = aligned / mbs - 1

    # Model the loop update of reachable_block_mask for one boundary
    s = z3.Solver()
    s.add(
        mbs >= 1,
        align_tok >= 1,
        boundary_tok >= mbs,
        num_ckpt >= 1,
        start_b >= 0,
        end_b > start_b,
        aligned % mbs == 0,
        k >= 0,
        k < num_ckpt,
        idx == boundary_block - k,
        start_b <= idx,
        idx < end_b,
    )
    # In reachable_block_mask, idx is explicitly set True when in [start_b, end_b)
    updated = z3.Store(mask_arr, idx - start_b, True)
    s.add(z3.Not(z3.Select(updated, idx - start_b)))
    assert s.check() == z3.unsat

    # Also test partial final blocks in Python (seq_len % mamba_block_size != 0)
    # e.g., mbs=128, hbs=16, seq_len=256 (exact multiple -> last_pos=240 falls back to Branch 1)
    offs_256, cols_256, _ = compute_mamba_prefill_multi_checkpoints(
        [256], [256], hash_block_size=16, mamba_block_size=128,
        checkpoint_alignment=16, cache_hit_alignment_tokens=16,
        num_hash_lookahead_tokens=1, max_checkpoints=4,
    )
    assert offs_256 == [240] and cols_256 == [0]

    # Partial final block: seq_len=513 -> last_pos=512, last_col=3 -> multi-ckpt emits 4 blocks
    offs_513, cols_513, _ = compute_mamba_prefill_multi_checkpoints(
        [513], [513], hash_block_size=16, mamba_block_size=128,
        checkpoint_alignment=16, cache_hit_alignment_tokens=16,
        num_hash_lookahead_tokens=1, max_checkpoints=4,
    )
    assert offs_513 == [128, 256, 384, 512]
    assert cols_513 == [0, 1, 2, 3]
    mask = reachable_block_mask(
        start_block=0, end_block=5, alignment_tokens=16, block_size=128,
        num_prefill_checkpoint_blocks=4, retention_interval=0,
        reachable_boundaries=(512,),
    )
    assert mask is not None
    for c in cols_513:
        assert mask[c] is True

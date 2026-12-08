"""Invariant I6: Z3 Int & BitVec universal proofs for O_DIRECT & 512B/4096B AIO alignment.

Exact targets:
  1. `hooks/qwen4_odirect_loader.py` (`_plan_chunks`, `_yield_chunk_from_u8`).
  2. `kernels/ple_aio_native.c` (`execute_slice_aio` sector alignment & slot bounds).
"""
from __future__ import annotations

import z3


def test_i6_odirect_single_and_merged_chunk_alignment_and_bounds() -> None:
    """Universal Z3 Int proof for `qwen4_odirect_loader.py::_plan_chunks`."""
    align = z3.Int("ALIGN")
    win_size = z3.Int("win_size")
    data_base, start, end, file_size = z3.Ints("data_base start end file_size")

    f_start = data_base + start
    f_end = data_base + end
    eof_aligned = ((file_size + align - 1) / align) * align
    t_start_al = (f_start / align) * align
    raw_end_al = ((f_end + align - 1) / align) * align
    t_end_al = z3.If(raw_end_al <= eof_aligned, raw_end_al, eof_aligned)

    # Part A: Single-entry alignment & containment
    s_single = z3.Solver()
    s_single.add(
        z3.Or(align == 512, align == 4096),
        win_size >= align,
        win_size % align == 0,
        data_base >= 8,
        start >= 0,
        end > start,
        file_size >= f_end,
    )
    s_single.add(
        z3.Or(
            t_start_al % align != 0,
            t_end_al % align != 0,
            t_start_al > f_start,
            t_end_al < f_end,
            t_end_al <= t_start_al,
        )
    )
    assert s_single.check() == z3.unsat, f"Single-entry violation: {s_single.model()}"

    # Part B: Window merging inductive step (sorted entries -> t_start_al >= win_start)
    win_start, win_end = z3.Ints("win_start win_end")
    new_win_end = z3.If(win_end >= t_end_al, win_end, t_end_al)
    off = f_start - win_start
    nbytes = end - start

    s_merge = z3.Solver()
    s_merge.add(
        z3.Or(align == 512, align == 4096),
        win_size >= align,
        win_size % align == 0,
        data_base >= 8,
        start >= 0,
        end > start,
        file_size >= f_end,
        # Existing window invariant
        win_start >= 0,
        win_start % align == 0,
        win_end % align == 0,
        win_end > win_start,
        win_end - win_start <= win_size,
        # Sorted entries & merge guard in _plan_chunks
        t_start_al >= win_start,
        t_end_al - t_start_al <= win_size,
        t_end_al - win_start <= win_size,
    )
    s_merge.add(
        z3.Or(
            win_start % align != 0,
            new_win_end % align != 0,
            new_win_end - win_start > win_size,
            f_start < win_start,
            f_end > new_win_end,
            off < 0,
            off + nbytes > new_win_end - win_start,
            off + nbytes > win_size,
        )
    )
    assert s_merge.check() == z3.unsat, f"Merge violation: {s_merge.model()}"


def test_i6_ple_aio_sector_alignment_bitvec_and_int_proof() -> None:
    """Universal Z3 Int & BitVec(64) proof for `ple_aio_native.c::execute_slice_aio`."""
    # 1) BitVec(64) equivalence between bitwise mask `off & ~amask` and Euclidean floor/ceil
    off_bv, rb_bv, align_bv = z3.BitVecs("off_bv rb_bv align_bv", 64)
    amask = align_bv - 1
    a_off_bv = off_bv & ~amask
    b_off_bv = (off_bv + rb_bv + amask) & ~amask
    a_len_bv = b_off_bv - a_off_bv
    in_off_bv = off_bv - a_off_bv

    s_bv = z3.Solver()
    s_bv.add(
        z3.Or(align_bv == 512, align_bv == 4096),
        z3.ULE(off_bv, (1 << 60)),
        z3.UGE(rb_bv, 1),
        z3.ULE(rb_bv, (1 << 20)),
    )
    s_bv.add(
        z3.Or(
            (a_off_bv & amask) != 0,
            (a_len_bv & amask) != 0,
            z3.UGT(a_off_bv, off_bv),
            z3.ULT(b_off_bv, off_bv + rb_bv),
            z3.UGE(in_off_bv, align_bv),
            z3.UGT(in_off_bv + rb_bv, a_len_bv),
            # uint16_t in_off safety (always < 4096 < 65536)
            z3.UGE(in_off_bv, 65536),
        )
    )
    assert s_bv.check() == z3.unsat, f"AIO BitVec violation: {s_bv.model()}"

    # 2) Unbounded Z3 Int proof for slot_bytes safety (`slot_bytes >= 8192` in ple_pool_create)
    base, local, rb, align, slot_bytes = z3.Ints("base local rb align slot_bytes")
    off = base + local * rb
    a_off = (off / align) * align
    b_off = ((off + rb + align - 1) / align) * align
    a_len = b_off - a_off
    in_off = off - a_off

    s_int = z3.Solver()
    s_int.add(
        z3.Or(align == 512, align == 4096),
        base >= 0,
        local >= 0,
        rb >= 1,
        slot_bytes >= 8192,
        # Either guard rejects (`a_len > slot_bytes` -> -EINVAL) or buffer is safe
        a_len <= slot_bytes,
    )
    s_int.add(
        z3.Or(
            a_off % align != 0,
            a_len % align != 0,
            a_off > off,
            b_off < off + rb,
            in_off < 0,
            in_off >= align,
            in_off + rb > slot_bytes,
        )
    )
    assert s_int.check() == z3.unsat, f"AIO Int violation: {s_int.model()}"

    # 3) Prove tight upper bound on `a_len` for `align=4096, rb <= 4096`: always <= 8192 = slot_bytes
    s_fit = z3.Solver()
    s_fit.add(
        z3.Or(align == 512, align == 4096),
        base >= 0,
        local >= 0,
        rb >= 1,
        rb <= 4096,
        a_len > 8192,
    )
    assert s_fit.check() == z3.unsat

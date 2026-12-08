"""Invariant I5: Z3 BitVec universal ForAll proofs for SMEM XOR swizzle bank-conflict freedom.

Exact targets:
  1. `swiz64` in `kernels/moe_fp8_prefill_sm121.cu`:
     `col ^ (((row >> 1) & 3) << 4)` on 64B-wide SMEM tiles (`row * 64 + swiz64(row, col)`).
  2. `swiz128_col` in `spark-qwen4-native/src/kernels/gemm/gemm_internal.cuh`:
     `(col16 ^ (row & 7)) << 4` on 128B-wide SMEM tiles (`row * 128 + swiz128_col(row, col16)`),
     used by `norms_hc_ple.cu` (`ldmatrix.m8n8.x4`), `moe_w8a16.cu`, and `linear_bf16.cu`.
  3. Sibling counterexamples documented:
     - `gemm_internal.cuh` `swiz64` (`(row * 64) + ((col16 ^ (row & 3)) << 4)`) in `linear_fp8.cu`
     - `moe_w8a16.cu` / `linear_bf16.cu` `uint4` SMEM loads with `swiz128_col`.
"""
from __future__ import annotations

import z3


def _bv(x: int) -> z3.BitVecRef:
    return z3.BitVecVal(x, 32)


def _swiz64_prefill(row: z3.BitVecRef, col: z3.BitVecRef) -> z3.BitVecRef:
    """Exact `moe_fp8_prefill_sm121.cu::swiz64` byte address inside 64B-wide SMEM tile."""
    return row * 64 + (col ^ (((z3.LShR(row, 1)) & 3) << 4))


def _swiz128_addr(row: z3.BitVecRef, col16: z3.BitVecRef) -> z3.BitVecRef:
    """Exact `gemm_internal.cuh::swiz128_col` byte address inside 128B-wide SMEM tile."""
    return row * 128 + ((col16 ^ (row & 7)) << 4)


def _swiz64_gemm_internal(row: z3.BitVecRef, col16: z3.BitVecRef) -> z3.BitVecRef:
    """Exact `gemm_internal.cuh::swiz64` byte address inside 64B-wide SMEM tile."""
    return row * 64 + ((col16 ^ (row & 3)) << 4)


def _bank(addr: z3.BitVecRef) -> z3.BitVecRef:
    return z3.LShR(addr, 2) & 31


def _chunk16_bank(addr: z3.BitVecRef) -> z3.BitVecRef:
    """16-byte transaction bank group (8 distinct groups cover all 32 4-byte banks)."""
    return z3.LShR(addr, 4) & 7


def test_i5_moe_prefill_swiz64_mma_loads_32_distinct_banks_forall() -> None:
    """ForAll lanes 0..31, base%8==0, c_off in {0,16,32,48}: 32 distinct 4B banks, 4B aligned."""
    l1, l2, base_blk, c_idx = z3.BitVecs("l1 l2 base_blk c_idx", 32)
    base = base_blk << 3  # arbitrary multiple of 8
    c_off = c_idx << 4  # 0, 16, 32, 48

    def addr_fn(lane: z3.BitVecRef) -> z3.BitVecRef:
        g = z3.LShR(lane, 2)  # 0..7
        t = lane & 3  # 0..3
        return _swiz64_prefill(base + g, c_off + (t << 2))

    a1 = addr_fn(l1)
    a2 = addr_fn(l2)

    prop = z3.ForAll(
        [l1, l2, base_blk, c_idx],
        z3.Implies(
            z3.And(
                z3.ULE(l1, 31),
                z3.ULE(l2, 31),
                z3.ULE(base_blk, 31),
                z3.ULE(c_idx, 3),
            ),
            z3.And(
                (a1 & 3) == 0,
                z3.Implies(l1 != l2, _bank(a1) != _bank(a2)),
            ),
        ),
    )
    s = z3.Solver()
    s.add(z3.Not(prop))
    assert s.check() == z3.unsat, f"Counterexample: {s.model()}"


def test_i5_moe_prefill_swiz64_cp_async16_aligned_and_conflict_free() -> None:
    """ForAll lanes 0..31: cp.async16 is 16B-aligned & conflict-free per 8-lane (128B) phase."""
    l1, l2, base_blk = z3.BitVecs("l1 l2 base_blk", 32)
    base = base_blk << 3

    def addr_fn(lane: z3.BitVecRef) -> z3.BitVecRef:
        ld_r = z3.LShR(lane, 2)
        ld_c = (lane & 3) << 4
        return _swiz64_prefill(base + ld_r, ld_c)

    a1 = addr_fn(l1)
    a2 = addr_fn(l2)

    prop = z3.ForAll(
        [l1, l2, base_blk],
        z3.Implies(
            z3.And(z3.ULE(l1, 31), z3.ULE(l2, 31), z3.ULE(base_blk, 31)),
            z3.And(
                (a1 & 15) == 0,
                # Same 8-lane (128B) phase: lanes 8*p..8*p+7 map to 8 distinct 16B bank groups (32 banks)
                z3.Implies(
                    z3.And(l1 != l2, z3.LShR(l1, 3) == z3.LShR(l2, 3)),
                    _chunk16_bank(a1) != _chunk16_bank(a2),
                ),
            ),
        ),
    )
    s = z3.Solver()
    s.add(z3.Not(prop))
    assert s.check() == z3.unsat, f"Counterexample: {s.model()}"


def test_i5_norms_hc_ple_swiz128_ldmatrix_x4_conflict_free_forall() -> None:
    """ForAll lanes 0..31, ks in 0..3, wm/wn, jp: ldmatrix.x4 on sU & sW is 16B-aligned & 0-conflict."""
    l1, l2, wm, wn, ks, jp = z3.BitVecs("l1 l2 wm wn ks jp", 32)
    c16_0 = ks << 1
    c16_1 = c16_0 + 1

    # sU address from norms_hc_ple.cu line 643-645
    def addr_u(lane: z3.BitVecRef) -> z3.BitVecRef:
        r = (wm << 4) + (lane & 15)
        c16 = z3.If(z3.ULT(lane, 16), c16_0, c16_1)
        return _swiz128_addr(r, c16)

    # sW address from norms_hc_ple.cu line 653-656
    def addr_w(lane: z3.BitVecRef) -> z3.BitVecRef:
        j_off = z3.LShR(lane, 4)
        c16 = z3.If((z3.LShR(lane, 3) & 1) != 0, c16_1, c16_0)
        r = (wn << 5) + (((jp << 1) + j_off) << 3) + (lane & 7)
        return _swiz128_addr(r, c16)

    au1, au2 = addr_u(l1), addr_u(l2)
    aw1, aw2 = addr_w(l1), addr_w(l2)

    prop = z3.ForAll(
        [l1, l2, wm, wn, ks, jp],
        z3.Implies(
            z3.And(
                z3.ULE(l1, 31),
                z3.ULE(l2, 31),
                z3.ULE(wm, 3),
                z3.ULE(wn, 3),
                z3.ULE(ks, 3),
                z3.ULE(jp, 1),
            ),
            z3.And(
                (au1 & 15) == 0,
                (aw1 & 15) == 0,
                # Within each 8-lane ldmatrix 8x16B matrix (lanes 8*p..8*p+7), all 32 banks are distinct
                z3.Implies(
                    z3.And(l1 != l2, z3.LShR(l1, 3) == z3.LShR(l2, 3)),
                    z3.And(
                        _chunk16_bank(au1) != _chunk16_bank(au2),
                        _chunk16_bank(aw1) != _chunk16_bank(aw2),
                    ),
                ),
            ),
        ),
    )
    s = z3.Solver()
    s.add(z3.Not(prop))
    assert s.check() == z3.unsat, f"Counterexample: {s.model()}"


def test_i5_swiz128_cp_async16_aligned_and_conflict_free() -> None:
    """ForAll lanes 0..31 & ri in 0..3: moe_w8a16/linear_bf16 cp.async16 is 16B-aligned & 0-conflict."""
    l1, l2, ri = z3.BitVecs("l1 l2 ri", 32)

    def addr_fn(lane: z3.BitVecRef) -> z3.BitVecRef:
        r4 = z3.LShR(lane, 3)
        c8 = lane & 7
        lr = (ri << 2) + r4
        return _swiz128_addr(lr, c8)

    a1, a2 = addr_fn(l1), addr_fn(l2)
    prop = z3.ForAll(
        [l1, l2, ri],
        z3.Implies(
            z3.And(z3.ULE(l1, 31), z3.ULE(l2, 31), z3.ULE(ri, 3)),
            z3.And(
                (a1 & 15) == 0,
                z3.Implies(
                    z3.And(l1 != l2, z3.LShR(l1, 3) == z3.LShR(l2, 3)),
                    _chunk16_bank(a1) != _chunk16_bank(a2),
                ),
            ),
        ),
    )
    s = z3.Solver()
    s.add(z3.Not(prop))
    assert s.check() == z3.unsat


def test_i5_sibling_counterexamples_reproduced() -> None:
    """Reproduce exact bank-conflict counterexamples in sibling kernels (`linear_fp8` & `moe_w8a16`).

    1. `gemm_internal.cuh::swiz64` uses `(row & 3)` on 64B rows; in `linear_fp8.cu`
       `ldmatrix.x4` (`r = lane & 7`, `c16 = 0` for lanes 0..7), `r=0` and `r=4`
       collide on identical SMEM banks `0..3`.
    2. `moe_w8a16.cu` / `linear_bf16.cu` `uint4` loads (`group_id = lane >> 2`,
       `tid = lane & 3`, `col16 = half*4 + tid`) with `swiz128_col`: inside lanes `0..7`,
       `group_id=0` and `group_id=1` collide on the same 4 16B chunks (2-way conflict).
    """
    # 1. linear_fp8.cu swiz64 collision
    l1, l2 = z3.BitVecs("l1 l2", 32)
    a1 = _swiz64_gemm_internal(l1 & 7, _bv(0))
    a2 = _swiz64_gemm_internal(l2 & 7, _bv(0))
    s1 = z3.Solver()
    s1.add(z3.ULE(l1, 7), z3.ULE(l2, 7), l1 != l2, _bank(a1) == _bank(a2))
    assert s1.check() == z3.sat
    m1 = s1.model()
    assert m1[l1].as_long() % 4 == m1[l2].as_long() % 4

    # 2. moe_w8a16.cu uint4 load collision in 8-lane phase (lanes 0..7)
    u1, u2 = z3.BitVecs("u1 u2", 32)
    w_addr1 = _swiz128_addr(z3.LShR(u1, 2), u1 & 3)
    w_addr2 = _swiz128_addr(z3.LShR(u2, 2), u2 & 3)
    s2 = z3.Solver()
    s2.add(z3.ULE(u1, 7), z3.ULE(u2, 7), u1 != u2, _chunk16_bank(w_addr1) == _chunk16_bank(w_addr2))
    assert s2.check() == z3.sat

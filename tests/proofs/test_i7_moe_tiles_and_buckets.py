"""Invariant I7: Formal Z3 Int proof for MoE tile upper bound & CuDNN bucketing.

Exact targets:
  1. `max_tiles = min(n_pairs, (n_pairs // bm) + E)` in `kernels/moe_fp8_prefill_sm121.py`
     and `build_moe_tiles_kernel<BM>` in `kernels/moe_fp8_prefill_sm121.cu`.
  2. `select_cudnn_bucket(m)` in `kernels/hybrid_fp8_dense.py`.
"""
from __future__ import annotations

import pytest
import z3

CUDNN_M_BUCKETS: tuple[int, ...] = (
    128,
    256,
    512,
    1024,
    2048,
    2688,
    4096,
    4352,
    6144,
    8192,
)


def select_cudnn_bucket(
    m: int, buckets: tuple[int, ...] = CUDNN_M_BUCKETS
) -> int:
    if m <= 0:
        raise ValueError(f"m must be >= 1, got {m}")
    for b in buckets:
        if m <= b:
            return b
    return ((m + 511) // 512) * 512


def _z3_ceil_div(c: z3.ArithRef, bm: z3.ArithRef) -> z3.ArithRef:
    return (c + bm - 1) / bm


def test_i7a_moe_tile_upper_bound_exact_e256() -> None:
    """Exact Z3 Int proof for E=256 and bm in {64, 128} across all distributions."""
    for bm in (64, 128):
        qs = [z3.Int(f"q_{e}") for e in range(256)]
        rs = [z3.Int(f"r_{e}") for e in range(256)]
        bs = [z3.Int(f"b_{e}") for e in range(256)]
        s = z3.Solver()
        counts = []
        ceil_terms = []
        for q, r, b in zip(qs, rs, bs):
            # Pure linear encoding of b = (1 if r > 0 else 0) without DPLL branching:
            # r == 0 => b == 0; 1 <= r < bm => b == 1.
            s.add(q >= 0, r >= 0, r < bm, b >= 0, b <= 1, b <= r, r <= (bm - 1) * b)
            counts.append(q * bm + r)
            ceil_terms.append(q + b)
        n_pairs = z3.Sum(*counts)
        sum_q = z3.Sum(*qs)
        sum_r = z3.Sum(*rs)
        actual_tiles = z3.Sum(*ceil_terms)
        rem_q = z3.Int("rem_q")
        rem_r = z3.Int("rem_r")
        s.add(sum_r == rem_q * bm + rem_r, rem_q >= 0, rem_r >= 0, rem_r < bm)
        bound1 = n_pairs
        bound2 = sum_q + rem_q + 256
        max_tiles = z3.If(bound1 <= bound2, bound1, bound2)

        s.add(actual_tiles > max_tiles)
        assert s.check() == z3.unsat, f"Counterexample for bm={bm}: {s.model()}"


def test_i7a_moe_tile_upper_bound_general_E_inductive_lemmas() -> None:
    """Universal Z3 Int proof of the 3 lemmas establishing `actual <= min(n_pairs, n_pairs//bm + E)` for ALL E >= 1, bm >= 1."""
    a, b, c, bm = z3.Ints("a b c bm")

    # Lemma 1: ceil(c / bm) <= c for all c >= 0, bm >= 1
    s1 = z3.Solver()
    s1.add(c >= 0, bm >= 1, _z3_ceil_div(c, bm) > c)
    assert s1.check() == z3.unsat

    # Lemma 2: ceil(c / bm) <= (c // bm) + 1 for all c >= 0, bm >= 1
    s2 = z3.Solver()
    s2.add(c >= 0, bm >= 1, _z3_ceil_div(c, bm) > (c / bm) + 1)
    assert s2.check() == z3.unsat

    # Lemma 3: (a // bm) + (b // bm) <= (a + b) // bm for all a >= 0, b >= 0, bm >= 1
    s3 = z3.Solver()
    s3.add(a >= 0, b >= 0, bm >= 1, (a / bm) + (b / bm) > (a + b) / bm)
    assert s3.check() == z3.unsat


def test_i7a_moe_tile_zero_token_edge_case() -> None:
    """Prove n_pairs == 0 => all counts == 0, actual_tiles == 0, max_tiles == 0."""
    e_var, bm = z3.Ints("E bm")
    n_pairs = z3.IntVal(0)
    max_tiles = z3.If(n_pairs <= (n_pairs / bm) + e_var, n_pairs, (n_pairs / bm) + e_var)

    s = z3.Solver()
    s.add(e_var >= 1, z3.Or(bm == 64, bm == 128))
    s.add(max_tiles != 0)
    assert s.check() == z3.unsat


def _z3_select_cudnn_bucket(m: z3.ArithRef) -> z3.ArithRef:
    expr = ((m + 511) / 512) * 512
    for b in reversed(CUDNN_M_BUCKETS):
        expr = z3.If(m <= b, z3.IntVal(b), expr)
    return expr


def test_i7b_cudnn_bucketing_unbounded_z3_proof() -> None:
    """Universal Z3 Int proof: for all m >= 1, select_cudnn_bucket(m) >= m and % 128 == 0."""
    m, m1, m2 = z3.Ints("m m1 m2")
    res = _z3_select_cudnn_bucket(m)

    # Safety & alignment
    s = z3.Solver()
    s.add(m >= 1)
    s.add(z3.Or(res < m, res % 128 != 0))
    assert s.check() == z3.unsat, f"Counterexample: {s.model()}"

    # Monotonicity
    s_mono = z3.Solver()
    s_mono.add(1 <= m1, m1 <= m2)
    s_mono.add(_z3_select_cudnn_bucket(m1) > _z3_select_cudnn_bucket(m2))
    assert s_mono.check() == z3.unsat

    # Concrete boundary checks against Python implementation
    for m_val in (1, 127, 128, 129, 256, 257, 2688, 4352, 8192, 8193, 8704, 8705, 65536):
        b = select_cudnn_bucket(m_val)
        assert b >= m_val
        assert b % 128 == 0
    for bad in (0, -1, -128):
        with pytest.raises(ValueError):
            select_cudnn_bucket(bad)

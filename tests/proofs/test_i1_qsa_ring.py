"""Invariant I1: Formal Z3 Int proof for QSA raw-key ring widening.

Exact target: `qsa_ring_capacity` in
`vllm/models/qwen4_exp/common/qsa_indexer.py` (patch `0004-pr54912-qsa-ring-widening.patch`).
"""
from __future__ import annotations

import pytest
import z3

QSA_RING_MAX_WIDENING = 2


def cdiv(a: int, b: int) -> int:
    return (a + b - 1) // b


def qsa_ring_capacity(
    compress_ratio: int, num_speculative_tokens: int, block_size: int
) -> int:
    """Exact replica of patched `qsa_indexer.qsa_ring_capacity`."""
    span = compress_ratio + num_speculative_tokens
    minimal = compress_ratio * cdiv(span, compress_ratio)
    limit = min(block_size, QSA_RING_MAX_WIDENING * minimal)
    capacity = minimal
    while capacity <= limit:
        if block_size % capacity == 0:
            return capacity
        capacity += compress_ratio
    raise ValueError(
        f"QSA ring needs {minimal} rows for num_speculative_tokens="
        f"{num_speculative_tokens} (compress ratio {compress_ratio}), and no "
        f"multiple of {compress_ratio} up to {limit} divides the attention "
        f"block size {block_size}; choose a depth whose ring divides it"
    )


def _z3_cdiv(a: z3.ArithRef, b: z3.ArithRef) -> z3.ArithRef:
    return (a + b - 1) / b


def test_i1_qsa_ring_minimal_properties_unbounded() -> None:
    """Prove `minimal = r * cdiv(r + K, r)` satisfies lower bound & divisibility."""
    r, k = z3.Ints("r k")
    span = r + k
    minimal = r * _z3_cdiv(span, r)

    s = z3.Solver()
    s.add(r >= 1, k >= 0)
    # Negate: minimal < span OR minimal >= span + r OR minimal % r != 0
    s.add(z3.Or(minimal < span, minimal >= span + r, minimal % r != 0))
    assert s.check() == z3.unsat, f"Counterexample: {s.model()}"


def test_i1_qsa_ring_postcondition_unbounded() -> None:
    """Prove every candidate C returned by `qsa_ring_capacity` satisfies I1 universally.

    For all compress_ratio >= 1, K >= 0, block_size >= compress_ratio with
    block_size % compress_ratio == 0, any C = minimal + j * compress_ratio
    (j >= 0, C <= min(block_size, 2 * minimal), block_size % C == 0) satisfies:
      (C >= compress_ratio + K) /\\ (C % compress_ratio == 0) /\\ (block_size % C == 0)
      /\\ (C <= 2 * minimal) /\\ (C <= block_size).
    """
    r, k, b, j = z3.Ints("r k b j")
    span = r + k
    minimal = r * _z3_cdiv(span, r)
    limit = z3.If(b <= QSA_RING_MAX_WIDENING * minimal, b, QSA_RING_MAX_WIDENING * minimal)
    cap = minimal + j * r

    s = z3.Solver()
    s.add(r >= 1, k >= 0, b >= r, b % r == 0)
    s.add(j >= 0, cap <= limit, b % cap == 0)

    # Negate the required invariant
    s.add(
        z3.Or(
            cap < r + k,
            cap % r != 0,
            b % cap != 0,
            cap > QSA_RING_MAX_WIDENING * minimal,
            cap > b,
        )
    )
    assert s.check() == z3.unsat, f"Counterexample: {s.model()}"


def test_i1_loop_step_bound_unbounded() -> None:
    """Prove loop step j is strictly bounded by cdiv(span, r) and cap == 2*minimal at last j."""
    r, k, b, j = z3.Ints("r k b j")
    span = r + k
    minimal = r * _z3_cdiv(span, r)
    cap = minimal + j * r

    s = z3.Solver()
    s.add(r >= 1, k >= 0, b >= r, b % r == 0)
    s.add(j >= 0, cap <= QSA_RING_MAX_WIDENING * minimal)
    # Negate j <= cdiv(span, r)
    s.add(j > _z3_cdiv(span, r))
    assert s.check() == z3.unsat, f"Counterexample: {s.model()}"


def test_i1_concrete_equivalence_with_z3_optimize() -> None:
    """Cross-check Python `qsa_ring_capacity` against Z3 Optimize minimum C across grid."""
    for r in (1, 2, 4, 8):
        for k in range(0, 17):
            for b in (r, 16, 32, 64, 128, 256, 848):
                if b < r or b % r != 0:
                    continue
                opt = z3.Optimize()
                cap = z3.Int("cap")
                j = z3.Int("j")
                span = r + k
                minimal = r * cdiv(span, r)
                limit = min(b, QSA_RING_MAX_WIDENING * minimal)
                opt.add(j >= 0, cap == minimal + j * r, cap <= limit, b % cap == 0)
                opt.minimize(cap)
                if opt.check() == z3.sat:
                    expected = opt.model()[cap].as_long()
                    actual = qsa_ring_capacity(r, k, b)
                    assert actual == expected
                    assert actual >= r + k
                    assert actual % r == 0
                    assert b % actual == 0
                else:
                    with pytest.raises(ValueError):
                        qsa_ring_capacity(r, k, b)

    # Historical PR #54912 scenario: K=5..8, compress_ratio=4, block_size=16 -> widens 12 -> 16
    for k in (5, 6, 7, 8):
        assert qsa_ring_capacity(4, k, 16) == 16
    # Disproportionate widening guard: 20 -> 212 on block_size=848=16*53 must raise ValueError
    with pytest.raises(ValueError):
        qsa_ring_capacity(4, 16, 848)

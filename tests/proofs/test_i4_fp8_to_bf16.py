"""Invariant I4: Exhaustive Z3 BitVec proof of PTX bit-exact FP8 E4M3 -> BF16/FP16.

Exact targets:
  1. `fp8x4_to_bf16x4` in `spark-qwen4-native/src/kernels/gemm/gemm_internal.cuh`
     (and `moe_w8a16.cu`).
  2. `_maybe_dequant` in `vllm/models/qwen4_exp/nvidia/ops/qsa.py`.
"""
from __future__ import annotations

import z3


def _prmt_b32(a: z3.BitVecRef, b: z3.BitVecRef, sel: int) -> z3.BitVecRef:
    """Exact PTX `prmt.b32 dst, a, b, sel` semantics on two 32-bit vectors."""
    ab = z3.Concat(b, a)  # byte 0..3 from a, byte 4..7 from b
    bytes_out = []
    for i in range(4):
        idx = (sel >> (4 * i)) & 0xF
        if idx < 8:
            byte_i = z3.Extract(8 * idx + 7, 8 * idx, ab)
        else:
            # Sign-extend bit 7 of byte (idx - 8)
            src_idx = idx - 8
            sign_bit = z3.Extract(8 * src_idx + 7, 8 * src_idx + 7, ab)
            byte_i = z3.SignExt(7, sign_bit)
        bytes_out.append(byte_i)
    return z3.Concat(*reversed(bytes_out))


def _z3_bf16_mul_pow2_120(r16: z3.BitVecRef) -> z3.BitVecRef:
    """Exact IEEE-754 BF16 multiplication of `r16` by `2^120` (0x7B80).

    Since `r16` comes from `(b << 8)` masked by `0x8000 | 0x07F0`, its biased
    exponent `e_in` is in `0..15` (`2^-127 .. 2^-112`), so multiplying by `2^120`
    never overflows (`e_out <= 135 < 255`) and never underflows.
    """
    sign = z3.Extract(15, 15, r16)
    exp = z3.Extract(14, 7, r16)
    mant = z3.Extract(6, 0, r16)

    # Zero
    is_zero = z3.And(exp == 0, mant == 0)

    # Subnormal in r16 (exp == 0, mant != 0): value = (-1)^s * (mant / 128) * 2^-126
    # Multiply by 2^120 -> (-1)^s * (mant / 128) * 2^-6.
    # Normalize mant (7 bits, nonzero): find leading 1 at bit k in 6..0
    norm_mant_expr = mant
    norm_exp_expr = z3.BitVecVal(0, 8)
    for k in range(7):
        # If highest set bit is at index k:
        # shift left by (7 - k) to drop implicit 1 at bit 7, keep 7 fraction bits
        # value = 1.(shifted) * 2^(k - 7) * 2^-6 = 1.(shifted) * 2^(k - 13)
        # biased exponent = 127 + k - 13 = 114 + k
        cond = z3.Extract(6, k, mant) == z3.BitVecVal(1, 7 - k)
        shifted = z3.Extract(6, 0, z3.ZeroExt(8, mant) << (7 - k))
        norm_mant_expr = z3.If(cond, shifted, norm_mant_expr)
        norm_exp_expr = z3.If(cond, z3.BitVecVal(114 + k, 8), norm_exp_expr)

    # Normal in r16 (exp != 0, and here exp <= 15): exact exponent shift by +120
    res_exp = z3.If(
        is_zero,
        z3.BitVecVal(0, 8),
        z3.If(exp == 0, norm_exp_expr, exp + z3.BitVecVal(120, 8)),
    )
    res_mant = z3.If(
        is_zero,
        z3.BitVecVal(0, 7),
        z3.If(exp == 0, norm_mant_expr, mant),
    )
    return z3.Concat(sign, res_exp, res_mant)


def _z3_fp8x4_to_bf16x4(w4: z3.BitVecRef) -> tuple[z3.BitVecRef, z3.BitVecRef]:
    """Exact Z3 BitVec model of `gemm_internal.cuh::fp8x4_to_bf16x4`."""
    zero32 = z3.BitVecVal(0, 32)
    v0 = _prmt_b32(w4, zero32, 0x1404)
    v1 = _prmt_b32(w4, zero32, 0x3424)
    r0 = (v0 & z3.BitVecVal(0x80008000, 32)) | (
        z3.LShR(v0 & z3.BitVecVal(0x7F007F00, 32), 4)
    )
    r1 = (v1 & z3.BitVecVal(0x80008000, 32)) | (
        z3.LShR(v1 & z3.BitVecVal(0x7F007F00, 32), 4)
    )
    b0 = _z3_bf16_mul_pow2_120(z3.Extract(15, 0, r0))
    b1 = _z3_bf16_mul_pow2_120(z3.Extract(31, 16, r0))
    b2 = _z3_bf16_mul_pow2_120(z3.Extract(15, 0, r1))
    b3 = _z3_bf16_mul_pow2_120(z3.Extract(31, 16, r1))
    return z3.Concat(b1, b0), z3.Concat(b3, b2)


def _z3_ref_e4m3_to_bf16(b: z3.BitVecRef) -> z3.BitVecRef:
    """Reference FP8 E4M3 -> F32 -> BF16 (exact for all 254 non-NaN bytes).

    E4M3 has bias 7, 4 exponent bits, 3 mantissa bits.
    Every non-NaN E4M3 value is exactly representable in BF16 (which has 8 exp bits
    and 7 mantissa bits), so F32->BF16 rounding is exact with zero rounding error.
    """
    sign = z3.Extract(7, 7, b)
    exp = z3.Extract(6, 3, b)
    mant = z3.Extract(2, 0, b)

    is_zero = z3.And(exp == 0, mant == 0)
    is_nan = z3.And(exp == 15, mant == 7)

    # Subnormal E4M3: (-1)^s * (mant / 8) * 2^-6.
    # Highest set bit k in 2..0: 1.(mant << (3-k)) * 2^(k - 3 - 6) = 1.(...) * 2^(k - 9)
    # Biased BF16 exp = 127 + k - 9 = 118 + k.
    sub_exp = z3.BitVecVal(0, 8)
    sub_mant = z3.BitVecVal(0, 7)
    for k in range(3):
        cond = z3.Extract(2, k, mant) == z3.BitVecVal(1, 3 - k)
        # Put remaining (k) bits at top of 7-bit mantissa: shift left by (7 - k)
        shifted = z3.Extract(6, 0, z3.ZeroExt(4, mant) << (7 - k))
        sub_mant = z3.If(cond, shifted, sub_mant)
        sub_exp = z3.If(cond, z3.BitVecVal(118 + k, 8), sub_exp)

    # Normal E4M3: biased BF16 exp = (exp - 7) + 127 = exp + 120, mant = mant << 4
    norm_exp = z3.ZeroExt(4, exp) + z3.BitVecVal(120, 8)
    norm_mant = z3.Concat(mant, z3.BitVecVal(0, 4))

    res_exp = z3.If(
        is_nan,
        z3.BitVecVal(0xFF, 8),
        z3.If(is_zero, z3.BitVecVal(0, 8), z3.If(exp == 0, sub_exp, norm_exp)),
    )
    res_mant = z3.If(
        is_nan,
        z3.BitVecVal(0x40, 7),
        z3.If(is_zero, z3.BitVecVal(0, 7), z3.If(exp == 0, sub_mant, norm_mant)),
    )
    return z3.Concat(sign, res_exp, res_mant)


def _z3_ref_e4m3_to_fp16_scaled_neg8(b: z3.BitVecRef) -> z3.BitVecRef:
    """Reference FP16 encoding of `exact_e4m3(b) * 2^-8` (expected by qsa._maybe_dequant)."""
    sign = z3.Extract(7, 7, b)
    exp = z3.Extract(6, 3, b)
    mant = z3.Extract(2, 0, b)
    # In FP16 (bias 15): x * 2^-8 shifts bias 7 -> 15 (same exponent bits 0..15!).
    # Subnormal E4M3: (-1)^s * (0.mant) * 2^-6 * 2^-8 = (-1)^s * (0.mant) * 2^-14
    # which is literally FP16 subnormal (exp_f16=0, mant_f16 = mant << 7)!
    # Normal E4M3: (-1)^s * (1.mant) * 2^(exp-7) * 2^-8 = (-1)^s * (1.mant) * 2^(exp-15)
    # which is literally FP16 normal (exp_f16=exp, mant_f16 = mant << 7)!
    exp_f16 = z3.ZeroExt(1, exp)  # 5 bits
    mant_f16 = z3.Concat(mant, z3.BitVecVal(0, 7))  # 10 bits
    return z3.Concat(sign, exp_f16, mant_f16)


def _z3_qsa_maybe_dequant(tile32: z3.BitVecRef) -> tuple[z3.BitVecRef, z3.BitVecRef]:
    """Exact Z3 BitVec model of `qsa.py::_maybe_dequant` PTX inline asm."""
    rot = z3.RotateRight(tile32, 1)
    mask80 = z3.BitVecVal(0x80808080, 32)
    # lop3.b32 high, $2, rot, 0x80808080, 0xE4 -> (c & a) | (~c & b)
    high = (mask80 & tile32) | (~mask80 & rot)
    out0 = _prmt_b32(rot, high, 0x5043) & z3.BitVecVal(0xBF80BF80, 32)
    out1 = _prmt_b32(rot, high, 0x7261) & z3.BitVecVal(0xBF80BF80, 32)
    return out0, out1


def test_i4_fp8x4_to_bf16x4_exhaustive_equivalence() -> None:
    """Prove `fp8x4_to_bf16x4` is bit-exact across ALL 254 non-NaN E4M3 codes on all 4 lanes."""
    w4 = z3.BitVec("w4", 32)
    b01, b23 = _z3_fp8x4_to_bf16x4(w4)

    lanes = [
        (z3.Extract(7, 0, w4), z3.Extract(15, 0, b01)),
        (z3.Extract(15, 8, w4), z3.Extract(31, 16, b01)),
        (z3.Extract(23, 16, w4), z3.Extract(15, 0, b23)),
        (z3.Extract(31, 24, w4), z3.Extract(31, 16, b23)),
    ]
    for idx, (byte_in, bf16_out) in enumerate(lanes):
        s = z3.Solver()
        is_nan = z3.Or(byte_in == 0x7F, byte_in == 0xFF)
        s.add(z3.Not(is_nan))
        s.add(bf16_out != _z3_ref_e4m3_to_bf16(byte_in))
        assert s.check() == z3.unsat, f"Lane {idx} mismatch: {s.model()}"

    # Check the 2 NaN codes explicitly decode to +-480.0 (BF16 0x43F0 / 0xC3F0), not NaN
    b = z3.BitVec("b", 8)
    w_rep = z3.Concat(b, b, b, b)
    nan_b01, _ = _z3_fp8x4_to_bf16x4(w_rep)
    s_nan = z3.Solver()
    s_nan.add(
        z3.Or(
            z3.And(b == 0x7F, z3.Extract(15, 0, nan_b01) != 0x43F0),
            z3.And(b == 0xFF, z3.Extract(15, 0, nan_b01) != 0xC3F0),
        )
    )
    assert s_nan.check() == z3.unsat


def test_i4_qsa_maybe_dequant_exhaustive_equivalence() -> None:
    """Prove `qsa.py::_maybe_dequant` PTX is bit-exact for all 254 non-NaN E4M3 codes (and check NaN)."""
    tile = z3.BitVec("tile", 32)
    out0, out1 = _z3_qsa_maybe_dequant(tile)

    lanes = [
        (z3.Extract(7, 0, tile), z3.Extract(15, 0, out0)),
        (z3.Extract(15, 8, tile), z3.Extract(31, 16, out0)),
        (z3.Extract(23, 16, tile), z3.Extract(15, 0, out1)),
        (z3.Extract(31, 24, tile), z3.Extract(31, 16, out1)),
    ]
    for idx, (byte_in, fp16_out) in enumerate(lanes):
        s = z3.Solver()
        # Even for 0x7F / 0xFF, _maybe_dequant produces +-480 * 2^-8 (0x1E80 / 0x9E80),
        # which matches _z3_ref_e4m3_to_fp16_scaled_neg8 for all 256 byte values!
        s.add(fp16_out != _z3_ref_e4m3_to_fp16_scaled_neg8(byte_in))
        assert s.check() == z3.unsat, f"QSA dequant lane {idx} mismatch: {s.model()}"

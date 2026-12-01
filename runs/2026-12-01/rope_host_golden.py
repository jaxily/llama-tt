#!/usr/bin/env python3
"""Host-side check of Metalium RoPE sinpi + FP32 range-reduce vs math.sin."""
from __future__ import annotations

import math
import struct
import sys


def f32(x: float) -> float:
    return struct.unpack("<f", struct.pack("<f", float(x)))[0]


def f32_add(a: float, b: float) -> float:
    return f32(f32(a) + f32(b))


def f32_sub(a: float, b: float) -> float:
    return f32(f32(a) - f32(b))


def f32_mul(a: float, b: float) -> float:
    return f32(f32(a) * f32(b))


C4 = f32(float.fromhex("0x1.406628p-4"))
C3 = f32(float.fromhex("0x9.93f86p-4"))
C2 = f32(float.fromhex("0x2.8cd64p+0"))
C1 = f32(float.fromhex("0x5.2aef6p+0"))
C0 = f32(float.fromhex("0x3.243f6cp+0"))
C231 = f32(12582912.0)
MAGIC_I = 1262485504


def sfpu_sinpi(x: float) -> float:
    x = f32(x)
    xx = f32_mul(x, x)
    # ((((C4*xx - C3)*xx + C2)*xx - C1)*xx + C0) * x
    t = f32_sub(f32_mul(C4, xx), C3)
    t = f32_add(f32_mul(t, xx), C2)
    t = f32_sub(f32_mul(t, xx), C1)
    t = f32_add(f32_mul(t, xx), C0)
    return f32_mul(x, t)


def vector_sin_phase(x_in: float) -> float:
    v = f32(x_in)
    tmp = f32_add(v, C231)
    whole_f = f32_sub(tmp, C231)
    tmp_bits = struct.unpack("<i", struct.pack("<f", tmp))[0]
    whole_v = tmp_bits - MAGIC_I
    v = f32_sub(v, whole_f)
    s = sfpu_sinpi(v)
    if whole_v & 1:
        s = f32(-s)
    return float(s)


def main() -> int:
    max_abs = 0.0
    worst = None
    n = 0
    for pos in range(0, 64):
        for i in range(0, 64):
            d = 64
            freq = 10000.0 ** (-(2 * i) / d)
            phase_pi = (pos * freq) / math.pi
            got = vector_sin_phase(phase_pi)
            got_c = vector_sin_phase(0.5 - phase_pi)
            want = math.sin(pos * freq)
            want_c = math.cos(pos * freq)
            err = abs(got - want)
            err_c = abs(got_c - want_c)
            n += 2
            if err > max_abs:
                max_abs = err
                worst = ("sin", pos, i, got, want, err)
            if err_c > max_abs:
                max_abs = err_c
                worst = ("cos", pos, i, got_c, want_c, err_c)

    poly_max = 0.0
    for k in range(-500, 501):
        x = k / 1000.0
        e = abs(sfpu_sinpi(x) - math.sin(math.pi * x))
        poly_max = max(poly_max, e)

    print(f"samples={n} max_rope_abs_err={max_abs:.6e} poly_max_abs_err={poly_max:.6e}")
    print(f"worst={worst}")
    ok = poly_max < 2e-4 and max_abs < 5e-4
    print("PASS" if ok else "FAIL")
    return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(main())

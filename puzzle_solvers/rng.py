"""Deterministic 128-bit XorShift128Plus PRNG and reverse Fisher-Yates shuffle."""

from __future__ import annotations


def _u32(value: int) -> int:
    return value & 0xFFFFFFFF


class XorShift128Plus:
    """Exact 4x32-bit state XorShift128Plus generator matching standard JS/C++ bit-level behavior."""

    def __init__(self, seed: list[int]):
        if (
            len(seed) != 4
            or not any(seed)
            or any(type(v) is not int or not (0 <= v <= 0xFFFFFFFF) for v in seed)
        ):
            raise ValueError("Expected four nonzero-state uint32 seed words")
        self.state0u, self.state0l, self.state1u, self.state1l = seed

    def random(self) -> float:
        e, t, n, i = self.state0u, self.state0l, self.state1u, self.state1l
        low_sum = _u32(i + t)
        high_sum = _u32(n + e + (1 if i + t > 0xFFFFFFFF else 0))
        self.state0u, self.state0l = n, i
        e = _u32(e ^ _u32((e << 23) | (t >> 9)))
        t = _u32(t ^ _u32(t << 23))
        self.state1u = _u32((e ^ n) ^ (e >> 18) ^ (n >> 5))
        self.state1l = _u32(
            (t ^ i)
            ^ ((t >> 18) | ((e & 0x3FFFF) << 14))
            ^ ((i >> 5) | ((n & 0x1F) << 27))
        )
        return 2.3283064365386963e-10 * high_sum + 2220446049250313e-31 * (low_sum >> 12)


def post_normal_shuffle_rng(seed: list[int], normal_pool_size: int) -> XorShift128Plus:
    """Advance XorShift128Plus past initial warmup + normal tile Fisher-Yates draws."""
    rng = XorShift128Plus(seed)
    rng.random()
    for index in range(normal_pool_size - 1, -1, -1):
        int(rng.random() * (index + 1))
    return rng


def xorshift_shuffle_inplace(arr: list[int], rng: XorShift128Plus) -> list[int]:
    """Reverse Fisher-Yates shuffle in place using XorShift128Plus."""
    for i in range(len(arr) - 1, -1, -1):
        j = int(rng.random() * (i + 1))
        arr[i], arr[j] = arr[j], arr[i]
    return arr

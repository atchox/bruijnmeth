from __future__ import annotations

from collections import Counter
import math
from typing import List


def bits_to_int(s: str) -> int:
    """e.g. '101' -> 5"""
    return int(s, 2)


def int_to_bits(x: int, length: int) -> str:
    """e.g. (5, 3) -> '101'"""
    return format(x, f"0{length}b")


def avg_meth(seq: str, w: int) -> float:
    """
    Average methylation over ``seq[: len(seq) - w]``.
    """
    if any(c not in "01" for c in seq):
        raise ValueError("seq must be a binary string of '0'/'1'")
    if w < 1:
        raise ValueError("w must be >= 1")
    n = len(seq) - w
    if n <= 0:
        raise ValueError("seq length must be >= w")
    return sum(int(c) for c in seq[:n]) / n


def sample_entropy_binary_exact(seq: str, w: int) -> tuple[float, int, int]:
    """
    Sample entropy for a binary string `seq` using exact-match distance on linear windows.

    Returns: (sampen, A, B)
      A = sum over (w+1)-mers of nC2
      B = sum over w-mers of nC2, using the same start positions as (w+1)-mers

    Window starts for both counts are i = 0..N-w-1 inclusive (N-w windows total).
    """
    if any(c not in "01" for c in seq):
        raise ValueError("seq must be a binary string of '0'/'1'")
    if w < 1:
        raise ValueError("w must be >= 1")

    n = len(seq)
    if n < w + 1:
        return (float("inf"), 0, 0)

    n_windows = n - w
    w_counts = Counter(seq[i : i + w] for i in range(n_windows))
    w1_counts = Counter(seq[i : i + w + 1] for i in range(n_windows))

    def n_c_2(x: int) -> int:
        return x * (x - 1) // 2

    b = sum(n_c_2(c) for c in w_counts.values())
    a = sum(n_c_2(c) for c in w1_counts.values())

    if b == 0 or a == 0:
        return (float("inf"), a, b)
    return (-math.log(a / b), a, b)


def det_bareiss(matrix: List[List[int]]) -> int:
    """
    Fraction-free exact determinant via Bareiss algorithm.
    Works well for integer matrices of modest size.
    """
    n = len(matrix)
    if n == 0:
        return 1

    m = [row[:] for row in matrix]
    sign = 1
    pivot_prev = 1

    for k in range(n - 1):
        if m[k][k] == 0:
            swap_row = None
            for i in range(k + 1, n):
                if m[i][k] != 0:
                    swap_row = i
                    break
            if swap_row is None:
                return 0
            m[k], m[swap_row] = m[swap_row], m[k]
            sign *= -1

        pivot = m[k][k]
        for i in range(k + 1, n):
            for j in range(k + 1, n):
                numer = m[i][j] * pivot - m[i][k] * m[k][j]
                if pivot_prev != 1:
                    numer //= pivot_prev
                m[i][j] = numer

        for i in range(k + 1, n):
            m[i][k] = 0
        pivot_prev = pivot

    return sign * m[n - 1][n - 1]

from itertools import product
import unittest

from bruijnmeth import BinaryDeBruijn


def distribution_from_sequence(seq: str, w: int) -> dict[int, int]:
    dist: dict[int, int] = {}
    for i in range(len(seq) - w):
        k = int(seq[i : i + w + 1], 2)
        dist[k] = dist.get(k, 0) + 1
    return dist


def brute_force_distribution_counts(
    w: int, n: int
) -> dict[tuple[tuple[int, int], ...], int]:
    """
    For fixed sequence length n, map each (w+1)-mer distribution to
    the number of binary strings with that distribution.
    """
    counts: dict[tuple[tuple[int, int], ...], int] = {}
    for bits in product("01", repeat=n):
        seq = "".join(bits)
        key = tuple(sorted(distribution_from_sequence(seq, w).items()))
        counts[key] = counts.get(key, 0) + 1
    return counts


class CountingTests(unittest.TestCase):
    def test_count_linear_sequences_matches_bruteforce(self) -> None:
        for w, max_n in [(1, 4), (1, 8), (2, 4), (2, 8), (3, 8), (4, 8)]:
            for n in range(w + 1, max_n + 1):
                for dist_key, expected in brute_force_distribution_counts(w, n).items():
                    graph = BinaryDeBruijn(w=w, dist_w1=dict(dist_key))
                    self.assertTrue(graph.check_exists_linear().exists)
                    self.assertEqual(
                        graph.count_linear_sequences(distinguishable_edges=False),
                        expected,
                    )

    def test_count_linear_sequences_for_empty_distribution(self) -> None:
        graph = BinaryDeBruijn(w=4, dist_w1={})
        self.assertEqual(graph.count_linear_sequences(distinguishable_edges=False), 16)
        self.assertEqual(graph.count_linear_sequences(distinguishable_edges=True), 16)

    def test_dist_accepts_mixed_int_and_bitstring_keys(self) -> None:
        dist_int = {1: 2, 2: 1, 7: 3}
        dist_mixed = {"001": 2, 2: 1, "111": 3}

        graph_int = BinaryDeBruijn(w=2, dist_w1=dist_int)
        graph_mixed = BinaryDeBruijn(w=2, dist_w1=dist_mixed)

        self.assertEqual(graph_mixed.dist, graph_int.dist)
        self.assertEqual(
            graph_mixed.count_linear_sequences(False),
            graph_int.count_linear_sequences(False),
        )

    def test_dist_coalesces_equivalent_int_and_bitstring_keys(self) -> None:
        graph = BinaryDeBruijn(w=2, dist_w1={1: 2, "001": 3})
        self.assertEqual(graph.dist, {1: 5})

    def test_dist_rejects_invalid_bitstring_key(self) -> None:
        with self.assertRaises(ValueError):
            BinaryDeBruijn(w=2, dist_w1={"01": 1})
        with self.assertRaises(ValueError):
            BinaryDeBruijn(w=2, dist_w1={"01x": 1})

    def test_dist_rejects_invalid_key_type(self) -> None:
        with self.assertRaises(TypeError):
            BinaryDeBruijn(w=2, dist_w1={(0, 1, 0): 1})

import unittest

from bruijnmeth import BinaryDeBruijn


def distribution_from_sequence(seq: str, w: int) -> dict[int, int]:
    dist: dict[int, int] = {}
    for i in range(len(seq) - w):
        k = int(seq[i : i + w + 1], 2)
        dist[k] = dist.get(k, 0) + 1
    return dist


class GenerationTests(unittest.TestCase):
    def test_generate_sequences_matches_requested_distribution_trail_case(self) -> None:
        dist = {int("00", 2): 1, int("01", 2): 1}
        graph = BinaryDeBruijn(w=1, dist_w1=dist)
        seqs = graph.generate_sequences(k=10)
        self.assertEqual(seqs, ["001"])

    def test_generate_sequences_collects_all_small_circuit_linearizations(self) -> None:
        dist = {int("01", 2): 1, int("10", 2): 1, int("11", 2): 1}
        graph = BinaryDeBruijn(w=1, dist_w1=dist)
        expected_count = graph.count_linear_sequences(distinguishable_edges=False)
        seqs = graph.generate_sequences(k=expected_count, seed=3)

        self.assertEqual(len(seqs), expected_count)
        self.assertEqual(len(set(seqs)), expected_count)
        for seq in seqs:
            self.assertEqual(distribution_from_sequence(seq, w=1), dist)

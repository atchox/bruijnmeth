import math
import unittest

from bruijnmeth import sample_entropy_binary_exact


class EntropyTests(unittest.TestCase):
    def test_sample_entropy_binary_exact_basic_case(self) -> None:
        sampen, a, b = sample_entropy_binary_exact("01010", w=2)
        self.assertEqual(a, 1)
        self.assertEqual(b, 1)
        self.assertTrue(math.isclose(sampen, 0.0))

    def test_sample_entropy_binary_exact_returns_inf_when_no_matches(self) -> None:
        sampen, a, b = sample_entropy_binary_exact("01", w=1)
        self.assertTrue(math.isinf(sampen))
        self.assertEqual(a, 0)
        self.assertEqual(b, 0)

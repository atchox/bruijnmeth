from __future__ import annotations

from bruijnmeth import BinaryDeBruijn, sample_entropy_binary_exact

if __name__ == "__main__":
    dist = {
        "000": 1,
        "001": 1,
        "010": 2,
        "011": 2,
        "100": 1,
        "101": 2,
        "110": 1,
        "111": 2,
    }

    g = BinaryDeBruijn(w=2, dist_w1=dist)
    ex = g.check_exists_linear()
    print(ex)
    print("Count (indistinguishable):", g.count_linear_sequences(False))
    print("Count (distinguishable):  ", g.count_linear_sequences(True))

    seqs = g.generate_sequences(k=10, seed=42)
    print("Generated sequences:")
    for s in seqs:
        print(" ", s, " ", len(s), " ", sample_entropy_binary_exact(s + "0", 2))

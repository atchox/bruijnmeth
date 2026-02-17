from __future__ import annotations

from pathlib import Path
from typing import Dict, Iterable, Tuple

from bruijnmeth import BinaryDeBruijn
import polars as pl

# Three 2-mer distributions for w=1.
DISTRIBUTIONS: dict[str, Dict[str, int]] = {
    "dist_a": {"00": 8, "01": 7, "10": 7, "11": 7},
    "dist_b": {"00": 4, "01": 10, "10": 10, "11": 5},
    "dist_c": {"00": 12, "01": 3, "10": 3, "11": 11},
}

CHROMOSOME = "chrBr"
N_SAMPLES_PER_DISTRIBUTION = 3
OUT_DIR = Path("gen")


def total_edges(dist: Dict[str, int]) -> int:
    return sum(dist.values())


def write_reference(path: Path, length: int) -> None:
    df = pl.DataFrame(
        {"chr": [CHROMOSOME] * length, "position": list(range(1, length + 1))}
    )
    df.write_csv(path, separator="\t", include_header=False)


def write_annotation(path: Path, length: int) -> None:
    df = pl.DataFrame({"chr": [CHROMOSOME], "start": [1], "end": [length + 1]})
    df.write_csv(path, separator="\t", include_header=False)


def sequence_to_rows(seq: str) -> Iterable[Tuple[int, int, int, int]]:
    # (position, methylated_reads, total_reads, rate)
    for pos, bit in enumerate(seq, start=1):
        rate = int(bit)
        yield pos, rate, 1, rate


def write_cell_file(path: Path, seq: str) -> None:
    rows = list(sequence_to_rows(seq))
    df = pl.DataFrame(
        {
            "chr": [CHROMOSOME] * len(rows),
            "position": [r[0] for r in rows],
            "methylated_reads": [r[1] for r in rows],
            "total_reads": [r[2] for r in rows],
            "rate": [r[3] for r in rows],
        }
    )
    df.write_csv(path, separator="\t", include_header=False)


if __name__ == "__main__":
    OUT_DIR.mkdir(parents=True, exist_ok=True)

    lengths = {name: total_edges(dist) + 1 for name, dist in DISTRIBUTIONS.items()}
    unique_lengths = set(lengths.values())

    if len(unique_lengths) != 1:
        raise ValueError(f"Distributions do not imply the same length: {lengths}")

    common_length = unique_lengths.pop()
    write_reference(OUT_DIR / "reference.tsv", common_length)
    write_annotation(OUT_DIR / "annotation.tsv", common_length)

    metadata_rows: list[dict[str, str]] = []
    cell_idx = 1
    for name, dist in DISTRIBUTIONS.items():
        g = BinaryDeBruijn(w=1, dist_w1=dist)
        ex = g.check_exists_linear()
        if not ex.exists:
            raise ValueError(f"Distribution {name} is not realizable: {ex.reason}")

        seqs = g.generate_sequences(k=N_SAMPLES_PER_DISTRIBUTION, seed=42)
        if len(seqs) != N_SAMPLES_PER_DISTRIBUTION:
            raise ValueError(
                f"Distribution {name} yielded {len(seqs)} samples; expected {N_SAMPLES_PER_DISTRIBUTION}."
            )

        dist_dir = OUT_DIR / name
        dist_dir.mkdir(parents=True, exist_ok=True)

        for seq in seqs:
            cell_id = f"cell_{cell_idx:04d}"
            cell_filename = f"{cell_id}.tsv"
            cell_rel_path = Path(name) / cell_filename

            write_cell_file(OUT_DIR / cell_rel_path, seq)
            metadata_rows.append(
                {
                    "cell_id": cell_id,
                    "cluster_id": name,
                    "path": cell_rel_path.as_posix(),
                }
            )
            cell_idx += 1

    metadata_df = pl.DataFrame(metadata_rows)
    metadata_df.write_csv(
        OUT_DIR / "metadata.tsv", separator="\t", include_header=False
    )

    print(f"Wrote data to {OUT_DIR.resolve()}")

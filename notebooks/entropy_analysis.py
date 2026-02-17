from __future__ import annotations

import marimo

__generated_with = "0.19.11"
app = marimo.App(width="medium")


@app.cell
def _():
    import marimo as mo
    import matplotlib.pyplot as plt
    import polars as pl
    import random

    from bruijnmeth import BinaryDeBruijn, sample_entropy_binary_exact

    distributions: dict[str, dict[str, int]] = {
        "dist_a": {"00": 8, "01": 7, "10": 7, "11": 7},
        "dist_b": {"00": 4, "01": 10, "10": 10, "11": 5},
        "dist_c": {"00": 12, "01": 3, "10": 3, "11": 11},
    }
    return (
        BinaryDeBruijn,
        distributions,
        mo,
        pl,
        plt,
        random,
        sample_entropy_binary_exact,
    )


@app.cell
def _(mo):
    mo.md(
        """
    ## Entropy Analysis (w=1 Distributions)

    This notebook:
    - samples sequences from three fixed 2-mer distributions
    - computes sample entropy for each sampled sequence
    - plots entropy by distribution
    """
    )
    return


@app.cell
def _(mo):
    sample_count = mo.ui.slider(
        start=1, stop=1000, step=10, value=50, label="Samples per distribution"
    )
    entropy_w = mo.ui.slider(start=1, stop=6, step=1, value=2, label="Entropy w")
    seed = mo.ui.slider(start=0, stop=10_000, step=1, value=42, label="Base seed")

    controls = mo.hstack([sample_count, entropy_w, seed], justify="space-between")
    controls
    return entropy_w, sample_count, seed


@app.cell
def _(
    BinaryDeBruijn,
    distributions,
    entropy_w,
    pl,
    sample_count,
    sample_entropy_binary_exact,
    seed,
):
    requested = int(sample_count.value)
    entropy_window = int(entropy_w.value)
    base_seed = int(seed.value)

    rows: list[dict[str, object]] = []
    status_rows: list[dict[str, object]] = []

    for i, (dist_name, dist) in enumerate(distributions.items()):
        graph = BinaryDeBruijn(w=1, dist_w1=dist)
        exists = graph.check_exists_linear()
        if not exists.exists:
            raise ValueError(
                f"{dist_name} has no realizable sequences: {exists.reason}"
            )

        # Offset seed per distribution so reruns are deterministic but not identical between groups.
        seqs = graph.generate_sequences(k=requested, seed=base_seed + i)
        status_rows.append(
            {
                "distribution": dist_name,
                "requested_samples": requested,
                "generated_samples": len(seqs),
                "count_linear_sequences": graph.count_linear_sequences(False),
            }
        )

        for j, seq in enumerate(seqs, start=1):
            sampen, a, b = sample_entropy_binary_exact(seq, entropy_window)
            rows.append(
                {
                    "distribution": dist_name,
                    "sample_index": j,
                    "sequence": seq,
                    "length": len(seq),
                    "entropy_w": entropy_window,
                    "sampen": float(sampen),
                    "A": int(a),
                    "B": int(b),
                }
            )

    entropy_df = pl.DataFrame(rows)
    status_df = pl.DataFrame(status_rows)
    return entropy_df, status_df


@app.cell
def _(entropy_df, mo, status_df):
    mo.vstack(
        [
            mo.md("### Generation Status"),
            status_df,
            mo.md("### Sample-Level Entropy Table"),
            entropy_df,
        ]
    )
    return


@app.cell
def _(entropy_df, pl, plt, random):
    finite = entropy_df.filter(pl.col("sampen").is_finite())

    fig, ax = plt.subplots(figsize=(8, 4))
    if finite.height == 0:
        ax.text(0.5, 0.5, "No finite entropy values.", ha="center", va="center")
        ax.set_axis_off()
    else:
        groups = sorted(finite.get_column("distribution").unique().to_list())
        data: list[list[float]] = [
            finite.filter(pl.col("distribution") == g).get_column("sampen").to_list()
            for g in groups
        ]

        ax.boxplot(data, tick_labels=groups, showfliers=False)

        rng = random.Random(0)
        for x, values in enumerate(data, start=1):
            jitter = [x + (rng.random() - 0.5) * 0.16 for _ in values]
            ax.scatter(jitter, values, s=18, alpha=0.7)

        ax.set_xlabel("Distribution")
        ax.set_ylabel("Sample Entropy")
        ax.set_title("Sample Entropy by Distribution")

    fig.tight_layout()
    fig
    return


if __name__ == "__main__":
    app.run()

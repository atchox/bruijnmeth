# bruijnmeth

`bruijnmeth` provides utilities for binary de Bruijn multigraphs derived from
fixed methylation w-mer count distributions.

Core capabilities:

- feasibility checks for realizable linear sequences
- exact counting of realizable linear sequences
- random generation of valid sequences
- exact binary sample entropy helpers

## Prerequisites

- Python 3.10+
- [`uv`](https://docs.astral.sh/uv/)

## Development Setup

Sync the project with the dependency groups you need:

```bash
# Lint/format tooling
uv sync --group dev

# Notebook + analysis tooling
uv sync --group analysis

# Or install both groups at once
uv sync --all-groups
```

## Running Analyses

Run the basic library example:

```bash
uv run scripts/example.py
```

Generate synthetic tabular test data under `gen/` compatible with [yamet](https://www.github.com/imallona/yamet):

```bash
uv run --group analysis scripts/yamet_test_data.py
```

`marimo` notebooks can be run with

```bash
uv run --group analysis marimo run notebooks/entropy_analysis.py
```

## Linting And Formatting

```bash
uv run --group dev ruff check --fix --force-exclude .
uv run --group dev ruff format .
```

## Test Suite

The test suite uses the standard library `unittest`:

```bash
uv run python -m unittest discover -s tests -p '*.py' -v
```

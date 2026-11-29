# ReShuffle

Core experiment code for **ReShuffle: Reusable Edge Feedback for Triangle Counting under Shuffle Differential Privacy**.

The package uses the analyzer-level simulation kernels from the study. It includes full-feedback ReShuffle (ReShuffle-F), sampled-feedback ReShuffle (ReShuffle-S), and the study's GenShuffle comparison (GenShuffle-R, with `q=1` and `m=n`). The simulation takes a complete graph and uses seeded randomness for repeatable Monte Carlo trials.

## Run an experiment

With Python 3.12, run these commands from the repository root.

```sh
python -m pip install -r requirements.txt
python -m reshuffle --trials 30
```

The output reports the true triangle count, empirical RMSE and MAE, and exact variance for each estimator.

This example uses settings from the controlled experiment. It runs one graph with a user-selectable seed.

```sh
python -m reshuffle --family random_regular --n 500 --alpha 0.4 --epsilon 2 --rho 0.5 --trials 30
```

The reported privacy budgets are 0.5, 1, 2, and 3. The synthetic graph choices are `random_regular`, `clustered_bounded`, `disjoint_clique_like`, and `bipartite_high_common_neighbor`. The default split is equal. Use `--epsilon 2 --split 0.50 0.35 0.15 --rho 0.5` for the common-rate allocation. Use `--help` for all arguments.

For a public graph, supply a whitespace-delimited edge list with two integer labels per line. The loader accepts gzip files and SNAP-style comments. It removes duplicate undirected edges and self-loops while retaining their vertices. Supply `--vertices` when the total vertex count includes isolated vertices absent from the file. The benchmark datasets are available from [SNAP](https://snap.stanford.edu/data/).

```sh
python -m reshuffle --edges ./data/ca-GrQc.txt.gz --rho 1 --epsilon 2 --trials 300
```

## Repository contents

- `reshuffle/kernels.py` contains the experiment estimators and variance formulas.
- `reshuffle/graph.py`, `profile.py`, and `synthetic.py` handle graph statistics and generators.
- `reshuffle/privacy.py` and `noise.py` define budget allocation and the noise laws.
- `tests/` checks graph statistics, noise moments, and estimator behavior.

The release covers the core simulators and representative experiments. Recreating every paper table and figure requires the original batch runs, WedgeShuffle artifacts, and analysis pipeline.

The GenShuffle comparison implements the estimator described by Juanru Fang and Ke Yi, *Counting Subgraphs under Shuffle Differential Privacy*, ACM CCS 2025, [doi:10.1145/3719027.3765047](https://doi.org/10.1145/3719027.3765047).

```sh
python -m pip install -r requirements-dev.txt
python -m pytest -q
```

Distributed under the [MIT License](LICENSE).

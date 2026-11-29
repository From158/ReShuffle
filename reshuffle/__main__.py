"""Run the paper's triangle-counting estimators on one graph."""

import argparse
import gzip
import json
import math
from pathlib import Path
from statistics import fmean

from .graph import UndirectedGraph
from .kernels import run_ccs25_pf_aggregate, run_ours_aggregate
from .privacy import PrivacyBudget
from .profile import build_graph_profile
from .synthetic import FAMILIES, SyntheticSpec, generate_formal_synthetic, stable_seed


def load_edge_list(path: Path, n: int | None) -> UndirectedGraph:
    """Remap integer labels and remove self-loops and duplicate edges."""
    open_text = gzip.open if path.suffix == ".gz" else open
    edges = set()
    vertices = set()
    with open_text(path, "rt", encoding="utf-8") as stream:
        for number, line in enumerate(stream, start=1):
            fields = line.partition("#")[0].split()
            if not fields:
                continue
            if len(fields) != 2:
                raise ValueError(f"{path}:{number}: expected two integer vertex labels")
            try:
                u, v = map(int, fields)
            except ValueError as exc:
                raise ValueError(f"{path}:{number}: expected two integer vertex labels") from exc
            vertices.update((u, v))
            if u != v:
                edges.add((min(u, v), max(u, v)))

    # A supplied vertex count preserves isolated vertices absent from the list.
    if n is not None and n < len(vertices):
        raise ValueError("--vertices cannot be smaller than the number of distinct labels")
    indices = {label: i for i, label in enumerate(sorted(vertices))}
    return UndirectedGraph.from_edges(
        len(vertices) if n is None else n, ((indices[u], indices[v]) for u, v in edges)
    )


def run_comparison(args: argparse.Namespace) -> dict:
    if args.edges is None:
        spec = SyntheticSpec(args.family, args.n, args.alpha, args.seed)
        graph = generate_formal_synthetic(spec)
        degree_cap = spec.requested_degree
    else:
        graph = load_edge_list(args.edges, args.vertices)
        degree_cap = graph.max_degree
    if args.degree_cap is not None:
        degree_cap = args.degree_cap
    if graph.n < 2 or not graph.max_degree <= degree_cap < graph.n:
        raise ValueError("the graph needs n >= 2 and max_degree <= degree_cap < n")
    if args.trials < 1 or not 0 < args.rho <= 1:
        raise ValueError("--trials must be positive and --rho must lie in (0, 1]")

    profile = build_graph_profile(graph)
    delta = 1 / graph.n**2
    budget = PrivacyBudget(args.epsilon, delta, *args.split)
    results = {}
    settings = [("ReShuffle-F", 1.0), ("GenShuffle-R", None)]
    if args.rho < 1:
        settings.insert(1, ("ReShuffle-S", args.rho))
    seeds = [stable_seed(args.seed, "trial", i) for i in range(args.trials)]

    for name, rho in settings:
        estimates = []
        for seed in seeds:
            if rho is None:
                result = run_ccs25_pf_aggregate(
                    profile, epsilon_total=args.epsilon, delta_total=delta,
                    public_degree=degree_cap, q=1.0, seed=seed,
                )
            else:
                # The paper's full and sampled feedback settings both use tau=1.
                method = "T-MR1c" if rho == 1 else "T-MR2a"
                result = run_ours_aggregate(
                    profile, budget, method=method, public_degree=degree_cap,
                    rho=rho, tau=1.0, seed=seed,
                )
            estimates.append(result.estimate)
        errors = [estimate - profile.triangle_count for estimate in estimates]
        results[name] = {
            "rho": rho,
            "mean_estimate": fmean(estimates),
            "rmse": math.sqrt(fmean(error * error for error in errors)),
            "mae": fmean(abs(error) for error in errors),
            "exact_variance": result.theorem_variance,
        }
    return {
        "vertices": graph.n, "edges": graph.m, "public_degree_cap": degree_cap,
        "triangles": profile.triangle_count, "epsilon": args.epsilon,
        "delta": delta, "split": args.split, "trials": args.trials, "seed": args.seed,
        "methods": results,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--family", choices=FAMILIES, default="disjoint_clique_like")
    parser.add_argument("--n", type=int, default=100, help="synthetic graph size")
    parser.add_argument("--alpha", type=float, default=0.4, help="synthetic graph degree exponent")
    parser.add_argument("--edges", type=Path, help="read a plain or gzipped integer edge list")
    parser.add_argument("--vertices", type=int, help="vertex count for an edge list with implicit isolates")
    parser.add_argument("--degree-cap", type=int, help="override the public degree cap")
    parser.add_argument("--epsilon", type=float, default=2.0)
    parser.add_argument("--rho", type=float, default=0.5)
    parser.add_argument("--split", type=float, nargs=3, default=(1/3, 1/3, 1/3), metavar=("A", "B", "C"))
    parser.add_argument("--trials", type=int, default=30)
    parser.add_argument("--seed", type=int, default=2026)
    args = parser.parse_args()
    if args.vertices is not None and args.edges is None:
        parser.error("--vertices requires --edges")
    try:
        result = run_comparison(args)
    except (OSError, ValueError) as exc:
        parser.error(str(exc))
    print(json.dumps(result, indent=2, allow_nan=False))


if __name__ == "__main__":
    main()

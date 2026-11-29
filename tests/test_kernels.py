"""Statistical and structural checks for the released experiment kernels."""

import math

import numpy as np

from reshuffle.graph import UndirectedGraph
from reshuffle.privacy import PrivacyBudget
from reshuffle.profile import build_graph_profile, build_grouped_graph_profile
from reshuffle.synthetic import FAMILIES, SyntheticSpec, generate_formal_synthetic
from reshuffle.kernels import ccs25_variance_components, run_ccs25_pf_aggregate, run_ours_aggregate

def single_triangle(n: int = 5) -> UndirectedGraph:
    if n < 3:
        raise ValueError("single_triangle requires n >= 3")
    return UndirectedGraph.from_edges(n, [(0, 1), (1, 2), (0, 2)])

def test_sparse_profile_matches_dense_graph_statistics() -> None:
    graph = generate_formal_synthetic(
        SyntheticSpec("random_regular", 30, 0.40, 1234)
    )
    profile = build_graph_profile(graph)
    dense = graph.all_pair_common_neighbor_counts()
    assert profile.sum_common_neighbors == sum(dense.values())
    assert profile.sum_common_neighbors_squared == sum(value * value for value in dense.values())
    assert profile.triangle_count == graph.triangle_count_forward()
    assert profile.wedge_count == graph.wedge_count


def test_all_formal_generators_respect_requested_degree() -> None:
    for index, family in enumerate(FAMILIES):
        spec = SyntheticSpec(family, 50, 0.40, 100 + index)
        graph = generate_formal_synthetic(spec)
        graph.validate()
        assert graph.max_degree <= spec.requested_degree
        build_graph_profile(graph).validate()


def test_formal_reductions_are_exact_under_shared_seed() -> None:
    graph = single_triangle(6)
    profile = build_graph_profile(graph)
    budget = PrivacyBudget()
    kwargs = dict(profile=profile, budget=budget, public_degree=2, seed=91)
    first = run_ours_aggregate(method="T-MR1c", rho=1.0, tau=1.0, **kwargs)
    second = run_ours_aggregate(method="T-MR2a", rho=1.0, tau=1.0, **kwargs)
    third = run_ours_aggregate(method="T-MR2b", rho=1.0, tau=1.0, **kwargs)
    assert first.estimate == second.estimate == third.estimate
    assert first.theorem_variance == second.theorem_variance == third.theorem_variance
    assert first.communication == second.communication == third.communication


def test_formal_ours_monte_carlo_matches_mean_and_variance() -> None:
    graph = single_triangle(6)
    profile = build_graph_profile(graph)
    budget = PrivacyBudget()
    values = np.asarray(
        [
            run_ours_aggregate(
                profile,
                budget,
                method="T-MR1c",
                public_degree=2,
                rho=1.0,
                tau=1.0,
                seed=seed,
            ).estimate
            for seed in range(1200)
        ]
    )
    theory = run_ours_aggregate(
        profile,
        budget,
        method="T-MR1c",
        public_degree=2,
        rho=1.0,
        tau=1.0,
        seed=5000,
    ).theorem_variance
    assert abs(values.mean() - 1.0) <= 6.0 * math.sqrt(theory / len(values))
    relative_variance_error = abs(values.var(ddof=1) / theory - 1.0)
    assert relative_variance_error <= 6.0 * math.sqrt(2.0 / (len(values) - 1))


def test_ccs25_aggregate_kernel_matches_its_exact_moments() -> None:
    graph = single_triangle(6)
    profile = build_graph_profile(graph)
    components, _privacy = ccs25_variance_components(
        profile,
        epsilon_total=2.0,
        delta_total=1e-6,
        public_degree=2,
        q=1.0,
    )
    values = np.asarray(
        [
            run_ccs25_pf_aggregate(
                profile,
                epsilon_total=2.0,
                delta_total=1e-6,
                public_degree=2,
                q=1.0,
                seed=seed,
            ).estimate
            for seed in range(1200)
        ]
    )
    theory = components["total"]
    assert abs(values.mean() - 1.0) <= 6.0 * math.sqrt(theory / len(values))
    relative_variance_error = abs(values.var(ddof=1) / theory - 1.0)
    assert relative_variance_error <= 6.0 * math.sqrt(2.0 / (len(values) - 1))


def test_grouped_profile_partitions_pair_universe() -> None:
    graph = generate_formal_synthetic(
        SyntheticSpec("clustered_bounded", 30, 0.40, 23)
    )
    grouped = build_grouped_graph_profile(graph)
    grouped.validate()
    assert grouped.graph == build_graph_profile(graph)
    assert sum(
        item.count
        for classes in grouped.group_pair_classes
        for item in classes
    ) == math.comb(graph.n, 2)


def test_ccs25_grouped_aggregate_matches_exact_moments() -> None:
    graph = single_triangle(6)
    grouped = build_grouped_graph_profile(graph)
    components, _privacy = ccs25_variance_components(
        grouped.graph,
        epsilon_total=2.0,
        delta_total=1e-6,
        public_degree=2,
        q=1.0,
        groups_m=1,
        grouped_profile=grouped,
    )
    values = np.asarray(
        [
            run_ccs25_pf_aggregate(
                grouped.graph,
                epsilon_total=2.0,
                delta_total=1e-6,
                public_degree=2,
                q=1.0,
                groups_m=1,
                grouped_profile=grouped,
                seed=seed,
            ).estimate
            for seed in range(2400)
        ]
    )
    theory = components["total"]
    assert abs(values.mean() - 1.0) <= 6.0 * math.sqrt(theory / len(values))
    relative_variance_error = abs(values.var(ddof=1) / theory - 1.0)
    assert relative_variance_error <= 6.0 * math.sqrt(2.0 / (len(values) - 1))

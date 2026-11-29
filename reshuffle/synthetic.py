"""The four synthetic graph families in the controlled experiment."""

from __future__ import annotations

import hashlib
import math
from dataclasses import dataclass
from itertools import combinations

import networkx as nx

from .graph import Edge, UndirectedGraph


FAMILIES = (
    "random_regular",
    "clustered_bounded",
    "disjoint_clique_like",
    "bipartite_high_common_neighbor",
)


@dataclass(frozen=True, slots=True)
class SyntheticSpec:
    family: str
    n: int
    alpha: float
    graph_seed: int

    @property
    def requested_degree(self) -> int:
        return min(self.n - 1, max(1, round(self.n**self.alpha)))


def stable_seed(base_seed: int, *parts: object) -> int:
    payload = "|".join([str(base_seed), *(str(part) for part in parts)])
    return int.from_bytes(hashlib.sha256(payload.encode("utf-8")).digest()[:4], "big")


def generate_formal_synthetic(spec: SyntheticSpec) -> UndirectedGraph:
    if spec.family not in FAMILIES:
        raise ValueError(f"unknown synthetic family: {spec.family}")
    if spec.n < 4:
        raise ValueError("formal synthetic graphs require n >= 4")
    if not 0.0 < spec.alpha < 0.5:
        raise ValueError("formal theorem-aware alpha must lie in (0, 1/2)")
    degree = spec.requested_degree
    if spec.family == "random_regular":
        return _random_regular(spec.n, degree, spec.graph_seed)
    if spec.family == "clustered_bounded":
        return _clustered_bounded(spec.n, degree)
    if spec.family == "disjoint_clique_like":
        return _disjoint_cliques(spec.n, degree)
    return _bipartite_blocks(spec.n, degree)


def _random_regular(n: int, degree_bound: int, seed: int) -> UndirectedGraph:
    degree = min(degree_bound, n - 1)
    if (n * degree) % 2:
        degree -= 1
    if degree <= 0:
        return UndirectedGraph.from_edges(n, [])
    graph = nx.random_regular_graph(degree, n, seed=seed)
    result = UndirectedGraph.from_edges(n, graph.edges())
    _assert_degree_bound(result, degree_bound)
    return result


def _blocks(n: int, block_size: int) -> list[list[int]]:
    return [list(range(start, min(n, start + block_size))) for start in range(0, n, block_size)]


def _clustered_bounded(n: int, degree_bound: int) -> UndirectedGraph:
    """A chain of dense clusters with at most one external edge per connector."""

    cluster_size = max(2, degree_bound)
    blocks = _blocks(n, cluster_size)
    edges: set[Edge] = set()
    for block in blocks:
        edges.update((left, right) for left, right in combinations(block, 2))
    for index in range(len(blocks) - 1):
        left_block = blocks[index]
        right_block = blocks[index + 1]
        left = left_block[-1]
        right = right_block[0]
        if left != right:
            edges.add((min(left, right), max(left, right)))
    result = UndirectedGraph.from_edges(n, sorted(edges))
    _assert_degree_bound(result, degree_bound)
    return result


def _disjoint_cliques(n: int, degree_bound: int) -> UndirectedGraph:
    edges: list[Edge] = []
    for block in _blocks(n, degree_bound + 1):
        edges.extend(combinations(block, 2))
    result = UndirectedGraph.from_edges(n, edges)
    _assert_degree_bound(result, degree_bound)
    return result


def _bipartite_blocks(n: int, degree_bound: int) -> UndirectedGraph:
    edges: list[Edge] = []
    block_size = max(2, 2 * degree_bound)
    for block in _blocks(n, block_size):
        split = min(degree_bound, math.ceil(len(block) / 2))
        left = block[:split]
        right = block[split:]
        edges.extend((u, v) for u in left for v in right)
    result = UndirectedGraph.from_edges(n, edges)
    _assert_degree_bound(result, degree_bound)
    return result


def _assert_degree_bound(graph: UndirectedGraph, degree_bound: int) -> None:
    if graph.max_degree > degree_bound:
        raise AssertionError(
            f"generator escaped requested degree bound: {graph.max_degree}>{degree_bound}"
        )

"""Sparse sufficient statistics for formal synthetic experiments.

The protocol estimators depend on a pair only through its true edge bit and
common-neighbor count.  Collapsing pairs into ``(x_e, c_e)`` classes preserves
the exact estimator distribution while avoiding an unnecessary dense pair
table.  Logical communication is still counted over all ``binom(n, 2)`` pairs.
"""

from __future__ import annotations

import hashlib
from collections import Counter
from dataclasses import dataclass
from math import comb

from .graph import Edge, UndirectedGraph


@dataclass(frozen=True, slots=True)
class PairClass:
    edge_bit: int
    common_neighbors: int
    count: int


@dataclass(frozen=True, slots=True)
class GraphProfile:
    n: int
    m: int
    max_degree: int
    average_degree: float
    triangle_count: int
    wedge_count: int
    sum_common_neighbors: int
    sum_common_neighbors_squared: int
    positive_common_neighbor_pairs: int
    total_pairs: int
    graph_sha256: str
    pair_classes: tuple[PairClass, ...]

    def validate(self) -> None:
        if sum(item.count for item in self.pair_classes) != self.total_pairs:
            raise AssertionError("pair-class counts do not cover the full pair universe")
        if sum(
            item.count * item.common_neighbors for item in self.pair_classes
        ) != self.sum_common_neighbors:
            raise AssertionError("pair-class first moment is inconsistent")
        if sum(
            item.count * item.common_neighbors**2 for item in self.pair_classes
        ) != self.sum_common_neighbors_squared:
            raise AssertionError("pair-class second moment is inconsistent")
        edge_count = sum(
            item.count for item in self.pair_classes if item.edge_bit == 1
        )
        if edge_count != self.m:
            raise AssertionError("pair-class edge count is inconsistent")
        if self.sum_common_neighbors != self.wedge_count:
            raise AssertionError("sum_e c_e must equal the number of centered wedges")
        if sum(
            item.count * item.common_neighbors
            for item in self.pair_classes
            if item.edge_bit == 1
        ) != 3 * self.triangle_count:
            raise AssertionError("sum over edge closing coordinates must equal 3T")


@dataclass(frozen=True, slots=True)
class GroupedGraphProfile:
    """Exact CCS25 ``(u+v) mod n`` group sufficient statistics.

    The outer tuple is indexed by the public group identifier.  Each inner
    tuple is a complete ``(x_e, c_e)`` histogram for that group, including
    zero-common-neighbor pairs.  This keeps grouped GenShuffle simulation
    aggregate-equivalent without materializing all ``binom(n, 2)`` pairs.
    """

    graph: GraphProfile
    group_pair_classes: tuple[tuple[PairClass, ...], ...]
    group_signals: tuple[int, ...]

    def validate(self) -> None:
        if len(self.group_pair_classes) != self.graph.n:
            raise AssertionError("there must be exactly n CCS25 pair groups")
        if len(self.group_signals) != self.graph.n:
            raise AssertionError("group signal vector must have length n")
        flattened = Counter()
        for group_index, classes in enumerate(self.group_pair_classes):
            signal = 0
            for item in classes:
                if item.count < 0:
                    raise AssertionError("group class count cannot be negative")
                flattened[(item.edge_bit, item.common_neighbors)] += item.count
                signal += item.count * item.edge_bit * item.common_neighbors
            if signal != self.group_signals[group_index]:
                raise AssertionError("group triangle signal is inconsistent")
        expected = Counter(
            {
                (item.edge_bit, item.common_neighbors): item.count
                for item in self.graph.pair_classes
            }
        )
        if flattened != expected:
            raise AssertionError("group classes do not partition the pair universe")
        if sum(self.group_signals) != 3 * self.graph.triangle_count:
            raise AssertionError("group signals must sum to the triangle multiplicity")


def graph_sha256(graph: UndirectedGraph) -> str:
    digest = hashlib.sha256()
    digest.update(f"n={graph.n}\n".encode("ascii"))
    for left, right in graph.edges:
        digest.update(f"{left},{right}\n".encode("ascii"))
    return digest.hexdigest().upper()


def build_graph_profile(graph: UndirectedGraph) -> GraphProfile:
    """Build an exact sparse common-neighbor histogram in ``O(wedges)`` work."""

    graph.validate()
    positive_counts: Counter[Edge] = Counter()
    for _center, closing_pair in graph.centered_wedges():
        positive_counts[closing_pair] += 1

    edge_set = graph.edge_set
    class_counts: Counter[tuple[int, int]] = Counter()
    positive_edges = 0
    positive_nonedges = 0
    for pair, common_neighbors in positive_counts.items():
        edge_bit = int(pair in edge_set)
        class_counts[(edge_bit, common_neighbors)] += 1
        if edge_bit:
            positive_edges += 1
        else:
            positive_nonedges += 1

    total_pairs = graph.n * max(graph.n - 1, 0) // 2
    zero_edges = graph.m - positive_edges
    zero_nonedges = total_pairs - graph.m - positive_nonedges
    if zero_edges:
        class_counts[(1, 0)] += zero_edges
    if zero_nonedges:
        class_counts[(0, 0)] += zero_nonedges

    pair_classes = tuple(
        PairClass(edge_bit=edge_bit, common_neighbors=common_neighbors, count=count)
        for (edge_bit, common_neighbors), count in sorted(class_counts.items())
    )
    sum_c = sum(value for value in positive_counts.values())
    sum_c2 = sum(value * value for value in positive_counts.values())
    triangle_count = sum(
        value for pair, value in positive_counts.items() if pair in edge_set
    ) // 3
    profile = GraphProfile(
        n=graph.n,
        m=graph.m,
        max_degree=graph.max_degree,
        average_degree=(2.0 * graph.m / graph.n if graph.n else 0.0),
        triangle_count=triangle_count,
        wedge_count=graph.wedge_count,
        sum_common_neighbors=sum_c,
        sum_common_neighbors_squared=sum_c2,
        positive_common_neighbor_pairs=len(positive_counts),
        total_pairs=total_pairs,
        graph_sha256=graph_sha256(graph),
        pair_classes=pair_classes,
    )
    profile.validate()
    return profile


def build_grouped_graph_profile(graph: UndirectedGraph) -> GroupedGraphProfile:
    """Build the exact graph profile plus CCS25 public pair-group histograms."""

    graph.validate()
    positive_counts: Counter[Edge] = Counter()
    for _center, closing_pair in graph.centered_wedges():
        positive_counts[closing_pair] += 1

    edge_set = graph.edge_set
    group_counts: list[Counter[tuple[int, int]]] = [
        Counter() for _ in range(graph.n)
    ]
    positive_edges_by_group = [0] * graph.n
    positive_nonedges_by_group = [0] * graph.n
    edge_totals_by_group = [0] * graph.n

    for u, v in graph.edges:
        edge_totals_by_group[(u + v) % graph.n] += 1
    for (u, v), common_neighbors in positive_counts.items():
        group = (u + v) % graph.n
        edge_bit = int((u, v) in edge_set)
        group_counts[group][(edge_bit, common_neighbors)] += 1
        if edge_bit:
            positive_edges_by_group[group] += 1
        else:
            positive_nonedges_by_group[group] += 1

    for group in range(graph.n):
        pair_total = _ccs25_group_pair_count(graph.n, group)
        zero_edges = edge_totals_by_group[group] - positive_edges_by_group[group]
        zero_nonedges = (
            pair_total
            - edge_totals_by_group[group]
            - positive_nonedges_by_group[group]
        )
        if zero_edges:
            group_counts[group][(1, 0)] += zero_edges
        if zero_nonedges:
            group_counts[group][(0, 0)] += zero_nonedges

    pair_classes = Counter()
    for counts in group_counts:
        pair_classes.update(counts)
    profile = GraphProfile(
        n=graph.n,
        m=graph.m,
        max_degree=graph.max_degree,
        average_degree=(2.0 * graph.m / graph.n if graph.n else 0.0),
        triangle_count=sum(
            value for pair, value in positive_counts.items() if pair in edge_set
        )
        // 3,
        wedge_count=graph.wedge_count,
        sum_common_neighbors=sum(positive_counts.values()),
        sum_common_neighbors_squared=sum(value * value for value in positive_counts.values()),
        positive_common_neighbor_pairs=len(positive_counts),
        total_pairs=comb(graph.n, 2),
        graph_sha256=graph_sha256(graph),
        pair_classes=tuple(
            PairClass(edge_bit, common_neighbors, count)
            for (edge_bit, common_neighbors), count in sorted(pair_classes.items())
        ),
    )
    profile.validate()
    grouped = GroupedGraphProfile(
        graph=profile,
        group_pair_classes=tuple(
            tuple(
                PairClass(edge_bit, common_neighbors, count)
                for (edge_bit, common_neighbors), count in sorted(counts.items())
            )
            for counts in group_counts
        ),
        group_signals=tuple(
            sum(
                item.count * item.edge_bit * item.common_neighbors
                for item in classes
            )
            for classes in (
                tuple(
                    PairClass(edge_bit, common_neighbors, count)
                    for (edge_bit, common_neighbors), count in sorted(counts.items())
                )
                for counts in group_counts
            )
        ),
    )
    grouped.validate()
    return grouped


def _ccs25_group_pair_count(n: int, group: int) -> int:
    """Number of unordered distinct pairs with ``(u+v) mod n == group``."""

    if n <= 1:
        return 0
    if n % 2:
        return (n - 1) // 2
    return n // 2 if group % 2 else n // 2 - 1

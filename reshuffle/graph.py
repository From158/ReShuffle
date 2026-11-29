"""Validated simple-undirected graph representation shared by every method."""

from __future__ import annotations

from dataclasses import dataclass
from itertools import combinations
from typing import Iterable, Iterator


Edge = tuple[int, int]


@dataclass(frozen=True, slots=True)
class UndirectedGraph:
    """A graph on the canonical vertex set ``{0, ..., n-1}``.

    Construction rejects self-loops, repeated undirected edges, and endpoints
    outside the canonical vertex set.  Immutable adjacency sets ensure that
    all baselines and proposed methods receive the same processed graph.
    """

    adjacency: tuple[frozenset[int], ...]

    def __post_init__(self) -> None:
        self.validate()

    @classmethod
    def from_edges(cls, n: int, edges: Iterable[Edge]) -> "UndirectedGraph":
        if n < 0:
            raise ValueError("n must be nonnegative")
        adjacency = [set() for _ in range(n)]
        seen: set[Edge] = set()
        for raw_u, raw_v in edges:
            if not isinstance(raw_u, int) or not isinstance(raw_v, int):
                raise TypeError("vertex identifiers must be integers")
            if raw_u == raw_v:
                raise ValueError(f"self-loop ({raw_u}, {raw_v}) is not allowed")
            if not (0 <= raw_u < n and 0 <= raw_v < n):
                raise ValueError(f"edge ({raw_u}, {raw_v}) has an endpoint outside [0, n)")
            edge = (min(raw_u, raw_v), max(raw_u, raw_v))
            if edge in seen:
                raise ValueError(f"duplicate undirected edge {edge} is not allowed")
            seen.add(edge)
            adjacency[edge[0]].add(edge[1])
            adjacency[edge[1]].add(edge[0])
        return cls(tuple(frozenset(neighbors) for neighbors in adjacency))

    @property
    def n(self) -> int:
        return len(self.adjacency)

    @property
    def edges(self) -> tuple[Edge, ...]:
        return tuple(
            (u, v)
            for u, neighbors in enumerate(self.adjacency)
            for v in sorted(neighbors)
            if u < v
        )

    @property
    def edge_set(self) -> frozenset[Edge]:
        return frozenset(self.edges)

    @property
    def m(self) -> int:
        return sum(len(neighbors) for neighbors in self.adjacency) // 2

    @property
    def degrees(self) -> tuple[int, ...]:
        return tuple(len(neighbors) for neighbors in self.adjacency)

    @property
    def max_degree(self) -> int:
        return max(self.degrees, default=0)

    @property
    def wedge_count(self) -> int:
        return sum(degree * (degree - 1) // 2 for degree in self.degrees)

    def validate(self) -> None:
        n = self.n
        for u, neighbors in enumerate(self.adjacency):
            if u in neighbors:
                raise ValueError(f"self-loop at vertex {u}")
            for v in neighbors:
                if not isinstance(v, int) or not 0 <= v < n:
                    raise ValueError(f"neighbor {v!r} of vertex {u} is outside [0, n)")
                if u not in self.adjacency[v]:
                    raise ValueError(f"adjacency is not symmetric at edge ({u}, {v})")

    def has_edge(self, u: int, v: int) -> bool:
        self._validate_vertex(u)
        self._validate_vertex(v)
        return v in self.adjacency[u]

    def common_neighbor_count(self, u: int, v: int) -> int:
        self._validate_vertex(u)
        self._validate_vertex(v)
        if u == v:
            raise ValueError("common-neighbor queries require distinct vertices")
        return len(self.adjacency[u] & self.adjacency[v])

    def all_pair_common_neighbor_counts(self) -> dict[Edge, int]:
        return {
            (u, v): len(self.adjacency[u] & self.adjacency[v])
            for u in range(self.n)
            for v in range(u + 1, self.n)
        }

    def centered_wedges(self) -> Iterator[tuple[int, Edge]]:
        """Yield every exact local wedge once, keyed by its center."""

        for center, neighbors in enumerate(self.adjacency):
            for left, right in combinations(sorted(neighbors), 2):
                yield center, (left, right)

    def triangle_count_forward(self) -> int:
        """Count triangles with degree ordering and forward intersections."""

        order = sorted(range(self.n), key=lambda u: (len(self.adjacency[u]), u))
        rank = {vertex: index for index, vertex in enumerate(order)}
        forward = [set() for _ in range(self.n)]
        for u, v in self.edges:
            if rank[u] < rank[v]:
                forward[u].add(v)
            else:
                forward[v].add(u)
        return sum(
            len(forward[u] & forward[v])
            for u in range(self.n)
            for v in forward[u]
        )

    def triangle_count_bruteforce(self) -> int:
        """Cubic checker for tiny test graphs only."""

        return sum(
            v in self.adjacency[u]
            and w in self.adjacency[u]
            and w in self.adjacency[v]
            for u in range(self.n)
            for v in range(u + 1, self.n)
            for w in range(v + 1, self.n)
        )

    def _validate_vertex(self, vertex: int) -> None:
        if not isinstance(vertex, int) or not 0 <= vertex < self.n:
            raise ValueError(f"vertex {vertex!r} is outside [0, n)")

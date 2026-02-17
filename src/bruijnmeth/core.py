from __future__ import annotations

from dataclasses import dataclass
import math
import random
from typing import Dict, List, Literal, Mapping, Optional, Set, Tuple, TypeAlias

from .utils import det_bareiss, int_to_bits

DistW1Input: TypeAlias = Mapping[int, int] | Mapping[str, int] | Mapping[int | str, int]


@dataclass
class ExistenceResult:
    exists: bool
    reason: str
    w: int
    total_edges: int
    start_node: Optional[int] = None
    end_node: Optional[int] = None
    euler_type: Optional[Literal["trail", "circuit"]] = None


class BinaryDeBruijn:
    """
    Graph on w-mers (nodes: 0..2^w-1).
    Edge for each (w+1)-mer label (w+1 bits): prefix w bits -> suffix w bits,
    with multiplicity from the supplied distribution.
    """

    def __init__(self, w: int, dist_w1: DistW1Input):
        if w < 1:
            raise ValueError("w must be >= 1")

        self.w = w
        self.l = w + 1
        self.mask_w = (1 << w) - 1
        self.mask_w1 = (1 << (w + 1)) - 1

        self.dist: Dict[int, int] = {}
        for k, v in dist_w1.items():
            if v <= 0:
                continue
            label = self._normalize_w1_key(k)
            self.dist[label] = self.dist.get(label, 0) + int(v)

        self.total_edges = sum(self.dist.values())
        n_nodes = 1 << w

        self.outdeg = [0] * n_nodes
        self.indeg = [0] * n_nodes
        self.adj: List[Dict[int, int]] = [dict() for _ in range(n_nodes)]

        for label, count in self.dist.items():
            u = label >> 1
            v = label & self.mask_w
            self.outdeg[u] += count
            self.indeg[v] += count
            self.adj[u][v] = self.adj[u].get(v, 0) + count

    def _normalize_w1_key(self, key: object) -> int:
        if isinstance(key, int):
            if key < 0 or key > self.mask_w1:
                raise ValueError(f"Invalid (w+1)-mer int {key} for w={self.w}")
            return key

        if isinstance(key, str):
            if len(key) != self.l or any(c not in "01" for c in key):
                raise ValueError(
                    f"Invalid (w+1)-mer bitstring '{key}' for w={self.w}; expected {self.l} bits."
                )
            return int(key, 2)

        raise TypeError(f"Unsupported (w+1)-mer key type: {type(key).__name__}")

    def _active_nodes(self) -> List[int]:
        return [i for i in range(1 << self.w) if self.outdeg[i] + self.indeg[i] > 0]

    def check_exists_linear(
        self,
    ) -> ExistenceResult:
        """
        A realizable linear sequence exists iff the graph has an Euler trail/circuit
        that uses all edges and active nodes are weakly connected.
        """
        if self.total_edges == 0:
            return ExistenceResult(
                True,
                "No edges: any length-w string works (trivial).",
                self.w,
                0,
                euler_type="circuit",
            )

        active = self._active_nodes()
        if not active:
            # Should be unreachable when total_edges > 0, but keeps static and runtime safety explicit.
            return ExistenceResult(
                False,
                "No active nodes despite positive edge count.",
                self.w,
                self.total_edges,
            )

        undirected: List[Set[int]] = [set() for _ in range(1 << self.w)]
        for u in range(1 << self.w):
            for v, c in self.adj[u].items():
                if c > 0:
                    undirected[u].add(v)
                    undirected[v].add(u)

        start = active[0]
        seen = {start}
        stack = [start]
        while stack:
            x = stack.pop()
            for y in undirected[x]:
                if y not in seen:
                    seen.add(y)
                    stack.append(y)

        if any(v not in seen for v in active):
            return ExistenceResult(
                False,
                "Graph is not weakly connected on active nodes.",
                self.w,
                self.total_edges,
            )

        plus: List[int] = []
        minus: List[int] = []
        for v in active:
            d = self.outdeg[v] - self.indeg[v]
            if d == 1:
                plus.append(v)
            elif d == -1:
                minus.append(v)
            elif d != 0:
                return ExistenceResult(
                    False,
                    f"Node {int_to_bits(v, self.w)} has out-in={d}, impossible.",
                    self.w,
                    self.total_edges,
                )

        if len(plus) == 0 and len(minus) == 0:
            return ExistenceResult(
                True,
                "Euler circuit exists.",
                self.w,
                self.total_edges,
                start_node=active[0],
                end_node=active[0],
                euler_type="circuit",
            )
        if len(plus) == 1 and len(minus) == 1:
            return ExistenceResult(
                True,
                "Euler trail exists.",
                self.w,
                self.total_edges,
                start_node=plus[0],
                end_node=minus[0],
                euler_type="trail",
            )

        return ExistenceResult(
            False,
            "Degree imbalance does not match trail/circuit pattern.",
            self.w,
            self.total_edges,
        )

    def _laplacian(
        self,
        nodes: List[int],
        add_edge: Optional[Tuple[int, int]] = None,
    ) -> List[List[int]]:
        """
        Directed Laplacian for Matrix-Tree cofactors on a node subset.

        Important: self-loops are ignored in this Laplacian (they cannot appear
        in directed spanning arborescences and should not contribute).
        """
        idx = {node: i for i, node in enumerate(nodes)}
        n = len(nodes)
        matrix = [[0] * n for _ in range(n)]

        for u in nodes:
            i = idx[u]
            out_no_loops = 0
            for v, count in self.adj[u].items():
                if count <= 0 or v not in idx or u == v:
                    continue
                matrix[i][idx[v]] -= count
                out_no_loops += count
            matrix[i][i] = out_no_loops

        if add_edge is not None:
            u, v = add_edge
            if u != v:
                matrix[idx[u]][idx[v]] -= 1
                matrix[idx[u]][idx[u]] += 1

        return matrix

    def _arborescences_count(
        self,
        root: int,
        add_edge: Optional[Tuple[int, int]] = None,
    ) -> int:
        """
        Matrix-Tree cofactor determinant on active nodes (+ edge endpoints if needed).
        """
        nodes = self._active_nodes()
        if add_edge is not None:
            u, v = add_edge
            if u not in nodes:
                nodes.append(u)
            if v not in nodes:
                nodes.append(v)
        nodes.sort()

        if root not in nodes:
            raise ValueError("Root must be in active nodes or added-edge endpoints.")

        lap = self._laplacian(nodes=nodes, add_edge=add_edge)
        root_ix = nodes.index(root)
        cofactor: List[List[int]] = []
        for i in range(len(nodes)):
            if i == root_ix:
                continue
            row: List[int] = [lap[i][j] for j in range(len(nodes)) if j != root_ix]
            cofactor.append(row)

        return det_bareiss(cofactor)

    def count_linear_sequences(self, distinguishable_edges: bool = False) -> int:
        """
        Count realizable linear sequences for the fixed (w+1)-mer multiset.

        Conventions:
          - Trail case: counts Euler trails from s to t.
          - Circuit case: counts linearizations by start-edge choice (multiply by E).
            This treats cyclic rotations as distinct linear sequences.

        If distinguishable_edges=False, identical (w+1)-mer copies are divided out by
        Π_e d_e!.
        """
        ex = self.check_exists_linear()
        if not ex.exists:
            return 0
        if self.total_edges == 0:
            return 2**self.w

        e = self.total_edges
        n = 1 << self.w

        if ex.euler_type == "trail":
            if ex.start_node is None or ex.end_node is None:
                raise RuntimeError(
                    "Internal inconsistency: trail requires start/end nodes."
                )
            s, t = ex.start_node, ex.end_node
            # Add t->s to balance the graph, then count Euler circuits in G'.
            tau = self._arborescences_count(root=s, add_edge=(t, s))

            prod = 1
            for v in range(n):
                outp = self.outdeg[v] + (1 if v == t else 0)
                if outp > 0:
                    prod *= math.factorial(outp - 1)
            count = tau * prod

        else:
            active = self._active_nodes()
            if not active:
                raise RuntimeError(
                    "Internal inconsistency: positive edge count with no active nodes."
                )
            tau = self._arborescences_count(root=active[0], add_edge=None)

            prod = 1
            for v in range(n):
                if self.outdeg[v] > 0:
                    prod *= math.factorial(self.outdeg[v] - 1)

            euler_circuits = tau * prod
            count = euler_circuits * e

        if not distinguishable_edges:
            denom = 1
            for c in self.dist.values():
                denom *= math.factorial(c)
            count //= denom

        return count

    def _random_hierholzer(self, start_node: int, rng: random.Random) -> List[int]:
        """
        Randomized Hierholzer traversal for Euler trail/circuit generation.
        Returns the node path (length E+1).
        """
        adj = [dict(m) for m in self.adj]
        stack = [start_node]
        path: List[int] = []

        while stack:
            v = stack[-1]
            if adj[v]:
                nxt, count = rng.choice(list(adj[v].items()))
                if count == 1:
                    del adj[v][nxt]
                else:
                    adj[v][nxt] = count - 1
                stack.append(nxt)
            else:
                path.append(stack.pop())

        path.reverse()
        return path

    def generate_sequences(self, k: int, seed: Optional[int] = None) -> List[str]:
        """
        Generate up to k unique linear bitstrings that realize the fixed (w+1)-mer
        distribution.
        """
        rng = random.Random(seed)

        ex = self.check_exists_linear()
        if not ex.exists:
            return []

        e = self.total_edges
        if e == 0:
            cap = min(k, 2**self.w)
            return [int_to_bits(x, self.w) for x in range(cap)]

        max_k = self.count_linear_sequences(distinguishable_edges=False)
        want = min(k, max_k)
        if want <= 0:
            return []

        if ex.euler_type == "trail":
            if ex.start_node is None:
                raise RuntimeError(
                    "Internal inconsistency: trail requires a start node."
                )
            start_nodes = [ex.start_node]
        else:
            start_nodes = [i for i in range(1 << self.w) if self.outdeg[i] > 0]

        seen: Set[str] = set()
        results: List[str] = []
        attempt_limit = max(10_000, 50 * want)

        for _ in range(attempt_limit):
            if len(results) >= want:
                break

            start = rng.choice(start_nodes)
            node_path = self._random_hierholzer(start, rng=rng)

            seq_bits = [int_to_bits(node_path[0], self.w)]
            for v in node_path[1:]:
                seq_bits.append(str(v & 1))
            seq = "".join(seq_bits)

            if len(seq) != self.w + e:
                continue
            if seq not in seen:
                seen.add(seq)
                results.append(seq)

        return results

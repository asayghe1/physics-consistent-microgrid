"""Radial-feeder topology data structure.

A radial distribution feeder is a tree rooted at the PCC (bus 0). Each
non-root bus has exactly one parent. We represent this as a list of
`(from_bus, to_bus, r, x)` tuples plus precomputed parent/children indices
that the DistFlow recursion needs.
"""

from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np


@dataclass
class RadialTopology:
    """Radial distribution feeder.

    Attributes
    ----------
    n_buses : int
        Total number of buses including the PCC (bus 0).
    branches : list of (i, j, r, x) tuples
        Each branch goes from bus `i` (closer to PCC) to bus `j` (farther),
        with line resistance `r` and reactance `x` in per-unit.
    parent : np.ndarray of shape (n_buses,)
        `parent[j]` is the upstream bus of `j`. `parent[0] = -1` (PCC has no
        parent).
    children : list of list[int]
        `children[i]` is the list of downstream buses of `i`.
    branch_index : dict[(int, int), int]
        Map from `(i, j)` to its index in `branches`.
    """

    n_buses: int
    branches: list[tuple[int, int, float, float]]
    parent: np.ndarray = field(init=False)
    children: list[list[int]] = field(init=False)
    branch_index: dict[tuple[int, int], int] = field(init=False)

    def __post_init__(self) -> None:
        self.parent = -np.ones(self.n_buses, dtype=np.int64)
        self.children = [[] for _ in range(self.n_buses)]
        self.branch_index = {}
        for k, (i, j, _, _) in enumerate(self.branches):
            if self.parent[j] != -1:
                raise ValueError(
                    f"Bus {j} already has parent {self.parent[j]}; "
                    f"radial topology must have at most one parent per bus."
                )
            self.parent[j] = i
            self.children[i].append(j)
            self.branch_index[(i, j)] = k

    @property
    def n_branches(self) -> int:
        return len(self.branches)

    def r_vec(self) -> np.ndarray:
        """Return resistances as a 1-D array indexed by branch order."""
        return np.array([b[2] for b in self.branches], dtype=np.float64)

    def x_vec(self) -> np.ndarray:
        """Return reactances as a 1-D array indexed by branch order."""
        return np.array([b[3] for b in self.branches], dtype=np.float64)

    def incidence(self) -> np.ndarray:
        """Return the (n_branches × n_buses) incidence matrix.

        Row `k` has +1 at column `i` and -1 at column `j` for branch `k = (i, j)`.
        Useful for vectorized DistFlow assembly.
        """
        a = np.zeros((self.n_branches, self.n_buses))
        for k, (i, j, _, _) in enumerate(self.branches):
            a[k, i] = 1.0
            a[k, j] = -1.0
        return a

    def downstream_buses(self, root: int) -> list[int]:
        """Return all buses downstream of (and including) `root`, BFS order."""
        out, queue = [root], [root]
        while queue:
            i = queue.pop(0)
            for c in self.children[i]:
                out.append(c)
                queue.append(c)
        return out

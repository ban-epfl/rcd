"""The recursion shared by RSL-D, RSL-W, MARVEL and L-MARVEL.

All four algorithms follow Algorithm 1 of the paper "Recursive Causal Discovery" (JMLR 2025): find a
removable variable, learn its neighbors, remove it, and repeat on the remaining variables. They mainly differ in
how they test removability and how they find neighbors, which is what the subclasses implement.
"""

from __future__ import annotations

from abc import ABC, abstractmethod
from heapq import heapify, heappop, heappush
from itertools import combinations

import networkx as nx
import numpy as np
import pandas as pd

from rcd.prepared_ci_test import prepare_ci_test
from rcd.utilities.utils import CiTest, MarkovBoundaryFinder


class RecursiveLearner(ABC):
    """Base class that removes one variable at a time and builds the skeleton along the way.

    Parameters
    ----------
    ci_test : CiTest or "auto"
        Conditional independence test, called as ``ci_test(x, y, cond_set, data)``. With ``"auto"``,
        ``rcd.utilities.ci_tests.choose_ci_test`` chooses one that suits the data.
    data : np.ndarray or pandas.DataFrame
        Data with one column per variable.
    find_markov_boundary_matrix_fun : MarkovBoundaryFinder, optional
        Function that maps the data to a Markov boundary matrix. By default it depends on ``ci_test``, see the README.
    """

    def __init__(
        self,
        ci_test: CiTest | str,
        data: np.ndarray | pd.DataFrame,
        find_markov_boundary_matrix_fun: MarkovBoundaryFinder | None = None,
    ) -> None:
        self.prepared_ci_test = prepare_ci_test(ci_test, data)
        self.data = self.prepared_ci_test.data
        self.num_vars = self.data.shape[1]

        if find_markov_boundary_matrix_fun is None:
            markov_boundary_matrix = self.prepared_ci_test.find_markov_boundaries(range(self.num_vars))
        else:
            markov_boundary_matrix = np.asarray(find_markov_boundary_matrix_fun(self.data))
        boundaries = (set(np.flatnonzero(row).tolist()) for row in markov_boundary_matrix)
        self.markov_boundaries = [mb - {var} for var, mb in enumerate(boundaries)]
        if any(x not in self.markov_boundaries[y] for x in range(self.num_vars) for y in self.markov_boundaries[x]):
            raise ValueError("The Markov boundary matrix must be symmetric.")

        self.skeleton = nx.empty_graph(self.num_vars)
        self.is_remaining = np.ones(self.num_vars, dtype=bool)

        # Priority queues of (size of the Markov boundary, variable). A variable is added again when its Markov boundary
        # gets smaller, which makes its older entries invalid. ``to_check`` has the variables whose removability is not
        # known. Once a variable was found not to be removable, it only comes back when its Markov boundary changes
        # (SkipCheck_vec in the paper).
        self.by_size = [(len(mb), var) for var, mb in enumerate(self.markov_boundaries)]
        heapify(self.by_size)
        self.to_check = self.by_size.copy()

    def run(self) -> list[int]:
        """Remove all variables one by one, fill in ``self.skeleton``, and return the removal order."""

        removal_order = []
        for _ in range(self.num_vars - 1):
            var = self.find_removable()
            neighbors = self.find_neighbors(var)
            self.skeleton.add_edges_from((var, neighbor) for neighbor in neighbors)
            self.remove(var, self.find_affected_vars(var, neighbors))
            removal_order.append(var)

        return removal_order + np.flatnonzero(self.is_remaining).tolist()

    def find_removable(self) -> int:
        """Return the first removable variable, trying small Markov boundaries first (Algorithm 2).

        With a perfect CI test, and a graph that satisfies the assumptions of the algorithm, there is always a
        removable variable. On real data the tests make mistakes and sometimes no variable passes. We then remove the
        variable with the smallest Markov boundary and carry on, while RSL-W in the paper stops (Section 5.3.1).
        """

        while (var := self._pop_smallest(self.to_check)) is not None:
            if self.is_removable(var):
                return var
        return self._pop_smallest(self.by_size)

    def _pop_smallest(self, queue: list[tuple[int, int]]) -> int | None:
        """Take the variable with the smallest Markov boundary from ``queue``. Returns ``None`` if it is empty."""

        while queue:
            size, var = heappop(queue)
            if self.is_remaining[var] and size == len(self.markov_boundaries[var]):
                return var
        return None

    def remove(self, var: int, affected_vars: list[int]) -> None:
        """Remove ``var`` and update the Markov boundaries (Algorithm 11).

        ``affected_vars`` are the variables that might leave each other's Markov boundary.
        """

        self.is_remaining[var] = False
        changed = self.markov_boundaries[var]
        self.markov_boundaries[var] = set()
        for v in changed:
            self.markov_boundaries[v].remove(var)

        for y, z in combinations(affected_vars, 2):
            if z not in self.markov_boundaries[y]:
                continue

            # given its Markov boundary, a variable is independent of all others, so test with the smaller boundary
            smaller = min(z, y, key=lambda v: len(self.markov_boundaries[v]))
            if self.ci_test(y, z, [v for v in self.get_markov_boundary(smaller) if v not in (y, z)]):
                self.markov_boundaries[y].remove(z)
                self.markov_boundaries[z].remove(y)
                changed |= {y, z}

        for v in changed:
            for queue in (self.by_size, self.to_check):
                heappush(queue, (len(self.markov_boundaries[v]), v))

    @abstractmethod
    def is_removable(self, var: int) -> bool:
        """Return whether ``var`` is removable from the remaining variables."""

    @abstractmethod
    def find_neighbors(self, var: int) -> list[int]:
        """Return the neighbors of ``var`` among the remaining variables."""

    def find_affected_vars(self, var: int, neighbors: list[int]) -> list[int]:
        """Return the variables that might leave each other's Markov boundary once ``var`` is removed.

        In a DAG these are pairs of parents of ``var``, so it is enough to look at its neighbors.
        """

        return neighbors

    def ci_test(self, x: int, y: int, cond_set: list[int]) -> bool:
        """Return whether ``x`` and ``y`` are independent given ``cond_set``."""

        return self.prepared_ci_test.is_independent(x, y, cond_set)

    def get_markov_boundary(self, var: int) -> list[int]:
        """Return the Markov boundary of ``var`` among the remaining variables."""

        return sorted(self.markov_boundaries[var])

    def find_sep_set(
        self, x: int, y: int, candidates: list[int], given: tuple[int, ...] = (), smallest: bool = False
    ) -> set[int] | None:
        """Return a set of ``candidates`` that separates ``x`` and ``y`` together with ``given``.

        Returns ``None`` if there is no such set. See ``PreparedCiTest.find_sep_set``.
        """

        return self.prepared_ci_test.find_sep_set(x, y, candidates, given, smallest)

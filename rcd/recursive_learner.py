"""The recursion shared by RSL-D, RSL-W, MARVEL and L-MARVEL.

All four algorithms follow Algorithm 1 of the paper "Recursive Causal Discovery" (JMLR 2025): find a
removable variable, learn its neighbors, remove it, and repeat on the remaining variables. They mainly differ in
how they test removability and how they find neighbors, which is what the subclasses implement.
"""

from __future__ import annotations

from abc import ABC, abstractmethod
from itertools import combinations

import networkx as nx
import numpy as np
import pandas as pd

from rcd.utilities.utils import (
    CiTest,
    MarkovBoundaryFinder,
    compute_mb_gaussian,
    sanitize_data,
    update_markov_boundary_matrix,
)


class RecursiveLearner(ABC):
    """Base class that removes one variable at a time and builds the skeleton along the way.

    Parameters
    ----------
    ci_test : CiTest
        Conditional independence test, called as ``ci_test(x, y, cond_set, data)``.
    data : np.ndarray or pandas.DataFrame
        Data with one column per variable.
    find_markov_boundary_matrix_fun : MarkovBoundaryFinder, optional
        Function that maps the data to a Markov boundary matrix. Defaults to ``compute_mb_gaussian``.
    """

    def __init__(
        self,
        ci_test: CiTest,
        data: np.ndarray | pd.DataFrame,
        find_markov_boundary_matrix_fun: MarkovBoundaryFinder | None = None,
    ) -> None:
        find_markov_boundary_matrix = find_markov_boundary_matrix_fun or compute_mb_gaussian

        self.data = sanitize_data(data)
        self.num_vars = self.data.shape[1]
        self._ci_test = ci_test

        self.skeleton = nx.empty_graph(self.num_vars)
        self.markov_boundary_matrix = np.array(find_markov_boundary_matrix(self.data), dtype=bool)
        self.is_remaining = np.ones(self.num_vars, dtype=bool)

        # SkipCheck_vec in the paper: True for variables that were found not to be removable and whose Markov
        # boundary has not changed since, so there is no need to test them again
        self.skip_check = np.zeros(self.num_vars, dtype=bool)

    def run(self) -> list[int]:
        """Remove all variables one by one, fill in ``self.skeleton``, and return the removal order."""

        removal_order = []
        for _ in range(self.num_vars - 1):
            var = self.find_removable()
            neighbors = self.find_neighbors(var)
            self.skeleton.add_edges_from((var, neighbor) for neighbor in neighbors)

            update_markov_boundary_matrix(
                self.markov_boundary_matrix,
                self.ci_test,
                var,
                self.find_affected_vars(var, neighbors),
                self.skip_check,
            )
            self.is_remaining[var] = False
            removal_order.append(var)

        return removal_order + np.flatnonzero(self.is_remaining).tolist()

    def find_removable(self) -> int:
        """Return the first removable variable, trying small Markov boundaries first (Algorithm 2).

        With a perfect CI test, and a graph that satisfies the assumptions of the algorithm, there is always a
        removable variable. On real data the tests make mistakes and sometimes no variable passes. We then remove the
        variable with the smallest Markov boundary and carry on, while RSL-W in the paper stops (Section 5.3.1).
        """

        mb_sizes = self.markov_boundary_matrix.sum(axis=1)

        candidates = np.flatnonzero(self.is_remaining & ~self.skip_check)
        for var in candidates[np.argsort(mb_sizes[candidates], kind="stable")].tolist():
            if self.is_removable(var):
                return var
            self.skip_check[var] = True

        remaining = np.flatnonzero(self.is_remaining)
        return int(remaining[np.argmin(mb_sizes[remaining])])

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

        return self._ci_test(x, y, cond_set, self.data)

    def get_markov_boundary(self, var: int) -> list[int]:
        """Return the Markov boundary of ``var`` among the remaining variables."""

        return np.flatnonzero(self.markov_boundary_matrix[var]).tolist()

    def find_sep_set(self, x: int, y: int, candidates: list[int], given: tuple[int, ...] = ()) -> set[int] | None:
        """Search for a set that separates ``x`` and ``y``, trying small sets first.

        Returns the first subset ``S`` of ``candidates`` such that ``x`` and ``y`` are independent given ``S`` and
        ``given``, or ``None`` if there is no such subset.
        """

        for size in range(len(candidates) + 1):
            for subset in combinations(candidates, size):
                if self.ci_test(x, y, [*subset, *given]):
                    return set(subset)
        return None

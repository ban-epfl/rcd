"""ROL-HC: hill climbing over the order in which variables are removed.

Implements Algorithms 3 and 10 of the paper "Recursive Causal Discovery" (JMLR 2025). All theorem and proposition
numbers refer to that paper.
"""

from __future__ import annotations

from collections.abc import Sequence
from functools import partial

import networkx as nx
import numpy as np
import pandas as pd

from rcd.rsl.rsl_d import _RSLDiamondFree, find_co_parents_diamond_free
from rcd.utilities.orientation import orient_skeleton
from rcd.utilities.utils import CiTest, MarkovBoundaryFinder, compute_mb_gaussian, sanitize_data


def learn_and_get_skeleton(
    ci_test: CiTest,
    data: np.ndarray | pd.DataFrame,
    max_iters: int,
    max_swaps: int,
    initial_r_order: Sequence[int] | None = None,
    find_markov_boundary_matrix_fun: MarkovBoundaryFinder | None = None,
) -> nx.Graph:
    """Learn the skeleton of a causal graph with ROL-HC.

    Removing the variables in a given order and connecting each one to its neighbors at that point gives a graph.
    That graph has the fewest edges when every removed variable is removable (Theorem 41). ROL-HC starts from some
    order and swaps variables as long as that lowers the number of edges.

    The neighbors are found like in RSL-D, so ROL-HC makes the same assumptions: no latent variables and no diamonds.
    It is a heuristic without a guarantee. Fewer edges are only better if the CI tests rarely miss a dependence. In our
    simulations ROL-HC was slightly more accurate than RSL-D with 50 or more samples per variable, and less accurate
    with fewer than 10.

    Parameters
    ----------
    ci_test : CiTest
        Conditional independence test, called as ``ci_test(x, y, cond_set, data)``.
    data : np.ndarray or pandas.DataFrame
        Data with one column per variable.
    max_iters : int
        Maximum number of swaps to make.
    max_swaps : int
        Maximum distance in the order between two variables that are swapped.
    initial_r_order : Sequence[int], optional
        Order to start from, as a permutation of the column indices. Defaults to the removal order of RSL-D.
    find_markov_boundary_matrix_fun : MarkovBoundaryFinder, optional
        Function that maps the data to a Markov boundary matrix. Defaults to ``compute_mb_gaussian``. ROL-HC also
        calls it with only some of the columns, so it has to work from the data it is given.

    Returns
    -------
    nx.Graph
        The learned skeleton. Node ``i`` is the variable in column ``i``.
    """

    rol_hc, r_order = _learn_order(
        ci_test, data, max_iters, max_swaps, initial_r_order, find_markov_boundary_matrix_fun
    )
    return rol_hc.learn_skeleton(r_order)


def learn_and_get_cpdag(
    ci_test: CiTest,
    data: np.ndarray | pd.DataFrame,
    max_iters: int,
    max_swaps: int,
    initial_r_order: Sequence[int] | None = None,
    find_markov_boundary_matrix_fun: MarkovBoundaryFinder | None = None,
) -> nx.DiGraph:
    """Learn the CPDAG of a causal graph with ROL-HC, which is the skeleton with edge directions where possible.

    Takes the same arguments and makes the same assumptions as ``learn_and_get_skeleton``. It needs some
    additional CI tests, all given at most one variable. If the graph has diamonds, there can be extra
    edges, and then also wrong directions.

    Returns
    -------
    nx.DiGraph
        The learned CPDAG. Node ``i`` is the variable in column ``i``. An undirected edge is stored as two edges, one
        in each direction. See ``rcd.utilities.orientation``.
    """

    rol_hc, r_order = _learn_order(
        ci_test, data, max_iters, max_swaps, initial_r_order, find_markov_boundary_matrix_fun
    )
    return orient_skeleton(rol_hc.learn_skeleton(r_order), partial(rol_hc.get_sep_set, r_order), rol_hc.ci_test)


def _learn_order(
    ci_test: CiTest,
    data: np.ndarray | pd.DataFrame,
    max_iters: int,
    max_swaps: int,
    initial_r_order: Sequence[int] | None,
    find_markov_boundary_matrix_fun: MarkovBoundaryFinder | None,
) -> tuple[_ROLHillClimb, list[int]]:
    """Return the order that the hill climbing found, and the object that did it."""

    data = sanitize_data(data)
    if initial_r_order is None:
        initial_r_order = _RSLDiamondFree(ci_test, data, find_markov_boundary_matrix_fun).run()
    r_order = np.asarray(initial_r_order).tolist()
    if sorted(r_order) != list(range(data.shape[1])):
        raise ValueError("initial_r_order must contain every column index exactly once.")

    rol_hc = _ROLHillClimb(ci_test, data, find_markov_boundary_matrix_fun)
    return rol_hc, rol_hc.improve_order(r_order, max_iters, max_swaps)


class _ROLHillClimb:
    """Computes and lowers the cost of a removal order."""

    def __init__(
        self,
        ci_test: CiTest,
        data: np.ndarray,
        find_markov_boundary_matrix_fun: MarkovBoundaryFinder | None = None,
    ) -> None:
        self.data = data
        self.ci_test = lambda x, y, cond_set: ci_test(x, y, cond_set, data)

        # by default, compute_mb_gaussian chooses its significance level from the number of columns, which would make
        # it less and less strict as variables are removed
        sig_level = 1 / data.shape[1] ** 2
        self.find_markov_boundary_matrix = find_markov_boundary_matrix_fun or partial(
            compute_mb_gaussian, sig_level=sig_level
        )

        # Markov boundaries and co-parents that were already computed, since the hill climbing looks at the same
        # situations many times
        self.known_co_parents: dict[tuple[int, tuple[int, ...]], tuple[list[int], dict[int, set[int]]]] = {}

    def improve_order(self, r_order: list[int], max_iters: int, max_swaps: int) -> list[int]:
        """Hill climbing of Algorithm 10. Returns an order whose cost is at most that of ``r_order``."""

        num_vars = len(r_order)
        costs = self.compute_costs(r_order, 0, num_vars - 1)

        def find_better_swap() -> tuple[int, int, list[int]] | None:
            for a in range(num_vars):
                for b in range(a + 1, min(a + max_swaps + 1, num_vars)):
                    new_costs = self.compute_costs(swap(r_order, a, b), a, b)
                    if sum(new_costs) < sum(costs[a : b + 1]):
                        return a, b, new_costs
            return None

        for _ in range(max_iters):
            better_swap = find_better_swap()
            if better_swap is None:
                break
            a, b, new_costs = better_swap
            r_order = swap(r_order, a, b)
            costs[a : b + 1] = new_costs

        return r_order

    def compute_costs(self, r_order: list[int], a: int, b: int) -> list[int]:
        """Return the number of neighbors that the variables at positions ``a`` to ``b`` have when removed.

        Swapping the variables at ``a`` and ``b`` only changes the costs at these positions, both ends included.
        """

        return [len(self.find_neighbors(r_order[t], r_order[t:])) for t in range(a, b + 1)]

    def learn_skeleton(self, r_order: list[int]) -> nx.Graph:
        """Learn the skeleton that belongs to an order (Algorithm 3)."""

        skeleton = nx.empty_graph(len(r_order))
        for t, var in enumerate(r_order):
            skeleton.add_edges_from((var, neighbor) for neighbor in self.find_neighbors(var, r_order[t:]))
        return skeleton

    def find_neighbors(self, var: int, remaining: list[int]) -> list[int]:
        """Return the neighbors of ``var`` when only the variables in ``remaining`` are left."""

        mb, sep_sets = self.find_co_parents(var, remaining)
        return [y for y in mb if y not in sep_sets]

    def find_co_parents(self, var: int, remaining: list[int]) -> tuple[list[int], dict[int, set[int]]]:
        """Return the Markov boundary of ``var`` among ``remaining``, and a separating set for each co-parent in it.

        The Markov boundary is computed from scratch. Updating it after each removal, like the other algorithms do,
        is only valid when the removed variables are removable, and here the order is arbitrary.
        """

        remaining = sorted(remaining)
        key = (var, tuple(remaining))
        if len(remaining) == 1:
            return [], {}
        if key not in self.known_co_parents:
            markov_boundary_matrix = self.find_markov_boundary_matrix(self.data[:, remaining])
            mb = [remaining[i] for i in np.flatnonzero(markov_boundary_matrix[remaining.index(var)])]
            self.known_co_parents[key] = mb, find_co_parents_diamond_free(self.ci_test, var, mb)
        return self.known_co_parents[key]

    def get_sep_set(self, r_order: list[int], x: int, y: int) -> set[int]:
        """Return a set that separates two variables that are not neighbors in the skeleton of an order.

        Works like ``RecursiveLearner.get_sep_set``.
        """

        first, other = sorted((x, y), key=r_order.index)
        mb, sep_sets = self.find_co_parents(first, r_order[r_order.index(first) :])
        return sep_sets.get(other, set(mb))


def swap(order: list[int], a: int, b: int) -> list[int]:
    """Return a copy of ``order`` with the elements at positions ``a`` and ``b`` swapped."""

    order = list(order)
    order[a], order[b] = order[b], order[a]
    return order

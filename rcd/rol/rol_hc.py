"""ROL-HC: hill climbing over the order in which variables are removed.

Implements Algorithms 3 and 10 of the paper "Recursive Causal Discovery" (JMLR 2025). All theorem and proposition
numbers refer to that paper.
"""

from __future__ import annotations

from collections.abc import Callable, Sequence

import networkx as nx
import numpy as np
import pandas as pd

from rcd.background_knowledge import NO_KNOWLEDGE, BackgroundKnowledge
from rcd.prepared_ci_test import PreparedCiTest, prepare_ci_test
from rcd.rsl.rsl_d import _RSLDiamondFree
from rcd.utilities.orientation import orient_skeleton
from rcd.utilities.utils import CiTest, MarkovBoundaryFinder, name_nodes


def learn_and_get_skeleton(
    ci_test: CiTest | str,
    data: np.ndarray | pd.DataFrame,
    max_iters: int,
    max_swaps: int,
    initial_r_order: Sequence[int] | None = None,
    find_markov_boundary_matrix_fun: MarkovBoundaryFinder | None = None,
    background_knowledge: BackgroundKnowledge = NO_KNOWLEDGE,
) -> nx.Graph:
    """Learn the skeleton of a causal graph with ROL-HC.

    Removing the variables in a given order and connecting each one to its neighbors at that point gives a graph.
    That graph has the fewest edges when every removed variable is removable (Theorem 41). ROL-HC starts from some
    order and swaps variables as long as that lowers the number of edges.

    The neighbors are found like in RSL-D, so ROL-HC makes the same assumptions: no latent variables and no diamonds.
    It is a heuristic without a guarantee. Fewer edges are only better if the CI tests rarely miss a dependence. In our
    simulations, ROL-HC was as accurate as RSL-D or slightly better with 50 or more samples per variable, and usually
    less accurate with fewer.

    Parameters
    ----------
    ci_test : CiTest or str
        Conditional independence test, called as ``ci_test(x, y, cond_set, data)``, or the name of a test in
        ``rcd.utilities.ci_tests``, such as ``"fisher_z"``. ``"auto"`` chooses one that suits the data, see
        ``choose_ci_test`` there.
    data : np.ndarray or pandas.DataFrame
        Data with one column per variable.
    max_iters : int
        Maximum number of swaps to make.
    max_swaps : int
        Maximum distance in the order between two variables that are swapped.
    initial_r_order : Sequence[int], optional
        Order to start from, as a permutation of the column indices. Defaults to the removal order of RSL-D.
    find_markov_boundary_matrix_fun : MarkovBoundaryFinder, optional
        Function that maps the data to a Markov boundary matrix. By default it depends on ``ci_test``, see the README.
        ROL-HC also calls it with only some of the columns, so it has to work from the data it is given. This is much
        slower than the default.
    background_knowledge : BackgroundKnowledge, optional
        What you already know about the causal graph, see ``rcd.background_knowledge``.

    Returns
    -------
    nx.Graph
        The learned skeleton. Its nodes are the column names of a DataFrame, or the column indices of an array.
    """

    background_knowledge = background_knowledge.with_column_indices(data)
    ci_test = prepare_ci_test(ci_test, data)
    skeleton, _ = _learn(ci_test, max_iters, max_swaps, initial_r_order, find_markov_boundary_matrix_fun)
    background_knowledge.correct_edges(skeleton)
    return name_nodes(skeleton, data)


def learn_and_get_cpdag(
    ci_test: CiTest | str,
    data: np.ndarray | pd.DataFrame,
    max_iters: int,
    max_swaps: int,
    initial_r_order: Sequence[int] | None = None,
    find_markov_boundary_matrix_fun: MarkovBoundaryFinder | None = None,
    background_knowledge: BackgroundKnowledge = NO_KNOWLEDGE,
    use_score: bool = True,
) -> nx.DiGraph:
    """Learn the CPDAG of a causal graph with ROL-HC, which is the skeleton with edge directions where possible.

    Takes the same arguments as ``learn_and_get_skeleton``, and also ``use_score``. It makes the same assumptions. It
    needs some additional CI tests, all given at most one variable. If the graph has diamonds, there can be extra
    edges, and then also wrong directions.

    Parameters
    ----------
    use_score : bool, optional
        Whether to improve the directions with a score, if ``ci_test`` has one. See the README.

    Returns
    -------
    nx.DiGraph
        The learned CPDAG. Its nodes are the column names of a DataFrame, or the column indices of an array. An
        undirected edge is stored as two edges, one in each direction. See ``rcd.utilities.orientation``.
    """

    background_knowledge = background_knowledge.with_column_indices(data)
    ci_test = prepare_ci_test(ci_test, data)
    skeleton, get_sep_set = _learn(ci_test, max_iters, max_swaps, initial_r_order, find_markov_boundary_matrix_fun)
    background_knowledge.correct_edges(skeleton)
    improve_directions = ci_test.improve_directions if use_score else None
    cpdag = orient_skeleton(skeleton, get_sep_set, ci_test.is_independent, background_knowledge, improve_directions)
    return name_nodes(cpdag, data)


def _learn(
    ci_test: PreparedCiTest,
    max_iters: int,
    max_swaps: int,
    initial_r_order: Sequence[int] | None,
    find_markov_boundary_matrix_fun: MarkovBoundaryFinder | None,
) -> tuple[nx.Graph, Callable[[int, int], set[int]]]:
    """Return the skeleton, and a function that returns a separating set for two variables that are not neighbors."""

    if initial_r_order is None:
        initial_r_order = _RSLDiamondFree(ci_test, ci_test.original_data, find_markov_boundary_matrix_fun).run()
    r_order = np.asarray(initial_r_order).tolist()
    if sorted(r_order) != list(range(ci_test.data.shape[1])):
        raise ValueError("initial_r_order must contain every column index exactly once.")

    better_order = None
    if find_markov_boundary_matrix_fun is None:
        better_order = ci_test.improve_removal_order(r_order, max_iters, max_swaps)
    if better_order is not None:
        r_order = better_order
        boundaries = ci_test.find_markov_boundaries_along(r_order)
        sep_sets = [ci_test.find_co_parents(var, mb, num_left_out=1) for var, mb in zip(r_order, boundaries)]
    else:
        rol_hc = _ROLHillClimb(ci_test, find_markov_boundary_matrix_fun)
        r_order = rol_hc.improve_order(r_order, max_iters, max_swaps)
        boundaries, sep_sets = zip(*(rol_hc.find_co_parents(var, r_order[t:]) for t, var in enumerate(r_order)))

    # Algorithm 3
    skeleton = nx.empty_graph(len(r_order))
    for t, var in enumerate(r_order):
        skeleton.add_edges_from((var, y) for y in boundaries[t] if y not in sep_sets[t])

    position = {var: t for t, var in enumerate(r_order)}

    def get_sep_set(x: int, y: int) -> set[int]:
        """This works like ``RecursiveLearner.get_sep_set``."""

        first, other = sorted((x, y), key=position.get)
        t = position[first]
        return sep_sets[t].get(other, set(boundaries[t]))

    return skeleton, get_sep_set


class _ROLHillClimb:
    """Computes and lowers the cost of a removal order."""

    def __init__(
        self,
        ci_test: PreparedCiTest,
        find_markov_boundary_matrix_fun: MarkovBoundaryFinder | None = None,
    ) -> None:
        self.ci_test = ci_test
        self.find_markov_boundary_matrix_fun = find_markov_boundary_matrix_fun

        # Markov boundaries and co-parents that were already computed, since the hill climbing looks at the same
        # situations many times
        self.known_co_parents: dict[tuple[int, tuple[int, ...]], tuple[list[int], dict[int, set[int]]]] = {}

    def improve_order(self, r_order: list[int], max_iters: int, max_swaps: int) -> list[int]:
        """Hill climbing of Algorithm 10. Returns an order whose cost is at most that of ``r_order``."""

        num_vars = len(r_order)
        costs = self.compute_costs(r_order, 0, num_vars - 1)

        def find_better_swap(start: int) -> tuple[int, int, list[int]] | None:
            for a in range(start, num_vars):
                for b in range(a + 1, min(a + max_swaps + 1, num_vars)):
                    new_costs = self.compute_costs(swap(r_order, a, b), a, b)
                    if sum(new_costs) < sum(costs[a : b + 1]):
                        return a, b, new_costs
            return None

        start = 0
        for _ in range(max_iters):
            better_swap = find_better_swap(start)
            if better_swap is None:
                break
            a, b, new_costs = better_swap
            r_order = swap(r_order, a, b)
            costs[a : b + 1] = new_costs
            # nothing has changed for swaps at positions before a, and they were not better
            start = max(a - max_swaps, 0)

        return r_order

    def compute_costs(self, r_order: list[int], a: int, b: int) -> list[int]:
        """Return the number of neighbors that the variables at positions ``a`` to ``b`` have when removed.

        Swapping the variables at ``a`` and ``b`` only changes the costs at these positions, both ends included.
        """

        co_parents = [self.find_co_parents(r_order[t], r_order[t:]) for t in range(a, b + 1)]
        return [len(mb) - len(sep_sets) for mb, sep_sets in co_parents]

    def find_co_parents(self, var: int, remaining: list[int]) -> tuple[list[int], dict[int, set[int]]]:
        """Return the Markov boundary of ``var`` among ``remaining``, and a separating set for each co-parent in it.

        The other variables in the Markov boundary are the neighbors (Proposition 40). The Markov boundary is computed
        from scratch. Updating it after each removal, like the other algorithms do, is only valid when the removed
        variables are removable, and here the order is arbitrary.
        """

        remaining = sorted(remaining)
        key = (var, tuple(remaining))
        if len(remaining) == 1:
            return [], {}
        if key not in self.known_co_parents:
            if self.find_markov_boundary_matrix_fun is None:
                mb = sorted(self.ci_test.find_markov_boundary(var, [v for v in remaining if v != var]))
            else:
                matrix = self.find_markov_boundary_matrix_fun(self.ci_test.data[:, remaining])
                is_in_boundary = matrix[remaining.index(var)]
                mb = [remaining[i] for i in np.flatnonzero(is_in_boundary) if remaining[i] != var]
            self.known_co_parents[key] = mb, self.ci_test.find_co_parents(var, mb, num_left_out=1)
        return self.known_co_parents[key]


def swap(order: list[int], a: int, b: int) -> list[int]:
    """Return a copy of ``order`` with the elements at positions ``a`` and ``b`` swapped."""

    order = list(order)
    order[a], order[b] = order[b], order[a]
    return order

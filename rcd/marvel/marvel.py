"""MARVEL: recursive causal discovery without assumptions on the structure of the graph.

Implements Algorithms 4 and 5 of the paper "Recursive Causal Discovery" (JMLR 2025). All theorem and lemma numbers
refer to that paper.
"""

from __future__ import annotations

from itertools import combinations

import networkx as nx
import numpy as np
import pandas as pd

from rcd.background_knowledge import NO_KNOWLEDGE, BackgroundKnowledge
from rcd.recursive_learner import RecursiveLearner
from rcd.utilities.orientation import orient_skeleton
from rcd.utilities.utils import CiTest, MarkovBoundaryFinder, name_nodes


def learn_and_get_skeleton(
    ci_test: CiTest | str,
    data: np.ndarray | pd.DataFrame,
    find_markov_boundary_matrix_fun: MarkovBoundaryFinder | None = None,
    background_knowledge: BackgroundKnowledge = NO_KNOWLEDGE,
) -> nx.Graph:
    """Learn the skeleton of a causal graph with MARVEL.

    MARVEL assumes that there are no latent variables. It works for any graph, but the number of CI tests grows
    exponentially with the size of the Markov boundaries.

    Parameters
    ----------
    ci_test : CiTest or str
        Conditional independence test, called as ``ci_test(x, y, cond_set, data)``, or the name of a test in
        ``rcd.utilities.ci_tests``, such as ``"fisher_z"``. ``"auto"`` chooses one that suits the data, see
        ``choose_ci_test`` there.
    data : np.ndarray or pandas.DataFrame
        Data with one column per variable.
    find_markov_boundary_matrix_fun : MarkovBoundaryFinder, optional
        Function that maps the data to a Markov boundary matrix. By default it depends on ``ci_test``, see the README.
    background_knowledge : BackgroundKnowledge, optional
        What you already know about the causal graph, see ``rcd.background_knowledge``.

    Returns
    -------
    nx.Graph
        The learned skeleton. Its nodes are the column names of a DataFrame, or the column indices of an array.
    """

    marvel = _Marvel(ci_test, data, find_markov_boundary_matrix_fun, background_knowledge)
    marvel.run()
    return name_nodes(marvel.skeleton, data)


def learn_and_get_cpdag(
    ci_test: CiTest | str,
    data: np.ndarray | pd.DataFrame,
    find_markov_boundary_matrix_fun: MarkovBoundaryFinder | None = None,
    background_knowledge: BackgroundKnowledge = NO_KNOWLEDGE,
    use_score: bool = True,
) -> nx.DiGraph:
    """Learn the CPDAG of a causal graph with MARVEL, which is the skeleton with edge directions where possible.

    Takes the same arguments as ``learn_and_get_skeleton``, and also ``use_score``. It makes the same assumptions. It
    needs some additional CI tests, all given at most one variable.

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

    marvel = _Marvel(ci_test, data, find_markov_boundary_matrix_fun, background_knowledge)
    marvel.run()
    improve_directions = marvel.prepared_ci_test.improve_directions if use_score else None
    cpdag = orient_skeleton(
        marvel.skeleton, marvel.get_sep_set, marvel.ci_test, marvel.background_knowledge, improve_directions
    )
    return name_nodes(cpdag, data)


class _Marvel(RecursiveLearner):
    """MARVEL. The recursion itself is in ``RecursiveLearner``."""

    def __init__(
        self,
        ci_test: CiTest | str,
        data: np.ndarray | pd.DataFrame,
        find_markov_boundary_matrix_fun: MarkovBoundaryFinder | None = None,
        background_knowledge: BackgroundKnowledge = NO_KNOWLEDGE,
    ) -> None:
        super().__init__(ci_test, data, find_markov_boundary_matrix_fun, background_knowledge)

        # the Markov boundary that each variable had when its neighbors were learned
        self.first_markov_boundaries: dict[int, list[int]] = {}

        # v_structures[x][y] is the set of all z with x -> z <- y
        self.v_structures: dict[int, dict[int, set[int]]] = {}

        # triples (x, y, z) that passed a condition once and never need to be tested again
        # (SkipCheck_cond1 and SkipCheck_cond2 in the paper)
        self.passed_condition_1: set[tuple[int, int, int]] = set()
        self.passed_condition_2: set[tuple[int, int, int]] = set()

    def find_neighbors(self, var: int) -> list[int]:
        """Return the remaining neighbors of ``var``, see ``RecursiveLearner.find_neighbors``."""

        if var not in self.first_markov_boundaries:
            self.first_markov_boundaries[var] = self.get_markov_boundary(var)
        return super().find_neighbors(var)

    def is_removable(self, var: int) -> bool:
        """Check the two conditions of Theorem 18."""

        neighbors = self.find_neighbors(var)
        mb = self.get_markov_boundary(var)
        co_parents = [v for v in mb if v not in neighbors]

        if not self.check_condition_1(var, neighbors, mb):
            return False

        if var not in self.v_structures:
            self.v_structures[var] = self.find_v_structures(var, neighbors, co_parents, mb)

        return self.check_condition_2(var, neighbors, co_parents, mb)

    def check_condition_1(self, var: int, neighbors: list[int], mb: list[int]) -> bool:
        """Lemma 29: no two neighbors of ``var`` can be separated by a set that contains ``var``."""

        for y, z in combinations(neighbors, 2):
            if (var, y, z) in self.passed_condition_1:
                continue
            if self.find_sep_set(y, z, [v for v in mb if v not in (y, z)], given=(var,)) is not None:
                return False
            self.passed_condition_1.add((var, y, z))
        return True

    def find_v_structures(
        self, var: int, neighbors: list[int], co_parents: list[int], mb: list[int]
    ) -> dict[int, set[int]]:
        """Find the common children of ``var`` and each of its co-parents with Lemma 28.

        A neighbor Z is a common child of ``var`` and Y if it is not in their separating set and it is a neighbor
        of Y.
        """

        def are_neighbors(y: int, z: int) -> bool:
            if not self.skeleton.has_edge(y, z):
                if self.find_sep_set(y, z, [v for v in mb if v not in (y, z)] + [var]) is not None:
                    return False
                self.skeleton.add_edge(y, z)
            return True

        v_structures = {}
        for y in co_parents:
            # Lemma 28 only holds for a separating set inside the Markov boundary. The known one is from when the
            # neighbors of var were learned, and some of its variables may have left the Markov boundary since.
            sep_set = self.sep_sets[var][y]
            is_smallest = self.prepared_ci_test.always_finds_smallest
            if not (is_smallest and sep_set.issubset(mb)):
                smallest = self.find_sep_set(var, y, [v for v in mb if v != y], smallest=True)
                if smallest is None and not is_smallest:
                    first_mb = self.first_markov_boundaries[var]
                    smallest = self.find_sep_set(var, y, [v for v in first_mb if v != y], smallest=True)
                if smallest is not None:
                    sep_set = smallest

            v_structures[y] = {z for z in neighbors if z not in sep_set and are_neighbors(y, z)}
        return v_structures

    def check_condition_2(self, var: int, neighbors: list[int], co_parents: list[int], mb: list[int]) -> bool:
        """Lemma 30: no co-parent Y and neighbor Z can be separated by a set that contains ``var`` and a third
        variable that is a common child of ``var`` and Y.
        """

        for y in co_parents:
            for z in neighbors:
                if (var, y, z) in self.passed_condition_2:
                    continue

                candidates = [v for v in mb if v not in (y, z)]
                for child in self.v_structures[var][y].intersection(candidates):
                    # leaving out the children that were already tried avoids testing the same set twice
                    candidates.remove(child)
                    if self.find_sep_set(y, z, candidates, given=(var, child)) is not None:
                        return False
                self.passed_condition_2.add((var, y, z))
        return True

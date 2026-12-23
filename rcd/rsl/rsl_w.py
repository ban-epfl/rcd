"""RSL-W (RSL-omega in the paper): recursive structure learning for graphs with a bounded clique number.

Implements Algorithm 7 of the paper "Recursive Causal Discovery" (JMLR 2025). All theorem and proposition numbers
refer to that paper.
"""

from __future__ import annotations

from itertools import combinations

import networkx as nx
import numpy as np
import pandas as pd

from rcd.recursive_learner import RecursiveLearner
from rcd.utilities.orientation import orient_skeleton
from rcd.utilities.utils import CiTest, MarkovBoundaryFinder


def learn_and_get_skeleton(
    ci_test: CiTest,
    data: np.ndarray | pd.DataFrame,
    clique_num: int,
    find_markov_boundary_matrix_fun: MarkovBoundaryFinder | None = None,
) -> nx.Graph:
    """Learn the skeleton of a causal graph whose clique number is at most ``clique_num`` with RSL-W.

    RSL-W assumes that there are no latent variables.

    Parameters
    ----------
    ci_test : CiTest
        Conditional independence test, called as ``ci_test(x, y, cond_set, data)``.
    data : np.ndarray or pandas.DataFrame
        Data with one column per variable.
    clique_num : int
        Upper bound on the clique number of the true skeleton. If it is too small, the result can be wrong. If it
        is larger than needed, more CI tests are done.
    find_markov_boundary_matrix_fun : MarkovBoundaryFinder, optional
        Function that maps the data to a Markov boundary matrix. Defaults to ``compute_mb_gaussian``.

    Returns
    -------
    nx.Graph
        The learned skeleton. Node ``i`` is the variable in column ``i``.
    """

    rsl_w = _RSLBoundedClique(ci_test, data, clique_num, find_markov_boundary_matrix_fun)
    rsl_w.run()
    return rsl_w.skeleton


def learn_and_get_cpdag(
    ci_test: CiTest,
    data: np.ndarray | pd.DataFrame,
    clique_num: int,
    find_markov_boundary_matrix_fun: MarkovBoundaryFinder | None = None,
) -> nx.DiGraph:
    """Learn the CPDAG of a causal graph with RSL-W, which is the skeleton with edge directions where possible.

    Takes the same arguments and makes the same assumptions as ``learn_and_get_skeleton``. It needs some
    additional CI tests, all given at most one variable.

    Returns
    -------
    nx.DiGraph
        The learned CPDAG. Node ``i`` is the variable in column ``i``. An undirected edge is stored as two edges, one
        in each direction. See ``rcd.utilities.orientation``.
    """

    rsl_w = _RSLBoundedClique(ci_test, data, clique_num, find_markov_boundary_matrix_fun)
    rsl_w.run()
    return orient_skeleton(rsl_w.skeleton, rsl_w.get_sep_set, rsl_w.ci_test)


class _RSLBoundedClique(RecursiveLearner):
    """RSL-W. The recursion itself is in ``RecursiveLearner``."""

    def __init__(
        self,
        ci_test: CiTest,
        data: np.ndarray | pd.DataFrame,
        clique_num: int,
        find_markov_boundary_matrix_fun: MarkovBoundaryFinder | None = None,
    ) -> None:
        super().__init__(ci_test, data, find_markov_boundary_matrix_fun)
        self.clique_num = clique_num

    def is_removable(self, var: int) -> bool:
        """Check both conditions of Theorem 36 for every set S of at most ``clique_num - 2`` variables."""

        mb = self.get_markov_boundary(var)
        for size in range(max(self.clique_num - 1, 1)):
            for s in combinations(mb, size):
                mb_without_s = [v for v in mb if v not in s]

                for i, y in enumerate(mb_without_s):
                    # condition 2: var and Y are dependent given the rest of the Markov boundary
                    if self.ci_test(var, y, [v for v in mb_without_s if v != y]):
                        return False

                    # condition 1: Y and Z are dependent given var and the rest of the Markov boundary
                    for z in mb_without_s[i + 1 :]:
                        if self.ci_test(y, z, [v for v in mb_without_s if v not in (y, z)] + [var]):
                            return False
        return True

    def find_neighbors(self, var: int) -> list[int]:
        """Split the Markov boundary of a variable that meets Theorem 36 into neighbors and co-parents (Proposition 37).

        Y is a co-parent if removing some set S of size ``clique_num - 1`` from the conditioning set makes it
        independent of ``var``. S is then the set of their common children.
        """

        mb = self.get_markov_boundary(var)
        self.sep_sets[var] = {}
        for y in mb:
            others = [v for v in mb if v != y]
            for s in combinations(others, self.clique_num - 1):
                others_without_s = [v for v in others if v not in s]
                if self.ci_test(var, y, others_without_s):
                    self.sep_sets[var][y] = set(others_without_s)
                    break
        return [y for y in mb if y not in self.sep_sets[var]]

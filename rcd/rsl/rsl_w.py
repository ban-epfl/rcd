"""RSL-W (RSL-omega in the paper): recursive structure learning for graphs with a bounded clique number.

Implements Algorithm 7 of the paper "Recursive Causal Discovery" (JMLR 2025). All theorem and proposition numbers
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
    clique_num: int,
    find_markov_boundary_matrix_fun: MarkovBoundaryFinder | None = None,
    background_knowledge: BackgroundKnowledge = NO_KNOWLEDGE,
) -> nx.Graph:
    """Learn the skeleton of a causal graph whose clique number is at most ``clique_num`` with RSL-W.

    RSL-W assumes that there are no latent variables.

    Parameters
    ----------
    ci_test : CiTest or str
        Conditional independence test, called as ``ci_test(x, y, cond_set, data)``, or the name of a test in
        ``rcd.utilities.ci_tests``, such as ``"fisher_z"``. ``"auto"`` chooses one that suits the data, see
        ``choose_ci_test`` there.
    data : np.ndarray or pandas.DataFrame
        Data with one column per variable.
    clique_num : int
        Upper bound on the clique number of the true skeleton. If it is too small, the result can be wrong. If it
        is larger than needed, more CI tests are done.
    find_markov_boundary_matrix_fun : MarkovBoundaryFinder, optional
        Function that maps the data to a Markov boundary matrix. By default it depends on ``ci_test``, see the README.
    background_knowledge : BackgroundKnowledge, optional
        What you already know about the causal graph, see ``rcd.background_knowledge``.

    Returns
    -------
    nx.Graph
        The learned skeleton. Its nodes are the column names of a DataFrame, or the column indices of an array.
    """

    rsl_w = _RSLBoundedClique(ci_test, data, clique_num, find_markov_boundary_matrix_fun, background_knowledge)
    rsl_w.run()
    return name_nodes(rsl_w.skeleton, data)


def learn_and_get_cpdag(
    ci_test: CiTest | str,
    data: np.ndarray | pd.DataFrame,
    clique_num: int,
    find_markov_boundary_matrix_fun: MarkovBoundaryFinder | None = None,
    background_knowledge: BackgroundKnowledge = NO_KNOWLEDGE,
    use_score: bool = True,
) -> nx.DiGraph:
    """Learn the CPDAG of a causal graph with RSL-W, which is the skeleton with edge directions where possible.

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

    rsl_w = _RSLBoundedClique(ci_test, data, clique_num, find_markov_boundary_matrix_fun, background_knowledge)
    rsl_w.run()
    improve_directions = rsl_w.prepared_ci_test.improve_directions if use_score else None
    cpdag = orient_skeleton(
        rsl_w.skeleton, rsl_w.get_sep_set, rsl_w.ci_test, rsl_w.background_knowledge, improve_directions
    )
    return name_nodes(cpdag, data)


class _RSLBoundedClique(RecursiveLearner):
    """RSL-W. The recursion itself is in ``RecursiveLearner``."""

    def __init__(
        self,
        ci_test: CiTest | str,
        data: np.ndarray | pd.DataFrame,
        clique_num: int,
        find_markov_boundary_matrix_fun: MarkovBoundaryFinder | None = None,
        background_knowledge: BackgroundKnowledge = NO_KNOWLEDGE,
    ) -> None:
        super().__init__(ci_test, data, find_markov_boundary_matrix_fun, background_knowledge)
        self.clique_num = clique_num

    def is_removable(self, var: int) -> bool:
        """Check both conditions of Theorem 36 for every set S of at most ``clique_num - 2`` variables."""

        mb = self.get_markov_boundary(var)
        for size in range(max(self.clique_num - 1, 1)):
            for s in combinations(mb, size):
                # condition 1 is about pairs Y and Z, and condition 2 about ``var`` and Y. In both cases the two
                # variables must be dependent given all others that are not in S.
                if self.prepared_ci_test.any_independent([v for v in mb if v not in s] + [var], given=[]):
                    return False
        return True

    def find_neighbors(self, var: int) -> list[int]:
        """Split the Markov boundary of a variable that meets Theorem 36 into neighbors and co-parents (Proposition 37).

        Y is a co-parent if removing some set S of size ``clique_num - 1`` from the conditioning set makes it
        independent of ``var``. S is then the set of their common children.
        """

        mb = self.get_markov_boundary(var)
        self.sep_sets[var] = self.prepared_ci_test.find_co_parents(var, mb, num_left_out=self.clique_num - 1)
        return [y for y in mb if y not in self.sep_sets[var]]

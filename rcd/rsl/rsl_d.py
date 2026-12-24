"""RSL-D: recursive structure learning for diamond-free graphs.

Implements Algorithm 9 of the paper "Recursive Causal Discovery" (JMLR 2025). All theorem and proposition numbers
refer to that paper.
"""

from __future__ import annotations

from collections.abc import Callable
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
    find_markov_boundary_matrix_fun: MarkovBoundaryFinder | None = None,
) -> nx.Graph:
    """Learn the skeleton of a diamond-free causal graph with RSL-D.

    RSL-D assumes that there are no latent variables and that the graph has no diamonds. A diamond (Figure 5 of the
    paper) consists of two non-adjacent parents of the same variable, and a third parent that is adjacent to both.
    If the graph does have diamonds, RSL-D still finds all edges, but possibly also some extra ones (Remark 52).

    Parameters
    ----------
    ci_test : CiTest
        Conditional independence test, called as ``ci_test(x, y, cond_set, data)``.
    data : np.ndarray or pandas.DataFrame
        Data with one column per variable.
    find_markov_boundary_matrix_fun : MarkovBoundaryFinder, optional
        Function that maps the data to a Markov boundary matrix. Defaults to ``compute_mb_gaussian``.

    Returns
    -------
    nx.Graph
        The learned skeleton. Node ``i`` is the variable in column ``i``.
    """

    rsl_d = _RSLDiamondFree(ci_test, data, find_markov_boundary_matrix_fun)
    rsl_d.run()
    return rsl_d.skeleton


def learn_and_get_cpdag(
    ci_test: CiTest,
    data: np.ndarray | pd.DataFrame,
    find_markov_boundary_matrix_fun: MarkovBoundaryFinder | None = None,
) -> nx.DiGraph:
    """Learn the CPDAG of a causal graph with RSL-D, which is the skeleton with edge directions where possible.

    Takes the same arguments and makes the same assumptions as ``learn_and_get_skeleton``. It needs some
    additional CI tests, all given at most one variable. If the graph has diamonds, there can be extra
    edges, and then also wrong directions.

    Returns
    -------
    nx.DiGraph
        The learned CPDAG. Node ``i`` is the variable in column ``i``. An undirected edge is stored as two edges, one
        in each direction. See ``rcd.utilities.orientation``.
    """

    rsl_d = _RSLDiamondFree(ci_test, data, find_markov_boundary_matrix_fun)
    rsl_d.run()
    return orient_skeleton(rsl_d.skeleton, rsl_d.get_sep_set, rsl_d.ci_test)


class _RSLDiamondFree(RecursiveLearner):
    """RSL-D. The recursion itself is in ``RecursiveLearner``."""

    def is_removable(self, var: int) -> bool:
        """Check Theorem 39: every Y and Z are dependent given ``var`` and the rest of its Markov boundary."""

        mb = self.get_markov_boundary(var)
        return not any(self.ci_test(y, z, [v for v in mb if v not in (y, z)] + [var]) for y, z in combinations(mb, 2))

    def find_neighbors(self, var: int) -> list[int]:
        """Return the neighbors of a removable variable."""

        mb = self.get_markov_boundary(var)
        self.sep_sets[var] = find_co_parents_diamond_free(self.ci_test, var, mb)
        return [y for y in mb if y not in self.sep_sets[var]]

    def find_affected_vars(self, var: int, neighbors: list[int]) -> list[int]:
        """Return the variables that might leave each other's Markov boundary once ``var`` is removed.

        A removable variable with a co-parent has a child that is also a child of all its parents (Theorem 18). The
        parents then stay in each other's Markov boundary, so there is nothing to update.
        """

        has_co_parents = len(self.get_markov_boundary(var)) > len(neighbors)
        return [] if has_co_parents else neighbors


def find_co_parents_diamond_free(
    ci_test: Callable[[int, int, list[int]], bool], var: int, mb: list[int]
) -> dict[int, set[int]]:
    """Find the co-parents of ``var`` in its Markov boundary ``mb``, and a separating set for each (Proposition 40).

    Y is a co-parent if removing some Z from the conditioning set makes it independent of ``var``. Z is then their
    only common child. All other variables in the Markov boundary are neighbors of ``var``.
    """

    sep_sets = {}
    for y in mb:
        for z in mb:
            others = [v for v in mb if v not in (y, z)]
            if y != z and ci_test(var, y, others):
                sep_sets[y] = set(others)
                break
    return sep_sets

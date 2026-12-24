"""RSL-D: recursive structure learning for diamond-free graphs.

Implements Algorithm 9 of the paper "Recursive Causal Discovery" (JMLR 2025). All theorem and proposition numbers
refer to that paper.
"""

from __future__ import annotations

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
    """Learn the skeleton of a diamond-free causal graph with RSL-D.

    RSL-D assumes that there are no latent variables and that the graph has no diamonds. A diamond (Figure 5 of the
    paper) consists of two non-adjacent parents of the same variable, and a third parent that is adjacent to both.
    If the graph does have diamonds, RSL-D still finds all edges, but possibly also some extra ones (Remark 52).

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

    rsl_d = _RSLDiamondFree(ci_test, data, find_markov_boundary_matrix_fun, background_knowledge)
    rsl_d.run()
    return name_nodes(rsl_d.skeleton, data)


def learn_and_get_cpdag(
    ci_test: CiTest | str,
    data: np.ndarray | pd.DataFrame,
    find_markov_boundary_matrix_fun: MarkovBoundaryFinder | None = None,
    background_knowledge: BackgroundKnowledge = NO_KNOWLEDGE,
    use_score: bool = True,
) -> nx.DiGraph:
    """Learn the CPDAG of a causal graph with RSL-D, which is the skeleton with edge directions where possible.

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

    rsl_d = _RSLDiamondFree(ci_test, data, find_markov_boundary_matrix_fun, background_knowledge)
    rsl_d.run()
    improve_directions = rsl_d.prepared_ci_test.improve_directions if use_score else None
    cpdag = orient_skeleton(
        rsl_d.skeleton, rsl_d.get_sep_set, rsl_d.ci_test, rsl_d.background_knowledge, improve_directions
    )
    return name_nodes(cpdag, data)


class _RSLDiamondFree(RecursiveLearner):
    """RSL-D. The recursion itself is in ``RecursiveLearner``."""

    def is_removable(self, var: int) -> bool:
        """Check Theorem 39: every Y and Z are dependent given ``var`` and the rest of its Markov boundary."""

        return not self.prepared_ci_test.any_independent(self.get_markov_boundary(var), given=[var])

    def find_neighbors(self, var: int) -> list[int]:
        """Split the Markov boundary of a removable variable into neighbors and co-parents (Proposition 40).

        Y is a co-parent if removing some Z from the conditioning set makes it independent of ``var``. Z is then their
        only common child.
        """

        mb = self.get_markov_boundary(var)
        self.sep_sets[var] = self.prepared_ci_test.find_co_parents(var, mb, num_left_out=1)
        return [y for y in mb if y not in self.sep_sets[var]]

    def find_affected_vars(self, var: int, neighbors: list[int]) -> list[int]:
        """Return the variables that might leave each other's Markov boundary once ``var`` is removed.

        A removable variable with a co-parent has a child that is also a child of all its parents (Theorem 18). The
        parents then stay in each other's Markov boundary, so there is nothing to update.
        """

        has_co_parents = len(self.get_markov_boundary(var)) > len(neighbors)
        return [] if has_co_parents else neighbors

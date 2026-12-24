"""L-MARVEL: recursive causal discovery in the presence of latent variables.

Implements Algorithm 6 of the paper "Recursive Causal Discovery" (JMLR 2025). All theorem and lemma numbers refer to
that paper.
"""

from __future__ import annotations

import networkx as nx
import numpy as np
import pandas as pd

from rcd.background_knowledge import NO_KNOWLEDGE, BackgroundKnowledge
from rcd.recursive_learner import RecursiveLearner
from rcd.utilities.pag import orient_skeleton_with_latents
from rcd.utilities.utils import CiTest, MarkovBoundaryFinder, name_nodes


def learn_and_get_skeleton(
    ci_test: CiTest | str,
    data: np.ndarray | pd.DataFrame,
    find_markov_boundary_matrix_fun: MarkovBoundaryFinder | None = None,
    background_knowledge: BackgroundKnowledge = NO_KNOWLEDGE,
) -> nx.Graph:
    """Learn the skeleton of a causal graph that may have latent variables with L-MARVEL.

    The result is the skeleton of the maximal ancestral graph (MAG) over the observed variables: two variables are
    neighbors if no set of observed variables separates them. The number of CI tests grows exponentially with the
    size of the Markov boundaries.

    Parameters
    ----------
    ci_test : CiTest or str
        Conditional independence test, called as ``ci_test(x, y, cond_set, data)``, or the name of a test in
        ``rcd.utilities.ci_tests``, such as ``"fisher_z"``. ``"auto"`` chooses one that suits the data, see
        ``choose_ci_test`` there.
    data : np.ndarray or pandas.DataFrame
        Data with one column per observed variable.
    find_markov_boundary_matrix_fun : MarkovBoundaryFinder, optional
        Function that maps the data to a Markov boundary matrix. By default it depends on ``ci_test``, see the README.
    background_knowledge : BackgroundKnowledge, optional
        The order of the variables in time, see ``rcd.background_knowledge``. L-MARVEL only takes ``tiers``. Required
        and forbidden edges raise a ``ValueError``.

    Returns
    -------
    nx.Graph
        The learned skeleton. Its nodes are the column names of a DataFrame, or the column indices of an array.
    """

    l_marvel = _LMarvel(ci_test, data, find_markov_boundary_matrix_fun, background_knowledge)
    l_marvel.run()
    return name_nodes(l_marvel.skeleton, data)


def learn_and_get_pag(
    ci_test: CiTest | str,
    data: np.ndarray | pd.DataFrame,
    find_markov_boundary_matrix_fun: MarkovBoundaryFinder | None = None,
    background_knowledge: BackgroundKnowledge = NO_KNOWLEDGE,
) -> nx.DiGraph:
    """Learn the PAG of a causal graph that may have latent variables with L-MARVEL.

    The partial ancestral graph (PAG) is the skeleton with all arrowheads and tails that CI tests can determine. This
    takes the same arguments, makes the same assumptions and does the same CI tests as ``learn_and_get_skeleton``.

    Returns
    -------
    nx.DiGraph
        The learned PAG. Its nodes are the column names of a DataFrame, or the column indices of an array. For two
        neighbors ``a`` and ``b``, ``pag[a][b]["mark"]`` is the mark at the end of ``b``: ``">"``, ``"-"``, or ``"o"``
        if it can be both. See ``rcd.utilities.pag``.
    """

    l_marvel = _LMarvel(ci_test, data, find_markov_boundary_matrix_fun, background_knowledge)
    l_marvel.run()
    pag = orient_skeleton_with_latents(l_marvel.skeleton, l_marvel.get_sep_set, l_marvel.background_knowledge)
    return name_nodes(pag, data)


class _LMarvel(RecursiveLearner):
    """L-MARVEL. The recursion itself is in ``RecursiveLearner``."""

    def __init__(
        self,
        ci_test: CiTest | str,
        data: np.ndarray | pd.DataFrame,
        find_markov_boundary_matrix_fun: MarkovBoundaryFinder | None = None,
        background_knowledge: BackgroundKnowledge = NO_KNOWLEDGE,
    ) -> None:
        background_knowledge.check_only_tiers()
        super().__init__(ci_test, data, find_markov_boundary_matrix_fun, background_knowledge)

        # (x, {y, z}) that passed Theorem 32 once and never need to be tested again (SkipCheck_mat in the paper)
        self.passed_check: set[tuple[int, frozenset[int]]] = set()

    def is_removable(self, var: int) -> bool:
        """Check Theorem 32 for every Y in the Markov boundary and every neighbor Z of ``var``.

        At least one of these must hold:

        1. some subset of the Markov boundary separates Y and Z
        2. no subset of the Markov boundary together with ``var`` separates Y and Z
        """

        mb = self.get_markov_boundary(var)
        for z in self.find_neighbors(var):
            for y in mb:
                triple = (var, frozenset((y, z)))
                if y == z or triple in self.passed_check:
                    continue

                others = [v for v in mb if v not in (y, z)]
                separable = self.find_sep_set(y, z, others) is not None
                if not separable and self.find_sep_set(y, z, others, given=(var,)) is not None:
                    return False
                self.passed_check.add(triple)
        return True

    def find_affected_vars(self, var: int, neighbors: list[int]) -> list[int]:
        """Return the whole Markov boundary of ``var``.

        With latent variables, Y and Z can be in each other's Markov boundary only because of a longer collider path
        through ``var``, for example Y -> V <-> ``var`` <- Z, where Y is not a neighbor of ``var``.
        """

        return self.get_markov_boundary(var)

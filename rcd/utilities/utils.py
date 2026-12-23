"""Shared helpers: Markov boundaries, data conversion and evaluation of learned skeletons."""

from __future__ import annotations

from collections.abc import Callable
from itertools import combinations

import networkx as nx
import numpy as np
import pandas as pd
from scipy.linalg import lapack
from scipy.special import ndtri

from rcd import _core

CiTest = Callable[[int, int, list[int], np.ndarray], bool]
"""``ci_test(x, y, cond_set, data)`` returns ``True`` if columns ``x`` and ``y`` are independent given ``cond_set``."""

MarkovBoundaryFinder = Callable[[np.ndarray], np.ndarray]
"""Maps data to a symmetric boolean matrix, where entry ``(i, j)`` says if ``j`` is in the Markov boundary of ``i``."""


def sanitize_data(data: pd.DataFrame | np.ndarray) -> np.ndarray:
    """Return ``data`` as a two-dimensional NumPy array with one column per variable."""

    if isinstance(data, pd.DataFrame):
        return data.to_numpy()
    if not isinstance(data, np.ndarray):
        raise TypeError("Input must be a pandas DataFrame or a numpy array.")
    if data.ndim != 2:
        raise ValueError("Input numpy array is not a matrix (2-dimensional).")
    return data


def get_clique_number(graph: nx.Graph) -> int:
    """Return the size of the largest clique of ``graph``."""

    return max(len(clique) for clique in nx.find_cliques(graph))


def f1_score_edges(
    true_graph: nx.Graph,
    est_graph: nx.Graph,
    return_only_f1: bool = True,
) -> float | tuple[float, float, float]:
    """Compare the edges of an estimated skeleton with the true one.

    Parameters
    ----------
    true_graph : nx.Graph
        The true skeleton.
    est_graph : nx.Graph
        The learned skeleton.
    return_only_f1 : bool
        If ``False``, return ``(precision, recall, f1_score)`` instead of only the F1 score.

    Returns
    -------
    float or tuple[float, float, float]
        The score(s). A score whose denominator is zero is reported as 0, so two empty graphs have an F1 score of 0.
    """

    # an undirected edge can be listed as (u, v) in one graph and as (v, u) in the other
    true_edges = {frozenset(edge) for edge in true_graph.edges()}
    est_edges = {frozenset(edge) for edge in est_graph.edges()}
    num_correct = len(true_edges & est_edges)

    precision = num_correct / len(est_edges) if est_edges else 0
    recall = num_correct / len(true_edges) if true_edges else 0
    f1_score = 2 * precision * recall / (precision + recall) if num_correct else 0

    if return_only_f1:
        return f1_score
    return precision, recall, f1_score


def compute_mb(data: np.ndarray, ci_test: CiTest) -> np.ndarray:
    """Compute the Markov boundary matrix with any CI test, by total conditioning (Section 5.5 of the paper).

    Two variables are in each other's Markov boundary if they are dependent given all other variables.
    """

    num_vars = data.shape[1]
    markov_boundary_matrix = np.zeros((num_vars, num_vars), dtype=bool)
    for i, j in combinations(range(num_vars), 2):
        others = [v for v in range(num_vars) if v not in (i, j)]
        markov_boundary_matrix[i, j] = markov_boundary_matrix[j, i] = not ci_test(i, j, others, data)
    return markov_boundary_matrix


def compute_mb_gaussian(data: np.ndarray, sig_level: float | None = None) -> np.ndarray:
    """Compute the Markov boundary matrix of Gaussian data, by total conditioning with Fisher's z-test.

    Gives the same result as ``compute_mb`` with ``fisher_z``, but gets all partial correlations at once from the
    inverse of the correlation matrix.

    Parameters
    ----------
    data : np.ndarray
        Data with one column per variable. Needs at least two more samples than variables.
    sig_level : float, optional
        Significance level of the tests. Defaults to ``1 / num_vars**2``.
    """

    num_samples, num_vars = data.shape
    if sig_level is None:
        sig_level = 1 / num_vars**2
    return total_conditioning_gaussian(np.corrcoef(data, rowvar=False), num_samples, sig_level)


def total_conditioning_gaussian(corr: np.ndarray, num_samples: int, sig_level: float) -> np.ndarray:
    """Do the work of ``compute_mb_gaussian``, given the correlation matrix."""

    num_vars = len(corr)
    if num_samples <= num_vars + 1:
        raise ValueError(
            f"compute_mb_gaussian needs more than {num_vars + 1} samples for {num_vars} variables, got {num_samples}."
        )

    # each test conditions on num_vars - 2 variables
    critical = fisher_z_critical_value(num_samples, num_vars - 2, sig_level)

    # a Cholesky factorization is much faster than the pseudoinverse, but only works without linear dependencies
    precision, failed = lapack.dpotrf(np.array(corr, order="F"), overwrite_a=True)
    if not failed:
        precision, failed = lapack.dpotri(precision, overwrite_c=True)
    if failed or not np.diag(precision).max() < 1e8:
        precision = np.asfortranarray(np.linalg.pinv(corr))
    return _core.strong_pairs(precision.T, critical)


def fisher_z_critical_value(num_samples: int, num_given: int | np.ndarray, sig_level: float) -> float | np.ndarray:
    """Return the smallest absolute partial correlation given ``num_given`` variables that Fisher's z-test rejects."""

    dof = np.maximum(num_samples - num_given - 3, 1)
    return np.tanh(ndtri(1 - sig_level / 2) / np.sqrt(dof))


def update_markov_boundary_matrix(
    markov_boundary_matrix: np.ndarray,
    mb_sizes: np.ndarray,
    ci_test: Callable[[int, int, list[int]], bool],
    var: int,
    affected_vars: list[int],
    skip_check: np.ndarray,
) -> None:
    """Update the Markov boundaries in place after removing ``var`` (Algorithm 11).

    Parameters
    ----------
    markov_boundary_matrix : np.ndarray
        Symmetric boolean Markov boundary matrix.
    mb_sizes : np.ndarray
        Number of variables in each Markov boundary, also updated in place.
    ci_test : Callable[[int, int, list[int]], bool]
        Conditional independence test, called as ``ci_test(x, y, cond_set)``.
    var : int
        Variable that is removed.
    affected_vars : list[int]
        Variables that might leave each other's Markov boundary because ``var`` is removed.
    skip_check : np.ndarray
        Boolean array that is set to ``False`` for each variable whose Markov boundary changes.
    """

    mb = np.flatnonzero(markov_boundary_matrix[var])
    skip_check[mb] = False
    markov_boundary_matrix[var, mb] = markov_boundary_matrix[mb, var] = False
    mb_sizes[mb] -= 1
    mb_sizes[var] = 0

    for y, z in combinations(affected_vars, 2):
        if not markov_boundary_matrix[y, z]:
            continue

        # given its Markov boundary, a variable is independent of all others, so test with the smaller boundary
        smaller = min(z, y, key=mb_sizes.__getitem__)
        cond_set = [v for v in np.flatnonzero(markov_boundary_matrix[smaller]).tolist() if v not in (y, z)]
        if ci_test(y, z, cond_set):
            markov_boundary_matrix[y, z] = markov_boundary_matrix[z, y] = False
            mb_sizes[[y, z]] -= 1
            skip_check[[y, z]] = False

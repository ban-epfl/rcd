"""Shared helpers: Markov boundaries, data conversion and evaluation of learned skeletons."""

from __future__ import annotations

from collections.abc import Callable
from itertools import combinations

import networkx as nx
import numpy as np
import pandas as pd
from scipy.special import ndtri

REMOVABLE_NOT_FOUND = -1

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


def sort_vars_by_mkb_size(markov_boundary_matrix: np.ndarray, var_idx_arr: np.ndarray) -> np.ndarray:
    """Return ``var_idx_arr`` sorted by ascending Markov-boundary size."""

    # sort variables by the size of their Markov boundary
    mb_size = np.sum(markov_boundary_matrix, axis=1)
    sort_indices = np.argsort(mb_size)
    sorted_var_idx = np.asarray(var_idx_arr, dtype=int)[sort_indices]
    return sorted_var_idx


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
    if num_samples <= num_vars + 1:
        raise ValueError(
            f"compute_mb_gaussian needs more than {num_vars + 1} samples for {num_vars} variables, got {num_samples}."
        )
    if sig_level is None:
        sig_level = 1 / num_vars**2

    precision = np.linalg.pinv(np.corrcoef(data, rowvar=False))
    scale = np.sqrt(np.diag(precision))
    partial_corr = np.abs(precision / np.outer(scale, scale))

    # each test conditions on num_vars - 2 variables, which leaves num_samples - (num_vars - 2) - 3 degrees of freedom
    threshold = np.tanh(ndtri(1 - sig_level / 2) / np.sqrt(num_samples - num_vars - 1))
    markov_boundary_matrix = partial_corr > threshold
    np.fill_diagonal(markov_boundary_matrix, False)
    return markov_boundary_matrix


def update_markov_boundary_matrix(
    markov_boundary_matrix: np.ndarray,
    data_included_ci_test: Callable[[int, int, list[int]], bool],
    var: int,
    var_neighbors: np.ndarray,
    is_diamond_free: bool = False,
    skip_check: np.ndarray | None = None,
) -> None:
    """Update ``markov_boundary_matrix`` after removing ``var``.

    Parameters
    ----------
    markov_boundary_matrix : np.ndarray
        Symmetric boolean Markov-boundary matrix.
    data_included_ci_test : Callable[[int, int, list[int]], bool]
        Wrapper around the CI oracle with data bound already.
    var : int
        Variable being removed.
    var_neighbors : np.ndarray
        Indices of the neighbors of ``var``.
    is_diamond_free : bool, default False
        Set to ``True`` when applying the diamond-free sufficient condition.
    skip_check : np.ndarray, optional
        Boolean array tracking which variables' removability checks can be skipped.
    """

    var_markov_boundary = np.flatnonzero(markov_boundary_matrix[var])

    # Remove var from Markov boundaries
    markov_boundary_matrix[var_markov_boundary, var] = False
    markov_boundary_matrix[var, var_markov_boundary] = False

    if skip_check is not None:
        skip_check[var_markov_boundary] = False

    if is_diamond_free:
        if len(var_markov_boundary) > len(var_neighbors):
            # Sufficient condition for diamond-free graphs
            return

    # Find nodes whose co-parent status changes after removing var
    # Only remove Y from Markov boundary of Z iff var is their ONLY common child and they are NOT neighbors
    for ne_idx_y in range(len(var_neighbors) - 1):  # -1 because no need to check last variable and also symmetry
        for ne_idx_z in range(ne_idx_y + 1, len(var_neighbors)):
            var_y = var_neighbors[ne_idx_y]
            var_z = var_neighbors[ne_idx_z]

            # determine whether the markov boundary of var_y or var_z is smaller, and use the smaller one as cond_set
            var_y_markov_boundary = np.flatnonzero(markov_boundary_matrix[var_y])
            var_z_markov_boundary = np.flatnonzero(markov_boundary_matrix[var_z])
            if np.sum(markov_boundary_matrix[var_y]) < np.sum(markov_boundary_matrix[var_z]):
                cond_set = list(set(var_y_markov_boundary) - {var_z})
            else:
                cond_set = list(set(var_z_markov_boundary) - {var_y})

            if data_included_ci_test(var_y, var_z, cond_set):
                # Y and Z are co-parents and thus NOT neighbors
                markov_boundary_matrix[var_y, var_z] = False
                markov_boundary_matrix[var_z, var_y] = False

                if skip_check is not None:
                    skip_check[var_y] = False
                    skip_check[var_z] = False


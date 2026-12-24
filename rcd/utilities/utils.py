"""Shared helpers: Markov boundaries, data conversion, names and evaluation of learned skeletons."""

from __future__ import annotations

from collections.abc import Callable
from itertools import combinations

import networkx as nx
import numpy as np
import pandas as pd

from rcd.linear_algebra import correlation_matrix
from rcd.markov_boundaries import (
    discrete_boundary_search,
    local_search_critical_values,
    local_search_gaussian,
    number_values,
    symmetric_matrix,
    total_conditioning_gaussian,
)
from rcd.missing_values import count_samples, reject_missing_values

CiTest = Callable[[int, int, list[int], np.ndarray], bool]
"""``ci_test(x, y, cond_set, data)`` returns ``True`` if columns ``x`` and ``y`` are independent given ``cond_set``."""

MarkovBoundaryFinder = Callable[[np.ndarray], np.ndarray]
"""Maps data to a symmetric boolean matrix, where entry ``(i, j)`` says if ``j`` is in the Markov boundary of ``i``."""


def sanitize_data(data: pd.DataFrame | np.ndarray) -> np.ndarray:
    """Return ``data`` as a two-dimensional NumPy array with one column per variable."""

    if isinstance(data, pd.DataFrame):
        if not data.columns.is_unique:
            raise ValueError(f"Several columns are called '{data.columns[data.columns.duplicated()][0]}'.")
        return data.to_numpy(na_value=np.nan)
    if not isinstance(data, np.ndarray):
        raise TypeError("Input must be a pandas DataFrame or a numpy array.")
    if data.ndim != 2:
        raise ValueError("Input numpy array is not a matrix (2-dimensional).")
    return data


def name_nodes(graph: nx.Graph, data: pd.DataFrame | np.ndarray) -> nx.Graph:
    """Replace the column indices in ``graph`` by the column names of ``data``, if it has any."""

    if not isinstance(data, pd.DataFrame) or data.columns.equals(pd.RangeIndex(data.shape[1])):
        return graph
    return nx.relabel_nodes(graph, dict(enumerate(data.columns)))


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


def compute_mb(data: np.ndarray | pd.DataFrame, ci_test: CiTest) -> np.ndarray:
    """Compute the Markov boundary matrix with any CI test, by total conditioning (Section 5.5 of the paper).

    Two variables are in each other's Markov boundary if they are dependent given all other variables.
    """

    from rcd.prepared_ci_test import prepare_ci_test  # it needs this module

    ci_test = prepare_ci_test(ci_test, data)
    num_vars = data.shape[1]
    markov_boundary_matrix = np.zeros((num_vars, num_vars), dtype=bool)
    for i, j in combinations(range(num_vars), 2):
        others = [v for v in range(num_vars) if v not in (i, j)]
        markov_boundary_matrix[i, j] = markov_boundary_matrix[j, i] = not ci_test.is_independent(i, j, others)
    return markov_boundary_matrix


def compute_mb_gaussian(data: np.ndarray | pd.DataFrame, sig_level: float | None = None) -> np.ndarray:
    """Compute the Markov boundary matrix of Gaussian data, by total conditioning with Fisher's z-test.

    Gives the same result as ``compute_mb`` with ``fisher_z``, but gets all partial correlations at once from the
    inverse of the correlation matrix.

    Parameters
    ----------
    data : np.ndarray or pandas.DataFrame
        Data with one column per variable. Needs at least two more samples than variables.
    sig_level : float, optional
        Significance level of the tests. Defaults to ``1 / num_vars**2``.
    """

    data = sanitize_data(data)
    num_samples, num_vars = count_samples(data), data.shape[1]
    if sig_level is None:
        sig_level = 1 / num_vars**2
    return total_conditioning_gaussian(correlation_matrix(data), num_samples, sig_level)


def compute_mb_gaussian_local(
    data: np.ndarray | pd.DataFrame, add_level: float | None = None, keep_level: float | None = None
) -> np.ndarray:
    """Compute the Markov boundary matrix of Gaussian data by a local search, also with fewer samples than variables.

    For each variable, adds the variable with the largest partial correlation given those already chosen, as long as
    Fisher's z-test finds a dependence. Then removes the chosen variables that are independent given the others, and
    repeats. Two variables are in each other's Markov boundary if at least one of the two searches finds the other.

    Parameters
    ----------
    data : np.ndarray or pandas.DataFrame
        Data with one column per variable.
    add_level : float, optional
        Significance level to add a variable. Defaults to ``0.5 / num_vars``.
    keep_level : float, optional
        Significance level to keep a variable. Defaults to ``1 / num_vars**2``.
    """

    data = sanitize_data(data)
    corr = correlation_matrix(data)
    return local_search_gaussian(corr, local_search_critical_values(corr, count_samples(data), add_level, keep_level))


def compute_mb_discrete(data: np.ndarray | pd.DataFrame, sig_level: float | None = None) -> np.ndarray:
    """Compute the Markov boundary matrix of discrete data by a local search with the G-test.

    Works for many variables, because each test conditions on only a few of them. For each variable, adds the variable
    with the strongest dependence given those already chosen, and drops those that are independent. A second run among
    the neighbors of neighbors finds the co-parents. After each run, removes the chosen variables that are independent
    given the others. Two variables are in each other's Markov boundary if at least one of the two searches finds the
    other.

    Parameters
    ----------
    data : np.ndarray or pandas.DataFrame
        Data with one column per variable, which has at most 256 different values.
    sig_level : float, optional
        Significance level of the tests. Defaults to ``1 / num_vars**2``.
    """

    data = sanitize_data(data)
    reject_missing_values(data)
    return symmetric_matrix(discrete_boundary_search(number_values(data), sig_level).find_all())

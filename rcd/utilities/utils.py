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


def markov_boundaries_gaussian(corr: np.ndarray, num_samples: int, num_all_vars: int) -> np.ndarray:
    """Compute the Markov boundary matrix that the algorithms use by default, from the correlation matrix.

    With enough samples, this is ``compute_mb_gaussian``, and otherwise ``compute_mb_gaussian_local``. The significance
    levels depend on the number of all variables, also when ``corr`` has only some of them. Otherwise the tests would be
    less and less strict for ROL-HC, which looks at fewer and fewer variables.
    """

    if num_samples > len(corr) + 1:
        return total_conditioning_gaussian(corr, num_samples, sig_level=1 / num_all_vars**2)
    return local_search_gaussian(corr, num_samples, add_level=0.5 / num_all_vars, keep_level=1 / num_all_vars**2)


def total_conditioning_gaussian(corr: np.ndarray, num_samples: int, sig_level: float) -> np.ndarray:
    """Do the work of ``compute_mb_gaussian``, given the correlation matrix."""

    num_vars = len(corr)
    if num_samples <= num_vars + 1:
        raise ValueError(
            f"compute_mb_gaussian needs more than {num_vars + 1} samples for {num_vars} variables, got {num_samples}. "
            "Use compute_mb_gaussian_local instead."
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


def compute_mb_gaussian_local(
    data: np.ndarray, add_level: float | None = None, keep_level: float | None = None
) -> np.ndarray:
    """Compute the Markov boundary matrix of Gaussian data by a local search, also with fewer samples than variables.

    For each variable, adds the variable with the largest partial correlation given those already chosen, as long as
    Fisher's z-test finds a dependence. Then removes the chosen variables that are independent given the others, and
    repeats. Two variables are in each other's Markov boundary if at least one of the two searches finds the other.

    Parameters
    ----------
    data : np.ndarray
        Data with one column per variable.
    add_level : float, optional
        Significance level to add a variable. Defaults to ``0.5 / num_vars``.
    keep_level : float, optional
        Significance level to keep a variable. Defaults to ``1 / num_vars**2``.
    """

    num_samples, num_vars = data.shape
    if add_level is None:
        add_level = 0.5 / num_vars
    if keep_level is None:
        keep_level = 1 / num_vars**2
    return local_search_gaussian(np.corrcoef(data, rowvar=False), num_samples, add_level, keep_level)


def local_search_gaussian(corr: np.ndarray, num_samples: int, add_level: float, keep_level: float) -> np.ndarray:
    """Do the work of ``compute_mb_gaussian_local``, given the correlation matrix."""

    num_vars = len(corr)
    if num_samples < 5:
        raise ValueError(f"compute_mb_gaussian_local needs at least 5 samples, got {num_samples}.")
    if not np.isfinite(corr).all():
        raise ValueError("The data have missing values or a variable that is constant.")

    num_given = np.arange(min(num_vars - 1, num_samples - 4))
    searches = _core.local_markov_boundaries(
        corr,
        fisher_z_critical_value(num_samples, num_given, add_level),
        fisher_z_critical_value(num_samples, num_given, keep_level),
    )
    return _symmetric_matrix(searches)


def compute_mb_discrete(data: np.ndarray, sig_level: float | None = None) -> np.ndarray:
    """Compute the Markov boundary matrix of discrete data by a local search with the G-test.

    Works for many variables, because each test conditions on only a few of them. For each variable, adds the variable
    with the strongest dependence given those already chosen, and drops those that are independent. A second run among
    the neighbors of neighbors finds the co-parents. After each run, removes the chosen variables that are independent
    given the others. Two variables are in each other's Markov boundary if at least one of the two searches finds the
    other.

    Parameters
    ----------
    data : np.ndarray
        Data with one column per variable, which has at most 256 different values.
    sig_level : float, optional
        Significance level of the tests. Defaults to ``1 / num_vars**2``.
    """

    if sig_level is None:
        sig_level = 1 / data.shape[1] ** 2
    return markov_boundaries_discrete(number_values(data), sig_level)


def markov_boundaries_discrete(values: np.ndarray, sig_level: float) -> np.ndarray:
    """Do the work of ``compute_mb_discrete``, given the result of ``number_values``."""

    return _symmetric_matrix(_core.discrete_markov_boundaries(values, ndtri(1 - sig_level)))


def _symmetric_matrix(searches: list[list[int]]) -> np.ndarray:
    """Return the matrix that is true for two variables if the search for one of them has found the other."""

    matrix = np.zeros((len(searches), len(searches)), dtype=bool)
    for var, found in enumerate(searches):
        matrix[var, found] = matrix[found, var] = True
    return matrix


def number_values(data: np.ndarray) -> np.ndarray:
    """Number the different values of each variable. Returns one ROW per variable, unlike ``data``."""

    if data.dtype.kind in "iub":
        # much faster than np.unique, and numbers that do not occur do no harm
        numbers = data.astype(np.int64) - data.min(axis=0)
        if numbers.max() < 256:
            return np.ascontiguousarray(numbers.T.astype(np.uint8))

    numbers = np.empty(data.shape[::-1], dtype=np.uint8)
    for var, column in enumerate(data.T):
        values, column_numbers = np.unique(column, return_inverse=True)
        if len(values) > 256:
            raise ValueError(f"Column {var} has {len(values)} different values. Discrete data can have at most 256.")
        numbers[var] = column_numbers
    return numbers


def fisher_z_critical_value(num_samples: int, num_given: int | np.ndarray, sig_level: float) -> float | np.ndarray:
    """Return the smallest absolute partial correlation given ``num_given`` variables that Fisher's z-test rejects."""

    dof = np.maximum(num_samples - num_given - 3, 1)
    return np.tanh(ndtri(1 - sig_level / 2) / np.sqrt(dof))

"""Conditional independence (CI) tests.

All tests can be passed to the learning algorithms. They are called as ``ci_test(x_idx, y_idx, cond_set, data)`` and
return ``True`` if the columns ``x_idx`` and ``y_idx`` of the data are independent given the columns in ``cond_set``.
"""

from __future__ import annotations

from collections.abc import Iterable
from functools import partial

import networkx as nx
import numpy as np
import pandas as pd
from scipy import stats
from scipy.special import ndtri

from rcd.utilities.utils import CiTest, sanitize_data


def is_d_separated(graph: nx.DiGraph, x: int, y: int, z: Iterable[int]) -> bool:
    """Return whether ``x`` and ``y`` are d-separated by ``z`` in a DAG."""

    return nx.is_d_separator(graph, {x}, {y}, set(z))


def get_perfect_ci_test(adj_mat: np.ndarray) -> CiTest:
    """Return a CI test that never makes mistakes, because it reads the answer from the true causal graph.

    Parameters
    ----------
    adj_mat : np.ndarray
        Adjacency matrix of the true DAG, where entry ``(i, j)`` is nonzero if there is an edge ``i -> j``.
    """

    dag = nx.from_numpy_array(adj_mat, create_using=nx.DiGraph)

    def perfect_ci_test(x_idx: int, y_idx: int, cond_set: list[int], data: np.ndarray | None = None) -> bool:
        return is_d_separated(dag, x_idx, y_idx, cond_set)

    return perfect_ci_test


def fisher_z(
    x_idx: int,
    y_idx: int,
    cond_set: list[int],
    data: np.ndarray | pd.DataFrame,
    significance_level: float = 0.01,
) -> bool:
    """Fisher's z-test of zero partial correlation, for data with a joint Gaussian distribution."""

    data_mat = sanitize_data(data)
    corr = np.corrcoef(data_mat[:, [x_idx, y_idx, *cond_set]], rowvar=False)
    precision = np.linalg.pinv(corr)
    partial_corr = -precision[0, 1] / np.sqrt(precision[0, 0] * precision[1, 1])

    dof = max(len(data_mat) - len(cond_set) - 3, 1)
    return bool(abs(np.arctanh(partial_corr)) < ndtri(1 - significance_level / 2) / np.sqrt(dof))


def pearsonr(
    x_idx: int,
    y_idx: int,
    cond_set: list[int],
    data: np.ndarray | pd.DataFrame,
    significance_level: float = 0.05,
    return_statistic: bool = False,
) -> bool | tuple[float, float]:
    """Student's t-test of zero partial correlation, for data with a joint Gaussian distribution.

    The partial correlation is the correlation between the residuals of two linear regressions, of ``x_idx`` and
    ``y_idx`` on ``cond_set``. If ``return_statistic`` is ``True``, returns ``(partial correlation, p-value)``.
    """

    data_mat = sanitize_data(data)
    regressors = np.column_stack([np.ones(len(data_mat)), data_mat[:, list(cond_set)]])
    targets = data_mat[:, [x_idx, y_idx]]
    residuals = targets - regressors @ np.linalg.lstsq(regressors, targets, rcond=None)[0]
    coef = np.corrcoef(residuals, rowvar=False)[0, 1]

    dof = len(data_mat) - len(cond_set) - 2
    p_value = 2 * stats.t.sf(abs(coef) * np.sqrt(dof / (1 - coef**2)), dof)

    if return_statistic:
        return coef, p_value
    return bool(p_value >= significance_level)


def power_divergence(
    x_idx: int,
    y_idx: int,
    cond_set: list[int],
    data: np.ndarray | pd.DataFrame,
    significance_level: float = 0.05,
    return_statistic: bool = False,
    *,
    lambda_: float | str = "cressie-read",
) -> bool | tuple[float, float, int]:
    """Power divergence test of conditional independence, for discrete data.

    The data are split into one contingency table for each observed combination of values of ``cond_set``. The
    statistics and the degrees of freedom of these tables are summed. If ``return_statistic`` is ``True``, returns
    ``(statistic, p-value, degrees of freedom)``.

    ``lambda_`` selects the statistic, see ``scipy.stats.power_divergence``. The common choices are available as
    ``chi_square``, ``g_sq``, ``freeman_tuckey``, ``modified_log_likelihood``, ``neyman`` and ``cressie_read``.
    """

    data_mat = sanitize_data(data)
    codes = [_number_rows(data_mat[:, columns]) for columns in ([*cond_set], [x_idx], [y_idx])]
    shape = [code.max() + 1 for code in codes]
    observed = np.bincount(np.ravel_multi_index(codes, shape), minlength=np.prod(shape)).reshape(shape)

    x_counts = observed.sum(axis=2, keepdims=True)
    y_counts = observed.sum(axis=1, keepdims=True)
    expected = x_counts * y_counts / observed.sum(axis=(1, 2), keepdims=True)

    # values of x or y that do not occur in a table do not count for its degrees of freedom
    dof = int((((x_counts > 0).sum(axis=1) - 1) * ((y_counts > 0).sum(axis=2) - 1)).sum())
    if dof == 0:
        statistic, p_value = 0.0, 1.0
    else:
        possible = expected > 0
        statistic = stats.power_divergence(observed[possible], expected[possible], lambda_=lambda_).statistic
        p_value = stats.chi2.sf(statistic, dof)

    if return_statistic:
        return statistic, p_value, dof
    return bool(p_value >= significance_level)


chi_square = partial(power_divergence, lambda_="pearson")
"""Pearson's chi-squared test, for discrete data. See ``power_divergence``."""

g_sq = partial(power_divergence, lambda_="log-likelihood")
"""G-test (likelihood ratio test), for discrete data. See ``power_divergence``."""

log_likelihood = g_sq
"""Another name for ``g_sq``."""

freeman_tuckey = partial(power_divergence, lambda_="freeman-tukey")
"""Freeman-Tukey test, for discrete data. See ``power_divergence``."""

modified_log_likelihood = partial(power_divergence, lambda_="mod-log-likelihood")
"""Modified log-likelihood ratio test, for discrete data. See ``power_divergence``."""

neyman = partial(power_divergence, lambda_="neyman")
"""Neyman's test, for discrete data. See ``power_divergence``."""

cressie_read = partial(power_divergence, lambda_="cressie-read")
"""Cressie-Read test, for discrete data. See ``power_divergence``."""


def _number_rows(columns: np.ndarray) -> np.ndarray:
    """Give each distinct row a number from 0 on, and return the number of every row."""

    codes = np.zeros(len(columns), dtype=int)
    for column in columns.T:
        values, column_codes = np.unique(column, return_inverse=True)
        codes = np.unique(codes * len(values) + column_codes, return_inverse=True)[1]
    return codes

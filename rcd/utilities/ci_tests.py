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

from rcd.discrete import PreparedPowerDivergenceTest
from rcd.gaussian import PreparedPartialCorrelationTest
from rcd.markov_boundaries import fisher_z_critical_value
from rcd.missing_values import count_samples, reject_missing_values
from rcd.prepared_ci_test import PreparedCiTest
from rcd.utilities.utils import CiTest, sanitize_data


def is_d_separated(graph: nx.DiGraph, x: int, y: int, z: Iterable[int]) -> bool:
    """Return whether ``x`` and ``y`` are d-separated by ``z`` in a DAG."""

    return nx.is_d_separator(graph, {x}, {y}, set(z))


def is_m_separated(mag: nx.DiGraph, x: int, y: int, z: Iterable[int]) -> bool:
    """Return whether ``x`` and ``y`` are m-separated by ``z`` in a MAG.

    This is d-separation for graphs with ``<->`` edges. The MAG has to be in the format of ``rcd.utilities.pag``. A PAG
    does not work, because its circles leave open which variables are colliders.
    """

    if any(mark == "o" for _, _, mark in mag.edges(data="mark")):
        raise ValueError("m-separation is defined for MAGs, but this graph has circles.")

    # a <-> b has the same meaning as a latent common cause of a and b
    dag = nx.empty_graph(mag.nodes, create_using=nx.DiGraph)
    for a, b in mag.edges:
        if mag[a][b]["mark"] == ">":
            dag.add_edge(a if mag[b][a]["mark"] == "-" else frozenset((a, b)), b)
    return is_d_separated(dag, x, y, z)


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
    """Fisher's z-test of zero partial correlation, for data with a joint Gaussian distribution.

    The data can have missing values (NaN). The test then uses the rows that have a value in all of its variables. The
    learning algorithms use all values instead, see ``rcd.missing_values``. This assumes that whether a value is missing
    may depend on the values that are there, but not on the missing value itself.
    """

    rows = _complete_rows([x_idx, y_idx, *cond_set], data)
    partial_corr = _partial_correlation(rows)

    dof = max(len(rows) - len(cond_set) - 3, 1)
    return bool(abs(np.arctanh(partial_corr)) < ndtri(1 - significance_level / 2) / np.sqrt(dof))


def _prepare_fisher_z(
    data: np.ndarray | pd.DataFrame, significance_level: float = 0.01
) -> PreparedPartialCorrelationTest:
    data = sanitize_data(data)
    num_samples = count_samples(data)
    critical = fisher_z_critical_value(num_samples, np.arange(data.shape[1]), significance_level)
    test = partial(fisher_z, significance_level=significance_level)
    return PreparedPartialCorrelationTest(test, data, num_samples, critical)


fisher_z.prepare = _prepare_fisher_z


def pearsonr(
    x_idx: int,
    y_idx: int,
    cond_set: list[int],
    data: np.ndarray | pd.DataFrame,
    significance_level: float = 0.05,
    return_statistic: bool = False,
) -> bool | tuple[float, float]:
    """Student's t-test of zero partial correlation, for data with a joint Gaussian distribution.

    If ``return_statistic`` is ``True``, returns ``(partial correlation, p-value)``.

    Missing values are handled in the same way as in ``fisher_z``.
    """

    rows = _complete_rows([x_idx, y_idx, *cond_set], data)
    partial_corr = _partial_correlation(rows)

    dof = len(rows) - len(cond_set) - 2
    p_value = 2 * stats.t.sf(abs(partial_corr) * np.sqrt(dof / (1 - partial_corr**2)), dof)

    if return_statistic:
        return partial_corr, p_value
    return bool(p_value >= significance_level)


def _prepare_pearsonr(
    data: np.ndarray | pd.DataFrame, significance_level: float = 0.05
) -> PreparedPartialCorrelationTest:
    data = sanitize_data(data)
    num_samples = count_samples(data)
    dof = num_samples - np.arange(data.shape[1]) - 2
    largest_t = stats.t.isf(significance_level / 2, np.maximum(dof, 1))
    # this is t / sqrt(t^2 + dof), also for an infinite t
    critical = np.sin(np.arctan2(largest_t, np.sqrt(np.maximum(dof, 1))))
    # without degrees of freedom there is no p-value, and nothing counts as independent
    critical = np.where(dof > 0, critical, -1)
    test = partial(pearsonr, significance_level=significance_level)
    return PreparedPartialCorrelationTest(test, data, num_samples, critical)


pearsonr.prepare = _prepare_pearsonr

_LAMBDAS = {
    "pearson": 1.0,
    "log-likelihood": 0.0,
    "freeman-tukey": -0.5,
    "mod-log-likelihood": -1.0,
    "neyman": -2.0,
    "cressie-read": 2 / 3,
}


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

    The test needs enough samples per table. With many small tables it finds dependencies that do not exist.

    If a variable has more than 256 different values, the algorithms are much slower with this test, and by default they
    find the Markov boundaries with ``compute_mb_gaussian`` instead of ``compute_mb_discrete``.

    ``lambda_`` selects the statistic, see ``scipy.stats.power_divergence``. The common choices are available as
    ``chi_square``, ``g_sq``, ``freeman_tuckey``, ``modified_log_likelihood``, ``neyman`` and ``cressie_read``.
    """

    data_mat = sanitize_data(data)
    reject_missing_values(data_mat[:, [x_idx, y_idx, *cond_set]])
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
        lambda_ = _LAMBDAS.get(lambda_, lambda_)
        if -1 < lambda_ < 0:
            # SciPy returns NaN if a cell is exactly 0
            observed = np.maximum(observed, 1e-300)
        statistic = stats.power_divergence(observed[possible], expected[possible], lambda_=lambda_).statistic
        p_value = stats.chi2.sf(statistic, dof)

    if return_statistic:
        return statistic, p_value, dof
    return bool(p_value >= significance_level)


def _prepare_power_divergence(
    data: np.ndarray | pd.DataFrame, significance_level: float = 0.05, *, lambda_: float | str = "cressie-read"
) -> PreparedCiTest:
    test = partial(power_divergence, significance_level=significance_level, lambda_=lambda_)
    reject_missing_values(sanitize_data(data))
    try:
        return PreparedPowerDivergenceTest(test, data, _LAMBDAS.get(lambda_, lambda_), significance_level)
    except ValueError:  # a variable has too many different values
        return PreparedCiTest(test, data)


power_divergence.prepare = _prepare_power_divergence

chi_square = partial(power_divergence, lambda_="pearson")
"""Pearson's chi-squared test, for discrete data. See ``power_divergence``."""

g_sq = partial(power_divergence, lambda_="log-likelihood")
"""G-test (likelihood ratio test), for discrete data. See ``power_divergence``."""

log_likelihood = g_sq
"""Another name for ``g_sq``."""

freeman_tuckey = partial(power_divergence, lambda_="freeman-tukey")
"""Freeman-Tukey test, for discrete data. See ``power_divergence``."""

modified_log_likelihood = partial(power_divergence, lambda_="mod-log-likelihood")
"""Modified log-likelihood ratio test, for discrete data. It always finds a dependence if a cell of a table is empty."""

neyman = partial(power_divergence, lambda_="neyman")
"""Neyman's test, for discrete data. It always finds a dependence if a cell of a table is empty."""

cressie_read = partial(power_divergence, lambda_="cressie-read")
"""Cressie-Read test, for discrete data. See ``power_divergence``."""


def _complete_rows(columns: list[int], data: np.ndarray | pd.DataFrame) -> np.ndarray:
    """Return ``columns`` of the data, without the rows in which one of their values is missing."""

    rows = sanitize_data(data)[:, columns].astype(np.float64)
    return rows[~np.isnan(rows).any(axis=1)]


def _partial_correlation(rows: np.ndarray) -> float:
    """Return the partial correlation of the first two columns given all others."""

    corr = np.corrcoef(rows, rowvar=False)
    precision = np.linalg.pinv(corr)
    return -precision[0, 1] / np.sqrt(precision[0, 0] * precision[1, 1])


def _number_rows(columns: np.ndarray) -> np.ndarray:
    """Give each distinct row a number from 0 on, and return the number of every row."""

    codes = np.zeros(len(columns), dtype=int)
    for column in columns.T:
        values, column_codes = np.unique(column, return_inverse=True)
        codes = np.unique(codes * len(values) + column_codes, return_inverse=True)[1]
    return codes

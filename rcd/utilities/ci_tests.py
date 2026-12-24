"""Conditional independence (CI) tests.

All tests can be passed to the learning algorithms. They are called as ``ci_test(x_idx, y_idx, cond_set, data)`` and
return ``True`` if the columns ``x_idx`` and ``y_idx`` of the data are independent given the columns in ``cond_set``.
"""

from __future__ import annotations

from collections.abc import Iterable
from dataclasses import dataclass
from functools import partial

import networkx as nx
import numpy as np
import pandas as pd
from scipy import stats
from scipy.special import ndtri

from rcd.additive_regression import (
    MAX_CATEGORIES,
    MAX_TARGETS,
    PreparedAdditiveRegression,
    find_curves,
    is_number,
    read_columns,
)
from rcd.discrete import PreparedPowerDivergenceTest
from rcd.gaussian import PreparedPartialCorrelationTest
from rcd.markov_boundaries import fisher_z_critical_value
from rcd.missing_values import count_samples, reject_missing_values
from rcd.prepared_ci_test import PreparedCiTest, prepare_ci_test
from rcd.utilities.utils import CiTest, compute_mb, sanitize_data


MIN_SAMPLES_PER_CELL = 5
"""``choose_ci_test`` only chooses ``chi_square`` if a typical table of two variables has this many samples per cell."""

MAX_SHARE_OF_CURVES = 0.1
"""``choose_ci_test`` only chooses ``fisher_z`` if at most this share of the variables depend on others in curves. A few
wrong edge directions are normal, and can look like curves."""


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

    This is to check an algorithm. The values in the data do not matter, only the number of columns. If there are fewer
    than variables in the graph, the last variables are latent.

    Parameters
    ----------
    adj_mat : np.ndarray
        Adjacency matrix of the true DAG, where entry ``(i, j)`` is nonzero if there is an edge ``i -> j``.
    """

    dag = nx.from_numpy_array(adj_mat, create_using=nx.DiGraph)

    def perfect_ci_test(x_idx: int, y_idx: int, cond_set: list[int], data: np.ndarray | None = None) -> bool:
        return is_d_separated(dag, x_idx, y_idx, cond_set)

    perfect_ci_test.prepare = partial(_PreparedPerfectCiTest, perfect_ci_test)
    return perfect_ci_test


class _PreparedPerfectCiTest(PreparedCiTest):
    """Also finds the Markov boundaries with the perfect test, and not in the data."""

    def find_markov_boundaries(self) -> np.ndarray:
        return compute_mb(self.data, self)

    def find_markov_boundary(self, var: int, candidates: list[int]) -> list[int]:
        return [v for v in candidates if not self.is_independent(var, v, [u for u in candidates if u != v])]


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
    find the Markov boundaries as for Gaussian data, instead of with ``compute_mb_discrete``.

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


def additive_regression(
    x_idx: int,
    y_idx: int,
    cond_set: list[int],
    data: np.ndarray | pd.DataFrame,
    significance_level: float = 0.01,
    return_p_value: bool = False,
) -> bool | float:
    """Test based on additive regression, for numbers, categories and any mix of them.

    It checks if X helps to predict Y, or Y helps to predict X, in a regression that also contains the variables in
    ``cond_set``. Numbers may have any distribution, and their effects can be curves. A variable counts as categorical if
    it does not consist of numbers, or if it has only two values. Categories in few samples are merged in X and Y.

    The test assumes that the effects of the variables add up, and that those of numbers do not jump. It looks for
    changes of the average, so it can miss variables that only have an effect in combination with others, or that only
    change the spread. It can also miss a rare category that is more common at both ends of the range of a number. Two or
    more variables in ``cond_set`` may interact in any way if they are categorical or have at most 6 different values,
    and if there are enough samples of their combinations.

    If ``return_p_value`` is ``True``, returns the p-value.
    """

    columns = [x_idx, y_idx, *cond_set]
    table = data.iloc[:, columns] if isinstance(data, pd.DataFrame) else sanitize_data(data)[:, columns]
    prepared = PreparedAdditiveRegression(additive_regression, table, significance_level)
    x, y, *z = range(len(columns))
    if return_p_value:
        return float(np.exp(prepared.log_p_values(x, [y], z)[0]))
    return prepared.is_independent(x, y, z)


def _prepare_additive_regression(
    data: np.ndarray | pd.DataFrame, significance_level: float = 0.01
) -> PreparedAdditiveRegression:
    test = partial(additive_regression, significance_level=significance_level)
    return PreparedAdditiveRegression(test, data, significance_level)


additive_regression.prepare = _prepare_additive_regression


CI_TESTS: dict[str, CiTest] = {
    "fisher_z": fisher_z,
    "pearsonr": pearsonr,
    "chi_square": chi_square,
    "g_sq": g_sq,
    "additive_regression": additive_regression,
}
"""The tests that the learning algorithms also accept by name, with their default options."""


@dataclass(frozen=True)
class ChosenCiTest:
    """The CI test that ``choose_ci_test`` chose. It works like any other CI test, and printing it says why."""

    name: str
    function: CiTest
    significance_level: float
    reason: str

    def __call__(self, x_idx: int, y_idx: int, cond_set: list[int], data: np.ndarray | pd.DataFrame) -> bool:
        columns = [x_idx, y_idx, *cond_set]
        data = self._convert(pd.DataFrame(data).iloc[:, columns])
        return self.function(0, 1, list(range(2, len(columns))), data, significance_level=self.significance_level)

    def __str__(self) -> str:
        return f"{self.name} with significance level {self.significance_level:.2g}, because {self.reason}."

    def prepare(self, data: np.ndarray | pd.DataFrame) -> PreparedCiTest:
        """Return the fast version of the test for ``data``."""

        return prepare_ci_test(partial(self.function, significance_level=self.significance_level), self._convert(data))

    def _convert(self, data: np.ndarray | pd.DataFrame) -> np.ndarray | pd.DataFrame:
        # only additive_regression accepts columns of any type
        if self.function is additive_regression:
            return data
        return pd.DataFrame(np.column_stack(read_columns(data)), columns=pd.DataFrame(data).columns)


def choose_ci_test(data: np.ndarray | pd.DataFrame, significance_level: float = 0.01) -> ChosenCiTest:
    """Choose a CI test that suits the data. The learning algorithms do this if their ``ci_test`` is ``"auto"``.

    The choice only depends on the data. A variable counts as categorical if it does not consist of numbers, or if it
    has only two values. Variables with the same value in all rows do not count.

    1. ``chi_square`` if no numbers have more than 6 different values, and if there are at least ``5 * m**2`` samples,
       where ``m`` is the number of different values that a variable has on average.
    2. ``additive_regression`` if some variables are categorical.
    3. Otherwise, a graph is learned with ``fisher_z``. If straight lines do not describe how variables depend on others
       that are not their effects, for more than 10% of the variables, the choice is ``additive_regression``. If
       there are more than 500 variables, this looks at 500 of them, chosen at random.
    4. ``fisher_z`` otherwise.

    Parameters
    ----------
    data : np.ndarray or pandas.DataFrame
        Data with one column per variable.
    significance_level : float, optional
        Significance level of the chosen test. In our simulations, a level that decreases with the number of variables
        missed more edges and gave fewer correct directions. The search for Markov boundaries has its own level.
    """

    columns, names = read_columns(data), pd.DataFrame(data).columns
    num_values = np.array([len(np.unique(column)) for column in columns])
    varying = np.flatnonzero(num_values > 1)
    columns, names, num_values = [columns[i] for i in varying], names[varying].tolist(), num_values[varying]
    num_samples, num_vars = len(data), len(columns)

    are_numbers = np.array([is_number(column) for column in columns])
    categorical = np.flatnonzero(~are_numbers)
    maybe_codes = np.flatnonzero(are_numbers & (num_values <= MAX_CATEGORIES))
    num_checked = min(num_vars, MAX_TARGETS)
    max_curves = MAX_SHARE_OF_CURVES * num_checked
    checked = f"{num_checked} checked variables" if num_checked < num_vars else f"{num_vars} variables"

    if len(categorical) + len(maybe_codes) == num_vars and num_samples >= MIN_SAMPLES_PER_CELL * num_values.mean() ** 2:
        name, function = "chi_square", chi_square
        reason = "all variables have few different values for this number of samples"
    elif len(categorical) == num_vars:
        name, function = "additive_regression", additive_regression
        reason = (
            f"{num_values.mean():.1f} categories per variable are too many for chi_square with {num_samples} samples"
        )
    elif len(categorical) > 0:
        name, function = "additive_regression", additive_regression
        reason = f"{len(categorical)} of {num_vars} variables are categorical, such as {names[categorical[0]]!r}"
    elif len(curves := _find_curves(columns, max_curves)) > max_curves:
        name, function = "additive_regression", additive_regression
        x, y = curves[0]
        reason = (
            f"for {len(curves)} of {checked}, straight lines do not describe how they depend on others, "
            f"such as {names[y]!r} on {names[x]!r}"
        )
        if num_vars >= 1000:
            reason += ". This can take minutes. If you know that all relations are linear, fisher_z takes seconds"
    else:
        name, function = "fisher_z", fisher_z
        reason = "all variables are numbers, and straight lines describe their relations"
        if curves:
            reason += f", except for {len(curves)} of {checked}, such as {names[curves[0][1]]!r}"
    if len(maybe_codes) > 0 and function is not chi_square:
        example = names[maybe_codes[0]]
        reason += f". {example!r} counts as an amount. If its numbers are codes for categories, store them as text"
    return ChosenCiTest(name, function, significance_level, reason)


def _find_curves(columns: list[np.ndarray], max_curves: float) -> list[tuple[int, int]]:
    """Learn a graph as if all effects were linear, and return the result of ``find_curves`` for it.

    Wrong directions look like curves. So if there are more than ``max_curves``, we look again with a better graph,
    which takes longer.
    """

    # these import this module
    from rcd import rsl_d
    from rcd.utilities.order_search import search_orders

    data = np.column_stack(columns)
    cpdag = rsl_d.learn_and_get_cpdag(fisher_z, data, use_score=False)
    curves = find_curves(columns, cpdag)
    if len(curves) > max_curves:
        curves = find_curves(columns, search_orders(cpdag, data, num_restarts=0))
    return curves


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

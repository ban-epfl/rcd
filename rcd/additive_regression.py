"""A CI test for any mix of numbers and categories, based on additive regression.

Every variable becomes a block of columns: a categorical variable one indicator per category, and a number its values,
their squares and several functions of its ranks, which can follow curves. X and Y are then dependent given Z if the
block of X helps to predict Y in a linear regression that also contains the blocks of Z, or the other way around.

In such a regression the effects of the variables in Z add up. That may only be true for the values of a number, or only
for its normal scores (its ranks, spread out like a normal distribution). So both are predicted, and X and Y only count
as dependent if they are dependent on both scales. The other columns of a number are never predicted. Their conditional
means usually are not sums, and the test would find dependencies that do not exist.
"""

from __future__ import annotations

from collections.abc import Collection, Sequence

import networkx as nx
import numpy as np
import pandas as pd
from numpy.polynomial.legendre import legvander
from scipy.special import digamma, fdtrc, ndtri
from scipy.stats import rankdata

from rcd import _core
from rcd.linear_algebra import correlation_matrix
from rcd.markov_boundaries import MarkovBoundarySearches, symmetric_matrix
from rcd.prepared_ci_test import PreparedCiTest
from rcd.utilities.directions import improve_directions
from rcd.utilities.utils import CiTest, sanitize_data

MAX_CATEGORIES = 6
"""Numbers with at most this many different values can be codes for categories, and are used to form groups."""

MIN_GROUP_SIZE = 5
"""Groups of samples need at least this many samples on average. The same number is in `src/additive_regression.rs`."""

CURVE_LEVEL = 0.01
"""Significance level of ``find_curve``, for all pairs of variables together."""

NUM_SCORE_COLUMNS = 4
"""The score for the edge directions uses this many columns of a number: values, normal scores, ranks, and a U-shape."""

SAMPLES_PER_COLUMN = 5
"""With fewer samples for each column that is involved, the score is not reliable."""


class PreparedAdditiveRegression(PreparedCiTest):
    """The test ``additive_regression``, prepared for a data set."""

    searches_again = True

    def __init__(self, ci_test: CiTest, data: np.ndarray | pd.DataFrame, significance_level: float = 0.01) -> None:
        super().__init__(ci_test, data)
        self.log_level = np.log(significance_level)

        blocks, variables, self.score_columns, start = [], [], [], 0
        for column in read_columns(data):
            block, responses, *description = _prepare(column)
            blocks.append(block.T)
            variables.append((len(block.T), responses, *description))
            num_tested = responses.shape[2]
            num_used = min(num_tested, NUM_SCORE_COLUMNS) if is_number(column) else num_tested
            self.score_columns.append(np.arange(start, start + num_used))
            start += len(block.T)
        columns = np.concatenate(blocks, out=np.empty((sum(map(len, blocks)), len(data))))
        corr = correlation_matrix(columns.T)
        # this keeps the matrix invertible if variables determine each other
        corr[np.diag_indices(len(corr))] += 1e-9
        self.block_corr = corr
        self.test = _core.AdditiveRegression(columns, corr, variables)

        # the rules of ``compute_mb_gaussian_local``, but with this test
        num_vars = len(variables)
        levels = np.log(0.5 / num_vars), np.log(1 / num_vars**2)
        test = self.test  # with a reference to self, the memory would only be freed by the garbage collector
        self.searches = MarkovBoundarySearches(
            lambda targets, variables: test.search_markov_boundaries(targets, variables, *levels)
        )

    def is_independent(self, x: int, y: int, cond_set: list[int]) -> bool:
        return bool(self.log_p_values(x, [y], cond_set)[0] >= self.log_level)

    def log_p_values(self, x: int, others: Sequence[int], cond_set: Sequence[int]) -> list[float]:
        """Return the logarithm of the p-value of ``x`` and each of the variables in ``others``, given ``cond_set``."""

        return self.test.log_p_values(x, others, cond_set)

    def find_markov_boundaries(self) -> np.ndarray:
        variables = range(self.data.shape[1])
        boundaries = self.searches.find(variables, variables)
        return symmetric_matrix([list(boundaries[v]) for v in variables])

    def find_markov_boundary(self, var: int, candidates: list[int]) -> list[int]:
        return list(self.searches.find([var], [var, *candidates])[var])

    def improve_directions(self, dag: nx.DiGraph, fixed: Collection[tuple[int, int]] = ()) -> nx.DiGraph:
        return improve_directions(dag, self._parent_gains, len(self.data), fixed)

    def _parent_gains(self, var: int, parents: list[int], candidates: list[int]) -> np.ndarray:
        """Return what each candidate adds as another parent of ``var``, see ``ParentGains``.

        A variable is a few columns of its block here, and the columns of all variables together are treated as normal.
        This score is the same for all graphs of a CPDAG, like the one for ``fisher_z``. The score of a regression on
        the parents is not. It prefers one direction of every edge, and often the wrong one if the noise does not simply
        add to the effects. Instead of the number of parameters, we return by how much the likelihood increases on
        average if there is no effect. With few samples, that is more than 1 for each parameter.
        """

        corr, own, num_samples = self.block_corr, self.score_columns[var], len(self.data)
        given = np.concatenate([np.arange(0), *(self.score_columns[parent] for parent in parents)])
        inverse_factor = np.linalg.inv(np.linalg.cholesky(corr[np.ix_(given, given)]))
        gains = np.full((2, len(candidates)), np.nan)
        for i, candidate in enumerate(candidates):
            columns = np.concatenate([own, self.score_columns[candidate]])
            if SAMPLES_PER_COLUMN * (len(given) + len(columns)) > num_samples:
                continue
            explained = inverse_factor @ corr[np.ix_(given, columns)]
            rest = corr[np.ix_(columns, columns)] - explained.T @ explained
            parts = rest, rest[: len(own), : len(own)], rest[len(own) :, len(own) :]
            together, var_alone, candidate_alone = (np.linalg.slogdet(part)[1] for part in parts)
            # the mean of Wilks' lambda on a log scale
            dof = num_samples - 1 - len(given) - np.arange(len(columns) - len(own))
            means = digamma(dof / 2) - digamma((dof - len(own)) / 2)
            gains[:, i] = num_samples * np.array([var_alone + candidate_alone - together, means.sum()])
        return gains


def read_columns(data: np.ndarray | pd.DataFrame) -> list[np.ndarray]:
    """Return every variable as an array: floats for numbers, and integers that number the categories of all others.

    A variable with only two values counts as categorical. Raises a ``ValueError`` if a variable cannot be used.
    """

    sanitize_data(data)  # raises an error if two columns have the same name
    columns = []
    for name, column in pd.DataFrame(data).infer_objects().items():
        if (column.isna() | column.isin([np.inf, -np.inf])).any():
            raise ValueError(
                f"Column {name!r} has missing or infinite values. Remove those rows or fill them. If all relations are "
                "linear, you can also use fisher_z, which works with missing values."
            )
        is_numeric = pd.api.types.is_numeric_dtype(column)
        if is_numeric:
            column = column.astype(float)
        num_values = column.nunique()
        if num_values < 2:
            raise ValueError(f"Column {name!r} has the same value in all rows. Leave it out.")
        if is_numeric and num_values > 2:
            columns.append(column.to_numpy())
        elif num_values <= max(MAX_CATEGORIES, len(column) / MIN_GROUP_SIZE):
            columns.append(pd.factorize(column, sort=True)[0])
        else:
            raise ValueError(
                f"Column {name!r} has {num_values} categories in {len(column)} rows, which is too many. Leave it out "
                "or merge categories. If it contains numbers, convert it to a numeric type."
            )
    return columns


def is_number(column: np.ndarray) -> bool:
    """Return whether an array from ``read_columns`` contains numbers, not categories."""

    return column.dtype == float


def find_curve(columns: list[np.ndarray]) -> tuple[int, int] | None:
    """Find the two numeric variables whose relation is most clearly not a straight line.

    For each variable X and each other variable Y, this tests if functions of the ranks of X help to predict Y beyond a
    straight line. That has to be true for the values and for the normal scores of Y. Returns ``None`` if it is not
    significant for any X and Y.
    """

    values = _standardize(np.column_stack(columns))
    ranks = _ranks(values)
    scales = [
        _standardize(np.column_stack([_limit_outliers(column) for column in columns])),
        _standardize(ndtri(ranks)),
    ]
    num_samples, num_vars = values.shape

    smallest, curve = CURVE_LEVEL / num_vars**2, None
    # one large matrix product is much faster than one for each variable
    for chunk in np.array_split(np.arange(num_vars), num_vars // 50 + 1):
        blocks = [np.column_stack([values[:, x], _rank_functions(ranks[:, x], max_polynomials=5)]) for x in chunk]
        curves = [_orthogonalize(block)[0][:, 1:] for block in blocks]
        num_curves = np.array([block.shape[1] for block in curves])
        curves, starts = np.hstack(curves), np.cumsum(num_curves) - num_curves

        ratios = np.full((len(chunk), num_vars), np.inf)
        for responses in scales:
            line = np.square(values[:, chunk].T @ responses / num_samples)
            explained = np.add.reduceat(np.square(curves.T @ responses / num_samples), starts, axis=0)
            ratios = np.minimum(ratios, explained / np.maximum(1 - line - explained, 1e-12))
        ratios[np.arange(len(chunk)), chunk] = 0  # a variable and itself

        dof = num_samples - 2 - num_curves
        p_values = fdtrc(num_curves, dof, ratios.max(axis=1) * dof / num_curves)
        if p_values.min() < smallest:
            best = np.argmin(p_values)
            smallest, curve = p_values[best], (int(chunk[best]), int(np.argmax(ratios[best])))
    return curve


def _prepare(column: np.ndarray) -> tuple[np.ndarray, np.ndarray, int, np.ndarray | None]:
    """Return what the test needs to know about a variable.

    - Its block of columns. Outliers and rare categories are not tested, but they can have effects. So the block starts
      with the columns that are tested, followed by the ones that are only conditioned on.
    - What has to be predicted on each of the two scales, as combinations of the tested columns. For categories, both
      scales are the same.
    - How many of these also have to be predicted by the curves of other variables.
    - The category of every sample, if the variable can form groups.
    """

    if is_number(column):
        columns, only_given, categories = _expand(column), _standardize(column)[:, None], None
        values, codes = np.unique(column, return_inverse=True)
        if len(values) <= MAX_CATEGORIES:
            categories = codes
            only_given = np.eye(len(values))[codes]
        block, num_tested = _orthogonalize(columns, only_given)
        return block, (columns[:, :2].T @ block[:, :num_tested])[:, None, :], 1, categories

    indicators, rare_indicators = _indicators(column)
    block, num_tested = _orthogonalize(indicators, rare_indicators)
    # the F-test is not accurate for curves and rare categories, which are the last ones
    num_curve_responses = np.sum(indicators.sum(axis=0) >= 3 * np.sqrt(len(column)))
    return block, np.eye(num_tested)[None], num_curve_responses, column


def _expand(column: np.ndarray) -> np.ndarray:
    """Return the values of a number, its normal scores, other functions of its ranks, and its squares."""

    values = _standardize(_limit_outliers(column))
    return np.column_stack([values, _rank_functions(_ranks(column)), values**2])


def _ranks(columns: np.ndarray) -> np.ndarray:
    """Return the ranks of the values in every column, scaled to numbers between 0 and 1."""

    return (rankdata(columns, axis=0) - 0.5) / len(columns)


def _rank_functions(ranks: np.ndarray, max_polynomials: int = 20) -> np.ndarray:
    """Return normal scores, and polynomials of the ranks.

    There are more polynomials for more samples, so that they can follow finer curves. With two or more, some function
    is not a straight line, whatever the values are.
    """

    num_polynomials = min(max(round(len(ranks) ** 0.4 / 2), 2), max_polynomials)
    return np.column_stack([ndtri(ranks), legvander(2 * ranks - 1, num_polynomials)[:, 1:]])


def _limit_outliers(column: np.ndarray) -> np.ndarray:
    """Move values that are separated from all others by a large gap to one step after the last value before that gap.

    Such values are usually errors or codes for missing values, and a few of them can hide a relation. The gap is large
    if the first value after it is more than 5 times as far from the median as the last one before it. The values after
    the gap can be up to 5% of all, or 25% if they are only a few different numbers, such as 997, 998 and 999.
    """

    median = np.median(column)
    distances = np.sort(np.abs(column - median))
    is_edge = (distances[:-1] > 0) & (distances[1:] > 5 * distances[:-1])
    for limit in distances[:-1][is_edge]:
        outliers = column[np.abs(column - median) > limit]
        if len(outliers) <= (0.25 if len(np.unique(outliers)) <= MAX_CATEGORIES else 0.05) * len(column):
            step = limit - max(distances[distances < 0.99 * limit], default=0)
            return np.clip(column, median - limit - step, median + limit + step)
    return column


def _indicators(codes: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Return one column for each category, and separate columns for the rare ones, which are merged in the first part.

    If two rare categories occur together, even once, that looks like a strong dependence. The first part is sorted from
    the most to the least frequent category, and leaves out the most frequent one.
    """

    codes = _number_by_frequency(codes)
    counts = np.bincount(codes)
    # if all categories are about equally frequent, none is rare
    min_count = min(np.sqrt(len(codes)), len(codes) / len(counts) / 2)
    num_kept = np.sum(counts >= min_count)
    if counts[num_kept:].sum() < min_count:
        num_kept -= 1
    num_kept = max(num_kept, 1)
    merged = _number_by_frequency(np.minimum(codes, num_kept))
    return np.eye(num_kept + 1)[merged][:, 1:], np.eye(len(counts))[codes][:, num_kept:]


def _number_by_frequency(codes: np.ndarray) -> np.ndarray:
    return np.argsort(np.argsort(-np.bincount(codes), kind="stable"))[codes]


def _standardize(columns: np.ndarray) -> np.ndarray:
    return (columns - columns.mean(axis=0)) / columns.std(axis=0)


def _orthogonalize(columns: np.ndarray, *more_columns: np.ndarray) -> tuple[np.ndarray, int]:
    """Center columns and make them uncorrelated. Leaves out those that are combinations of the ones before.

    Also returns how many are left of the first argument.
    """

    all_columns, num_samples = np.hstack([columns, *more_columns]), len(columns)
    q, r = np.linalg.qr(all_columns - all_columns.mean(axis=0))
    kept = np.arange(r.shape[1])
    while True:
        rotation, r_kept = np.linalg.qr(r[:, kept])
        # After a column with a small rest of size e, the next rests have rounding errors of about 1e-16 / e. These must
        # not count as new, which a smaller limit than this would allow.
        is_new = np.abs(np.diag(r_kept)) > 1e-7 * np.sqrt(num_samples)
        if is_new.all():
            return q @ rotation * np.sqrt(num_samples), np.sum(kept < columns.shape[1])
        # the result for the columns after the first one that is not new is arbitrary, so they have to wait
        kept = np.delete(kept, np.argmin(is_new))

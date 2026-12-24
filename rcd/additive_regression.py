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

from collections.abc import Sequence

import numpy as np
import pandas as pd
from numpy.polynomial.legendre import legvander
from scipy.sparse import csr_array
from scipy.special import betaln, fdtrc, ndtri
from scipy.stats import rankdata

from rcd.markov_boundaries import symmetric_matrix
from rcd.prepared_ci_test import PreparedCiTest
from rcd.utilities.utils import CiTest

MAX_CATEGORIES = 6
"""Numbers with at most this many different values can be codes for categories, and are used to form groups."""

MIN_GROUP_SIZE = 5
"""Compare within groups of samples only if the groups have at least this many samples on average."""

MAX_ROUNDS = 5
"""Maximum number of times that the search for a Markov boundary adds and then removes variables."""

CURVE_LEVEL = 0.01
"""Significance level of ``find_curve``, for all pairs of variables together."""


class PreparedAdditiveRegression(PreparedCiTest):
    """The test ``additive_regression``, prepared for a data set."""

    searches_again = True

    def __init__(self, ci_test: CiTest, data: np.ndarray | pd.DataFrame, significance_level: float = 0.01) -> None:
        super().__init__(ci_test, data)
        self.log_level = np.log(significance_level)

        blocks = []
        # what has to be predicted, as combinations of the columns of a block, on each of the two scales
        self.responses = []
        # how many of these also have to be predicted by the curves of other variables
        self.num_curve_responses = []
        # the category of every sample, for the variables that can form groups
        self.categories = {}
        for v, column in enumerate(read_columns(data)):
            # Outliers and rare categories are not tested, but they can have effects. So a block starts with the columns
            # that are tested, followed by the ones that are only conditioned on.
            if is_number(column):
                columns, only_given = _expand(column), _standardize(column)[:, None]
                values, codes = np.unique(column, return_inverse=True)
                if len(values) <= MAX_CATEGORIES:
                    self.categories[v] = codes
                    only_given = np.eye(len(values))[codes]
                block, num_tested = _orthogonalize(columns, only_given)
                self.responses.append((columns[:, :2].T @ block[:, :num_tested])[:, :, None])
                self.num_curve_responses.append(1)
            else:
                indicators, rare_indicators = _indicators(column)
                block, num_tested = _orthogonalize(indicators, rare_indicators)
                self.responses.append(np.array([np.eye(num_tested)] * 2))
                # the F-test is not accurate for curves and rare categories, which are the last ones
                self.num_curve_responses.append(np.sum(indicators.sum(axis=0) >= 3 * np.sqrt(len(column))))
                self.categories[v] = column
            blocks.append(block)

        self.columns = np.hstack(blocks)
        # the small constant keeps the matrix invertible if variables determine each other
        self.corr = self.columns.T @ self.columns / len(self.columns) + 1e-9 * np.eye(self.columns.shape[1])
        self.blocks = _number_columns([block.shape[1] for block in blocks])
        self.tested_blocks = [block[: response.shape[1]] for block, response in zip(self.blocks, self.responses)]

    def is_independent(self, x: int, y: int, cond_set: list[int]) -> bool:
        return bool(self.log_p_values(x, [y], cond_set)[0] >= self.log_level)

    def log_p_values(self, x: int, others: Sequence[int], cond_set: Sequence[int]) -> np.ndarray:
        """Return the logarithm of the p-value of ``x`` and each of the variables in ``others``, given ``cond_set``."""

        blocks = [self.tested_blocks[v] for v in [x, *others]]
        groups = self._groups([v for v in cond_set if v in self.categories])
        if groups is None:
            corr, num_given = self.corr, 0
            blocks += [self.blocks[v] for v in cond_set]
        else:
            blocks += [self.blocks[v] for v in cond_set if v not in self.categories]
            corr, blocks = self._subtract_group_means(groups, blocks)
            num_given = groups.max()

        x_block, other_blocks = blocks[0], blocks[1 : len(others) + 1]
        given = np.concatenate([*blocks[len(others) + 1 :], np.empty(0, dtype=int)])
        cholesky = np.linalg.cholesky(corr[np.ix_(given, given)])
        whitening = np.linalg.inv(cholesky)
        # columns that are combinations of others do not count
        dof = len(self.columns) - 1 - num_given - np.sum(np.diag(cholesky) > 1e-4)
        log_p_values = np.zeros(len(others))

        # variables whose blocks have the same shape are tested at once
        shapes = [(*self.responses[v].shape, self.num_curve_responses[v]) for v in others]
        for shape in set(shapes):
            same = [i for i in range(len(others)) if shapes[i] == shape]
            pairs = np.array([[*x_block, *other_blocks[i]] for i in same])
            explained = whitening @ corr[given[:, None], pairs[:, None, :]]
            cov = corr[pairs[:, :, None], pairs[:, None, :]] - explained.swapaxes(1, 2) @ explained
            y_responses = np.stack([self.responses[others[i]] for i in same], axis=1)
            num_curve_responses = self.num_curve_responses[x], shape[-1]
            log_p_values[same] = _log_p_value(
                cov, self.responses[x][:, None], y_responses, num_curve_responses, dof
            ).max(axis=0)
        return log_p_values

    def _groups(self, variables: list[int]) -> np.ndarray | None:
        """Number the samples by their combination of categories, if the combinations occur often enough.

        For fewer than two variables this returns ``None``, because their blocks already tell the groups apart.
        """

        if len(variables) < 2:
            return None
        groups = np.zeros(len(self.columns), dtype=int)
        for v in variables:
            groups = pd.factorize(groups * (self.categories[v].max() + 1) + self.categories[v])[0]
        return groups if (groups.max() + 1) * MIN_GROUP_SIZE <= len(groups) else None

    def _subtract_group_means(
        self, groups: np.ndarray, blocks: list[np.ndarray]
    ) -> tuple[np.ndarray, list[np.ndarray]]:
        """Return the correlations of the columns in ``blocks`` within groups, and the blocks with new column numbers.

        This is the same as conditioning on one indicator per group.
        """

        used, num_samples = np.concatenate(blocks), len(groups)
        indicators = csr_array((np.ones(num_samples), groups, np.arange(num_samples + 1)))
        sums = indicators.T @ self.columns[:, used] / np.sqrt(num_samples * np.bincount(groups))[:, None]
        corr = self.corr[np.ix_(used, used)] - sums.T @ sums
        return corr, _number_columns([len(block) for block in blocks])

    def find_markov_boundaries(self) -> np.ndarray:
        variables = range(len(self.blocks))
        return symmetric_matrix([self.find_markov_boundary(x, [v for v in variables if v != x]) for x in variables])

    def find_markov_boundary(self, var: int, candidates: list[int]) -> list[int]:
        """Search for a Markov boundary by the rules of ``compute_mb_gaussian_local``, but with this test."""

        num_vars = len(self.blocks)
        log_add_level, log_keep_level = np.log(0.5 / num_vars), np.log(1 / num_vars**2)

        boundary = []
        for _ in range(MAX_ROUNDS):
            previous = set(boundary)
            while others := [v for v in candidates if v not in boundary]:
                log_p_values = self.log_p_values(var, others, boundary)
                if log_p_values.min() >= log_add_level:
                    break
                boundary.append(others[np.argmin(log_p_values)])
            while boundary:
                log_p_values = [self.log_p_values(var, [v], [w for w in boundary if w != v])[0] for v in boundary]
                if max(log_p_values) < log_keep_level:
                    break
                boundary.pop(np.argmax(log_p_values))
            if set(boundary) == previous:
                break
        return boundary


def read_columns(data: np.ndarray | pd.DataFrame) -> list[np.ndarray]:
    """Return every variable as an array: floats for numbers, and integers that number the categories of all others.

    A variable with only two values counts as categorical. Raises a ``ValueError`` if a variable cannot be used.
    """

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


def _number_columns(lengths: list[int]) -> list[np.ndarray]:
    """Return the column numbers of each block, for blocks that follow each other."""

    return np.split(np.arange(sum(lengths)), np.cumsum(lengths)[:-1])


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
        is_new = np.abs(np.diag(r_kept)) > 1e-9 * np.sqrt(num_samples)
        if is_new.all():
            return q @ rotation * np.sqrt(num_samples), np.sum(kept < columns.shape[1])
        # the result for the columns after the first one that is not new is arbitrary, so they have to wait
        kept = np.delete(kept, np.argmin(is_new))


def _log_p_value(
    cov: np.ndarray,
    x_responses: np.ndarray,
    y_responses: np.ndarray,
    num_curve_responses: tuple[int, int],
    dof: int,
) -> np.ndarray:
    """Return the logarithm of the p-value for a stack of covariance matrices of the block of X, then the block of Y.

    There are three questions: are the responses of X and Y related, does the rest of the block of X help to predict the
    responses of Y, and does the rest of the block of Y help to predict the responses of X?
    """

    num_x, num_x_responses = x_responses.shape[-2:]
    num_y, num_y_responses = y_responses.shape[-2:]
    cov_x, cov_y, cov_xy = cov[:, :num_x, :num_x], cov[:, num_x:, num_x:], cov[:, :num_x, num_x:]
    cov_yx = cov_xy.swapaxes(1, 2)

    unexplained = _log_unexplained(cov_x, cov_xy, cov_y, x_responses, y_responses)
    log_p_values = [_log_f_test(unexplained, num_x_responses, num_y_responses, dof)]
    x_curves, y_curves = x_responses[..., : num_curve_responses[0]], y_responses[..., : num_curve_responses[1]]
    if num_x > num_x_responses and num_curve_responses[1] > 0:
        log_p_values.append(_log_curve_test(cov_x, cov_xy, cov_y, x_responses, y_curves, dof))
    if num_y > num_y_responses and num_curve_responses[0] > 0:
        log_p_values.append(_log_curve_test(cov_y, cov_yx, cov_x, y_responses, x_curves, dof))
    return _combine(np.array(log_p_values))


def _log_curve_test(
    cov_x: np.ndarray, cov_xy: np.ndarray, cov_y: np.ndarray, x_responses: np.ndarray, y_responses: np.ndarray, dof: int
) -> np.ndarray:
    """Return the logarithm of the p-value for whether all of the block of X predicts Y better than its responses."""

    num_x, num_x_responses = x_responses.shape[-2:]
    change = _log_unexplained(cov_x, cov_xy, cov_y, np.eye(num_x), y_responses)
    change -= _log_unexplained(cov_x, cov_xy, cov_y, x_responses, y_responses)
    return _log_f_test(change, num_x - num_x_responses, y_responses.shape[-1], dof - num_x_responses)


def _log_unexplained(
    cov_x: np.ndarray, cov_xy: np.ndarray, cov_y: np.ndarray, predictors: np.ndarray, responses: np.ndarray
) -> np.ndarray:
    """Return the logarithm of the share of the (generalized) variance of the responses that is not explained.

    Predictors and responses are given as combinations of the columns of X and Y.
    """

    predictor_var = predictors.swapaxes(-1, -2) @ cov_x @ predictors
    response_var = responses.swapaxes(-1, -2) @ cov_y @ responses
    cross_cov = predictors.swapaxes(-1, -2) @ cov_xy @ responses
    explained = cross_cov.swapaxes(-1, -2) @ np.linalg.solve(predictor_var, cross_cov)
    return np.linalg.slogdet(response_var - explained)[1] - np.linalg.slogdet(response_var)[1]


def _log_f_test(log_unexplained: np.ndarray, num_predictors: int, num_responses: int, dof: int) -> np.ndarray:
    """Return the logarithm of the p-value for whether predictors help to predict responses.

    This is the F-test of a linear regression. For more than one response it is Rao's approximation of the distribution
    of Wilks' lambda, whose logarithm is ``log_unexplained``.
    """

    p, q = num_predictors, num_responses
    # With fewer than p + q, predictors and responses overlap even if they are independent. With only a few more, the
    # approximation finds far too many dependencies.
    if dof < 1.5 * (p + q):
        return np.zeros(log_unexplained.shape)
    root = np.sqrt((p**2 * q**2 - 4) / (p**2 + q**2 - 5)) if p**2 + q**2 > 5 else 1
    dof = root * (dof - (p + q + 1) / 2) - p * q / 2 + 1
    log_lambda = np.minimum(log_unexplained / root, -1e-16)
    p_values = fdtrc(p * q, dof, np.expm1(-log_lambda) * dof / (p * q))

    # very small p-values underflow, but the search for Markov boundaries has to compare them
    a, b = dof / 2, p * q / 2
    log_tail = a * log_lambda + (b - 1) * np.log(-np.expm1(log_lambda)) - np.log(a) - betaln(a, b)
    return np.where(p_values < 1e-250, log_tail, np.log(np.maximum(p_values, 1e-250)))


def _combine(log_p_values: np.ndarray) -> np.ndarray:
    """Combine p-values that may depend on each other with the Cauchy combination test (Liu and Xie 2020)."""

    # a p-value of 1 would outweigh all others, and for small p-values the test is their harmonic mean
    log_harmonic_mean = np.log(len(log_p_values)) - np.logaddexp.reduce(-log_p_values, axis=0)
    mean = np.mean(1 / np.tan(np.pi * np.exp(np.clip(log_p_values, -50, np.log(0.99)))), axis=0)
    return np.where(log_harmonic_mean < -40, log_harmonic_mean, np.log(np.arctan2(1, mean) / np.pi))

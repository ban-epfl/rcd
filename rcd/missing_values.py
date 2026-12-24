"""Gaussian data with missing values.

The tests for Gaussian data only need the correlation matrix and the number of samples. If values are missing, both are
estimated from all values that are there. No rows are removed, and no values are filled in for the tests.
"""

from __future__ import annotations

from collections.abc import Hashable, Sequence

import numpy as np
import pandas as pd

# The tests need at least this many samples.
MIN_COMMON_ROWS = 5
# The iterations stop when no entry of the covariance matrix of the standardized variables changes by more than this.
# With 10,000 samples, the standard error of a correlation is up to 100 times larger.
TOLERANCE = 1e-4
# Added to the variances, so that the covariance matrix has an inverse if variables are linearly dependent.
RIDGE = 1e-8


def reject_missing_values(data: np.ndarray, way_out: str = "Remove these rows.") -> None:
    """Raise a ``ValueError`` if a value is missing. The data can also be text."""

    if pd.isna(data).any():
        raise ValueError(f"The data have missing values, which only fisher_z and pearsonr can handle. {way_out}")


def reject_constant_columns(data: np.ndarray, names: Sequence[Hashable]) -> None:
    """Raise a ``ValueError`` if all values of a column are the same, because it then has no correlations."""

    data = np.asarray(data, dtype=np.float64)
    is_constant = np.fmin.reduce(data) == np.fmax.reduce(data)  # these ignore missing values
    if is_constant.any():
        raise ValueError(f"Column {names[is_constant.argmax()]!r} has the same value in all rows. Leave it out.")


def count_samples(data: np.ndarray) -> int:
    """Return the number of samples for tests on ``data``.

    With missing values, this is the number of rows that have both values of a pair of variables, for the pair with the
    fewest such rows. A larger number leads to false links of the variables with many missing values.
    """

    if not np.isnan(data.sum()):
        return len(data)
    return int(count_common_rows(pd.isna(data)).min())


def count_common_rows(missing: np.ndarray) -> np.ndarray:
    """Return the number of rows that have both values, for each pair of variables."""

    present = (~missing).astype(np.float64)
    return present.T @ present


def estimate_correlation_matrix(data: np.ndarray) -> np.ndarray:
    """Return the maximum likelihood estimate of the correlation matrix of Gaussian data with missing values.

    This is the EM algorithm. It replaces each missing value by its expectation given the values that are there in the
    same row, computes the covariance matrix, adds the uncertainty of the missing values, and repeats.

    The estimate is consistent if values are missing at random: whether a value is missing may depend on the values that
    are there in the same row, but not on the missing value itself.
    """

    num_samples, num_vars = data.shape
    if num_samples <= num_vars:
        raise ValueError(
            f"With missing values, there have to be more samples than variables, got {num_samples} samples and "
            f"{num_vars} variables."
        )
    missing = np.isnan(data)
    common_rows = count_common_rows(missing)
    if common_rows.min() < MIN_COMMON_ROWS:
        i, j = np.unravel_index(common_rows.argmin(), common_rows.shape)
        raise ValueError(
            f"Only {common_rows[i, j]:.0f} rows have a value in both column {i} and column {j}. Leave out one of them."
        )
    reject_constant_columns(data, range(num_vars))
    data = (data - np.nanmean(data, axis=0)) / np.nanstd(data, axis=0)
    data[missing] = 0

    # rows with equally many missing values are computed together: their numbers, and which variables are missing
    num_missing_in_row = missing.sum(axis=1)
    groups = []
    for size in np.unique(num_missing_in_row[num_missing_in_row > 0]):
        rows = np.flatnonzero(num_missing_in_row == size)
        groups.append((rows, np.nonzero(missing[rows])[1].reshape(-1, size)))

    mean = np.zeros(num_vars)
    cov = data.T @ data / num_samples + np.diag(missing.mean(axis=0))
    change = np.inf
    while change > TOLERANCE:
        precision = np.linalg.inv(cov + RIDGE * np.eye(num_vars))
        centered = np.where(missing, 0, data - mean)
        weighted = centered @ precision
        uncertainty = np.zeros_like(cov)
        for rows, variables in groups:
            conditional_cov = np.linalg.inv(precision[variables[:, :, None], variables[:, None, :]])
            shift = np.einsum("rij,rj->ri", conditional_cov, weighted[rows[:, None], variables])
            data[rows[:, None], variables] = mean[variables] - shift
            np.add.at(uncertainty, (variables[:, :, None], variables[:, None, :]), conditional_cov)

        mean = data.mean(axis=0)
        centered = data - mean
        new_cov = (centered.T @ centered + uncertainty) / num_samples
        change = np.abs(new_cov - cov).max()
        cov = new_cov

    scales = np.sqrt(np.diag(cov))
    return cov / scales / scales[:, None]

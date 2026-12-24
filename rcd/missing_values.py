"""Gaussian data with missing values.

The tests for Gaussian data only need the correlation matrix and the number of samples. If values are missing, both are
estimated from all values that are there. No rows are removed, and no values are filled in for the tests.
"""

from __future__ import annotations

import warnings
from collections.abc import Hashable

import numpy as np
import pandas as pd

# The tests need at least this many samples.
MIN_COMMON_ROWS = 5
# The iterations stop when no entry of the covariance matrix of the standardized variables changes by more than this.
# With 10,000 samples, the standard error of a correlation is up to 100 times larger.
TOLERANCE = 1e-4
MAX_ITERATIONS = 1000
# Added to the variances, so that the covariance matrix has an inverse if variables are linearly dependent.
RIDGE = 1e-8


def reject_missing_values(data: np.ndarray, way_out: str = "Remove these rows.") -> None:
    """Raise a ``ValueError`` if a value is missing. The data can also be text."""

    if pd.isna(data).any():
        raise ValueError(f"The data have missing values, which only fisher_z and pearsonr can handle. {way_out}")


def warn_about_constant_columns(names: list[Hashable]) -> None:
    """Warn that columns have the same value in all rows. They are independent of all others."""

    if names:
        shown = ", ".join(map(repr, names[:10])) + (", ..." if len(names) > 10 else "")
        warnings.warn(f"No edges can be learned for columns with the same value in all rows: {shown}", stacklevel=1)


def count_samples(data: np.ndarray | pd.DataFrame) -> int:
    """Return the number of samples for the tests of Gaussian data.

    With missing values, this is the number of rows that have both values of a pair of variables, for the pair with the
    fewest such rows. A larger number leads to false edges of the variables with many missing values. Columns with the
    same value in all rows do not count.

    All tests need this number, so this is also where we raise a ``ValueError`` if a column cannot be used.
    """

    data = pd.DataFrame(data)
    for name, column in data.select_dtypes(exclude=["number", "bool"]).infer_objects().items():
        if not pd.api.types.is_numeric_dtype(column):
            raise ValueError(
                f"Column {name!r} does not consist of numbers. Leave it out. If it contains numbers, convert it to a "
                "numeric type. The CI test additive_regression can use text."
            )

    names = data.columns
    data = data.to_numpy(dtype=np.float64, na_value=np.nan)
    lowest, highest = np.fmin.reduce(data), np.fmax.reduce(data)  # these ignore missing values
    is_infinite = np.isinf(lowest) | np.isinf(highest)
    if is_infinite.any():
        raise ValueError(f"Column {names[is_infinite.argmax()]!r} has infinite values. Remove those rows or fill them.")
    is_constant = lowest == highest
    warn_about_constant_columns(names[is_constant].tolist())

    if not np.isnan(data.sum()):
        return len(data)
    names, missing = names[~is_constant], np.isnan(data[:, ~is_constant])
    if not missing.any():
        return len(data)
    common_rows = count_common_rows(missing)
    np.fill_diagonal(common_rows, len(data))
    i, j = np.unravel_index(common_rows.argmin(), common_rows.shape)
    if common_rows[i, j] < MIN_COMMON_ROWS:
        raise ValueError(
            f"Only {common_rows[i, j]:.0f} rows have a value in both column {names[i]!r} and column {names[j]!r}. "
            "Leave out one of them."
        )
    return int(common_rows[i, j])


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

    If a variable has only about as many values as there are variables, the iterations hardly get anywhere. They stop at
    ``MAX_ITERATIONS`` then, and the estimate for this variable is not reliable.
    """

    num_samples, num_vars = data.shape
    if num_samples <= num_vars:
        raise ValueError(
            f"With missing values, there have to be more samples than variables, got {num_samples} samples and "
            f"{num_vars} variables."
        )
    missing = np.isnan(data)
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
    for _ in range(MAX_ITERATIONS):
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
        if change <= TOLERANCE:
            break

    scales = np.sqrt(np.diag(cov))
    return cov / scales / scales[:, None]

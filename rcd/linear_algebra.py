"""Correlation matrices and their inverses, for up to tens of thousands of variables.

Large ones are computed on the GPU, if there is one that PyTorch can use.
"""

from __future__ import annotations

import numpy as np
from scipy.linalg import blas, lapack

from rcd import _core, gpu

# Largest variance inflation factor for which Cholesky factorizations are accurate enough to decide the tests.
MAX_INFLATION = 1e10
# Number of values that are copied at a time. They take 160 MB.
CHUNK_SIZE = 20_000_000


def correlation_matrix(data: np.ndarray) -> np.ndarray:
    """Return the same as ``np.corrcoef(data, rowvar=False)``, up to rounding errors.

    This does not need a copy of all data. It is also faster on small data, because only the threads of SciPy are used.
    NumPy starts its own, and the two groups of threads slow each other down.
    """

    num_samples, num_vars = data.shape
    if gpu.is_worth_it(num_samples * num_vars**2):
        corr = gpu.correlation_matrix(data)
        if corr is not None:
            return corr

    means = data.mean(axis=0, dtype=np.float64)
    corr = np.zeros((num_vars, num_vars), order="F")
    for rows in _slices(num_samples, CHUNK_SIZE // num_vars + 1):
        centered = np.ascontiguousarray(data[rows] - means)
        corr = blas.dsyrk(1, centered.T, beta=1, c=corr, overwrite_c=True)

    # so far only the upper triangle is filled, and these are covariances times the number of samples
    deviations = np.sqrt(np.diag(corr))
    for columns in _slices(num_vars, 1000):
        corr[: columns.stop, columns] /= deviations[: columns.stop, None] * deviations[columns]
        corr[columns, : columns.start] = corr[: columns.start, columns].T
        square = corr[columns, columns]
        corr[columns, columns] = np.triu(square) + np.triu(square, 1).T
    return corr.T  # equal, but row by row in memory


def strong_partial_correlations(corr: np.ndarray, critical: float) -> np.ndarray:
    """Return which pairs have an absolute partial correlation given all other variables above ``critical``."""

    if gpu.is_worth_it(len(corr) ** 3):
        strong = gpu.strong_partial_correlations(corr, critical, MAX_INFLATION)
        if strong is not None:
            return strong

    # a Cholesky factorization is much faster than the pseudoinverse, but only works without linear dependencies
    precision, failed = lapack.dpotrf(np.array(corr, order="F"), overwrite_a=True)
    if not failed:
        precision, failed = lapack.dpotri(precision, overwrite_c=True)
    if failed or not np.diag(precision).max() < MAX_INFLATION:
        precision = np.asfortranarray(np.linalg.pinv(corr))
    return _core.strong_pairs(precision.T, critical)


def _slices(end: int, length: int) -> list[slice]:
    return [slice(start, min(start + length, end)) for start in range(0, end, length)]

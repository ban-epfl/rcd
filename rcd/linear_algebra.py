"""Correlation matrices and their inverses, for up to tens of thousands of variables.

Large ones are computed on the GPU, if there is one that PyTorch can use.
"""

from __future__ import annotations

import numpy as np

from rcd import _core, gpu
from rcd.missing_values import estimate_correlation_matrix, has_missing_values

# Largest variance inflation factor for which Cholesky factorizations are accurate enough to decide the tests.
MAX_INFLATION = 1e10


def correlation_matrix(data: np.ndarray) -> np.ndarray:
    """Return the same as ``np.corrcoef(data, rowvar=False)``, up to rounding errors, without a copy of all data.

    If values are missing, returns an estimate from all values that are there.
    """

    if has_missing_values(data):
        return estimate_correlation_matrix(data.astype(np.float64))

    num_samples, num_vars = data.shape
    if gpu.is_worth_it(num_samples * num_vars**2):
        corr = gpu.correlation_matrix(data)
        if corr is not None:
            return corr

    means = data.mean(axis=0, dtype=np.float64)
    corr = np.zeros((num_vars, num_vars))
    # about 1,000,000 values at a time, but always enough rows for fast products
    rows_per_chunk = max(1_000_000 // num_vars, 384)
    for start in range(0, num_samples, rows_per_chunk):
        rows = np.ascontiguousarray(data[start : start + rows_per_chunk], dtype=np.float64)
        _core.add_products(corr, rows, means)
    # so far these are covariances times the number of samples, and only in the upper triangle
    _core.scale_to_correlations(corr)
    return corr


def strong_partial_correlations(corr: np.ndarray, critical: float) -> np.ndarray:
    """Return which pairs have an absolute partial correlation given all other variables above ``critical``."""

    if gpu.is_worth_it(len(corr) ** 3):
        strong = gpu.strong_partial_correlations(corr, critical, MAX_INFLATION)
        if strong is not None:
            return strong

    # a Cholesky factorization is much faster than the pseudoinverse, but only works without linear dependencies
    factor = _core.inverse_cholesky_factor(corr, MAX_INFLATION)
    if factor is not None:
        return _core.strong_partial_correlations(factor, critical)
    precision = np.linalg.pinv(corr)
    scales = np.sqrt(np.diag(precision))
    strong = np.tril(np.abs(precision) > critical * scales * scales[:, None], -1)
    return strong | strong.T

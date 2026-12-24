"""Correlation matrices and their inverses, for up to tens of thousands of variables.

Large ones are computed on the GPU, if there is one that PyTorch can use.
"""

from __future__ import annotations

import numpy as np

from rcd import _core, gpu
from rcd.missing_values import estimate_correlation_matrix

# Largest variance inflation factor for which we compute Markov boundaries from an inverse. Rounding errors then change
# the partial correlations by about 1e-4 at most. ``MIN_VARIANCE`` in ``src/local_search.rs`` is the same limit.
MAX_INFLATION = 1e12


def correlation_matrix(data: np.ndarray) -> np.ndarray:
    """Return the same as ``np.corrcoef(data, rowvar=False)``, up to rounding errors, without a copy of all data.

    If values are missing, returns an estimate from all values that are there. A column with the same value in all rows
    has a correlation of 0 with all others.
    """

    means = data.mean(axis=0, dtype=np.float64)
    num_samples, num_vars = data.shape
    if np.isnan(means).any():
        data = data.astype(np.float64)
        varies = np.fmin.reduce(data) != np.fmax.reduce(data)  # these ignore missing values
        corr = np.eye(num_vars)
        corr[np.ix_(varies, varies)] = estimate_correlation_matrix(data[:, varies])
        return corr

    corr = gpu.correlation_matrix(data) if gpu.is_worth_it(num_samples * num_vars**2) else None
    if corr is None:
        corr = np.zeros((num_vars, num_vars))
        # about 1,000,000 values at a time, but always enough rows for fast products
        rows_per_chunk = max(1_000_000 // num_vars, 384)
        for start in range(0, num_samples, rows_per_chunk):
            rows = np.ascontiguousarray(data[start : start + rows_per_chunk], dtype=np.float64)
            _core.add_products(corr, rows, means)
        # so far these are covariances times the number of samples, and only in the upper triangle
        _core.scale_to_correlations(corr)

    # For constant columns, the result only consists of rounding errors. Few others have their mean in the first row.
    maybe_constant = np.flatnonzero(np.isclose(data[0].astype(np.float64), means, rtol=1e-6, atol=0))
    columns = data[:, maybe_constant].astype(np.float64)
    constant = maybe_constant[(columns == columns[0]).all(axis=0)]
    corr[constant] = corr[:, constant] = 0
    corr[constant, constant] = 1
    return corr


def strong_partial_correlations(corr: np.ndarray, critical: float) -> np.ndarray:
    """Return which pairs have an absolute partial correlation given all other variables above ``critical``."""

    result = strong_partial_correlations_if_regular(corr, critical)
    if result is not None:
        return result[0]
    precision = np.linalg.pinv(corr)
    scales = np.sqrt(np.diag(precision))
    strong = np.tril(np.abs(precision) > critical * scales * scales[:, None], -1)
    return strong | strong.T


def strong_partial_correlations_if_regular(corr: np.ndarray, critical: float) -> tuple[np.ndarray, np.ndarray] | None:
    """Do the same with a Cholesky factorization, which is much faster than the pseudoinverse.

    Also returns the variance inflation factor of each variable, or only ``None`` if some variables are almost linearly
    dependent.
    """

    if gpu.is_worth_it(len(corr) ** 3):
        result = gpu.strong_partial_correlations(corr, critical, MAX_INFLATION)
        if result is not None:
            return result
    factor = _core.inverse_cholesky_factor(corr, MAX_INFLATION)
    if factor is None:
        return None
    return _core.strong_partial_correlations(factor, critical), np.einsum("ij,ij->j", factor, factor)

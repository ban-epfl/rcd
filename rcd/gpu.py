"""The most expensive matrix computations on an NVIDIA GPU, if PyTorch is installed and finds one.

The functions return ``None`` if they cannot do the work, for example because the GPU has too little memory. The caller
then uses the CPU. All arithmetic is in double precision, because single precision is not enough to decide all tests.
"""

from __future__ import annotations

from collections.abc import Callable
from functools import cache, wraps
from importlib import import_module
from importlib.util import find_spec

import numpy as np

# Several cores do this many multiplications in a few seconds, and it takes as long to start using a GPU.
_MIN_MULTIPLICATIONS = 3e11


def is_worth_it(num_multiplications: float) -> bool:
    """Return whether to use the GPU for a computation of this size."""

    return num_multiplications > _MIN_MULTIPLICATIONS and _is_available()


@cache
def _is_available() -> bool:
    return find_spec("torch") is not None and import_module("torch").cuda.is_available()


def _on_gpu(function: Callable) -> Callable:  # pragma: no cover
    """Call ``function`` with the module ``torch`` first. Return ``None`` if the memory of the GPU is not enough."""

    @wraps(function)
    def wrapper(*args):
        import torch

        try:
            return function(torch, *args)
        except torch.OutOfMemoryError:
            return None
        finally:
            torch.cuda.empty_cache()

    return wrapper


@_on_gpu  # pragma: no cover
def correlation_matrix(torch, data: np.ndarray) -> np.ndarray:
    """Return the correlation matrix of the columns of ``data``."""

    num_samples, num_vars = data.shape
    means = torch.from_numpy(data.mean(axis=0, dtype=np.float64)).cuda()
    corr = torch.zeros((num_vars, num_vars), dtype=torch.float64, device="cuda")
    tiles = torch.arange(num_vars).split(max(1, num_vars // 8))
    for rows in np.array_split(np.arange(num_samples), num_samples // 4096 + 1):
        chunk = np.ascontiguousarray(data[rows[0] : rows[-1] + 1], dtype=np.float64)
        centered = torch.from_numpy(chunk).cuda() - means
        for tile in tiles:
            # only the lower triangle, because the matrix is symmetric
            first, end = tile[0], tile[-1] + 1
            corr[first:, first:end].addmm_(centered[:, first:].T, centered[:, first:end])

    deviations = corr.diagonal().sqrt()
    corr /= deviations
    corr /= deviations[:, None]
    for tile in tiles:
        first, end = tile[0], tile[-1] + 1
        corr[first:end, end:] = corr[end:, first:end].T
    return corr.cpu().numpy()


@_on_gpu  # pragma: no cover
def strong_partial_correlations(
    torch, corr: np.ndarray, critical: float, max_inflation: float
) -> tuple[np.ndarray, np.ndarray] | None:
    """Return which pairs have an absolute partial correlation given all other variables above ``critical``.

    Also returns the variance inflation factor of each variable, or only ``None`` if one of them is above
    ``max_inflation``, because some variables are then almost linearly dependent.
    """

    factor, failed = torch.linalg.cholesky_ex(torch.from_numpy(corr).cuda())
    if failed:
        return None
    precision = torch.cholesky_inverse(factor)
    del factor
    scales = precision.diagonal().sqrt()
    if not scales.max() ** 2 < max_inflation:
        return None
    precision /= scales
    precision /= scales[:, None]
    strong = (precision.abs_() > critical).tril(-1)
    return (strong | strong.T).cpu().numpy(), (scales**2).cpu().numpy()

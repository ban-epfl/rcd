"""The computations behind ``compute_mb_gaussian``, ``compute_mb_gaussian_local`` and ``compute_mb_discrete``.

They start from the correlation matrix or from numbered values, so that these are computed only once for a data set.
"""

from __future__ import annotations

from collections import defaultdict
from collections.abc import Callable, Sequence

import numpy as np
import pandas as pd
from scipy.special import ndtri

from rcd import _core
from rcd.linear_algebra import strong_partial_correlations


def markov_boundaries_gaussian(corr: np.ndarray, num_samples: int, num_all_vars: int) -> np.ndarray:
    """Compute the Markov boundary matrix that the algorithms use by default, from the correlation matrix.

    With enough samples, this is ``compute_mb_gaussian``, and otherwise ``compute_mb_gaussian_local``. This choice and the
    significance levels depend on the number of all variables, also when ``corr`` has only some of them. ROL-HC looks at
    fewer and fewer variables, and would otherwise use less and less strict tests, and change to ``compute_mb_gaussian``
    as soon as there are just enough samples for it, when it misses most dependencies.
    """

    if num_samples > num_all_vars + 1:
        return total_conditioning_gaussian(corr, num_samples, sig_level=1 / num_all_vars**2)
    return local_search_gaussian(corr, num_samples, add_level=0.5 / num_all_vars, keep_level=1 / num_all_vars**2)


def total_conditioning_gaussian(corr: np.ndarray, num_samples: int, sig_level: float) -> np.ndarray:
    """Do the work of ``compute_mb_gaussian``, given the correlation matrix."""

    num_vars = len(corr)
    if num_samples <= num_vars + 1:
        raise ValueError(
            f"compute_mb_gaussian needs more than {num_vars + 1} samples for {num_vars} variables, got {num_samples}. "
            "Use compute_mb_gaussian_local instead."
        )

    # each test conditions on num_vars - 2 variables
    critical = fisher_z_critical_value(num_samples, num_vars - 2, sig_level)

    return strong_partial_correlations(corr, critical)


def local_search_gaussian(corr: np.ndarray, num_samples: int, add_level: float, keep_level: float) -> np.ndarray:
    """Do the work of ``compute_mb_gaussian_local``, given the correlation matrix."""

    return local_searches_gaussian(corr, num_samples, add_level, keep_level).find_all(range(len(corr)))


def local_searches_gaussian(
    corr: np.ndarray, num_samples: int, add_level: float, keep_level: float
) -> MarkovBoundarySearches:
    """Return the searches of ``compute_mb_gaussian_local``, given the correlation matrix."""

    if num_samples < 5:
        raise ValueError(f"compute_mb_gaussian_local needs at least 5 samples, got {num_samples}.")

    num_given = np.arange(min(len(corr) - 1, num_samples - 4))
    critical = [fisher_z_critical_value(num_samples, num_given, level) for level in (add_level, keep_level)]
    return MarkovBoundarySearches(
        lambda targets, variables: _core.search_markov_boundaries(corr, targets, variables, *critical)
    )


class MarkovBoundarySearches:
    """Local searches for Markov boundaries, among all or some of the variables.

    Two variables are in each other's Markov boundary if the search for one of them has found the other.

    Parameters
    ----------
    search : Callable
        ``search(targets, variables)`` searches for the Markov boundary of each target when only ``variables`` exist. It
        returns pairs of the Markov boundary, and of all variables that were in it at some point.
    """

    def __init__(self, search: Callable[[Sequence[int], Sequence[int]], list[tuple[list[int], list[int]]]]) -> None:
        self.search = search
        # The searches for each target that ``find_one`` has done, with sets of variables as the bits of a number: those
        # that did not exist, those that were in the Markov boundary at some point, and the Markov boundary.
        self.known: dict[int, list[tuple[int, int, set[int]]]] = defaultdict(list)

    def find_all(self, variables: Sequence[int]) -> np.ndarray:
        """Return the Markov boundary matrix of ``variables``, when no other variables exist."""

        position = {var: i for i, var in enumerate(variables)}
        searches = self.search(variables, variables)
        return _symmetric_matrix([[position[var] for var in boundary] for boundary, _ in searches])

    def find_one(self, x: int, variables: Sequence[int]) -> list[int]:
        """Return the Markov boundary of ``x`` when only ``variables`` exist.

        This remembers all searches. A search does not change if we leave out variables that were never in the Markov
        boundary, so the next searches among other variables are often known already.
        """

        exist = _to_bits(variables)
        not_exist = ~exist
        boundaries = {}
        for target in variables:
            known = self.known[target]
            for i, (missing, ever_chosen, boundary) in enumerate(known):
                if not exist & missing and not ever_chosen & not_exist:
                    boundaries[target] = boundary
                    known.insert(0, known.pop(i))  # the next question is probably similar
                    break

        new_targets = [target for target in variables if target not in boundaries]
        for target, (boundary, ever_chosen) in zip(new_targets, self.search(new_targets, variables)):
            boundaries[target] = set(boundary)
            self.known[target].append((not_exist, _to_bits(ever_chosen), boundaries[target]))
        return [y for y in variables if y in boundaries[x] or x in boundaries[y]]


def _to_bits(variables: Sequence[int]) -> int:
    bits = 0
    for var in variables:
        bits |= 1 << int(var)  # the integers of NumPy only have 64 bits
    return bits


def markov_boundaries_discrete(values: np.ndarray, sig_level: float) -> np.ndarray:
    """Do the work of ``compute_mb_discrete``, given the result of ``number_values``."""

    return _symmetric_matrix(_core.discrete_markov_boundaries(values, -ndtri(sig_level)))


def _symmetric_matrix(searches: list[list[int]]) -> np.ndarray:
    """Return the matrix that is true for two variables if the search for one of them has found the other."""

    matrix = np.zeros((len(searches), len(searches)), dtype=bool)
    for var, found in enumerate(searches):
        matrix[var, found] = matrix[found, var] = True
    return matrix


def number_values(data: np.ndarray | pd.DataFrame) -> np.ndarray:
    """Number the different values of each variable. Returns one ROW per variable, unlike ``data``.

    Raises a ``ValueError`` if a variable has more than 256 different values.
    """

    names = pd.DataFrame(data).columns.tolist()
    data = np.asarray(data)
    if data.dtype.kind in "iub":
        # much faster than np.unique, and numbers that do not occur do no harm
        numbers = data.astype(np.int64) - data.min(axis=0).astype(np.int64)
        if numbers.min() >= 0 and numbers.max() < 256:  # negative numbers come from an overflow
            return np.ascontiguousarray(numbers.T.astype(np.uint8))

    numbers = np.empty(data.shape[::-1], dtype=np.uint8)
    for var, column in enumerate(data.T):
        values, column_numbers = np.unique(column, return_inverse=True)
        if len(values) > 256:
            raise ValueError(
                f"Column {names[var]!r} has {len(values)} different values. Discrete data can have at most 256."
            )
        numbers[var] = column_numbers
    return numbers


def fisher_z_critical_value(num_samples: int, num_given: int | np.ndarray, sig_level: float) -> float | np.ndarray:
    """Return the smallest absolute partial correlation given ``num_given`` variables that Fisher's z-test rejects."""

    dof = np.maximum(num_samples - num_given - 3, 1)
    return np.tanh(ndtri(1 - sig_level / 2) / np.sqrt(dof))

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
from rcd.linear_algebra import strong_partial_correlations, strong_partial_correlations_if_regular

# With fewer samples, tests given almost all variables are too weak to be of use. It is then also slightly better to
# update the Markov boundaries with CI tests after a removal, as in the paper, than to search for them again.
MIN_SAMPLES_PER_VARIABLE = 2
# With many samples, total conditioning misses little. The search would then do more harm than good if a hidden variable
# influences many others: these all become dependent on each other, given only a few of them. Total conditioning is still
# weak for a variable that the others almost determine, such as a near copy of another one, so we search for these.
MANY_SAMPLES_PER_VARIABLE = 30
HIGH_INFLATION = 10


def min_inflation_to_search(num_samples: int, num_vars: int) -> float:
    """Return which variance inflation factor one of two variables must exceed for the search to connect them."""

    return HIGH_INFLATION if num_samples >= MANY_SAMPLES_PER_VARIABLE * num_vars else 0


def markov_boundaries_gaussian(corr: np.ndarray, num_samples: int) -> np.ndarray:
    """Compute the Markov boundary matrix that the algorithms use by default, from the correlation matrix.

    This is ``compute_mb_gaussian_local``. With enough samples, the search starts from the result of
    ``compute_mb_gaussian``, because it could otherwise miss variables that only matter together with others. We do not
    use that result if some variables depend linearly on others, since it is then arbitrary. With many samples, the search
    only adds what ``compute_mb_gaussian`` is likely to miss.
    """

    num_vars = len(corr)
    start = is_inflated = None
    if num_samples >= MIN_SAMPLES_PER_VARIABLE * num_vars:
        critical = fisher_z_critical_value(num_samples, num_vars - 2, 1 / num_vars**2)
        result = strong_partial_correlations_if_regular(corr, critical)
        if result is not None:
            start = [np.flatnonzero(row).tolist() for row in result[0]]
            is_inflated = (result[1] > min_inflation_to_search(num_samples, num_vars)).tolist()
    return local_search_gaussian(corr, local_search_critical_values(corr, num_samples), start, is_inflated)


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


def local_search_critical_values(
    corr: np.ndarray, num_samples: int, add_level: float | None = None, keep_level: float | None = None
) -> tuple[np.ndarray, np.ndarray]:
    """Return the critical values to add and to keep a variable, by the number of variables that are given.

    The significance levels are those of ``compute_mb_gaussian_local``. Every search needs these values, so this is also
    where we raise a ``ValueError`` if there are too few samples.
    """

    if num_samples < 5:
        raise ValueError(f"compute_mb_gaussian_local needs at least 5 samples, got {num_samples}.")

    num_vars = len(corr)
    num_given = np.arange(min(num_vars - 1, num_samples - 4))
    return (
        fisher_z_critical_value(num_samples, num_given, 0.5 / num_vars if add_level is None else add_level),
        fisher_z_critical_value(num_samples, num_given, 1 / num_vars**2 if keep_level is None else keep_level),
    )


def local_search_gaussian(
    corr: np.ndarray,
    critical: tuple[np.ndarray, np.ndarray],
    start: list[list[int]] | None = None,
    is_inflated: list[bool] | None = None,
) -> np.ndarray:
    """Do the work of ``compute_mb_gaussian_local``, given the correlation matrix and the critical values.

    ``start[i]`` has the variables that are already chosen for variable ``i`` when the search starts, by default none.
    The search only connects two variables if ``is_inflated`` is true for one of them, by default for all.
    """

    variables = range(len(corr))
    searches = _core.search_markov_boundaries(corr, variables, variables, *critical, start, is_inflated)
    return symmetric_matrix([boundary for boundary, _ in searches])


class MarkovBoundarySearches:
    """Searches for Markov boundaries among some of the variables, which are remembered.

    A search that starts from nothing does not change if we leave out variables that it never added. So the next
    searches among other variables are often known already. This is not true for a search that starts from total
    conditioning, since that depends on all variables.

    Parameters
    ----------
    search : Callable
        ``search(targets, variables)`` searches for the Markov boundary of each target when only ``variables`` exist. It
        returns pairs of the Markov boundary, and of all variables that were in it at some point.
    """

    def __init__(self, search: Callable[[Sequence[int], Sequence[int]], list[tuple[list[int], list[int]]]]) -> None:
        self.search = search
        # The searches for each target, with sets of variables as the bits of a number: those that did not exist, those
        # that were in the Markov boundary at some point, and the Markov boundary.
        self.known: dict[int, list[tuple[int, int, set[int]]]] = defaultdict(list)

    def find(self, targets: Sequence[int], variables: Sequence[int]) -> dict[int, set[int]]:
        """Return what the search for each target finds when only ``variables`` exist."""

        exist = _to_bits(variables)
        not_exist = ~exist
        boundaries = {}
        for target in targets:
            known = self.known[target]
            for i, (missing, ever_chosen, boundary) in enumerate(known):
                if not exist & missing and not ever_chosen & not_exist:
                    boundaries[target] = boundary
                    known.insert(0, known.pop(i))  # the next question is probably similar
                    break

        new_targets = [target for target in targets if target not in boundaries]
        for target, (boundary, ever_chosen) in zip(new_targets, self.search(new_targets, variables)):
            boundaries[target] = set(boundary)
            self.known[target].append((not_exist, _to_bits(ever_chosen), boundaries[target]))
        return boundaries


def _to_bits(variables: Sequence[int]) -> int:
    bits = 0
    for var in variables:
        bits |= 1 << int(var)  # the integers of NumPy only have 64 bits
    return bits


def discrete_boundary_search(values: np.ndarray, sig_level: float | None = None) -> _core.DiscreteBoundarySearch:
    """Prepare the searches of ``compute_mb_discrete``, given the result of ``number_values``."""

    if sig_level is None:
        sig_level = 1 / len(values) ** 2
    return _core.DiscreteBoundarySearch(values, -ndtri(sig_level))


def symmetric_matrix(searches: list[list[int]]) -> np.ndarray:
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
        # np.unique would sort all values, which takes long for text. Missing values were rejected before.
        column_numbers, values = pd.factorize(column, sort=True)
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

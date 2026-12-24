"""Fast versions of the tests of zero partial correlation, for data with a joint Gaussian distribution.

All answers are read from the correlation matrix of the variables, which is computed only once. If x and y are part of a
set V, the inverse of the correlation matrix of V contains their partial correlation given the rest of V. One inverse
therefore answers a question about every pair in V. The arithmetic is done in Rust, see ``src/gaussian.rs``.
"""

from __future__ import annotations

from collections.abc import Sequence
from functools import cached_property

import numpy as np
import pandas as pd

from rcd import _core
from rcd.linear_algebra import correlation_matrix
from rcd.markov_boundaries import (
    MarkovBoundarySearches,
    fisher_z_critical_value,
    local_searches_gaussian,
    markov_boundaries_gaussian,
)
from rcd.prepared_ci_test import PreparedCiTest
from rcd.utilities.utils import CiTest

# How many swaps of variables ROL-HC makes before the Cholesky factorization is computed again.
SWAPS_PER_FACTORIZATION = 1000


class PreparedPartialCorrelationTest(PreparedCiTest):
    """A CI test that only depends on the partial correlation and on the number of conditioning variables.

    Parameters
    ----------
    ci_test : CiTest
        The ordinary version of the test. It decides when variables are almost linearly dependent, because the result
        then depends on rounding errors.
    data : np.ndarray or pandas.DataFrame
        Data with one column per variable. Values can be missing.
    num_samples : int
        Number of samples for the tests that find Markov boundaries, see ``rcd.missing_values.count_samples``.
    critical : np.ndarray
        Entry ``k`` is the largest absolute partial correlation given ``k`` variables that counts as independent.
    local_search : bool
        Whether to find Markov boundaries by a local search even if there are enough samples for total conditioning.
    """

    always_finds_smallest = False

    def __init__(
        self,
        ci_test: CiTest,
        data: np.ndarray | pd.DataFrame,
        num_samples: int,
        critical: np.ndarray,
        local_search: bool = False,
    ) -> None:
        super().__init__(ci_test, data)
        self.num_samples = num_samples
        self.critical = critical
        self.local_search = local_search or num_samples <= self.data.shape[1] + 1
        self.corr = correlation_matrix(self.data)

    def is_independent(self, x: int, y: int, cond_set: list[int]) -> bool:
        answer = _core.is_independent(self.corr, self.critical, x, y, cond_set)
        return super().is_independent(x, y, cond_set) if answer is None else answer

    def any_independent(self, variables: list[int], given: list[int]) -> bool:
        answer = _core.any_independent(self.corr, self.critical, variables, given)
        return super().any_independent(variables, given) if answer is None else answer

    def find_co_parents(self, x: int, mb: list[int], num_left_out: int) -> dict[int, set[int]]:
        answer = _core.find_co_parents(self.corr, self.critical, x, mb, num_left_out)
        return super().find_co_parents(x, mb, num_left_out) if answer is None else answer

    def find_sep_set(
        self, x: int, y: int, candidates: list[int], given: tuple[int, ...] = (), smallest: bool = False
    ) -> set[int] | None:
        is_reliable, sep_set = _core.find_sep_set(self.corr, self.critical, x, y, candidates, list(given), smallest)
        return sep_set if is_reliable else super().find_sep_set(x, y, candidates, given, smallest)

    def find_markov_boundaries(self, variables: Sequence[int]) -> np.ndarray:
        if self.local_search:
            return self._searches.find_all(variables)
        num_vars = self.data.shape[1]
        corr = self.corr
        if variables != range(num_vars):  # otherwise do not copy the matrix, because it can take many GB
            corr = corr[np.ix_(variables, variables)]
        return markov_boundaries_gaussian(corr, self.num_samples, num_vars)

    def find_markov_boundary(self, x: int, variables: Sequence[int]) -> list[int]:
        return self._searches.find_one(x, variables) if self.local_search else super().find_markov_boundary(x, variables)

    @cached_property
    def _searches(self) -> MarkovBoundarySearches:
        num_vars = self.data.shape[1]
        return local_searches_gaussian(
            self.corr, self.num_samples, add_level=0.5 / num_vars, keep_level=1 / num_vars**2
        )

    def find_markov_boundaries_along(self, order: list[int]) -> list[list[int]]:
        factor = self._inverse_factor(order)
        if factor is None:
            return super().find_markov_boundaries_along(order)
        return _core.markov_boundaries_along(factor, self._boundary_critical(), order)

    def improve_removal_order(self, order: list[int], max_iters: int, max_swaps: int) -> list[int] | None:
        while max_iters > 0:
            factor = self._inverse_factor(order)
            if factor is None:
                return None
            # start again from an exact factorization now and then, so that rounding errors cannot add up
            num_iters = min(max_iters, SWAPS_PER_FACTORIZATION)
            order, num_swaps = _core.improve_removal_order(
                self.corr, self._boundary_critical(), self.critical, factor, order, num_iters, max_swaps
            )
            if num_swaps < num_iters:
                break
            max_iters -= num_swaps
        return order

    def _boundary_critical(self) -> np.ndarray:
        """Return the critical values of the tests that decide which variables are in a Markov boundary."""

        num_vars = self.data.shape[1]
        return fisher_z_critical_value(self.num_samples, np.arange(num_vars), 1 / num_vars**2)

    def _inverse_factor(self, order: list[int]) -> np.ndarray | None:
        """Return the inverse of the Cholesky factor of the correlation matrix, with the variables in reverse order.

        Returns ``None`` if some variables are almost linearly dependent, or if there is no total conditioning, which is
        the only thing that the factor is for.
        """

        if self.local_search:
            return None
        reverse = order[::-1]
        # The limit is lower than MAX_INFLATION, because ROL-HC updates the factor many times, and every update adds
        # rounding errors.
        return _core.inverse_cholesky_factor(self.corr[np.ix_(reverse, reverse)], 1e8)

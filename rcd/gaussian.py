"""Fast versions of the tests of zero partial correlation, for data with a joint Gaussian distribution.

All answers are read from the correlation matrix of the variables, which is computed only once. If x and y are part of a
set V, the inverse of the correlation matrix of V contains their partial correlation given the rest of V. One inverse
therefore answers a question about every pair in V. The arithmetic is done in Rust, see ``src/gaussian.rs``.
"""

from __future__ import annotations

from collections.abc import Sequence

import numpy as np
import pandas as pd

from rcd import _core
from rcd.prepared_ci_test import PreparedCiTest
from rcd.utilities.utils import CiTest, total_conditioning_gaussian


class PreparedPartialCorrelationTest(PreparedCiTest):
    """A CI test that only depends on the partial correlation and on the number of conditioning variables.

    Parameters
    ----------
    ci_test : CiTest
        The ordinary version of the test. It decides when variables are almost linearly dependent, because the result
        then depends on rounding errors.
    data : np.ndarray or pandas.DataFrame
        Data with one column per variable.
    critical : np.ndarray
        Entry ``k`` is the largest absolute partial correlation given ``k`` variables that counts as independent.
    """

    def __init__(self, ci_test: CiTest, data: np.ndarray | pd.DataFrame, critical: np.ndarray) -> None:
        super().__init__(ci_test, data)
        self.critical = critical
        self.corr = np.corrcoef(self.data, rowvar=False)

    def is_independent(self, x: int, y: int, cond_set: list[int]) -> bool:
        answer = _core.is_independent(self.corr, self.critical, x, y, cond_set)
        return super().is_independent(x, y, cond_set) if answer is None else answer

    def any_independent(self, variables: list[int], given: list[int]) -> bool:
        answer = _core.any_independent(self.corr, self.critical, variables, given)
        return super().any_independent(variables, given) if answer is None else answer

    def independent_of(self, x: int, among: list[int], variables: list[int]) -> list[int]:
        answer = _core.independent_of(self.corr, self.critical, x, among, variables)
        return super().independent_of(x, among, variables) if answer is None else answer

    def find_sep_set(self, x: int, y: int, candidates: list[int], given: tuple[int, ...] = ()) -> set[int] | None:
        sep_set = _core.find_sep_set(
            self.corr, self.critical, x, y, candidates, list(given), super().is_independent
        )
        return None if sep_set is None else set(sep_set)

    def find_markov_boundaries(self, variables: Sequence[int]) -> np.ndarray:
        num_samples, num_vars = self.data.shape
        return total_conditioning_gaussian(self.corr[np.ix_(variables, variables)], num_samples, 1 / num_vars**2)

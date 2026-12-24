"""Fast version of the power divergence tests, for discrete data.

The questions of an algorithm are about a few variables at a time. The values of these variables often have far fewer
combinations than there are samples, so the samples are first counted by combination, and all tests are then done on the
counts. The counting is done in Rust, see ``src/discrete.rs``.
"""

from __future__ import annotations

import numpy as np
import pandas as pd
from scipy.special import chdtri

from rcd import _core
from rcd.markov_boundaries import discrete_boundary_search, number_values, symmetric_matrix
from rcd.prepared_ci_test import PreparedCiTest
from rcd.utilities.utils import CiTest


class PreparedPowerDivergenceTest(PreparedCiTest):
    """A power divergence test.

    Parameters
    ----------
    ci_test : CiTest
        The ordinary version of the test.
    data : np.ndarray or pandas.DataFrame
        Data with one column per variable, which has at most 256 different values.
    lambda_ : float
        Selects the statistic, see ``scipy.stats.power_divergence``.
    significance_level : float
        Significance level of the test.
    """

    searches_markov_boundaries = True

    def __init__(
        self, ci_test: CiTest, data: np.ndarray | pd.DataFrame, lambda_: float, significance_level: float
    ) -> None:
        super().__init__(ci_test, data)
        values = number_values(self.data)
        self.test = _core.PowerDivergenceTest(values, lambda_, lambda dof: chdtri(dof, significance_level))
        self.boundary_search = discrete_boundary_search(values)

    def is_independent(self, x: int, y: int, cond_set: list[int]) -> bool:
        return self.test.is_independent(x, y, cond_set)

    def any_independent(self, variables: list[int], given: list[int]) -> bool:
        return self.test.any_independent(variables, given)

    def find_co_parents(self, x: int, mb: list[int], num_left_out: int) -> dict[int, set[int]]:
        return self.test.find_co_parents(x, mb, num_left_out)

    def find_sep_set(
        self, x: int, y: int, candidates: list[int], given: tuple[int, ...] = (), smallest: bool = False
    ) -> set[int] | None:
        return self.test.find_sep_set(x, y, candidates, list(given))

    def find_markov_boundaries(self) -> np.ndarray:
        return symmetric_matrix(self.boundary_search.find_all())

    def find_markov_boundary(self, var: int, candidates: list[int]) -> list[int]:
        return self.boundary_search.find(var, candidates)

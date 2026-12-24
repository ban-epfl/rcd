"""Fast version of the power divergence tests, for discrete data.

The questions of an algorithm are about a few variables at a time. The values of these variables often have far fewer
combinations than there are samples, so the samples are first counted by combination, and all tests are then done on the
counts. The counting is done in Rust, see ``src/discrete.rs``.
"""

from __future__ import annotations

from collections.abc import Collection, Sequence

import networkx as nx
import numpy as np
import pandas as pd
from scipy.special import chdtri

from rcd import _core
from rcd.markov_boundaries import markov_boundaries_discrete, number_values
from rcd.prepared_ci_test import PreparedCiTest
from rcd.utilities.directions import improve_directions
from rcd.utilities.utils import CiTest

# The score of a graph only uses tables with at least this many samples per cell on average.
SAMPLES_PER_CELL = 5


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

    def __init__(
        self, ci_test: CiTest, data: np.ndarray | pd.DataFrame, lambda_: float, significance_level: float
    ) -> None:
        super().__init__(ci_test, data)
        self.values = number_values(self.data)
        self.num_values = np.array([np.count_nonzero(np.bincount(column)) for column in self.values], dtype=float)
        self.test = _core.PowerDivergenceTest(self.values, lambda_, lambda dof: chdtri(dof, significance_level))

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

    def find_markov_boundaries(self, variables: Sequence[int]) -> np.ndarray:
        return markov_boundaries_discrete(self.values[variables], sig_level=1 / len(self.values) ** 2)

    def improve_directions(self, dag: nx.DiGraph, fixed: Collection[tuple[int, int]] = ()) -> nx.DiGraph:
        return improve_directions(dag, self._parent_gains, len(self.data), fixed)

    def _parent_gains(self, var: int, parents: list[int], candidates: list[int]) -> np.ndarray:
        """Return what each candidate adds as another parent of ``var``, see ``ParentGains``.

        The increase is the statistic of the G-test. Each combination of values of the parents has its own parameters,
        also if it does not occur in the data.
        """

        num_strata = self.num_values[parents].prod()
        num_cells = num_strata * self.num_values[var] * self.num_values[candidates]
        num_parameters = num_strata * (self.num_values[var] - 1) * (self.num_values[candidates] - 1)
        log_likelihoods = np.full(len(candidates), np.nan)
        is_large_enough = SAMPLES_PER_CELL * num_cells <= len(self.data)
        if is_large_enough.any():
            large_enough = np.array(candidates)[is_large_enough].tolist()
            log_likelihoods[is_large_enough] = self.test.g_statistics(var, parents, large_enough)
        return np.array([log_likelihoods, num_parameters])

"""CI tests that are prepared once for a data set, and then answer many questions about it quickly.

The learning algorithms never call a CI test directly. They ask a ``PreparedCiTest``, which has a method for each kind
of question that they have. ``PreparedCiTest`` itself works with any CI test and answers every question with one call of
the test after another. Subclasses give the same answers faster, because they know what the test computes.
"""

from __future__ import annotations

from collections.abc import Collection
from functools import cached_property, partial
from itertools import combinations

import networkx as nx
import numpy as np
import pandas as pd

from rcd import _core
from rcd.linear_algebra import correlation_matrix
from rcd.markov_boundaries import (
    MarkovBoundarySearches,
    local_search_critical_values,
    markov_boundaries_gaussian,
    min_inflation_to_search,
)
from rcd.missing_values import count_samples, reject_missing_values
from rcd.utilities.utils import CiTest, sanitize_data


class PreparedCiTest:
    """Any CI test, together with the data that it is used on.

    To make a CI test faster, write a subclass that overrides ``is_independent``, and the other methods if they can be
    answered faster than with one test after another. Then set the attribute ``prepare`` of the test to a function that
    returns an object of this class. It is called with the data, and with the keyword arguments that the user gave to
    ``functools.partial``.
    """

    always_finds_smallest = True
    """Whether ``find_sep_set`` returns the first of the smallest sets even if this is not asked for."""

    searches_again = False
    """Whether to update Markov boundaries with ``find_markov_boundary`` after a removal, and not with the CI test."""

    def __init__(self, ci_test: CiTest, data: np.ndarray | pd.DataFrame) -> None:
        self.ci_test = ci_test
        self.data = sanitize_data(data)
        self.original_data = self.data  # from the user, if a test like Spearman's gives transformed data to this class
        self.num_samples = len(self.data)

    def is_independent(self, x: int, y: int, cond_set: list[int]) -> bool:
        """Return whether ``x`` and ``y`` are independent given ``cond_set``."""

        return self.ci_test(x, y, cond_set, self.data)

    def any_independent(self, variables: list[int], given: list[int]) -> bool:
        """Return whether any two of ``variables`` are independent given ``given`` and the other ``variables``."""

        return any(
            self.is_independent(y, z, [v for v in variables if v not in (y, z)] + given)
            for y, z in combinations(variables, 2)
        )

    def find_co_parents(self, x: int, mb: list[int], num_left_out: int) -> dict[int, set[int]]:
        """Find the variables in the Markov boundary ``mb`` of ``x`` that are only there because of common children.

        Y is a co-parent if it is independent of ``x`` given the rest of ``mb``, except for some ``num_left_out``
        variables. Returns the co-parents, each with the first set that separates it from ``x``.
        """

        sep_sets = {}
        for left_out in combinations(mb, num_left_out):
            others = [v for v in mb if v not in left_out]
            for y in others:
                cond_set = [v for v in others if v != y]
                if y not in sep_sets and self.is_independent(x, y, cond_set):
                    sep_sets[y] = set(cond_set)
        return sep_sets

    def find_sep_set(
        self, x: int, y: int, candidates: list[int], given: tuple[int, ...] = (), smallest: bool = False
    ) -> set[int] | None:
        """Search for a set that separates ``x`` and ``y``.

        Returns a subset ``S`` of ``candidates`` such that ``x`` and ``y`` are independent given ``S`` and ``given``, or
        ``None`` if there is no such subset. If ``smallest`` is ``True``, it has to be the first of the smallest ones.
        Otherwise a subclass can return any of them, which can be much faster to find. It then has to set
        ``always_finds_smallest`` to ``False``.
        """

        for size in range(len(candidates) + 1):
            for subset in combinations(candidates, size):
                if self.is_independent(x, y, [*subset, *given]):
                    return set(subset)
        return None

    @cached_property
    def corr(self) -> np.ndarray:
        """The correlation matrix of all variables, from which the default Markov boundaries are computed."""

        reject_missing_values(self.data, "If your CI test can, too, pass a find_markov_boundary_matrix_fun.")
        count_samples(self.data)  # raises an error if a column cannot be used
        return correlation_matrix(self.data)

    @cached_property
    def boundary_critical(self) -> tuple[np.ndarray, np.ndarray]:
        """The critical values to add a variable to a Markov boundary and to keep it there."""

        return local_search_critical_values(self.corr, self.num_samples)

    def find_markov_boundaries(self) -> np.ndarray:
        """Return the Markov boundary matrix of all variables.

        This is used if the user does not pass a ``find_markov_boundary_matrix_fun``.
        """

        return markov_boundaries_gaussian(self.corr, self.num_samples)

    def find_markov_boundary(self, var: int, candidates: list[int]) -> list[int]:
        """Return the Markov boundary of ``var`` when only ``candidates`` exist besides it.

        The significance levels are those of ``find_markov_boundaries``, so they depend on the number of all variables.
        Otherwise the tests would get less and less strict as variables are removed. With more samples than variables,
        the search starts from total conditioning. With fewer, a single search misses many variables, so we also look for
        the candidates whose own search finds ``var``.
        """

        num_samples, num_vars = self.num_samples, self.data.shape[1]
        if num_samples > num_vars + 1:
            min_inflation = min_inflation_to_search(num_samples, num_vars)
            return _core.local_markov_boundary(self.corr, *self.boundary_critical, min_inflation, var, candidates)
        variables = [var, *candidates]
        boundaries = self.searches_from_nothing.find(variables, variables)
        return [v for v in candidates if v in boundaries[var] or var in boundaries[v]]

    @cached_property
    def searches_from_nothing(self) -> MarkovBoundarySearches:
        """The searches of ``compute_mb_gaussian_local``."""

        corr, critical = self.corr, self.boundary_critical
        return MarkovBoundarySearches(
            lambda targets, variables: _core.search_markov_boundaries(corr, targets, variables, *critical)
        )

    def find_markov_boundaries_along(self, order: list[int]) -> list[list[int]]:
        """Return the Markov boundary of each variable in ``order`` among itself and the variables after it."""

        return [sorted(self.find_markov_boundary(var, order[t + 1 :])) for t, var in enumerate(order)]

    def improve_removal_order(self, order: list[int], max_iters: int, max_swaps: int) -> list[int] | None:
        """Do the hill climbing of ROL-HC. Returns ``None`` if there is no fast version of it for this test."""

        return None

    def improve_directions(self, dag: nx.DiGraph, fixed: Collection[tuple[int, int]] = ()) -> nx.DiGraph:
        """Reverse edges of a DAG to improve a score that suits this test.

        For each pair ``(a, b)`` in ``fixed``, ``b`` cannot become a cause of ``a``, direct or indirect.

        A subclass that has such a score can use ``rcd.utilities.directions.improve_directions``. Without one, the
        directions stay as they are.
        """

        return dag


def prepare_ci_test(ci_test: CiTest | PreparedCiTest | str, data: np.ndarray | pd.DataFrame) -> PreparedCiTest:
    """Prepare a CI test for ``data``, with the fast version of the test if it has one.

    A text is a name in ``rcd.utilities.ci_tests.CI_TESTS``, or ``"auto"``, which chooses a test that suits the data, see
    ``rcd.utilities.ci_tests.choose_ci_test``.
    """

    if isinstance(ci_test, PreparedCiTest):
        if not pd.DataFrame(ci_test.original_data).equals(pd.DataFrame(sanitize_data(data))):
            raise ValueError("The CI test was prepared for other data. Pass the test itself, and not a prepared one.")
        return ci_test
    if isinstance(ci_test, str):
        from rcd.utilities.ci_tests import CI_TESTS, choose_ci_test  # it needs this module

        if ci_test == "auto":
            ci_test = choose_ci_test(data)
            print(f"Chosen CI test: {ci_test}")
        elif ci_test in CI_TESTS:
            ci_test = CI_TESTS[ci_test]
        else:
            raise ValueError(f"There is no CI test {ci_test!r}. Pass a function or one of {['auto', *CI_TESTS]}.")

    is_partial = isinstance(ci_test, partial) and not ci_test.args
    function, options = (ci_test.func, ci_test.keywords) if is_partial else (ci_test, {})
    prepare = getattr(function, "prepare", None)
    # functools.wraps copies this attribute from the wrapped test, but the new test can do something else
    is_copied = prepare == getattr(getattr(function, "__wrapped__", None), "prepare", None)
    prepared = PreparedCiTest(ci_test, data) if prepare is None or is_copied else prepare(data, **options)
    prepared.original_data = sanitize_data(data)
    return prepared

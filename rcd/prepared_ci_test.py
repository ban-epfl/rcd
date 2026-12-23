"""CI tests that are prepared once for a data set, and then answer many questions about it quickly.

The learning algorithms never call a CI test directly. They ask a ``PreparedCiTest``, which has a method for each kind of
question that they have. ``PreparedCiTest`` itself works with any CI test and answers every question with one call of the
test after another. Subclasses give the same answers faster, because they know what the test computes.
"""

from __future__ import annotations

from functools import partial
from itertools import combinations

import numpy as np

from rcd.utilities.utils import CiTest


class PreparedCiTest:
    """Any CI test, together with the data that it is used on.

    To make a CI test faster, write a subclass that overrides ``is_independent``, and the other methods if they can be
    answered faster than with one test after another. Then set it as the attribute ``prepare`` of the test function. It is
    called with the data and with the keyword arguments that the user gave to ``functools.partial``.
    """

    def __init__(self, ci_test: CiTest, data: np.ndarray) -> None:
        self.ci_test = ci_test
        self.data = data

    def is_independent(self, x: int, y: int, cond_set: list[int]) -> bool:
        """Return whether ``x`` and ``y`` are independent given ``cond_set``."""

        return self.ci_test(x, y, cond_set, self.data)

    def any_independent(self, variables: list[int], given: list[int]) -> bool:
        """Return whether any two of ``variables`` are independent given ``given`` and the other ``variables``."""

        return any(
            self.is_independent(y, z, [v for v in variables if v not in (y, z)] + given)
            for y, z in combinations(variables, 2)
        )

    def independent_of(self, x: int, among: list[int], variables: list[int]) -> list[int]:
        """Return each variable in ``among`` that is independent of ``x`` given the other ``variables``."""

        return [y for y in among if self.is_independent(x, y, [v for v in variables if v != y])]

    def find_sep_set(self, x: int, y: int, candidates: list[int], given: tuple[int, ...] = ()) -> set[int] | None:
        """Search for a set that separates ``x`` and ``y``, trying small sets first.

        Returns the first subset ``S`` of ``candidates`` such that ``x`` and ``y`` are independent given ``S`` and
        ``given``, or ``None`` if there is no such subset.
        """

        for size in range(len(candidates) + 1):
            for subset in combinations(candidates, size):
                if self.is_independent(x, y, [*subset, *given]):
                    return set(subset)
        return None


def prepare_ci_test(ci_test: CiTest, data: np.ndarray) -> PreparedCiTest:
    """Prepare a CI test for ``data``, with the fast version of the test if it has one."""

    is_partial = isinstance(ci_test, partial) and not ci_test.args
    function, options = (ci_test.func, ci_test.keywords) if is_partial else (ci_test, {})
    if hasattr(function, "prepare"):
        return function.prepare(data, **options)
    return PreparedCiTest(ci_test, data)

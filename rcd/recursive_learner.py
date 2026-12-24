"""The recursion shared by RSL-D, RSL-W, MARVEL and L-MARVEL.

All four algorithms follow Algorithm 1 of the paper "Recursive Causal Discovery" (JMLR 2025): find a
removable variable, learn its neighbors, remove it, and repeat on the remaining variables. They mainly differ in
how they test removability, which is what the subclasses implement. RSL-D and RSL-W also have a faster way to find
neighbors.
"""

from __future__ import annotations

from abc import ABC, abstractmethod
from heapq import heapify, heappop, heappush
from itertools import combinations

import networkx as nx
import numpy as np
import pandas as pd

from rcd.background_knowledge import NO_KNOWLEDGE, BackgroundKnowledge
from rcd.prepared_ci_test import prepare_ci_test
from rcd.utilities.orientation import orient_skeleton
from rcd.utilities.utils import CiTest, MarkovBoundaryFinder


class RecursiveLearner(ABC):
    """Base class that removes one variable at a time and builds the skeleton along the way.

    Parameters
    ----------
    ci_test : CiTest or str
        Conditional independence test, called as ``ci_test(x, y, cond_set, data)``, or the name of a test in
        ``rcd.utilities.ci_tests``, such as ``"fisher_z"``. ``"auto"`` chooses one that suits the data, see
        ``choose_ci_test`` there.
    data : np.ndarray or pandas.DataFrame
        Data with one column per variable.
    find_markov_boundary_matrix_fun : MarkovBoundaryFinder, optional
        Function that maps the data to a Markov boundary matrix. By default it depends on ``ci_test``, see the README.
        If it is given, the Markov boundaries are updated with ``ci_test`` after each removal, as in the paper.
    background_knowledge : BackgroundKnowledge, optional
        What is already known about the causal graph. If all variables are in tiers, they are removed tier by tier, the
        last one first.
    """

    def __init__(
        self,
        ci_test: CiTest | str,
        data: np.ndarray | pd.DataFrame,
        find_markov_boundary_matrix_fun: MarkovBoundaryFinder | None = None,
        background_knowledge: BackgroundKnowledge = NO_KNOWLEDGE,
    ) -> None:
        self.background_knowledge = background_knowledge.with_column_indices(data)
        self.prepared_ci_test = prepare_ci_test(ci_test, data)
        self.data = self.prepared_ci_test.data
        self.num_vars = self.data.shape[1]

        if find_markov_boundary_matrix_fun is None:
            markov_boundary_matrix = self.prepared_ci_test.find_markov_boundaries()
        else:
            markov_boundary_matrix = np.asarray(find_markov_boundary_matrix_fun(self.data))
        boundaries = (set(np.flatnonzero(row).tolist()) for row in markov_boundary_matrix)
        self.markov_boundaries = [mb - {var} for var, mb in enumerate(boundaries)]
        if any(x not in self.markov_boundaries[y] for x in range(self.num_vars) for y in self.markov_boundaries[x]):
            raise ValueError("The Markov boundary matrix must be symmetric.")

        # Only if we search again after each removal: the Markov boundaries as far as we know, and the candidates and the
        # result of the latest search for a variable. The algorithms use the ones above, which never gain variables.
        self.searches_again = find_markov_boundary_matrix_fun is None and self.prepared_ci_test.searches_again
        self.latest_boundaries = [mb.copy() for mb in self.markov_boundaries] if self.searches_again else []
        self.searches: dict[int, tuple[set[int], set[int]]] = {}

        self.skeleton = nx.empty_graph(self.num_vars)
        self.is_remaining = np.ones(self.num_vars, dtype=bool)

        # sep_sets[x][y] is a set that separates x from y, which is in the Markov boundary of x but not a neighbor
        self.sep_sets: dict[int, dict[int, set[int]]] = {}
        # when each variable was removed
        self.position: dict[int, int] = {}

        self.earlier_tiers = self.background_knowledge.get_complete_tiers(range(self.num_vars))
        self.start_tier()

    def start_tier(self) -> None:
        """Take the last tier that remains. Only its variables can be removed until none of them is left.

        One of them is always removable: the one that comes last in the causal order has no effects.
        """

        self.tier = self.earlier_tiers.pop()

        # Priority queues of (size of the Markov boundary, variable). A variable is added again when its Markov boundary
        # gets smaller, which makes its older entries invalid. ``to_check`` has the variables whose removability is not
        # known. Once a variable was found not to be removable, it only comes back when its Markov boundary changes
        # (SkipCheck_vec in the paper).
        self.by_size = [(len(self.markov_boundaries[var]), var) for var in self.tier]
        heapify(self.by_size)
        self.to_check = self.by_size.copy()

    def run(self) -> list[int]:
        """Remove all variables one by one, fill in ``self.skeleton``, and return the removal order."""

        for position in range(self.num_vars - 1):
            if not self.tier:
                self.start_tier()
            var = self.find_removable()
            neighbors = self.find_neighbors(var)
            self.skeleton.add_edges_from((var, neighbor) for neighbor in neighbors)
            self.remove(var, self.find_affected_vars(var, neighbors))
            self.position[var] = position

        self.position |= {var: self.num_vars - 1 for var in np.flatnonzero(self.is_remaining).tolist()}
        self.background_knowledge.correct_edges(self.skeleton)
        return list(self.position)

    def learn_cpdag(self, use_score: bool) -> nx.DiGraph:
        """Do the same as ``run``, and return the CPDAG. This is only right if there are no latent variables."""

        self.run()
        improve_directions = self.prepared_ci_test.improve_directions if use_score else None
        return orient_skeleton(
            self.skeleton, self.get_sep_set, self.ci_test, self.background_knowledge, improve_directions
        )

    def get_sep_set(self, x: int, y: int) -> set[int]:
        """Return a set that separates two variables that are not neighbors, after ``run``.

        This needs no CI tests. When a variable is removed, its Markov boundary separates it from all variables that
        are not in there. For those that are in there but are not neighbors, we found a separating set when we learned
        the neighbors.
        """

        first, other = sorted((x, y), key=self.position.get)
        return self.sep_sets[first].get(other, self.markov_boundaries[first])

    def find_removable(self) -> int:
        """Return the first removable variable, trying small Markov boundaries first (Algorithm 2).

        With a perfect CI test, and a graph that satisfies the assumptions of the algorithm, there is always a
        removable variable. On real data the tests make mistakes and sometimes no variable passes. We then remove the
        variable with the smallest Markov boundary and carry on, while RSL-W in the paper stops (Section 5.3.1).
        """

        while (var := self._pop_smallest(self.to_check)) is not None:
            if self.is_removable(var):
                return var
        return self._pop_smallest(self.by_size)

    def _pop_smallest(self, queue: list[tuple[int, int]]) -> int | None:
        """Take the variable with the smallest Markov boundary from ``queue``. Returns ``None`` if it is empty."""

        while queue:
            size, var = heappop(queue)
            if self.is_remaining[var] and size == len(self.markov_boundaries[var]):
                return var
        return None

    def remove(self, var: int, affected_vars: list[int]) -> None:
        """Remove ``var`` and update the Markov boundaries of the remaining variables.

        ``affected_vars`` are the variables that might leave each other's Markov boundary.
        """

        self.is_remaining[var] = False
        self.tier.remove(var)
        changed = self.markov_boundaries[var].copy()
        for v in changed:
            self.markov_boundaries[v].remove(var)
        changed |= self.search_again(var) if self.searches_again else self.test_again(affected_vars)

        for v in changed & self.tier:
            for queue in (self.by_size, self.to_check):
                heappush(queue, (len(self.markov_boundaries[v]), v))

    def test_again(self, affected_vars: list[int]) -> set[int]:
        """Update the Markov boundaries with CI tests (Algorithm 11). Returns the variables whose boundaries changed."""

        changed = set()
        for y, z in combinations(affected_vars, 2):
            if z not in self.markov_boundaries[y]:
                continue

            # given its Markov boundary, a variable is independent of all others, so test with the smaller boundary
            smaller = min(z, y, key=lambda v: len(self.markov_boundaries[v]))
            if self.ci_test(y, z, [v for v in self.get_markov_boundary(smaller) if v not in (y, z)]):
                self.markov_boundaries[y].remove(z)
                self.markov_boundaries[z].remove(y)
                changed |= {y, z}
        return changed

    def search_again(self, removed_var: int) -> set[int]:
        """Update the Markov boundaries by searching for them again. Returns the variables whose boundaries changed.

        Only variables in the Markov boundary of ``removed_var`` are affected: whether two variables are dependent given
        all others changes only if both are in there. We search again for these variables, and this can also correct
        earlier mistakes about them and variables that are not in there. Two variables stay in each other's Markov
        boundary if at least one of their searches finds the other, as in the first step.

        If ``removed_var`` was not really removable, some variables can now depend on each other that did not before.
        The searches have to know them, to see which others became independent. But they are not neighbors, so they do
        not enter the Markov boundaries that the algorithms use.
        """

        near = self.latest_boundaries[removed_var]
        for v in near:
            self.latest_boundaries[v].remove(removed_var)
        if len(near) < 2:
            return set()

        found = {}

        def finds(v: int, other: int) -> bool:
            if v not in found:
                candidates = self.latest_boundaries[v] | (near - {v} if v in near else set())
                if v not in self.searches or self.searches[v][0] != candidates:
                    result = self.prepared_ci_test.find_markov_boundary(v, sorted(candidates))
                    self.searches[v] = candidates, set(result)
                found[v] = self.searches[v][1]
            return other in found[v]

        def depend(y: int, z: int) -> bool:
            # a search takes longer for a variable with a larger Markov boundary, and is often not needed
            first, second = sorted((y, z), key=lambda v: (v not in found, len(self.latest_boundaries[v])))
            return finds(first, second) or finds(second, first)

        pairs = [(y, z) for y in near for z in self.latest_boundaries[y] | near if y < z or z not in near]
        are_dependent = [depend(y, z) for y, z in pairs]

        changed = set()
        for (y, z), is_dependent in zip(pairs, are_dependent):
            if is_dependent:
                self.latest_boundaries[y].add(z)
                self.latest_boundaries[z].add(y)
                continue
            self.latest_boundaries[y].discard(z)
            self.latest_boundaries[z].discard(y)
            if z in self.markov_boundaries[y]:
                self.markov_boundaries[y].remove(z)
                self.markov_boundaries[z].remove(y)
                changed |= {y, z}
        return changed

    @abstractmethod
    def is_removable(self, var: int) -> bool:
        """Return whether ``var`` is removable from the remaining variables."""

    def find_neighbors(self, var: int) -> list[int]:
        """Return the remaining neighbors of ``var``, which are learned with Lemma 27 the first time.

        Y is a neighbor if no subset of the rest of the Markov boundary separates it from ``var``. The lemma leaves
        out the full set, because Y would otherwise not be in the Markov boundary. We test it as well: with perfect
        CI tests that changes nothing, and on real data it removes some false edges.

        This works for any graph, also with latent variables. RSL-D and RSL-W use faster methods, which have to fill
        in ``self.sep_sets[var]`` too.
        """

        if var not in self.sep_sets:
            self.sep_sets[var] = {}
            mb = self.get_markov_boundary(var)
            for y in mb:
                if self.skeleton.has_edge(var, y):
                    continue
                sep_set = self.find_sep_set(var, y, [v for v in mb if v != y])
                if sep_set is None:
                    self.skeleton.add_edge(var, y)
                else:
                    self.sep_sets[var][y] = sep_set

        return sorted(v for v in self.skeleton.neighbors(var) if self.is_remaining[v])

    def find_affected_vars(self, var: int, neighbors: list[int]) -> list[int]:
        """Return the variables that might leave each other's Markov boundary once ``var`` is removed.

        In a DAG these are pairs of parents of ``var``, so it is enough to look at its neighbors.
        """

        return neighbors

    def ci_test(self, x: int, y: int, cond_set: list[int]) -> bool:
        """Return whether ``x`` and ``y`` are independent given ``cond_set``."""

        return self.prepared_ci_test.is_independent(x, y, cond_set)

    def get_markov_boundary(self, var: int) -> list[int]:
        """Return the Markov boundary of ``var`` among the remaining variables, or the last one if it was removed."""

        return sorted(self.markov_boundaries[var])

    def find_sep_set(
        self, x: int, y: int, candidates: list[int], given: tuple[int, ...] = (), smallest: bool = False
    ) -> set[int] | None:
        """Return a set of ``candidates`` that separates ``x`` and ``y`` together with ``given``.

        Returns ``None`` if there is no such set. See ``PreparedCiTest.find_sep_set``.
        """

        return self.prepared_ci_test.find_sep_set(x, y, candidates, given, smallest)

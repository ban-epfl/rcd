"""Better edge directions with a score.

``orient_skeleton`` finds the edge directions from a few CI tests for each edge, so one wrong answer can cause several
wrong directions. A score such as the BIC instead measures how well the whole graph fits the data. Here we reverse edges
as long as that improves the score. The edges themselves stay the same.
"""

from __future__ import annotations

from collections import OrderedDict
from collections.abc import Callable, Collection

import networkx as nx
import numpy as np

ParentGains = Callable[[int, list[int], list[int]], np.ndarray]
"""``parent_gains(var, parents, candidates)`` returns how much the score of ``var`` with the given parents improves by
each of ``candidates`` as an additional parent, or NaN if the data are not enough to tell. Edges with an unknown gain
are not reversed."""


def improve_directions(
    dag: nx.DiGraph, parent_gains: ParentGains, min_gain: float, fixed: Collection[tuple[int, int]] = ()
) -> nx.DiGraph:
    """Reverse edges of a DAG to improve its score.

    We take one variable at a time, and search for the best way to divide its neighbors into parents and children. All
    its edges can change at once. This finds better directions than reversing one edge at a time, which gets stuck when
    several edges have to be reversed together. We stop when no variable has a better division.

    Parameters
    ----------
    dag : nx.DiGraph
        The graph to start from.
    parent_gains : ParentGains
        The score.
    min_gain : float
        Edges are only reversed if that improves the score by more than this.
    fixed : Collection[tuple[int, int]], optional
        Edges ``(a, b)`` of ``dag`` that cannot be reversed.

    Returns
    -------
    nx.DiGraph
        A DAG with the same edges, some of them reversed.
    """

    search = _DirectionSearch(dag, parent_gains, min_gain, fixed)
    search.run()
    return search.dag


class _DirectionSearch:
    """The search of ``improve_directions``."""

    def __init__(
        self, dag: nx.DiGraph, parent_gains: ParentGains, min_gain: float, fixed: Collection[tuple[int, int]]
    ) -> None:
        self.dag = dag.copy()
        self.parent_gains = parent_gains
        self.min_gain = min_gain
        self.fixed = set(fixed)
        self.order = list(nx.topological_sort(dag))  # parents always come before their children
        self.position = {var: i for i, var in enumerate(self.order)}

    def run(self) -> None:
        """Go through the variables until none of them has better parents."""

        queue = OrderedDict.fromkeys(self.order)
        while queue:
            var, _ = queue.popitem(last=False)
            neighbors = sorted(nx.all_neighbors(self.dag, var), key=self.position.get)
            descendants = self.find_descendants(var, neighbors)
            parents = self.find_better_parents(var, neighbors, descendants)
            if parents is not None:
                for changed in {var} | (parents ^ set(self.dag.pred[var])):
                    queue.update(dict.fromkeys([changed, *nx.all_neighbors(self.dag, changed)]))
                self.set_parents(var, neighbors, parents, descendants)

    def find_descendants(self, var: int, neighbors: list[int]) -> dict[int, set[int]]:
        """Return what must come after each neighbor of ``var``, no matter which of them are parents of ``var``.

        These are the descendants because of paths without ``var``. We leave out those that come after ``var`` and all
        its neighbors in the current order.
        """

        last = max(self.position[v] for v in [var, *neighbors])
        descendants = {}
        for neighbor in neighbors:
            found, to_do = {var}, [neighbor]
            while to_do:
                for child in self.dag.successors(to_do.pop()):
                    if child not in found and self.position[child] <= last:
                        found.add(child)
                        to_do.append(child)
            descendants[neighbor] = found - {var}
        return descendants

    def find_better_parents(self, var: int, neighbors: list[int], descendants: dict[int, set[int]]) -> set[int] | None:
        """Return the best parents of ``var`` among its neighbors, or ``None`` if the current ones are good enough.

        We start with all neighbors as children, and turn one after another into a parent. In each step, we take the
        neighbor that improves the score most, among those that are not a descendant of a remaining child, which would
        cause a cycle. The best parents are those after the best step.
        """

        def gain(v: int, parents: list[int], parent: int) -> float:
            return self.parent_gains(v, parents, [parent])[0]

        # what the score loses if a neighbor is no longer a child
        losses = {u: gain(u, [p for p in self.dag.pred[u] if p != var], var) for u in neighbors}
        current = list(self.dag.pred[var])
        current_score = sum(gain(var, current[:i], u) - losses[u] for i, u in enumerate(current))

        must_be_parents = {u for u in current if (u, var) in self.fixed}
        num_before = {u: sum(u in descendants[v] for v in neighbors) for u in neighbors}
        parents, score = [], 0.0
        best_parents, best_score = None, current_score + self.min_gain
        while True:
            if score > best_score and must_be_parents.issubset(parents):
                best_parents, best_score = set(parents), score
            candidates = [u for u, number in num_before.items() if number == 0 and (var, u) not in self.fixed]
            gains = self.parent_gains(var, parents, candidates) - [losses[u] for u in candidates]
            if np.isnan(gains).all():  # also if there are no candidates
                return best_parents
            best = np.nanargmax(gains)
            score += gains[best]
            parents.append(candidates[best])
            del num_before[candidates[best]]
            for u in num_before.keys() & descendants[candidates[best]]:
                num_before[u] -= 1

    def set_parents(self, var: int, neighbors: list[int], parents: set[int], descendants: dict[int, set[int]]) -> None:
        """Make ``parents`` the parents of ``var``, and the other neighbors its children."""

        children = set(neighbors) - parents
        self.dag.remove_edges_from([(var, u) for u in parents] + [(u, var) for u in children])
        self.dag.add_edges_from([(u, var) for u in parents] + [(var, u) for u in children])

        # in the part of the order that has var and its neighbors, move everything that comes after var to the end
        after = children.union(*(descendants[u] for u in children))
        start = min(self.position[v] for v in [var, *neighbors])
        end = max(self.position[v] for v in [var, *neighbors]) + 1
        others = [v for v in self.order[start:end] if v != var]
        self.order[start:end] = [v for v in others if v not in after] + [var] + [v for v in others if v in after]
        self.position.update((v, i) for i, v in enumerate(self.order[start:end], start))

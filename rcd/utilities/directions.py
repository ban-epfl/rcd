"""Better edge directions with a score.

``orient_skeleton`` finds the edge directions from a few CI tests for each edge, so one wrong answer can cause several
wrong directions. A score instead measures how well the whole graph fits the data. Here we reverse edges if that improves
the score by more than noise can explain. The edges themselves stay the same.
"""

from __future__ import annotations

from collections import OrderedDict
from collections.abc import Callable, Collection

import networkx as nx
import numpy as np

# The score is twice the log-likelihood, minus this for each parameter. A parameter without any effect increases twice
# the log-likelihood by 1 on average, and by up to about 1.1 if there are few samples for it.
PENALTY = 1.1

ParentGains = Callable[[int, list[int], list[int]], np.ndarray]
"""``parent_gains(var, parents, candidates)`` returns what each of ``candidates`` adds as another parent of ``var``, which
already has the given parents. The first row of the result is the increase of twice the log-likelihood, or NaN if there
are not enough data to tell. The second row is the number of additional parameters."""


def improve_directions(
    dag: nx.DiGraph, parent_gains: ParentGains, num_samples: int, fixed: Collection[tuple[int, int]] = ()
) -> nx.DiGraph:
    """Reverse edges of a DAG to improve its score.

    We take one variable at a time, and search for the best way to divide its neighbors into parents and children. All
    its edges can change at once. This finds better directions than reversing one edge at a time, which gets stuck when
    several edges have to be reversed together. After a change, we look at the variables around it again.

    Parameters
    ----------
    dag : nx.DiGraph
        The graph to start from.
    parent_gains : ParentGains
        How well graphs fit the data.
    num_samples : int
        Number of samples in the data.
    fixed : Collection[tuple[int, int]], optional
        Edges ``(a, b)`` of ``dag`` that cannot be reversed.

    Returns
    -------
    nx.DiGraph
        A DAG with the same edges, some of them reversed.
    """

    search = _DirectionSearch(dag, parent_gains, num_samples, fixed)
    search.run()
    return search.dag


class _DirectionSearch:
    """The search of ``improve_directions``."""

    def __init__(
        self, dag: nx.DiGraph, parent_gains: ParentGains, num_samples: int, fixed: Collection[tuple[int, int]]
    ) -> None:
        self.dag = dag.copy()
        self.parent_gains = parent_gains
        self.num_samples = num_samples
        self.fixed = set(fixed)

    def run(self) -> None:
        """Go through the variables until none of them has better parents."""

        queue = OrderedDict.fromkeys(self.dag)
        while queue:
            var, _ = queue.popitem(last=False)
            parents = self.find_better_parents(var)
            if parents is not None:
                new_parents = parents - set(self.dag.pred[var])
                new_children = set(self.dag.pred[var]) - parents
                self.dag.remove_edges_from([(var, u) for u in new_parents] + [(u, var) for u in new_children])
                self.dag.add_edges_from([(u, var) for u in new_parents] + [(var, u) for u in new_children])
                for changed in [var, *new_parents, *new_children]:
                    queue.update(dict.fromkeys([changed, *nx.all_neighbors(self.dag, changed)]))

    def find_better_parents(self, var: int) -> set[int] | None:
        """Return the best parents of ``var`` among its neighbors, or ``None`` if the current ones are good enough.

        We start with all neighbors as children, and turn one after another into a parent. In each step, we take the
        neighbor that improves the score most, among those that are not a descendant of a remaining child, which would
        cause a cycle. The best parents are those after the best step.
        """

        def gain(v: int, parents: list[int], parent: int) -> np.ndarray:
            return self.parent_gains(v, parents, [parent])[:, 0]

        neighbors = list(nx.all_neighbors(self.dag, var))
        descendants = {u: self.find_descendants(u, var) for u in neighbors}
        num_before = {u: sum(u in descendants[v] for v in neighbors) for u in neighbors}
        current = list(self.dag.pred[var])
        must_be_parents = {u for u in current if (u, var) in self.fixed}

        # what is lost if a neighbor is no longer a child
        losses = {u: gain(u, [p for p in self.dag.pred[u] if p != var], var) for u in neighbors}
        # what is gained by all changes so far, compared with the current parents
        total = -sum((gain(var, current[:i], u) - losses[u] for i, u in enumerate(current)), np.zeros(2))
        parents: list[int] = []
        best_parents, best_improvement = None, 0.0
        while True:
            improvement = self.find_improvement(total, len(neighbors))
            if improvement > best_improvement and must_be_parents.issubset(parents):
                best_parents, best_improvement = set(parents), improvement
            candidates = [u for u, number in num_before.items() if number == 0 and (var, u) not in self.fixed]
            gains = self.parent_gains(var, parents, candidates) - np.array([losses[u] for u in candidates]).T
            scores = gains[0] - PENALTY * gains[1]
            if np.isnan(scores).all():  # also if there are no candidates
                return best_parents
            best = np.nanargmax(scores)
            total += gains[:, best]
            parents.append(candidates[best])
            del num_before[candidates[best]]
            for u in num_before.keys() & descendants[candidates[best]]:
                num_before[u] -= 1

    def find_descendants(self, start: int, without: int) -> set[int]:
        """Return the descendants of ``start`` because of paths that do not contain the variable ``without``."""

        found, to_do = {without}, [start]
        while to_do:
            for child in self.dag.successors(to_do.pop()):
                if child not in found:
                    found.add(child)
                    to_do.append(child)
        return found - {without}

    def find_improvement(self, gain: np.ndarray, num_neighbors: int) -> float:
        """Return how much the score improves, beyond what noise can explain.

        Noise can make a graph with a wrong direction fit better than the true one, and more so if the graph has more
        parameters. The search also takes the best of all pairs of neighbors that can be common causes. So we subtract a
        bound on the noise (Laurent and Massart, 2000, Lemma 1). A pair that is no common cause exceeds it with a
        probability of about ``exp(-t)`` at most, which is ``1 / sqrt(num_samples)`` for all pairs together.
        """

        log_likelihood, num_parameters = gain
        num_pairs = max(num_neighbors * (num_neighbors - 1) / 2, 1)
        t = np.log(np.sqrt(self.num_samples) * num_pairs)
        return log_likelihood - PENALTY * num_parameters - 2 * t - 2 * np.sqrt(abs(num_parameters) * t)

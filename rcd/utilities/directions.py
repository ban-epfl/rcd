"""Better edge directions with a score.

``orient_skeleton`` finds the edge directions from a few CI tests for each edge, so one wrong answer can cause several
wrong directions. A score instead measures how well the whole graph fits the data. Here we reverse edges if that
improves the score by more than noise can explain. The edges themselves stay the same.
"""

from __future__ import annotations

import math
from collections import OrderedDict
from collections.abc import Callable, Collection

import networkx as nx
import numpy as np

# The score is twice the log-likelihood, minus the number of parameters. A parameter without any effect increases twice
# the log-likelihood by 1 on average, and by up to about this much more if there are few samples for it.
MAX_BIAS = 0.1

ParentGains = Callable[[int, list[int], list[int]], np.ndarray]
"""``parent_gains(var, parents, candidates)`` returns what each of ``candidates`` adds as another parent of ``var``,
which already has the given parents. The first row of the result is the increase of twice the log-likelihood, or NaN if
there are not enough data to tell. The second row is the number of additional parameters. For several parents, the sum
of each row must not depend on the order in which they are added, or else the search may never end."""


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
        Pairs ``(a, b)`` such that ``b`` cannot be a cause of ``a``, direct or indirect. This means that together with
        the edges of the DAG, these pairs never form a cycle. This must already be the case at the start. The pairs can
        also have nodes that are not in the DAG.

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
        self.fixed = nx.DiGraph(fixed)
        self.fixed.add_nodes_from(dag)

    def run(self) -> None:
        """Go through the variables, and after each change again through those around it."""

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

        We start with all neighbors as children, except for parents that have to stay. Then we turn one after another
        into a parent. In each step, we take the neighbor that improves the score most, among those that are not a
        descendant of a remaining child, which would cause a cycle. The best parents are those after the best step. A
        single new parent often makes no difference or looks worse than before, so we look for the best two at first.
        """

        def gain(v: int, parents: list[int], parent: int) -> np.ndarray:
            return self.parent_gains(v, parents, [parent])[:, 0]

        def find_candidates(parents: list[int]) -> list[int]:
            children = set(neighbors) - set(parents)
            return list(children - later.union(*(descendants[u] for u in children)))

        def find_gains(parents: list[int], candidates: list[int]) -> np.ndarray:
            return self.parent_gains(var, parents, candidates) - np.array([losses[u] for u in candidates]).T

        def find_best_score(parents: list[int]) -> float:
            log_likelihoods, num_parameters = find_gains(parents, find_candidates(parents))
            return np.fmax.reduce(log_likelihoods - num_parameters, initial=0)

        neighbors = list(nx.all_neighbors(self.dag, var))
        current = list(self.dag.pred[var])
        descendants = {u: self.find_descendants(u, var) for u in neighbors}
        # a parent cannot be a descendant of these
        later = set(self.fixed.succ[var]).union(*(self.find_descendants(v, var) for v in self.fixed.succ[var]))
        # what is lost if a neighbor is no longer a child
        losses = {u: gain(u, [p for p in self.dag.pred[u] if p != var], var) for u in neighbors}

        # these have to stay parents, or we do not know what is lost, and then their ancestors have to stay parents too
        earlier = self.fixed.pred[var].keys()
        staying = {u for u in current if u in earlier or descendants[u] & earlier or np.isnan(losses[u][0])}
        parents = [u for u in current if u in staying or descendants[u] & staying]
        num_staying = len(parents)
        # what is gained by all changes so far, compared with the current parents
        others = [u for u in current if u not in parents]
        total = -sum((gain(var, parents + others[:i], u) - losses[u] for i, u in enumerate(others)), np.zeros(2))
        if np.isnan(total[0]):
            return None
        best_parents, best_improvement = None, 0.0
        while True:
            improvement = self.find_improvement(total, var, set(parents) ^ set(current))
            if improvement > best_improvement:
                best_parents, best_improvement = set(parents), improvement
            candidates = find_candidates(parents)
            if not candidates:
                return best_parents
            gains = find_gains(parents, candidates)
            scores = gains[0] - gains[1]
            if len(parents) == num_staying and len(candidates) > 1:
                scores += [find_best_score([*parents, u]) for u in candidates]
            if np.isnan(scores).all():
                return best_parents
            best = np.nanargmax(scores)
            total += gains[:, best]
            parents.append(candidates[best])

    def find_descendants(self, start: int, var: int) -> set[int]:
        """Return the neighbors of ``var`` that are descendants of its neighbor ``start`` by paths without ``var``.

        The pairs in ``fixed`` count as edges here.
        """

        others = set(self.dag.succ[var]) - {start}
        # a parent cannot be a descendant of a child, so there is often nothing to look for
        if start not in self.dag.succ[var] and start not in self.fixed.succ[var]:
            others.update(self.dag.pred[var], self.fixed.pred[var])
            others.discard(start)
        found, to_do = {var}, [start] if others else []
        while to_do:
            current = to_do.pop()
            for child in [*self.dag.succ.get(current, ()), *self.fixed.succ[current]]:
                if child not in found:
                    found.add(child)
                    to_do.append(child)
        return found & others

    def find_improvement(self, gain: np.ndarray, var: int, changed: set[int]) -> float:
        """Return how much the score improves, beyond what noise can explain, if ``changed`` neighbors of ``var`` do.

        Noise can make a graph with a wrong direction fit better than the true one, and more so if the graph has more
        parameters. The search also takes the best of all ways to change so many edges at one variable. That can be
        ``var`` or a changed neighbor, so we count the ways for the one with the most edges. We subtract a bound on the
        noise (Laurent and Massart, 2000, Lemma 1). A wrong change exceeds it with a probability of about ``exp(-t)`` at
        most, which is ``1 / sqrt(num_samples)`` for all of them together.

        There is an exception: reversing an edge between two variables that both have other parents can remove about as
        many parameters as it adds, and then the bound is too small. This matters for discrete data if the edge is not
        in the true graph. A bound for the sum of both numbers gave worse directions on average, so we do not use it.
        """

        log_likelihood, num_parameters = gain
        num_neighbors = max(self.dag.degree(u) for u in [var, *changed])
        t = math.log(self.num_samples) / 2 + math.log(math.comb(num_neighbors, len(changed)))
        noise = 2 * t + 2 * math.sqrt(abs(num_parameters) * t) + MAX_BIAS * max(num_parameters, 0)
        return log_likelihood - num_parameters - noise

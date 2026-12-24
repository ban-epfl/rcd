"""Random causal graphs with perfect CI tests, and the correct answers to compare the algorithms with."""

from __future__ import annotations

from collections.abc import Iterable, Iterator
from functools import cache
from itertools import combinations

import networkx as nx
import numpy as np
import pandas as pd

from rcd.background_knowledge import BackgroundKnowledge
from rcd.gaussian import PreparedPartialCorrelationTest
from rcd.linear_algebra import correlation_matrix
from rcd.utilities.ci_tests import get_perfect_ci_test
from rcd.utilities.data_graph_generation import gen_er_dag_adj_mat
from rcd.utilities.utils import compute_mb


class GroundTruth:
    """A causal graph in which the first ``num_observed`` variables are observed and the others are latent."""

    def __init__(self, adj_mat: np.ndarray, num_observed: int | None = None) -> None:
        self.adj_mat = adj_mat
        self.dag = nx.from_numpy_array(adj_mat, create_using=nx.DiGraph)
        self.num_observed = num_observed or len(adj_mat)
        self.is_independent = cache(get_perfect_ci_test(adj_mat))

        # The perfect CI test does not look at the data. Our "data" is one row that contains the column indices, so
        # that find_mb still knows the variables when it is called with only some of the columns.
        self.data = np.arange(self.num_observed)[None, :]
        self.skeleton = self.skeleton_over(range(self.num_observed))

    def ci_test(self, x: int, y: int, cond_set: Iterable[int], data: np.ndarray | None = None) -> bool:
        """Perfect CI test that remembers its answers, since the algorithms ask many questions more than once."""

        return self.is_independent(min(x, y), max(x, y), frozenset(cond_set))

    def prepare_fast_ci_test(self) -> PreparedPartialCorrelationTest:
        """Return the fast version of a perfect CI test, to check the compiled code.

        It uses data in which the correlations are exactly the true ones, for a random linear model.
        """

        shape = self.adj_mat.shape
        weights = self.adj_mat * np.random.uniform(0.5, 1, shape) * np.random.choice([-1, 1], shape)
        noise = np.random.normal(size=(2 * len(weights) + 1, len(weights) + 1))
        noise[:, 0] = 1
        noise = np.linalg.qr(noise).Q[:, 1:]  # now all correlations and means are zero
        data = noise @ np.linalg.inv(np.eye(len(weights)) - weights)

        # the tests for the Markov boundaries find any dependence if there are this many samples
        many_samples = np.broadcast_to(self.data, (10**12, self.num_observed))
        prepared = PreparedPartialCorrelationTest(self.ci_test, many_samples, critical=np.full(self.num_observed, 1e-6))
        prepared.corr = correlation_matrix(data[:, : self.num_observed])
        return prepared

    def find_mb(self, data: np.ndarray) -> np.ndarray:
        """Compute the true Markov boundaries among the columns of ``data``."""

        columns = data[0].tolist()
        return compute_mb(data, lambda x, y, z, _: self.ci_test(columns[x], columns[y], [columns[v] for v in z]))

    def skeleton_over(self, variables) -> nx.Graph:
        """Return the skeleton of the MAG over ``variables``, in which all other variables are latent.

        Two variables are neighbors if no set separates them. If there is such a set, then their ancestors among
        ``variables`` are one too.
        """

        skeleton = nx.Graph()
        skeleton.add_nodes_from(variables)
        for x, y in combinations(variables, 2):
            ancestors = (nx.ancestors(self.dag, x) | nx.ancestors(self.dag, y)) - {x, y}
            if not self.ci_test(x, y, ancestors & set(variables)):
                skeleton.add_edge(x, y)
        return skeleton

    def is_removal_order(self, order: list[int]) -> bool:
        """Return whether every variable is removable when it is its turn.

        A variable is removable if removing it does not create new edges between the others (Proposition 17).
        """

        return sorted(order) == list(range(self.num_observed)) and all(
            nx.utils.graphs_equal(self.skeleton_over(sorted(order[t:])), self.skeleton.subgraph(order[t:]))
            for t in range(len(order))
        )

    def has_diamond(self) -> bool:
        """Return whether two non-adjacent parents of a variable have a third parent adjacent to both (Figure 5)."""

        return any(
            not self.skeleton.has_edge(b, c) and self.skeleton.has_edge(a, b) and self.skeleton.has_edge(a, c)
            for d in self.dag
            for a in self.dag.predecessors(d)
            for b, c in combinations(self.dag.predecessors(d), 2)
        )


def find_cpdag(dag: nx.DiGraph, background_knowledge: BackgroundKnowledge | None = None) -> nx.DiGraph:
    """Return the CPDAG of ``dag``, by going through all equivalent DAGs, or through those that agree with the knowledge.

    Two DAGs are equivalent if and only if reversing covered edges, one at a time, turns one into the other
    (Chickering, 1995). An edge a -> b is covered if b has the same parents as a, plus a itself. Unlike the code we
    test, this does not use v-structures, separating sets or Meek rules.
    """

    equivalent_dags = {frozenset(dag.edges)}
    to_visit = list(equivalent_dags)
    while to_visit:
        edges = to_visit.pop()
        parents = {v: {a for a, b in edges if b == v} for v in dag}
        for a, b in edges:
            reversed_dag = edges - {(a, b)} | {(b, a)}
            if parents[b] == parents[a] | {a} and reversed_dag not in equivalent_dags:
                equivalent_dags.add(reversed_dag)
                to_visit.append(reversed_dag)

    if background_knowledge is not None:
        equivalent_dags = [edges for edges in equivalent_dags if agrees(nx.DiGraph(edges), background_knowledge)]

    cpdag = nx.empty_graph(dag.nodes, create_using=nx.DiGraph)
    cpdag.add_edges_from(edge for edges in equivalent_dags for edge in edges)
    return cpdag


def agrees(causes: nx.DiGraph, background_knowledge: BackgroundKnowledge) -> bool:
    """Return whether a graph of ``->`` edges has the required edges, no forbidden ones, and no effect before a cause."""

    tier_of = background_knowledge.tier_of
    return (
        causes.edges >= background_knowledge.required
        and causes.edges.isdisjoint(background_knowledge.forbidden)
        and all(
            tier_of[cause] <= tier_of[var]
            for var in tier_of.keys() & causes.nodes
            for cause in tier_of.keys() & nx.ancestors(causes, var)
        )
    )


def random_knowledge(
    causes: nx.DiGraph, rng: np.random.Generator, tiered: float = 1, known_edges: float = 0
) -> BackgroundKnowledge:
    """Return random knowledge that agrees with a graph of ``->`` edges.

    ``tiered`` is the share of variables that are in one of three tiers, and ``known_edges`` the share of the required and
    of the forbidden edges that are known.
    """

    order = list(nx.topological_sort(causes))
    first, second = sorted(rng.integers(len(order) + 1, size=2))
    tiers = [order[:first], order[first:second], order[second:]]
    return BackgroundKnowledge(
        tiers=[[var for var in tier if rng.random() < tiered] for tier in tiers],
        required=[edge for edge in causes.edges if rng.random() < known_edges],
        forbidden=[edge for edge in nx.complement(causes).edges if rng.random() < known_edges],
    )


def gen_mixed_data() -> pd.DataFrame:
    """Generate numbers and text for the graph x -> z <- y and z -> w. The effect of x is curved."""

    rng = np.random.default_rng(0)
    x, y, noise, other_noise = rng.normal(size=(4, 1000))
    z = np.where(x**2 + y + 0.5 * noise > 1, "yes", "no")
    return pd.DataFrame({"x": x, "y": y, "z": z, "w": (z == "yes") + 0.5 * other_noise})


def random_graphs(num_graphs: int, num_vars: int, edge_prob: float, num_latent: int = 0) -> Iterator[GroundTruth]:
    """Generate random causal graphs, always the same ones."""

    np.random.seed(2308)
    for _ in range(num_graphs):
        yield GroundTruth(gen_er_dag_adj_mat(num_vars + num_latent, edge_prob), num_observed=num_vars)

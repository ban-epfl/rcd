"""What you already know about the causal graph: the order in time, and edges that must or cannot exist."""

from __future__ import annotations

import math
from collections.abc import Hashable, Iterable

import networkx as nx
import numpy as np
import pandas as pd

from rcd.utilities.utils import sanitize_data


class BackgroundKnowledge:
    """Knowledge about the causal graph that does not come from the data.

    The algorithms take this as ``background_knowledge``. They assume that it is correct: if the data contradict it, the
    learned graph follows the knowledge. Wrong knowledge can therefore also cause mistakes in other parts of the graph.

    Variables are given by their column name if the data are a DataFrame, and by their column index otherwise.

    L-MARVEL only takes ``time_order``. With latent variables, an edge can also stand for an indirect effect, so it is
    not clear what a required or forbidden edge would mean.

    Parameters
    ----------
    time_order : iterable of iterables, optional
        Groups of variables, the earliest one first. They are also known as tiers. A variable cannot be a cause, direct
        or indirect, of a variable in an earlier group. Variables of the same group can cause each other. There is no
        restriction for variables that are in no group. If all variables are in a group, the algorithms also use the
        order to find the edges, except ROL-HC.
    required : iterable of pairs, optional
        Each pair ``(a, b)`` is an edge ``a -> b`` that exists.
    forbidden : iterable of pairs, optional
        Each pair ``(a, b)`` is an edge ``a -> b`` that does not exist. The edge ``b -> a`` can still exist, unless you
        forbid it too.
    """

    def __init__(
        self,
        time_order: Iterable[Iterable[Hashable]] = (),
        required: Iterable[tuple[Hashable, Hashable]] = (),
        forbidden: Iterable[tuple[Hashable, Hashable]] = (),
    ) -> None:
        time_order = list(time_order)
        for tier in time_order:
            if isinstance(tier, str):  # list(tier) would be its letters
                raise TypeError(f"time_order must contain lists of variables, for example [{tier!r}] and not {tier!r}.")
        self.tiers = [list(tier) for tier in time_order]
        self.required = set(required)
        self.forbidden = set(forbidden)

        self.tier_of = {var: number for number, tier in enumerate(self.tiers) for var in tier}
        if len(self.tier_of) < sum(map(len, self.tiers)):
            raise ValueError("A variable can only be in one group of time_order.")
        if self.required & self.forbidden:
            raise ValueError(f"These edges are both required and forbidden: {self.required & self.forbidden}")

        # required edges and the order of the tiers must not form a cycle
        self.order = order = nx.DiGraph(self.required)
        for number, tier in enumerate(self.tiers):
            order.add_edges_from((("end of tier", number - 1), var) for var in tier)
            order.add_edges_from((var, ("end of tier", number)) for var in tier)
            order.add_edge(("end of tier", number - 1), ("end of tier", number))
        if not nx.is_directed_acyclic_graph(order):
            raise ValueError("The required edges form a cycle, or go back in time.")

    def forbids(self, a: Hashable, b: Hashable) -> bool:
        """Return whether ``a -> b`` is impossible."""

        is_later = self.tier_of.get(a, -math.inf) > self.tier_of.get(b, math.inf)
        return is_later or (a, b) in self.forbidden or (b, a) in self.required

    def get_order(self, graph: nx.Graph) -> nx.DiGraph:
        """Return a graph with an edge or a path from ``a`` to ``b`` if ``b`` cannot be a cause of ``a``.

        This includes the edges of ``graph`` that have only one possible direction. If all variables are in tiers, these
        already prevent all paths back in time, so we leave out the order of the tiers to save time.
        """

        order = nx.DiGraph(self.required) if graph.nodes <= self.tier_of.keys() else self.order.copy()
        edges = [*graph.edges, *((b, a) for a, b in graph.edges)]
        order.add_edges_from((a, b) for a, b in edges if self.forbids(b, a))
        return order

    def check_only_tiers(self) -> None:
        """Raise a ``ValueError`` if there are required or forbidden edges."""

        if self.required or self.forbidden:
            raise ValueError("With latent variables, only time_order can be used, and no required or forbidden edges.")

    def correct_edges(self, skeleton: nx.Graph) -> None:
        """Add the required edges to ``skeleton``, and remove edges for which no direction agrees with the knowledge."""

        skeleton.add_edges_from(self.required)
        skeleton.remove_edges_from([(a, b) for a, b in skeleton.edges if self.forbids(a, b) and self.forbids(b, a)])

        # If the edges with only one possible direction form a cycle, the data must be wrong about one that they added.
        order = self.get_order(skeleton)
        while not nx.is_directed_acyclic_graph(order):
            wrong_edge = next((a, b) for a, b in nx.find_cycle(order) if not self.order.has_edge(a, b))
            order.remove_edge(*wrong_edge)
            skeleton.remove_edge(*wrong_edge)

    def get_complete_tiers(self, variables: Iterable[Hashable]) -> list[set[Hashable]]:
        """Return the tiers without the empty ones, or a single one if some of ``variables`` are in no tier."""

        variables = set(variables)
        if variables <= self.tier_of.keys():
            return [set(tier) for tier in self.tiers if tier]
        return [variables]

    def with_column_indices(self, data: np.ndarray | pd.DataFrame) -> BackgroundKnowledge:
        """Return the same knowledge with column indices instead of the column names of ``data``."""

        columns = data.columns if isinstance(data, pd.DataFrame) else range(sanitize_data(data).shape[1])
        index_of = {name: index for index, name in enumerate(columns)}
        edges = self.required | self.forbidden
        unknown = (self.tier_of.keys() | {var for edge in edges for var in edge}) - index_of.keys()
        if unknown:
            raise ValueError(f"The background knowledge has variables that are not in the data: {unknown}")

        return BackgroundKnowledge(
            time_order=[[index_of[var] for var in tier] for tier in self.tiers],
            required=[(index_of[a], index_of[b]) for a, b in self.required],
            forbidden=[(index_of[a], index_of[b]) for a, b in self.forbidden],
        )


NO_KNOWLEDGE = BackgroundKnowledge()

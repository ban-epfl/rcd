"""What you already know about the causal graph: the order in time, and edges that must or cannot exist."""

from __future__ import annotations

import math
from collections.abc import Hashable, Iterable

import networkx as nx
import numpy as np
import pandas as pd


class BackgroundKnowledge:
    """Knowledge about the causal graph that does not come from the data.

    The algorithms take this as ``background_knowledge``. They assume that it is correct: if the data contradict it, the
    learned graph follows the knowledge. Wrong knowledge can therefore also cause mistakes in other parts of the graph.

    Variables are given by their column name if the data are a DataFrame, and by their column index otherwise.

    Parameters
    ----------
    tiers : iterable of iterables, optional
        Groups of variables in the order of time. A variable cannot be a cause, direct or indirect, of a variable in an
        earlier tier. Variables of the same tier can cause each other. There is no restriction for variables that are
        in no tier.
    required : iterable of pairs, optional
        Each pair ``(a, b)`` is an edge ``a -> b`` that exists.
    forbidden : iterable of pairs, optional
        Each pair ``(a, b)`` is an edge ``a -> b`` that does not exist. The edge ``b -> a`` can still exist, unless you
        forbid it too.
    """

    def __init__(
        self,
        tiers: Iterable[Iterable[Hashable]] = (),
        required: Iterable[tuple[Hashable, Hashable]] = (),
        forbidden: Iterable[tuple[Hashable, Hashable]] = (),
    ) -> None:
        self.tiers = [list(tier) for tier in tiers]
        self.required = set(required)
        self.forbidden = set(forbidden)

        self.tier_of = {var: number for number, tier in enumerate(self.tiers) for var in tier}
        if len(self.tier_of) < sum(map(len, self.tiers)):
            raise ValueError("A variable can only be in one tier.")
        if self.required & self.forbidden:
            raise ValueError(f"These edges are both required and forbidden: {self.required & self.forbidden}")

        # required edges and the order of the tiers must not form a cycle
        order = nx.DiGraph(self.required)
        for number, tier in enumerate(self.tiers):
            order.add_edges_from((("end of tier", number - 1), var) for var in tier)
            order.add_edges_from((var, ("end of tier", number)) for var in tier)
            order.add_edge(("end of tier", number - 1), ("end of tier", number))
        if not nx.is_directed_acyclic_graph(order):
            raise ValueError("The required edges form a cycle, or lead from a tier to an earlier one.")

    def forbids(self, a: Hashable, b: Hashable) -> bool:
        """Return whether ``a -> b`` is impossible."""

        is_later = self.tier_of.get(a, -math.inf) > self.tier_of.get(b, math.inf)
        return is_later or (a, b) in self.forbidden or (b, a) in self.required

    def correct_edges(self, skeleton: nx.Graph, has_latent_variables: bool) -> None:
        """Add the required edges to ``skeleton``, and remove those that are forbidden in both directions.

        With latent variables, a pair that is forbidden in both directions keeps its edge, because it can have a latent
        common cause.
        """

        skeleton.add_edges_from(self.required)
        if not has_latent_variables:
            skeleton.remove_edges_from([(a, b) for a, b in skeleton.edges if self.forbids(a, b) and self.forbids(b, a)])

    def find_possibly_last(self, variables: Iterable[Hashable]) -> list[Hashable]:
        """Return those of ``variables`` that can come last in time: the last tier, and all that are in no tier.

        A variable without a tier always counts, because it can be the effect of all others.
        """

        variables = list(variables)
        last = max((self.tier_of[var] for var in variables if var in self.tier_of), default=None)
        return [var for var in variables if self.tier_of.get(var, last) == last]

    def with_column_indices(self, data: np.ndarray | pd.DataFrame) -> BackgroundKnowledge:
        """Return the same knowledge with column indices instead of the column names of ``data``."""

        columns = data.columns if isinstance(data, pd.DataFrame) else range(data.shape[1])
        index_of = {name: index for index, name in enumerate(columns)}
        edges = self.required | self.forbidden
        unknown = (self.tier_of.keys() | {var for edge in edges for var in edge}) - index_of.keys()
        if unknown:
            raise ValueError(f"The background knowledge has variables that are not in the data: {unknown}")

        return BackgroundKnowledge(
            tiers=[[index_of[var] for var in tier] for tier in self.tiers],
            required=[(index_of[a], index_of[b]) for a, b in self.required],
            forbidden=[(index_of[a], index_of[b]) for a, b in self.forbidden],
        )


NO_KNOWLEDGE = BackgroundKnowledge()

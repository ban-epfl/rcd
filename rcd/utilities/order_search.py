"""Search for a causal graph that fits Gaussian data better. It can also add and remove edges.

An order of the variables determines a graph: the parents of a variable are chosen among the variables before it, one
after the other, as long as that improves the score (Teyssier and Koller, 2005). The search moves one variable at a time
to its best place in the order, as in BOSS (Andrews et al., 2023), until no move improves the score. Then it makes a few
random changes and starts again, as in FLOP (Wienöbst et al., 2025). The search itself is in ``src/order_search.rs``.
"""

from __future__ import annotations

import networkx as nx
import numpy as np
import pandas as pd

from rcd import _core
from rcd.prepared_ci_test import prepare_ci_test
from rcd.utilities.ci_tests import fisher_z
from rcd.utilities.orientation import _find_dag, dag_to_cpdag
from rcd.utilities.utils import name_nodes


def search_orders(
    cpdag: nx.DiGraph,
    data: np.ndarray | pd.DataFrame,
    penalty: float | None = None,
    num_restarts: int | None = None,
) -> nx.DiGraph:
    """Improve a learned CPDAG with a search over causal orders, which can also add and remove edges.

    This is only for numbers with linear effects, that is, for data that suit ``fisher_z``. If effects are curved, or if
    numbers are codes for categories, it adds edges that do not exist. The search does not always find the best graph,
    and with few variables that have weak effects, the result can be worse than ``cpdag``. It does not take background
    knowledge into account, so the result can contradict it.

    Parameters
    ----------
    cpdag : nx.DiGraph
        The result of ``learn_and_get_cpdag``, where the search starts.
    data : np.ndarray or pandas.DataFrame
        The data that ``cpdag`` was learned from. Values can be missing.
    penalty : float, optional
        By how much an edge has to increase twice the log-likelihood, more than 0. A larger value leads to fewer edges.
        The default is that of the extended BIC (Foygel and Drton, 2010), ``log(num_samples) + 2 * log(num_vars)``.
    num_restarts : int, optional
        How often to change the best order at random and search again, as FLOP does. The default is 20 for at most 400
        variables, and 0 for more, because it takes long then. The random changes are always the same.

    Returns
    -------
    nx.DiGraph
        The CPDAG of the best graph that was found, with the same nodes as ``cpdag``.
    """

    if not cpdag.is_directed() or nx.get_edge_attributes(cpdag, "mark"):
        raise ValueError("cpdag must be the result of learn_and_get_cpdag, and not a skeleton or a PAG.")
    prepared_ci_test = prepare_ci_test(fisher_z, data)
    corr, num_samples, num_vars = prepared_ci_test.corr, prepared_ci_test.num_samples, len(cpdag)
    index_of = {name: index for index, name in enumerate(pd.DataFrame(data).columns)}
    if set(cpdag) != set(index_of):
        raise ValueError("The nodes of cpdag must be the columns of data.")
    if penalty is None:
        penalty = np.log(num_samples) + 2 * np.log(num_vars)
    if penalty <= 0:
        raise ValueError(f"penalty must be larger than 0, got {penalty}.")
    if num_restarts is None:
        num_restarts = 20 if num_vars <= 400 else 0

    order = [index_of[name] for name in nx.topological_sort(_find_dag(cpdag))]
    best_score, best_order, best_parents = _core.search_orders(corr, num_samples, penalty, order)
    rng = np.random.default_rng(0)
    for _ in range(num_restarts):
        order = best_order.copy()
        for _ in range(max(2, round(np.log(num_vars)))):
            i, j = rng.integers(num_vars, size=2)
            order[i], order[j] = order[j], order[i]
        score, order, parents = _core.search_orders(corr, num_samples, penalty, order)
        if score < best_score - 1e-6:  # not only because of rounding errors
            best_score, best_order, best_parents = score, order, parents

    dag = nx.empty_graph(num_vars, create_using=nx.DiGraph)
    dag.add_edges_from((parent, i) for i in range(num_vars) for parent in best_parents[i])
    return name_nodes(dag_to_cpdag(dag), data)

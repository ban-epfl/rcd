"""How stable is each edge? Learn the graph again from random parts of the data, and count."""

from __future__ import annotations

import os
from collections import Counter
from collections.abc import Callable, Iterator
from concurrent.futures import ProcessPoolExecutor

import networkx as nx
import numpy as np
import pandas as pd

Learner = Callable[[pd.DataFrame], nx.Graph]


def link_stability(
    learn: Learner,
    data: np.ndarray | pd.DataFrame,
    num_resamples: int = 200,
    num_processes: int = 1,
    seed: int = 0,
    replace: bool = False,
) -> pd.DataFrame:
    """Learn a graph from many resamples of the data, and return how often it finds each edge, and with which type.

    By default, a resample is a random two thirds of the rows. Each graph is therefore learned from fewer rows than you
    have, and weak edges have a lower share than they would have with as many rows as in the data. A column that has
    only one value in a resample has no edges there, so the shares of a very rare category are also rather too low. If
    your background knowledge names such a column, there is a ``ValueError``, so remove the column first.

    Parameters
    ----------
    learn : Callable
        Function that maps a DataFrame to a graph, for example ``partial(rsl_d.learn_and_get_cpdag, fisher_z)``. The
        graph can be a skeleton, a CPDAG or a PAG.
    data : np.ndarray or pandas.DataFrame
        Data with one row per sample.
    num_resamples : int
        How many graphs to learn.
    num_processes : int
        How many graphs to learn at the same time. With more than one, each process uses one core, and ``learn`` cannot
        be a ``lambda`` or a function from a notebook. A script then needs ``if __name__ == "__main__":`` around the
        code that calls this function.
    seed : int
        Seed for drawing the resamples. The result does not depend on the number of processes.
    replace : bool
        If true, draw as many rows as the data have, with replacement. Use this only with ``fisher_z`` or ``pearsonr``,
        for which the shares are then more accurate. Other CI tests take repeated rows for more evidence than there is,
        and find edges that do not exist.

    Returns
    -------
    pandas.DataFrame
        One row for each pair ``a`` and ``b`` that has an edge at least once, the most frequent ones first. The column
        ``link`` is the share of graphs with an edge between them. The other columns are the shares of each type of
        edge: ``"-->"``, ``"<--"`` and ``"---"`` for CPDAGs, and also ``"<->"``, ``"o->"``, ``"<-o"`` and ``"o-o"`` for
        PAGs. Only the types that occur have a column.
    """

    seeds = np.random.SeedSequence(seed).spawn(num_resamples)
    if num_processes == 1:
        counts = Counter(edge for s in seeds for edge in _learn_from_resample(learn, data, replace, s))
    else:
        with ProcessPoolExecutor(num_processes, initializer=_start_worker, initargs=(learn, data, replace)) as executor:
            counts = Counter(edge for edges in executor.map(_work, seeds) for edge in edges)

    pairs = pd.MultiIndex.from_tuples(dict.fromkeys((a, b) for a, b, _ in counts), names=["a", "b"])
    edge_types = sorted({edge_type for _, _, edge_type in counts})
    table = pd.DataFrame([[counts[a, b, t] for t in edge_types] for a, b in pairs], index=pairs, columns=edge_types)
    table.insert(0, "link", table.sum(axis=1))
    return (table.sort_values("link", ascending=False, kind="stable") / num_resamples).reset_index()


def _learn_from_resample(
    learn: Learner, data: np.ndarray | pd.DataFrame, replace: bool, seed: np.random.SeedSequence
) -> list[tuple[int, int, str]]:
    size = len(data) if replace else len(data) * 2 // 3
    rows = np.random.default_rng(seed).choice(len(data), size, replace)
    resample = pd.DataFrame(data).iloc[rows]
    first_values = resample.bfill().iloc[0]
    resample = resample.loc[:, (resample.notna() & (resample != first_values)).any()]
    if resample.shape[1] == 0:
        return []
    return list(_get_typed_edges(learn(resample), resample.columns))


def _get_typed_edges(graph: nx.Graph, columns: pd.Index) -> Iterator[tuple[int, int, str]]:
    """Yield every edge once, as ``(a, b, type)`` with a type like ``"-->"``. ``a`` comes before ``b`` in the data."""

    position = {name: index for index, name in enumerate(columns)}
    for edge in nx.Graph(graph).edges:
        a, b = sorted(edge, key=position.__getitem__)
        if not graph.is_directed():
            yield a, b, "---"
        elif "mark" in graph.get_edge_data(a, b, {}):
            yield a, b, graph[b][a]["mark"].replace(">", "<") + "-" + graph[a][b]["mark"]
        else:
            yield a, b, ("-" if graph.has_edge(a, b) else "<") + "-" + ("-" if graph.has_edge(b, a) else ">")


def _start_worker(learn: Learner, data: np.ndarray | pd.DataFrame, replace: bool) -> None:
    """Prepare a process, so that the data are sent only once, and that the processes do not compete for the cores."""

    global _worker_arguments
    os.environ["OMP_NUM_THREADS"] = "1"
    _worker_arguments = learn, data, replace


def _work(seed: np.random.SeedSequence) -> list[tuple[int, int, str]]:
    return _learn_from_resample(*_worker_arguments, seed)

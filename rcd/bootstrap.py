"""How sure can you be of each link? Learn the graph again from resampled data, and count."""

from __future__ import annotations

import os
from collections import Counter
from collections.abc import Callable, Iterator
from concurrent.futures import ProcessPoolExecutor

import networkx as nx
import numpy as np
import pandas as pd

Learner = Callable[[np.ndarray | pd.DataFrame], nx.Graph]


def bootstrap(
    learn: Learner,
    data: np.ndarray | pd.DataFrame,
    num_resamples: int = 200,
    num_processes: int | None = None,
    seed: int = 0,
) -> pd.DataFrame:
    """Learn a graph from many resamples of the data, and return how often each link was found.

    Each resample has as many rows as the data, drawn with replacement.

    Parameters
    ----------
    learn : Callable
        Function that maps data to a graph, for example ``partial(rsl_d.learn_and_get_cpdag, fisher_z)``. The graph can
        be a skeleton, a CPDAG or a PAG. Functions that cannot be sent to another process, such as a ``lambda``, only
        work with ``num_processes=1``.
    data : np.ndarray or pandas.DataFrame
        Data with one row per sample.
    num_resamples : int
        How many graphs to learn.
    num_processes : int, optional
        How many graphs to learn at the same time, each on one core. Defaults to the number of cores.
    seed : int
        Seed for drawing the resamples. The result does not depend on the number of processes.

    Returns
    -------
    pandas.DataFrame
        One row for each pair ``a`` and ``b`` that was linked at least once, the most frequent ones first. The column
        ``link`` is the share of graphs that link them. The other columns are the shares of each type of edge:
        ``"-->"``, ``"<--"`` and ``"---"`` for CPDAGs, and also ``"<->"``, ``"o->"``, ``"<-o"`` and ``"o-o"`` for PAGs.
    """

    seeds = np.random.SeedSequence(seed).spawn(num_resamples)
    if num_processes == 1:
        counts = Counter(edge for s in seeds for edge in _learn_from_resample(learn, data, s))
    else:
        with ProcessPoolExecutor(num_processes, initializer=_start_worker, initargs=(learn, data)) as executor:
            counts = Counter(edge for edges in executor.map(_work, seeds) for edge in edges)

    pairs = pd.MultiIndex.from_tuples(dict.fromkeys((a, b) for a, b, _ in counts), names=["a", "b"])
    edge_types = sorted({edge_type for _, _, edge_type in counts})
    shares = [[counts[a, b, edge_type] / num_resamples for edge_type in edge_types] for a, b in pairs]
    table = pd.DataFrame(shares, index=pairs, columns=edge_types)
    table.insert(0, "link", table.sum(axis=1))
    return table.sort_index().sort_values("link", ascending=False, kind="stable").reset_index()


def _learn_from_resample(
    learn: Learner, data: np.ndarray | pd.DataFrame, seed: np.random.SeedSequence
) -> list[tuple[int, int, str]]:
    rows = np.random.default_rng(seed).integers(len(data), size=len(data))
    resample = data.iloc[rows] if isinstance(data, pd.DataFrame) else data[rows]
    return list(_get_typed_edges(learn(resample)))


def _get_typed_edges(graph: nx.Graph) -> Iterator[tuple[int, int, str]]:
    """Yield every edge once, as ``(a, b, type)`` with a type like ``"-->"``. ``a`` comes before ``b`` in the graph."""

    for a, b in nx.Graph(graph).edges:
        if not graph.is_directed():
            yield a, b, "---"
        elif "mark" in graph.get_edge_data(a, b, {}):
            yield a, b, graph[b][a]["mark"].replace(">", "<") + "-" + graph[a][b]["mark"]
        else:
            yield a, b, ("-" if graph.has_edge(a, b) else "<") + "-" + ("-" if graph.has_edge(b, a) else ">")


def _start_worker(learn: Learner, data: np.ndarray | pd.DataFrame) -> None:
    """Prepare a process, so that the data are sent only once, and that the processes do not compete for the cores."""

    global _worker_arguments
    os.environ["OMP_NUM_THREADS"] = "1"
    _worker_arguments = learn, data


def _work(seed: np.random.SeedSequence) -> list[tuple[int, int, str]]:
    return _learn_from_resample(*_worker_arguments, seed)

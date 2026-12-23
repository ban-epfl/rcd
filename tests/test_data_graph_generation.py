import networkx as nx
import numpy as np
import pandas as pd

from rcd.utilities.data_graph_generation import gen_er_dag_adj_mat, gen_gaussian_data


def test_gen_er_dag_adj_mat():
    np.random.seed(2308)
    adj_mats = [gen_er_dag_adj_mat(20, 0.3) for _ in range(50)]
    assert all(nx.is_directed_acyclic_graph(nx.from_numpy_array(a, create_using=nx.DiGraph)) for a in adj_mats)
    assert abs(np.mean([a.sum() for a in adj_mats]) / (20 * 19 / 2) - 0.3) < 0.02
    assert gen_er_dag_adj_mat(5, 0).sum() == 0
    assert gen_er_dag_adj_mat(5, 1).sum() == 10


def test_gen_gaussian_data_follows_the_model_of_the_paper():
    """Section 9.1.2: every edge has its own weight, and every variable its own noise level."""

    np.random.seed(2308)
    adj_mat = gen_er_dag_adj_mat(8, 0.6)
    data = gen_gaussian_data(adj_mat, 200_000, return_numpy=True)

    weights = np.zeros((8, 8))
    noise_levels = []
    for var in range(8):
        parents = np.flatnonzero(adj_mat[:, var])
        weights[parents, var] = np.linalg.lstsq(data[:, parents], data[:, var], rcond=None)[0]
        noise = data[:, var] - data[:, parents] @ weights[parents, var]
        noise_levels.append(noise.std())
    assert 0.69 < min(noise_levels) < max(noise_levels) - 0.1 < 1.11

    edge_weights = np.abs(weights[adj_mat])
    assert np.all((edge_weights > 0.98) & (edge_weights < 1.52))

    # edges out of the same variable have different weights
    source = np.argmax(adj_mat.sum(axis=1))
    assert np.ptp(np.abs(weights[source, adj_mat[source]])) > 0.05


def test_gen_gaussian_data_return_type():
    adj_mat = gen_er_dag_adj_mat(4, 0.5)
    assert isinstance(gen_gaussian_data(adj_mat, 10), pd.DataFrame)
    assert isinstance(gen_gaussian_data(adj_mat, 10, return_numpy=True), np.ndarray)

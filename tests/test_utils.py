import networkx as nx
import numpy as np
import pandas as pd
import pytest

from ground_truth import random_graphs
from rcd.utilities.ci_tests import fisher_z
from rcd.utilities.data_graph_generation import gen_er_dag_adj_mat, gen_gaussian_data
from rcd.utilities.utils import compute_mb, compute_mb_gaussian, f1_score_edges, get_clique_number, sanitize_data


def test_sanitize_data():
    data = np.arange(6).reshape(3, 2)
    assert sanitize_data(data) is data
    assert np.array_equal(sanitize_data(pd.DataFrame(data, columns=["a", "b"])), data)
    with pytest.raises(ValueError):
        sanitize_data(np.arange(3))
    with pytest.raises(TypeError):
        sanitize_data([[1, 2], [3, 4]])


def test_get_clique_number():
    assert get_clique_number(nx.empty_graph(3)) == 1
    assert get_clique_number(nx.cycle_graph(5)) == 2
    assert get_clique_number(nx.complete_graph(4)) == 4


def test_f1_score_edges():
    true_graph = nx.Graph([(0, 1), (1, 2), (2, 3), (3, 4)])
    est_graph = nx.Graph([(0, 1), (1, 2), (0, 4)])
    precision, recall, f1_score = f1_score_edges(true_graph, est_graph, return_only_f1=False)
    assert (precision, recall, f1_score) == pytest.approx((2 / 3, 1 / 2, 4 / 7))
    assert f1_score_edges(true_graph, est_graph) == f1_score
    assert f1_score_edges(true_graph, nx.empty_graph(5)) == 0


def test_f1_score_edges_ignores_the_order_of_nodes():
    assert f1_score_edges(nx.Graph([(0, 1), (1, 2)]), nx.Graph([(2, 1), (1, 0)])) == 1


def test_compute_mb_finds_parents_children_and_co_parents():
    for truth in random_graphs(20, num_vars=8, edge_prob=0.3):
        expected = np.zeros((8, 8), dtype=bool)
        for var in range(8):
            children = set(truth.dag.successors(var))
            co_parents = {parent for child in children for parent in truth.dag.predecessors(child)}
            expected[var, list((set(truth.dag.predecessors(var)) | children | co_parents) - {var})] = True
        assert np.array_equal(compute_mb(truth.data, truth.ci_test), expected)


def test_compute_mb_gaussian_is_compute_mb_with_fisher_z():
    np.random.seed(2308)
    for num_samples in (30, 500):
        data = gen_gaussian_data(gen_er_dag_adj_mat(12, 0.2), num_samples, return_numpy=True)
        expected = compute_mb(data, lambda x, y, z, d: fisher_z(x, y, z, d, significance_level=0.05))
        assert np.array_equal(compute_mb_gaussian(data, sig_level=0.05), expected)
        assert np.array_equal(compute_mb_gaussian(data), compute_mb_gaussian(data, sig_level=1 / 12**2))


def test_compute_mb_gaussian_needs_enough_samples():
    data = np.random.default_rng(0).normal(size=(11, 10))
    with pytest.raises(ValueError, match="needs more than 11 samples"):
        compute_mb_gaussian(data)

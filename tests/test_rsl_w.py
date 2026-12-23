from __future__ import annotations

import networkx as nx
import numpy as np

from rcd import rsl_w
from rcd.utilities.ci_tests import fisher_z, get_perfect_ci_test
from rcd.utilities.data_graph_generation import gen_er_dag_adj_mat, gen_gaussian_data
from rcd.utilities.utils import compute_mb, f1_score_edges, get_clique_number, sanitize_data


def test_with_data():
    """RSL-W should recover a bounded-clique graph with high accuracy."""

    # generate a random Erdos-Renyi DAG
    np.random.seed(2308)
    n = 10
    p = n ** (-0.5)
    adj_mat = gen_er_dag_adj_mat(n, p)

    # get graph clique number
    graph = nx.from_numpy_array(adj_mat, create_using=nx.DiGraph).to_undirected()
    clique_number = get_clique_number(graph)

    # generate data from the DAG
    data_df = gen_gaussian_data(adj_mat, 10000)

    # run rsl-w
    ci_test = lambda x, y, z, d: fisher_z(x, y, z, d, significance_level=2 / n**2)
    learned_skeleton = rsl_w.learn_and_get_skeleton(ci_test, data_df, clique_number)

    # compare the learned skeleton to the true skeleton
    true_skeleton = nx.from_numpy_array(adj_mat, create_using=nx.Graph)

    # compute F1 score
    _, _, f1_score = f1_score_edges(true_skeleton, learned_skeleton, return_only_f1=False)
    assert f1_score >= 0.95, "F1 score should be larger!"

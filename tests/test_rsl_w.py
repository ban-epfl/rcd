import networkx as nx
import numpy as np

from ground_truth import random_graphs
from rcd import rsl_w
from rcd.rsl.rsl_w import _RSLBoundedClique
from rcd.utilities.ci_tests import fisher_z
from rcd.utilities.data_graph_generation import gen_er_dag_adj_mat, gen_gaussian_data
from rcd.utilities.utils import f1_score_edges, get_clique_number


def test_exact_when_clique_number_is_bounded():
    for truth in random_graphs(30, num_vars=7, edge_prob=0.4):
        clique_num = get_clique_number(truth.skeleton)
        for bound in (clique_num, clique_num + 1):
            learned = rsl_w.learn_and_get_skeleton(truth.ci_test, truth.data, bound, truth.find_mb)
            assert nx.utils.graphs_equal(learned, truth.skeleton)

        removal_order = _RSLBoundedClique(truth.ci_test, truth.data, clique_num, truth.find_mb).run()
        assert truth.is_removal_order(removal_order)


def test_with_gaussian_data():
    np.random.seed(2308)
    f1_scores = []
    for _ in range(5):
        adj_mat = gen_er_dag_adj_mat(12, 0.15)
        true_skeleton = nx.from_numpy_array(adj_mat, create_using=nx.Graph)
        data = gen_gaussian_data(adj_mat, 2000)
        learned = rsl_w.learn_and_get_skeleton(fisher_z, data, get_clique_number(true_skeleton))
        f1_scores.append(f1_score_edges(true_skeleton, learned))
    assert np.mean(f1_scores) > 0.95

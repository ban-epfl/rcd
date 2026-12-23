import networkx as nx
import numpy as np

from ground_truth import random_graphs
from rcd import rsl_d
from rcd.rsl.rsl_d import _RSLDiamondFree
from rcd.utilities.ci_tests import fisher_z
from rcd.utilities.data_graph_generation import gen_er_dag_adj_mat, gen_gaussian_data
from rcd.utilities.utils import f1_score_edges


def test_exact_on_diamond_free_graphs():
    graphs = [truth for truth in random_graphs(60, num_vars=8, edge_prob=0.3) if not truth.has_diamond()]
    assert len(graphs) > 20

    for truth in graphs:
        learned = rsl_d.learn_and_get_skeleton(truth.ci_test, truth.data, truth.find_mb)
        assert nx.utils.graphs_equal(learned, truth.skeleton)

        removal_order = _RSLDiamondFree(truth.ci_test, truth.data, truth.find_mb).run()
        assert truth.is_removal_order(removal_order)


def test_finds_all_edges_despite_diamonds():
    """Remark 52: diamonds can only lead to extra edges."""

    graphs = [truth for truth in random_graphs(30, num_vars=8, edge_prob=0.5) if truth.has_diamond()]
    assert len(graphs) > 10

    num_extra_edges = 0
    for truth in graphs:
        learned = rsl_d.learn_and_get_skeleton(truth.ci_test, truth.data, truth.find_mb)
        assert all(learned.has_edge(*edge) for edge in truth.skeleton.edges)
        num_extra_edges += learned.number_of_edges() - truth.skeleton.number_of_edges()
    assert num_extra_edges > 0


def test_with_gaussian_data():
    np.random.seed(2308)
    f1_scores = []
    for _ in range(5):
        adj_mat = gen_er_dag_adj_mat(20, 0.08)
        data = gen_gaussian_data(adj_mat, 2000)
        learned = rsl_d.learn_and_get_skeleton(fisher_z, data)
        f1_scores.append(f1_score_edges(nx.from_numpy_array(adj_mat, create_using=nx.Graph), learned))
    assert np.mean(f1_scores) > 0.95

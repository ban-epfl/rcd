import networkx as nx
import numpy as np

from ground_truth import GroundTruth, random_graphs
from rcd import l_marvel
from rcd.l_marvel.l_marvel import _LMarvel
from rcd.utilities.ci_tests import fisher_z
from rcd.utilities.data_graph_generation import gen_er_dag_adj_mat, gen_gaussian_data
from rcd.utilities.utils import f1_score_edges


def test_exact_with_latent_variables():
    num_induced_edges = 0
    for num_latent in (0, 2, 3):
        for truth in random_graphs(25, num_vars=7, edge_prob=0.3, num_latent=num_latent):
            learned = l_marvel.learn_and_get_skeleton(truth.ci_test, truth.data, truth.find_mb)
            assert nx.utils.graphs_equal(learned, truth.skeleton)

            removal_order = _LMarvel(truth.ci_test, truth.data, truth.find_mb).run()
            assert truth.is_removal_order(removal_order)

            num_induced_edges += sum(not truth.dag.to_undirected().has_edge(*edge) for edge in learned.edges)

    # make sure that the latent variables matter: some learned edges are not in the DAG
    assert num_induced_edges > 20


def test_with_gaussian_data():
    np.random.seed(2308)
    f1_scores = []
    for _ in range(5):
        truth = GroundTruth(gen_er_dag_adj_mat(14, 0.12), num_observed=11)
        data = gen_gaussian_data(truth.adj_mat, 5000).iloc[:, : truth.num_observed]
        learned = l_marvel.learn_and_get_skeleton(fisher_z, data)
        f1_scores.append(f1_score_edges(truth.skeleton, learned))
    assert np.mean(f1_scores) > 0.9

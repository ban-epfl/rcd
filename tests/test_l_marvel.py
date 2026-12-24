import networkx as nx
import numpy as np
import pytest

from ground_truth import GroundTruth, gen_mixed_data, random_graphs
from rcd import l_marvel
from rcd.l_marvel.l_marvel import _LMarvel
from rcd.utilities.ci_tests import additive_regression, fisher_z
from rcd.utilities.data_graph_generation import gen_er_dag_adj_mat, gen_gaussian_data
from rcd.utilities.pag import _find_mag, dag_to_mag, mag_to_pag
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


def test_exact_pag_with_latent_variables():
    marks = set()
    for num_latent in (0, 2, 3):
        for truth in random_graphs(25, num_vars=7, edge_prob=0.3, num_latent=num_latent):
            ci_tests = []

            def ci_test(*args):
                ci_tests.append(args[:3])
                return truth.ci_test(*args)

            l_marvel.learn_and_get_skeleton(ci_test, truth.data, truth.find_mb)
            num_ci_tests = len(ci_tests)
            pag = l_marvel.learn_and_get_pag(ci_test, truth.data, truth.find_mb)
            true_pag = mag_to_pag(dag_to_mag(truth.dag, range(truth.num_observed)))
            assert nx.utils.graphs_equal(pag, true_pag)
            assert ci_tests[:num_ci_tests] == ci_tests[num_ci_tests:]  # the directions do not need more CI tests
            assert nx.utils.graphs_equal(l_marvel.learn_and_get_pag(truth.prepare_fast_ci_test(), truth.data), true_pag)

            marks |= {(pag[a][b]["mark"], pag[b][a]["mark"]) for a, b in pag.edges}

    assert {(">", "-"), (">", ">"), (">", "o"), ("o", "o")} <= marks


def test_with_gaussian_data():
    np.random.seed(2308)
    f1_scores = []
    mark_accuracies = []
    for _ in range(5):
        truth = GroundTruth(gen_er_dag_adj_mat(14, 0.12), num_observed=11)
        data = gen_gaussian_data(truth.adj_mat, 5000).iloc[:, : truth.num_observed]
        learned = l_marvel.learn_and_get_skeleton(fisher_z, data)
        f1_scores.append(f1_score_edges(truth.skeleton, learned))

        pag = l_marvel.learn_and_get_pag(fisher_z, data)
        assert nx.utils.edges_equal(nx.Graph(pag).edges, learned.edges)
        assert nx.utils.graphs_equal(mag_to_pag(_find_mag(pag)), pag)  # it is a valid PAG
        true_pag = mag_to_pag(dag_to_mag(truth.dag, range(truth.num_observed)))
        true_marks = set(true_pag.edges(data="mark"))
        mark_accuracies.append(len(true_marks & set(pag.edges(data="mark"))) / len(true_marks))
    assert np.mean(f1_scores) > 0.9
    assert np.mean(mark_accuracies) > 0.8


@pytest.mark.parametrize("ci_test", ["auto", additive_regression])
def test_pag_with_numbers_and_text(ci_test):
    """The PAG is x o-> z <-o y and z --> w."""

    pag = l_marvel.learn_and_get_pag(ci_test, gen_mixed_data())
    marks = {("x", "z", ">"), ("z", "x", "o"), ("y", "z", ">"), ("z", "y", "o"), ("z", "w", ">"), ("w", "z", "-")}
    assert set(pag.edges(data="mark")) == marks

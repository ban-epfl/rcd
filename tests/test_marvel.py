import networkx as nx
import numpy as np

from ground_truth import GroundTruth, random_graphs
from rcd import marvel
from rcd.marvel.marvel import _Marvel
from rcd.utilities.ci_tests import fisher_z
from rcd.utilities.data_graph_generation import gen_er_dag_adj_mat, gen_gaussian_data
from rcd.utilities.utils import f1_score_edges


def test_exact_without_assumptions_on_the_graph():
    for edge_prob in (0.2, 0.4, 0.6):
        for truth in random_graphs(20, num_vars=7, edge_prob=edge_prob):
            learned = marvel.learn_and_get_skeleton(truth.ci_test, truth.data, truth.find_mb)
            assert nx.utils.graphs_equal(learned, truth.skeleton)

            removal_order = _Marvel(truth.ci_test, truth.data, truth.find_mb).run()
            assert truth.is_removal_order(removal_order)


def test_with_gaussian_data():
    np.random.seed(2308)
    f1_scores = []
    for _ in range(5):
        adj_mat = gen_er_dag_adj_mat(12, 0.15)
        data = gen_gaussian_data(adj_mat, 2000)
        learned = marvel.learn_and_get_skeleton(fisher_z, data)
        f1_scores.append(f1_score_edges(nx.from_numpy_array(adj_mat, create_using=nx.Graph), learned))
    assert np.mean(f1_scores) > 0.95


def test_v_structures_are_kept_while_their_variables_remain():
    """MARVEL finds the v-structures of a variable once and uses them again in later iterations.

    In this graph, a common child was forgotten because it did not need a removability check in that iteration.
    """

    edges = [(3, 0), (4, 0), (9, 0), (0, 1), (2, 1), (6, 1), (8, 1), (9, 1)]
    edges += [(0, 5), (4, 5), (7, 5), (0, 8), (5, 8), (7, 8), (2, 9), (6, 9)]
    truth = GroundTruth(nx.to_numpy_array(nx.DiGraph(edges), nodelist=range(10)))
    learner = _Marvel(truth.ci_test, truth.data, truth.find_mb)
    check_condition_2 = learner.check_condition_2

    def checked_check_condition_2(var, neighbors, co_parents, mb):
        for y in co_parents:
            common_children = set(truth.dag.successors(var)) & set(truth.dag.successors(y))
            assert learner.v_structures[var][y] & set(mb) == common_children & set(mb)
        return check_condition_2(var, neighbors, co_parents, mb)

    learner.check_condition_2 = checked_check_condition_2
    learner.run()
    assert nx.utils.graphs_equal(learner.skeleton, truth.skeleton)


def test_separating_sets_from_earlier_iterations():
    """A separating set can contain variables that have left the Markov boundary by the time it is used.

    In this graph, that led to a v-structure that does not exist, and to a false edge between 5 and 6.
    """

    edges = [(0, 1), (0, 2), (1, 4), (2, 4), (3, 1), (3, 4), (3, 5), (3, 6), (5, 0), (5, 2), (5, 4), (6, 2), (6, 4)]
    truth = GroundTruth(nx.to_numpy_array(nx.DiGraph(edges), nodelist=range(7)))
    learned = marvel.learn_and_get_skeleton(truth.ci_test, truth.data, truth.find_mb)
    assert nx.utils.graphs_equal(learned, truth.skeleton)


def test_with_a_random_ci_test():
    """It gives a different answer to the same question the second time."""

    rng = np.random.default_rng(0)
    for _ in range(20):
        learned = marvel.learn_and_get_skeleton(
            lambda *_: rng.random() < 0.1, np.zeros((1, 7)), lambda _: np.ones((7, 7))
        )
        assert learned.number_of_nodes() == 7

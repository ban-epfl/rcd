import networkx as nx
import numpy as np
import pytest

from ground_truth import GroundTruth, random_graphs
from rcd import rol_hc
from rcd.prepared_ci_test import prepare_ci_test
from rcd.rol.rol_hc import _ROLHillClimb, swap
from rcd.utilities.ci_tests import fisher_z
from rcd.utilities.data_graph_generation import gen_er_dag_adj_mat, gen_gaussian_data
from rcd.utilities.utils import f1_score_edges


def chain():
    """0 -> 1 -> 2"""

    return GroundTruth(np.array([[0, 1, 0], [0, 0, 1], [0, 0, 0]]))


def test_exact_on_diamond_free_graphs():
    graphs = [truth for truth in random_graphs(25, num_vars=7, edge_prob=0.3) if not truth.has_diamond()]
    assert len(graphs) > 10

    for truth in graphs:
        learned = rol_hc.learn_and_get_skeleton(
            truth.ci_test, truth.data, max_iters=5, max_swaps=3, find_markov_boundary_matrix_fun=truth.find_mb
        )
        assert nx.utils.graphs_equal(learned, truth.skeleton)


def test_skeleton_depends_on_the_order():
    """Algorithm 3: removing the middle of a chain first connects its two ends."""

    truth = chain()
    rol = _ROLHillClimb(prepare_ci_test(truth.ci_test, truth.data), truth.find_mb)
    assert nx.utils.graphs_equal(rol.learn_skeleton([0, 1, 2]), nx.path_graph(3))
    assert nx.utils.graphs_equal(rol.learn_skeleton([1, 0, 2]), nx.complete_graph(3))
    assert rol.compute_costs([0, 1, 2], 0, 2) == [1, 1, 0]
    assert rol.compute_costs([1, 0, 2], 0, 2) == [2, 1, 0]


def test_climbs_from_a_bad_order_to_the_true_skeleton():
    truth = chain()

    def learn(max_iters):
        return rol_hc.learn_and_get_skeleton(
            truth.ci_test,
            truth.data,
            max_iters,
            2,
            initial_r_order=[1, 0, 2],
            find_markov_boundary_matrix_fun=truth.find_mb,
        )

    assert nx.utils.graphs_equal(learn(max_iters=0), nx.complete_graph(3))
    assert nx.utils.graphs_equal(learn(max_iters=1), nx.path_graph(3))


def test_swap_only_changes_the_costs_between_the_swapped_positions():
    """Algorithm 10 only compares the costs from position a to b, which must include b itself."""

    for truth in random_graphs(10, num_vars=6, edge_prob=0.4):
        rol = _ROLHillClimb(prepare_ci_test(truth.ci_test, truth.data), truth.find_mb)
        order = np.random.permutation(6).tolist()
        costs = rol.compute_costs(order, 0, 5)
        assert sum(costs) == rol.learn_skeleton(order).number_of_edges()

        for a, b in [(0, 1), (1, 4), (2, 5)]:
            new_costs = costs[:a] + rol.compute_costs(swap(order, a, b), a, b) + costs[b + 1 :]
            assert new_costs == rol.compute_costs(swap(order, a, b), 0, 5)


def test_never_increases_the_number_of_edges():
    num_improved = 0
    for truth in random_graphs(10, num_vars=7, edge_prob=0.4):
        rol = _ROLHillClimb(prepare_ci_test(truth.ci_test, truth.data), truth.find_mb)
        order = np.random.permutation(7).tolist()
        before = rol.learn_skeleton(order)
        after = rol.learn_skeleton(rol.improve_order(order, max_iters=10, max_swaps=4))
        assert after.number_of_edges() <= before.number_of_edges()
        assert all(after.has_edge(*edge) for edge in truth.skeleton.edges)
        num_improved += after.number_of_edges() < before.number_of_edges()
    assert num_improved > 3


def test_with_gaussian_data():
    np.random.seed(2308)
    f1_scores = []
    for _ in range(4):
        adj_mat = gen_er_dag_adj_mat(10, 0.2)
        data = gen_gaussian_data(adj_mat, 2000)
        learned = rol_hc.learn_and_get_skeleton(fisher_z, data, max_iters=5, max_swaps=3)
        f1_scores.append(f1_score_edges(nx.from_numpy_array(adj_mat, create_using=nx.Graph), learned))
    assert np.mean(f1_scores) > 0.95


def test_rejects_an_order_that_is_not_a_permutation():
    truth = chain()
    with pytest.raises(ValueError, match="every column index exactly once"):
        rol_hc.learn_and_get_skeleton(truth.ci_test, truth.data, 5, 3, [0, 1], truth.find_mb)

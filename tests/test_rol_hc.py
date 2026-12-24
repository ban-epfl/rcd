import networkx as nx
import numpy as np
import pytest

from ground_truth import GroundTruth, random_graphs
from rcd import gaussian, rol_hc
from rcd.markov_boundaries import total_conditioning_gaussian
from rcd.prepared_ci_test import PreparedCiTest, prepare_ci_test
from rcd.rol.rol_hc import _ROLHillClimb, swap
from rcd.utilities.ci_tests import fisher_z
from rcd.utilities.data_graph_generation import gen_er_dag_adj_mat, gen_gaussian_data
from rcd.utilities.utils import f1_score_edges


def chain():
    """0 -> 1 -> 2"""

    return GroundTruth(np.array([[0, 1, 0], [0, 0, 1], [0, 0, 0]]))


def learn_along(order, truth, find_mb=None):
    """Learn the skeleton that belongs to an order, without looking for a better one."""

    return rol_hc.learn_and_get_skeleton(truth.ci_test, truth.data, 0, 0, order, find_mb or truth.find_mb)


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
    assert nx.utils.graphs_equal(learn_along([0, 1, 2], truth), nx.path_graph(3))
    assert nx.utils.graphs_equal(learn_along([1, 0, 2], truth), nx.complete_graph(3))
    rol = _ROLHillClimb(prepare_ci_test(truth.ci_test, truth.data), truth.find_mb)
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
        assert sum(costs) == learn_along(order, truth).number_of_edges()

        for a, b in [(0, 1), (1, 4), (2, 5)]:
            new_costs = costs[:a] + rol.compute_costs(swap(order, a, b), a, b) + costs[b + 1 :]
            assert new_costs == rol.compute_costs(swap(order, a, b), 0, 5)


def test_never_increases_the_number_of_edges():
    num_improved = 0
    for truth in random_graphs(10, num_vars=7, edge_prob=0.4):
        rol = _ROLHillClimb(prepare_ci_test(truth.ci_test, truth.data), truth.find_mb)
        order = np.random.permutation(7).tolist()
        before = learn_along(order, truth)
        after = learn_along(rol.improve_order(order, max_iters=10, max_swaps=4), truth)
        assert after.number_of_edges() <= before.number_of_edges()
        assert all(after.has_edge(*edge) for edge in truth.skeleton.edges)
        num_improved += after.number_of_edges() < before.number_of_edges()
    assert num_improved > 3


def test_makes_the_first_better_swap_of_all():
    """The search for the next swap does not start at the beginning, but must not miss any."""

    num_swaps = 0
    for truth in random_graphs(30, num_vars=8, edge_prob=0.4):
        rol = _ROLHillClimb(prepare_ci_test(truth.ci_test, truth.data), truth.find_mb)
        order = np.random.permutation(8).tolist()
        max_swaps = np.random.randint(1, 4)
        better_order = rol.improve_order(order, max_iters=100, max_swaps=max_swaps)
        while True:
            swapped = [swap(order, a, b) for a in range(8) for b in range(a + 1, min(a + max_swaps + 1, 8))]
            cost = sum(rol.compute_costs(order, 0, 7))
            better = [new_order for new_order in swapped if sum(rol.compute_costs(new_order, 0, 7)) < cost]
            if not better:
                break
            order = better[0]
            num_swaps += 1
        assert better_order == order
    assert num_swaps > 30


def test_with_gaussian_data():
    np.random.seed(2308)
    f1_scores = []
    for _ in range(4):
        adj_mat = gen_er_dag_adj_mat(10, 0.2)
        data = gen_gaussian_data(adj_mat, 2000)
        learned = rol_hc.learn_and_get_skeleton(fisher_z, data, max_iters=5, max_swaps=3)
        f1_scores.append(f1_score_edges(nx.from_numpy_array(adj_mat, create_using=nx.Graph), learned))
    assert np.mean(f1_scores) > 0.95


def test_fewer_samples_than_variables():
    """The last Markov boundaries are those of a few variables, for which there would be enough samples."""

    np.random.seed(0)
    f1_scores = []
    for _ in range(8):
        adj_mat = gen_er_dag_adj_mat(20, 0.1)
        data = gen_gaussian_data(adj_mat, 15)
        learned = rol_hc.learn_and_get_skeleton(fisher_z, data, max_iters=5, max_swaps=3)
        f1_scores.append(f1_score_edges(nx.from_numpy_array(adj_mat, create_using=nx.Graph), learned))
    assert np.mean(f1_scores) > 0.5


def test_automatic_ci_test_with_few_samples():
    """The hill climbing also has to find the Markov boundaries by the local search."""

    np.random.seed(0)
    f1_scores = []
    for _ in range(8):
        adj_mat = gen_er_dag_adj_mat(20, 0.1)
        data = gen_gaussian_data(adj_mat, 30)
        learned = rol_hc.learn_and_get_skeleton("auto", data, max_iters=5, max_swaps=3)
        f1_scores.append(f1_score_edges(nx.from_numpy_array(adj_mat, create_using=nx.Graph), learned))
    assert np.mean(f1_scores) > 0.65


def test_diagonal_of_the_markov_boundary_matrix_is_ignored():
    truth = chain()
    learned = learn_along([0, 1, 2], truth, lambda data: truth.find_mb(data) | np.eye(data.shape[1], dtype=bool))
    assert nx.utils.graphs_equal(learned, nx.path_graph(3))


@pytest.mark.parametrize("bad_value, num_samples, message", [(np.nan, 50, "missing values"), (0, 4, "at least 5")])
def test_rejects_unusable_data_also_with_an_initial_order(bad_value, num_samples, message):
    data = np.random.default_rng(0).normal(size=(num_samples, 3))
    data[3, 1] = bad_value
    with pytest.raises(ValueError, match=message):
        rol_hc.learn_and_get_skeleton(fisher_z, data, max_iters=10, max_swaps=3, initial_r_order=[0, 1, 2])


def test_rejects_an_order_that_is_not_a_permutation():
    truth = chain()
    with pytest.raises(ValueError, match="every column index exactly once"):
        rol_hc.learn_and_get_skeleton(truth.ci_test, truth.data, 5, 3, [0, 1], truth.find_mb)


class TotalConditioning(PreparedCiTest):
    """Finds Markov boundaries like the compiled hill climbing."""

    def find_markov_boundary(self, var, candidates):
        variables = [var, *candidates]
        corr = self.corr[np.ix_(variables, variables)]
        is_in_boundary = total_conditioning_gaussian(corr, len(self.data), 1 / self.data.shape[1] ** 2)[0]
        return [v for v, is_in in zip(variables, is_in_boundary) if is_in]


@pytest.mark.parametrize("swaps_per_factorization", [1, 1000])
def test_compiled_hill_climbing_finds_the_same_order(swaps_per_factorization, monkeypatch):
    monkeypatch.setattr(gaussian, "SWAPS_PER_FACTORIZATION", swaps_per_factorization)
    np.random.seed(0)
    num_swapped = 0
    for num_samples in (30, 100, 1000):
        data = gen_gaussian_data(gen_er_dag_adj_mat(12, 0.3), num_samples, return_numpy=True)
        fast, slow = prepare_ci_test(fisher_z, data), PreparedCiTest(fisher_z, data)
        order = np.random.permutation(12).tolist()
        assert fast.find_markov_boundaries_along(order) == slow.find_markov_boundaries_along(order)

        better_order = fast.improve_removal_order(order, max_iters=40, max_swaps=4)
        climb = _ROLHillClimb(TotalConditioning(fisher_z, data))
        assert better_order == climb.improve_order(order, max_iters=40, max_swaps=4)
        num_swapped += better_order != order
    assert num_swapped == 3


@pytest.mark.parametrize("num_samples", [8, 100])
def test_without_compiled_hill_climbing(num_samples):
    """It does not support fewer samples than variables, or variables that are linearly dependent."""

    np.random.seed(0)
    data = gen_gaussian_data(gen_er_dag_adj_mat(8, 0.3), num_samples, return_numpy=True)
    data[:, 1] = data[:, 0]
    fast, slow = prepare_ci_test(fisher_z, data), PreparedCiTest(fisher_z, data)
    order = np.random.permutation(8).tolist()
    assert fast.improve_removal_order(order, max_iters=5, max_swaps=3) is None
    assert slow.improve_removal_order(order, max_iters=5, max_swaps=3) is None
    assert fast.find_markov_boundaries_along(order) == slow.find_markov_boundaries_along(order)
    assert rol_hc.learn_and_get_skeleton(fisher_z, data, max_iters=5, max_swaps=3).number_of_edges() > 0

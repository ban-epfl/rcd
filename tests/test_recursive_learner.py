"""Tests of the recursion that RSL-D, RSL-W, MARVEL and L-MARVEL share."""

from functools import partial

import networkx as nx
import numpy as np
import pytest

from ground_truth import GroundTruth, gen_mixed_data, random_graphs
from rcd import l_marvel, marvel, rol_hc, rsl_d, rsl_w
from rcd.l_marvel.l_marvel import _LMarvel
from rcd.marvel.marvel import _Marvel
from rcd.rsl.rsl_d import _RSLDiamondFree
from rcd.rsl.rsl_w import _RSLBoundedClique
from rcd.utilities.ci_tests import CI_TESTS, fisher_z, g_sq, get_perfect_ci_test
from rcd.utilities.data_graph_generation import gen_er_dag_adj_mat, gen_gaussian_data
from rcd.utilities.utils import compute_mb_gaussian, f1_score_edges, get_clique_number

LEARNERS = {
    "rsl_d": _RSLDiamondFree,
    "rsl_w": lambda ci_test, data, find_mb=None: _RSLBoundedClique(ci_test, data, 3, find_mb),
    "marvel": _Marvel,
    "l_marvel": _LMarvel,
}

ALGORITHMS = {
    "rsl_d": rsl_d.learn_and_get_skeleton,
    "rsl_w": lambda ci_test, data: rsl_w.learn_and_get_skeleton(ci_test, data, clique_num=3),
    "marvel": marvel.learn_and_get_skeleton,
    "l_marvel": l_marvel.learn_and_get_skeleton,
    "rol_hc": lambda ci_test, data: rol_hc.learn_and_get_skeleton(ci_test, data, max_iters=5, max_swaps=3),
}


def assert_markov_boundaries_stay_correct(learner, truth):
    """Run ``learner`` and compare its Markov boundaries with the true ones before every removal."""

    find_removable = learner.find_removable

    def checked_find_removable():
        remaining = np.flatnonzero(learner.is_remaining)
        for var, mb in zip(remaining, truth.find_mb(truth.data[:, remaining]), strict=True):
            assert learner.get_markov_boundary(var) == remaining[mb].tolist()
        return find_removable()

    learner.find_removable = checked_find_removable
    learner.run()


@pytest.mark.parametrize("name", LEARNERS)
def test_markov_boundaries_stay_correct(name):
    for truth in random_graphs(30, num_vars=7, edge_prob=0.25, num_latent=2 if name == "l_marvel" else 0):
        if truth.has_diamond() or max(map(len, nx.find_cliques(truth.skeleton))) > 3:
            continue
        assert_markov_boundaries_stay_correct(LEARNERS[name](truth.ci_test, truth.data, truth.find_mb), truth)
        assert_markov_boundaries_stay_correct(LEARNERS[name](truth.prepare_fast_ci_test(), truth.data), truth)


@pytest.mark.parametrize("name", LEARNERS)
def test_separating_sets(name):
    """After the run there is a valid separating set for all variables that are not neighbors."""

    for truth in random_graphs(30, num_vars=7, edge_prob=0.25, num_latent=2 if name == "l_marvel" else 0):
        clique_num = get_clique_number(truth.skeleton)
        if truth.has_diamond() or clique_num > 3:
            continue
        for learner in (
            LEARNERS[name](truth.ci_test, truth.data, truth.find_mb),
            LEARNERS[name](truth.prepare_fast_ci_test(), truth.data),
        ):
            if name == "rsl_w":
                learner.clique_num = clique_num
            learner.run()
            assert all(truth.ci_test(x, y, learner.get_sep_set(x, y)) for x, y in nx.non_edges(learner.skeleton))


def sample_discrete_data(adj_mat, num_samples):
    """Every variable is the parity of its parents, but flipped in 20% of the samples."""

    data = np.random.random((num_samples, len(adj_mat))) < 0.2
    for var in nx.topological_sort(nx.from_numpy_array(adj_mat, create_using=nx.DiGraph)):
        for parent in np.flatnonzero(adj_mat[:, var]):
            data[:, var] ^= data[:, parent]
    return data


@pytest.mark.parametrize("name", LEARNERS)
@pytest.mark.parametrize("ci_test, sample", [(fisher_z, gen_gaussian_data), (g_sq, sample_discrete_data)])
def test_markov_boundaries_never_gain_variables(name, ci_test, sample):
    """MARVEL and L-MARVEL remember what they know about the members of a Markov boundary."""

    np.random.seed(2308)
    for _ in range(5):
        learner = LEARNERS[name](ci_test, sample(gen_er_dag_adj_mat(12, 0.4), 100))
        assert learner.searches_again
        remove = learner.remove

        def checked_remove(var, affected_vars, learner=learner, remove=remove):
            before = [mb.copy() for mb in learner.markov_boundaries]
            remove(var, affected_vars)
            for v in np.flatnonzero(learner.is_remaining).tolist():
                assert learner.markov_boundaries[v] <= before[v] - {var}
                assert all(v in learner.markov_boundaries[w] for w in learner.markov_boundaries[v])

        learner.remove = checked_remove
        learner.run()


@pytest.mark.parametrize("name", LEARNERS)
def test_default_markov_boundaries_are_more_accurate_than_the_paper(name):
    np.random.seed(2308)
    f1_scores = []
    for _ in range(10):
        adj_mat = gen_er_dag_adj_mat(30, 0.1)
        data = gen_gaussian_data(adj_mat, 90)
        truth = nx.from_numpy_array(adj_mat, create_using=nx.Graph)
        for find_mb in (None, compute_mb_gaussian):
            learner = LEARNERS[name](fisher_z, data, find_mb)
            learner.run()
            f1_scores.append(f1_score_edges(truth, learner.skeleton))
    default, paper = np.reshape(f1_scores, (-1, 2)).mean(axis=0)
    assert default > paper + 0.1


@pytest.mark.parametrize("name", LEARNERS)
def test_new_dependencies_after_removing_the_wrong_variable(name):
    """In 0 -> 1 -> 2, variable 1 is not removable. Without it, 0 and 2 depend on each other but are not neighbors."""

    np.random.seed(2308)
    learner = LEARNERS[name](fisher_z, gen_gaussian_data(np.diag([1, 1], k=1), 1000))
    assert learner.markov_boundaries == [{1}, {0, 2}, {1}]
    learner.remove(1, [0, 2])
    assert learner.latest_boundaries[0] == {2}
    assert learner.markov_boundaries[0] == set()


@pytest.mark.parametrize("name", LEARNERS)
def test_earlier_searches_do_not_change_the_result(name):
    np.random.seed(2308)
    for _ in range(20):
        data = gen_gaussian_data(gen_er_dag_adj_mat(30, 0.1), 80)
        learner = LEARNERS[name](fisher_z, data)
        forgetful = LEARNERS[name](fisher_z, data)
        search_again = forgetful.search_again

        def forget_and_search_again(removed_var, learner=forgetful, search_again=search_again):
            learner.searches.clear()
            return search_again(removed_var)

        forgetful.search_again = forget_and_search_again
        assert learner.run() == forgetful.run()
        assert learner.markov_boundaries == forgetful.markov_boundaries
        assert nx.utils.graphs_equal(learner.skeleton, forgetful.skeleton)


def test_l_marvel_updates_markov_boundaries_along_longer_collider_paths():
    """In Y -> V <-> X <- Z, removing X takes Y and Z out of each other's Markov boundary.

    Y is not a neighbor of X, so it is not enough to look at the neighbors of X.
    """

    x, v, y, z, latent = range(5)
    adj_mat = np.zeros((5, 5), dtype=bool)
    for parent, child in [(y, v), (latent, v), (latent, x), (z, x)]:
        adj_mat[parent, child] = True

    truth = GroundTruth(adj_mat, num_observed=4)
    assert_markov_boundaries_stay_correct(_LMarvel(truth.ci_test, truth.data, truth.find_mb), truth)


def test_removability_is_only_checked_again_when_the_markov_boundary_changes():
    np.random.seed(2308)
    data = gen_gaussian_data(gen_er_dag_adj_mat(15, 0.3), 150)
    learner = LEARNERS["rsl_w"](fisher_z, data)
    is_removable = learner.is_removable
    checks = []

    def recorded_is_removable(var):
        checks.append((var, *learner.get_markov_boundary(var)))
        return is_removable(var)

    learner.is_removable = recorded_is_removable
    learner.run()
    assert len(checks) == len(set(checks))


def test_queues_contain_every_variable_whose_markov_boundary_changed():
    """On real data, a neighbor of the removed variable may no longer be in its Markov boundary."""

    np.random.seed(2308)
    for _ in range(30):
        learner = _Marvel(
            partial(fisher_z, significance_level=0.05), gen_gaussian_data(gen_er_dag_adj_mat(10, 0.4), 100)
        )
        find_removable = learner.find_removable

        def checked_find_removable(learner=learner, find_removable=find_removable):
            for var in np.flatnonzero(learner.is_remaining).tolist():
                assert (len(learner.get_markov_boundary(var)), var) in learner.by_size
            return find_removable()

        learner.find_removable = checked_find_removable
        learner.run()


def test_removability_is_checked_again_when_a_variable_leaves_the_markov_boundary():
    edges = [(0, 8), (1, 8), (2, 1), (2, 4), (2, 6), (2, 7), (2, 8), (3, 4), (3, 6), (3, 7), (5, 4), (7, 1)]
    truth = GroundTruth(nx.to_numpy_array(nx.DiGraph(edges), nodelist=range(9)))
    learned = rsl_w.learn_and_get_skeleton(truth.ci_test, truth.data, 3, truth.find_mb)
    assert nx.utils.graphs_equal(learned, truth.skeleton)


@pytest.mark.parametrize("name", LEARNERS)
def test_markov_boundary_matrix_can_have_any_type_and_is_not_modified(name):
    np.random.seed(2308)
    data = gen_gaussian_data(gen_er_dag_adj_mat(12, 0.2), 200)
    markov_boundaries = compute_mb_gaussian(data.to_numpy())
    expected = LEARNERS[name](fisher_z, data, compute_mb_gaussian)
    expected.run()

    for dtype in (bool, int, float):
        given = markov_boundaries.astype(dtype)
        learner = LEARNERS[name](fisher_z, data, lambda _: given)
        learner.run()
        assert nx.utils.graphs_equal(learner.skeleton, expected.skeleton)
        assert np.array_equal(given, markov_boundaries)


def test_markov_boundary_matrix_must_be_symmetric():
    with pytest.raises(ValueError, match="symmetric"):
        _Marvel(fisher_z, np.eye(5, 3), lambda _: np.triu(np.ones((3, 3)), k=1))


@pytest.mark.parametrize("name", LEARNERS)
def test_every_variable_is_removed_once_when_none_is_removable(name):
    """No DAG has the independencies of an undirected cycle of four variables, so no variable is removable."""

    cycle = nx.cycle_graph(4)

    def ci_test(x, y, cond_set, data):
        return not cycle.has_edge(x, y) and len(cond_set) > 0

    def find_mb(data):
        return nx.to_numpy_array(cycle, dtype=bool)

    learner = LEARNERS[name](ci_test, np.zeros((1, 4)), find_mb)
    assert not any(learner.is_removable(var) for var in range(4))

    learner = LEARNERS[name](ci_test, np.zeros((1, 4)), find_mb)
    assert sorted(learner.run()) == [0, 1, 2, 3]
    assert nx.utils.graphs_equal(learner.skeleton, cycle)


@pytest.mark.parametrize("name", ALGORITHMS)
def test_independent_variables_give_an_empty_graph(name):
    data = np.random.default_rng(0).normal(size=(1000, 6))
    learned = ALGORITHMS[name](lambda x, y, z, d: fisher_z(x, y, z, d, significance_level=1e-6), data)
    assert set(learned.nodes) == set(range(6))
    assert learned.number_of_edges() == 0


@pytest.mark.parametrize("ci_test", [fisher_z, lambda x, y, z, data: fisher_z(x, y, z, data)])
def test_fewer_samples_than_variables(ci_test):
    np.random.seed(2308)
    adj_mat = gen_er_dag_adj_mat(60, 1 / 60)
    learned = rsl_d.learn_and_get_skeleton(ci_test, gen_gaussian_data(adj_mat, 50))
    assert f1_score_edges(nx.from_numpy_array(adj_mat, create_using=nx.Graph), learned) > 0.8


def test_just_enough_samples_for_total_conditioning():
    """Total conditioning alone finds almost nothing with only a few more samples than variables."""

    np.random.seed(2308)
    f1_scores = []
    for num_samples in np.repeat([40, 42, 43, 44, 60, 79, 80], 5):
        adj_mat = gen_er_dag_adj_mat(40, 1 / 40)
        learned = rsl_d.learn_and_get_skeleton(fisher_z, gen_gaussian_data(adj_mat, num_samples))
        f1_scores.append(f1_score_edges(nx.from_numpy_array(adj_mat, create_using=nx.Graph), learned))
    assert np.reshape(f1_scores, (-1, 5)).mean(axis=1).min() > 0.8


@pytest.mark.parametrize("name", ALGORITHMS)
def test_automatic_ci_test(name, capsys):
    learned = ALGORITHMS[name]("auto", gen_mixed_data())
    assert nx.utils.edges_equal(learned.edges, [("x", "z"), ("y", "z"), ("z", "w")])
    assert capsys.readouterr().out.startswith("Chosen CI test: additive_regression with significance level 0.01")


@pytest.mark.parametrize("name", ALGORITHMS)
def test_perfect_ci_test_does_not_look_at_the_data(name):
    """Also not for the Markov boundaries, which come from the data if the user passes any other function."""

    adj_mat = nx.to_numpy_array(nx.DiGraph([(0, 2), (1, 2), (2, 3), (3, 4)]), nodelist=range(5))
    learned = ALGORITHMS[name](get_perfect_ci_test(adj_mat), np.random.normal(size=(20, 5)))
    assert nx.utils.edges_equal(learned.edges, [(0, 2), (1, 2), (2, 3), (3, 4)])


def test_lists_as_data():
    with pytest.raises(TypeError, match="must be a pandas DataFrame or a numpy array"):
        rsl_d.learn_and_get_skeleton(fisher_z, [[1, 2], [3, 4], [5, 7]])


def test_name_of_ci_test():
    data = np.random.default_rng(0).integers(0, 2, size=(200, 3))
    data[:, 2] = data[:, 0] | data[:, 1]
    for name in CI_TESTS:
        assert nx.utils.edges_equal(rsl_d.learn_and_get_skeleton(name, data).edges, [(0, 2), (1, 2)])
    with pytest.raises(ValueError, match="one of .*'auto', 'fisher_z'"):
        rsl_d.learn_and_get_skeleton("fisher", data)

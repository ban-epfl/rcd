"""Tests of the CPDAGs that the algorithms return."""

import networkx as nx
import numpy as np
import pandas as pd
import pytest

from ground_truth import find_cpdag, gen_mixed_data, random_graphs
from rcd import marvel, rol_hc, rsl_d, rsl_w
from rcd.utilities.ci_tests import additive_regression, fisher_z
from rcd.utilities.data_graph_generation import gen_er_dag_adj_mat, gen_gaussian_data
from rcd.utilities.orientation import _find_dag, dag_to_cpdag, orient_skeleton
from rcd.utilities.utils import get_clique_number

ALGORITHMS = {
    "rsl_d": (rsl_d, {}),
    "rsl_w": (rsl_w, {"clique_num": 3}),
    "marvel": (marvel, {}),
    "rol_hc": (rol_hc, {"max_iters": 5, "max_swaps": 3}),
}


def record_calls(ci_test):
    """Return a CI test that gives the same answers, and the list in which it writes down the questions."""

    calls = []

    def recorded_ci_test(x, y, cond_set, data):
        calls.append((x, y, tuple(cond_set)))
        return ci_test(x, y, cond_set, data)

    return recorded_ci_test, calls


def orient(skeleton, v_structures, ci_test=lambda x, y, cond_set: False):
    """Orient a skeleton with separating sets that say that exactly these ``(x, z, y)`` are v-structures."""

    def get_sep_set(x, y):
        return {z for z in skeleton if (x, z, y) not in v_structures and (y, z, x) not in v_structures}

    return orient_skeleton(skeleton, get_sep_set, ci_test)


@pytest.mark.parametrize("name", ALGORITHMS)
def test_exact_with_a_perfect_ci_test(name):
    module, arguments = ALGORITHMS[name]
    num_graphs = 0
    for edge_prob in (0.25, 0.4):
        for truth in random_graphs(40, num_vars=7, edge_prob=edge_prob):
            if name in ("rsl_d", "rol_hc") and truth.has_diamond():
                continue
            if name == "rsl_w":
                arguments = {"clique_num": get_clique_number(truth.skeleton)}
            learned = module.learn_and_get_cpdag(
                truth.ci_test, truth.data, find_markov_boundary_matrix_fun=truth.find_mb, **arguments
            )
            assert nx.utils.graphs_equal(learned, find_cpdag(truth.dag))
            learned = module.learn_and_get_cpdag(truth.prepare_fast_ci_test(), truth.data, **arguments)
            assert nx.utils.graphs_equal(learned, find_cpdag(truth.dag))
            num_graphs += 1
    assert num_graphs > 40


@pytest.mark.parametrize("name", ALGORITHMS)
def test_same_skeleton_as_without_directions(name):
    module, arguments = ALGORITHMS[name]
    np.random.seed(2308)
    for _ in range(5):
        data = gen_gaussian_data(gen_er_dag_adj_mat(10, 0.3), 100)
        ci_test, calls = record_calls(fisher_z)
        cpdag = module.learn_and_get_cpdag(ci_test, data, **arguments)
        ci_test, calls_for_skeleton = record_calls(fisher_z)
        skeleton = module.learn_and_get_skeleton(ci_test, data, **arguments)

        assert calls[: len(calls_for_skeleton)] == calls_for_skeleton
        for x, y, cond_set in calls[len(calls_for_skeleton) :]:
            assert len(cond_set) <= 1 and not skeleton.has_edge(x, y)
        assert nx.utils.graphs_equal(cpdag.to_undirected(), skeleton)
        assert list(cpdag) == list(range(10))


@pytest.mark.parametrize("name", ALGORITHMS)
def test_with_gaussian_data(name):
    module, arguments = ALGORITHMS[name]
    np.random.seed(2308)
    num_wrong, num_edges = 0, 0
    for _ in range(5):
        adj_mat = gen_er_dag_adj_mat(12, 0.15)
        data = gen_gaussian_data(adj_mat, 2000)
        learned = nx.to_numpy_array(module.learn_and_get_cpdag(fisher_z, data, **arguments))
        true = nx.to_numpy_array(dag_to_cpdag(nx.from_numpy_array(adj_mat, create_using=nx.DiGraph)))

        is_wrong = learned != true
        num_wrong += np.triu(is_wrong | is_wrong.T).sum()
        num_edges += adj_mat.sum()
    assert num_wrong < 0.2 * num_edges


@pytest.mark.parametrize("ci_test", ["auto", additive_regression])
@pytest.mark.parametrize("name", ALGORITHMS)
def test_with_numbers_and_text(name, ci_test):
    module, arguments = ALGORITHMS[name]
    cpdag = module.learn_and_get_cpdag(ci_test, gen_mixed_data(), **arguments)
    assert set(cpdag.edges) == {("x", "z"), ("y", "z"), ("z", "w")}


def test_cpdag_of_a_dag():
    for edge_prob in (0.2, 0.4, 0.6):
        for truth in random_graphs(40, num_vars=6, edge_prob=edge_prob):
            assert nx.utils.graphs_equal(dag_to_cpdag(truth.dag), find_cpdag(truth.dag))


def test_cpdag_keeps_names_but_no_weights():
    weights = pd.DataFrame([[0, 0, 2.5], [0, 0, 1.5], [0, 0, 0]], index=list("abc"), columns=list("abc"))
    cpdag = dag_to_cpdag(nx.from_pandas_adjacency(weights, create_using=nx.DiGraph))
    assert list(cpdag.edges(data=True)) == [("a", "c", {}), ("b", "c", {})]


def test_contradictory_tests_still_give_a_valid_cpdag():
    rng = np.random.default_rng(2308)
    for _ in range(100):
        skeleton = nx.gnp_random_graph(6, 0.5, seed=int(rng.integers(10**6)))
        sep_sets = {frozenset(pair): set(np.flatnonzero(rng.random(6) < 0.5)) for pair in nx.non_edges(skeleton)}
        cpdag = orient_skeleton(
            skeleton, lambda x, y: sep_sets[frozenset((x, y))], lambda x, y, cond_set: rng.random() < 0.5
        )

        dag = _find_dag(cpdag)
        assert nx.is_directed_acyclic_graph(dag)
        assert nx.utils.graphs_equal(cpdag, find_cpdag(dag))
        assert nx.utils.graphs_equal(cpdag.to_undirected(), skeleton)


def test_the_v_structure_that_contradicts_the_fewest_others_is_kept():
    """0 -> 1 <- 2 contradicts the two v-structures 1 -> 2 <- 3 and 1 -> 2 <- 4, which only contradict one each."""

    skeleton = nx.Graph([(0, 1), (1, 2), (2, 3), (2, 4)])
    cpdag = orient(skeleton, [(0, 1, 2), (1, 2, 3), (1, 2, 4), (3, 2, 4)])
    assert set(cpdag.edges) == {(0, 1), (1, 0), (1, 2), (3, 2), (4, 2)}


def test_v_structure_with_weak_effects():
    """The separating sets say that 0 and 1 are independent given 2 and 3, but they are dependent given only 2."""

    skeleton = nx.Graph([(0, 2), (1, 2), (2, 3)])
    cpdag = orient(skeleton, [], ci_test=lambda x, y, cond_set: {x, y} == {0, 1} and not cond_set)
    assert set(cpdag.edges) == {(0, 2), (1, 2), (2, 3)}


def test_no_v_structure_when_the_tests_find_no_dependence():
    """In 0 -> 1 -> 2 with weak effects, 0 and 2 look independent whether we condition on 1 or not."""

    cpdag = orient(nx.path_graph(3), [], ci_test=lambda x, y, cond_set: True)
    assert set(cpdag.edges) == {(0, 1), (1, 0), (1, 2), (2, 1)}


def test_a_cycle_without_v_structures_gets_one():
    """Every DAG with this skeleton has a v-structure, so the tests that found none must be wrong."""

    cpdag = orient(nx.cycle_graph(4), [])
    assert sum(cpdag.in_degree(v) == 2 and cpdag.out_degree(v) == 0 for v in cpdag) == 1
    assert cpdag.number_of_edges() == 2 + 2 * 2

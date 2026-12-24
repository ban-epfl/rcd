"""Tests of the edge directions that are improved with a score."""

from functools import partial
from itertools import product

import networkx as nx
import numpy as np
import pytest

from ground_truth import random_graphs
from rcd import marvel, rol_hc, rsl_d, rsl_w
from rcd.prepared_ci_test import PreparedCiTest, prepare_ci_test
from rcd.utilities.ci_tests import chi_square, fisher_z, g_sq
from rcd.utilities.data_graph_generation import gen_er_dag_adj_mat, gen_gaussian_data
from rcd.utilities.directions import _DirectionSearch, improve_directions
from rcd.utilities.orientation import dag_to_cpdag


def gaussian_data(dag, num_samples):
    adj_mat = nx.to_numpy_array(dag, nodelist=range(len(dag)))
    return gen_gaussian_data(adj_mat, num_samples, return_numpy=True)


def discrete_data(dag, num_samples):
    """Each variable has three values. It often has the value of one of its parents, and is otherwise random."""

    data = np.random.randint(3, size=(num_samples, len(dag)))
    for var in nx.topological_sort(dag):
        for parent in dag.pred[var]:
            is_copied = np.random.random(num_samples) < 0.4
            data[is_copied, var] = data[is_copied, parent]
    return data


def gaussian_score(data, var, parents):
    """Twice the log-likelihood of a linear regression, without the constants."""

    data = data - data.mean(axis=0)
    residuals = data[:, var] - data[:, parents] @ np.linalg.lstsq(data[:, parents], data[:, var])[0]
    return -len(data) * np.log(residuals.var())


def discrete_score(data, var, parents):
    """The AIC, as in the textbook."""

    log_likelihood, num_parameters = 0, 0
    for values in product(range(3), repeat=len(parents)):
        counts = np.bincount(data[(data[:, parents] == values).all(axis=1), var], minlength=3)
        log_likelihood += sum(count * np.log(count / counts.sum()) for count in counts if count)
        num_parameters += 2
    return 2 * log_likelihood - 2 * num_parameters


KINDS = {
    "gaussian": (fisher_z, gaussian_data, gaussian_score),
    "discrete": (g_sq, discrete_data, discrete_score),
}


@pytest.mark.parametrize("kind", KINDS)
def test_score(kind):
    ci_test, make_data, score = KINDS[kind]
    np.random.seed(2308)
    data = make_data(nx.DiGraph([(0, 2), (1, 2), (2, 3), (2, 4)]), 2000)
    prepared = prepare_ci_test(ci_test, 2 * data)  # discrete data can also have the values 0, 2 and 4
    for parents in ([], [0], [4, 1]):
        gains = prepared._parent_gains(2, parents, [3])
        assert gains == pytest.approx(score(data, 2, [*parents, 3]) - score(data, 2, parents), abs=1e-3)


@pytest.mark.parametrize("kind", KINDS)
def test_finds_a_better_dag_with_the_same_edges(kind):
    ci_test, make_data, score = KINDS[kind]
    np.random.seed(2308)
    rng = np.random.default_rng(2308)
    num_improved, num_exact = 0, 0
    for truth in random_graphs(20, num_vars=8, edge_prob=0.3):
        data = make_data(truth.dag, 5000)

        def total(dag):
            return sum(score(data, var, list(dag.pred[var])) for var in dag)

        position = rng.permutation(8)
        start = nx.empty_graph(8, create_using=nx.DiGraph)
        start.add_edges_from((a, b) if position[a] < position[b] else (b, a) for a, b in truth.skeleton.edges)
        dag = prepare_ci_test(ci_test, data).improve_directions(start)

        assert nx.is_directed_acyclic_graph(dag)
        assert nx.utils.graphs_equal(dag.to_undirected(), truth.skeleton)
        is_changed = set(dag.edges) != set(start.edges)
        assert not is_changed or total(dag) > total(start) + np.log(5000)
        num_improved += is_changed
        num_exact += nx.utils.graphs_equal(dag_to_cpdag(dag), dag_to_cpdag(truth.dag))
    assert num_improved >= 15 and num_exact >= 17


def test_the_true_dag_stays_as_it_is():
    """Each variable depends on its parents and on its own noise, and every combination of the noises occurs once."""

    noises = np.array(list(product(range(4), repeat=5)))
    for truth in random_graphs(30, num_vars=5, edge_prob=0.4):
        data = np.zeros_like(noises)
        for var in nx.topological_sort(truth.dag):
            weighted_sum = data[:, list(truth.dag.pred[var])] @ np.arange(1, truth.dag.in_degree(var) + 1)
            data[:, var] = (weighted_sum + noises[:, var]) % 6 // 2
        prepared = prepare_ci_test(chi_square, np.tile(data, (20, 1)))
        assert set(prepared.improve_directions(truth.dag).edges) == set(truth.dag.edges)


def test_reverses_several_edges_together():
    """Variables 0, 1 and 2 are causes of 3. Reversing only one of the edges 3 -> 0, 3 -> 1 and 3 -> 2 has no effect on
    the score."""

    causes = [(0, 3), (1, 3), (2, 3)]
    np.random.seed(2308)
    prepared = prepare_ci_test(fisher_z, gaussian_data(nx.DiGraph(causes), 1000))
    effects = nx.DiGraph([(3, 0), (3, 1), (3, 2)])
    assert set(prepared.improve_directions(effects).edges) == set(causes)
    assert set(prepared.improve_directions(effects, fixed=[(3, 1)]).edges) == {(0, 3), (3, 1), (2, 3)}


def test_descendants_without_paths_through_the_variable():
    dag = nx.DiGraph([(0, 1), (1, 2), (0, 3), (3, 4), (1, 4), (4, 5)])
    search = _DirectionSearch(dag, parent_gains=None, min_gain=1, fixed=())
    # 2 is only a descendant of 0 because of 1, and 5 comes after 1 and all its neighbors
    assert search.find_descendants(1, [0, 2, 4]) == {0: {3, 4}, 2: set(), 4: set()}


def test_parents_of_one_variable():
    """Variables 0, 1 and 3 are causes of 2, and 0 is also a cause of 1. We start with 0, 1 and 3 as effects of 2."""

    np.random.seed(2308)
    prepared = prepare_ci_test(fisher_z, gaussian_data(nx.DiGraph([(0, 1), (0, 2), (1, 2), (3, 2)]), 1000))
    start = nx.DiGraph([(2, 0), (2, 1), (0, 1), (2, 3)])
    search = _DirectionSearch(start, prepared._parent_gains, min_gain=1, fixed=())
    descendants = search.find_descendants(2, [0, 1, 3])
    assert descendants == {0: {1}, 1: set(), 3: set()}
    assert search.find_better_parents(2, [0, 1, 3], descendants) == {0, 1, 3}


def test_fixed_edges_are_not_reversed():
    np.random.seed(2308)
    num_reversed = 0
    for truth in random_graphs(20, num_vars=8, edge_prob=0.3):
        prepared = prepare_ci_test(fisher_z, gaussian_data(truth.dag, 1000))
        start = nx.DiGraph((min(edge), max(edge)) for edge in truth.dag.edges)
        fixed = list(start.edges)[::2]
        dag = prepared.improve_directions(start, fixed)
        assert nx.is_directed_acyclic_graph(dag)
        assert set(fixed) <= set(dag.edges)
        num_reversed += len(set(start.edges) - set(dag.edges))
        assert set(prepared.improve_directions(start, start.edges).edges) == set(start.edges)
    assert num_reversed > 20


@pytest.mark.parametrize(
    "kind, module, arguments",
    [
        ("gaussian", rsl_d, {}),
        ("gaussian", rsl_w, {"clique_num": 3}),
        ("gaussian", marvel, {}),
        ("gaussian", rol_hc, {"max_iters": 10, "max_swaps": 5}),
        ("discrete", rsl_d, {}),
    ],
)
def test_fewer_mistakes_than_without_a_score(kind, module, arguments):
    ci_test, make_data, _ = KINDS[kind]
    np.random.seed(2308)
    num_wrong = {False: 0, True: 0}
    for _ in range(3):
        dag = nx.from_numpy_array(gen_er_dag_adj_mat(60, 0.08), create_using=nx.DiGraph)
        data = make_data(dag, 5000)
        for use_score in num_wrong:
            learned = module.learn_and_get_cpdag(
                partial(ci_test, significance_level=0.001), data, use_score=use_score, **arguments
            )
            is_wrong = nx.to_numpy_array(learned) != nx.to_numpy_array(dag_to_cpdag(dag))
            num_wrong[use_score] += np.triu(is_wrong | is_wrong.T).sum()
    assert num_wrong[True] < 0.9 * num_wrong[False], num_wrong


@pytest.mark.parametrize("kind", KINDS)
def test_weak_effects_in_a_chain_do_not_get_directions(kind):
    """The effects are so weak that a graph with a common effect often fits a little better than the true one."""

    chain = nx.path_graph(8, create_using=nx.DiGraph)
    rng = np.random.default_rng(2308)
    num_changed, num_tempting = 0, 0
    for _ in range(20):
        data = rng.normal(size=(300, 8))
        for var in range(1, 8):
            data[:, var] += 0.2 * data[:, var - 1]
        prepared = prepare_ci_test(KINDS[kind][0], data if kind == "gaussian" else (data > 0).astype(int))
        num_changed += set(prepared.improve_directions(chain).edges) != set(chain.edges)
        without_limit = improve_directions(chain, prepared._parent_gains, min_gain=1e-6)
        num_tempting += set(without_limit.edges) != set(chain.edges)
    assert num_changed <= 1 and num_tempting >= 10


def test_small_tables_are_not_used():
    """The table of the first three variables has 27 cells, so it needs 135 samples. Variable 3 has too many values."""

    data = np.random.default_rng(2308).integers(3, size=(135, 4))
    data[:, 2] = (data[:, 0] + data[:, 1]) // 2
    data[:, 3] = np.arange(135)
    dag = nx.DiGraph([(2, 0), (2, 1)])
    assert set(prepare_ci_test(g_sq, data).improve_directions(dag).edges) == {(0, 2), (1, 2)}
    assert set(prepare_ci_test(g_sq, data[1:]).improve_directions(dag).edges) == set(dag.edges)
    dag.add_edge(2, 3)
    assert set(prepare_ci_test(g_sq, data).improve_directions(dag).edges) == {(0, 2), (1, 2), (2, 3)}


def test_linearly_dependent_variables():
    np.random.seed(2308)
    data = gaussian_data(nx.DiGraph([(0, 2), (1, 2)]), 100)
    data = np.column_stack([data, data[:, 2], data[:, 0] + data[:, 1]])
    dag = nx.DiGraph([(2, 0), (2, 1), (2, 3), (3, 4), (2, 4)])
    assert nx.is_directed_acyclic_graph(prepare_ci_test(fisher_z, data).improve_directions(dag))


def test_other_ci_tests_have_no_score():
    np.random.seed(2308)
    data = gen_gaussian_data(gen_er_dag_adj_mat(12, 0.3), 200)

    def my_ci_test(x, y, cond_set, data):
        return fisher_z(x, y, cond_set, data)

    assert type(prepare_ci_test(my_ci_test, data)) is PreparedCiTest
    cpdag = rsl_d.learn_and_get_cpdag(my_ci_test, data)
    assert nx.utils.graphs_equal(cpdag, rsl_d.learn_and_get_cpdag(my_ci_test, data, use_score=False))
    assert not nx.utils.graphs_equal(cpdag, rsl_d.learn_and_get_cpdag(fisher_z, data))

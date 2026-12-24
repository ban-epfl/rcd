"""Tests of the edge directions that are improved with a score."""

from functools import partial
from itertools import combinations, permutations, product

import networkx as nx
import numpy as np
import pandas as pd
import pytest
from scipy import special, stats

from ground_truth import random_graphs
from rcd import marvel, rol_hc, rsl_d, rsl_w
from rcd.prepared_ci_test import PreparedCiTest, prepare_ci_test
from rcd.utilities.ci_tests import additive_regression, chi_square, fisher_z, g_sq
from rcd.utilities.data_graph_generation import gen_er_dag_adj_mat, gen_gaussian_data
from rcd.utilities.directions import _DirectionSearch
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


def curved_data(dag, num_samples):
    """The effects are U-shapes and steps."""

    data = np.random.normal(size=(num_samples, len(dag)))
    for var in nx.topological_sort(dag):
        for parent in dag.pred[var]:
            x = data[:, parent]
            data[:, var] += np.abs(x) if np.random.random() < 0.5 else np.tanh(2 * x)
        data[:, var] /= data[:, var].std()
    return data


def gaussian_fit(data, var, parents):
    """Twice the log-likelihood of a linear regression, without the constants, and the number of coefficients.

    The k-th coefficient counts as n / (n - k - 1), for n samples.
    """

    data = data - data.mean(axis=0)
    residuals = data[:, var] - data[:, parents] @ np.linalg.lstsq(data[:, parents], data[:, var])[0]
    num_parameters = sum(len(data) / (len(data) - k - 1) for k in range(1, len(parents) + 1))
    return np.array([-len(data) * np.log(residuals.var()), num_parameters])


def discrete_fit(data, var, parents):
    """Twice the log-likelihood and the number of free probabilities, as in the textbook."""

    log_likelihood, num_parameters = 0, 0
    for values in product(range(3), repeat=len(parents)):
        counts = np.bincount(data[(data[:, parents] == values).all(axis=1), var], minlength=3)
        log_likelihood += sum(count * np.log(count / counts.sum()) for count in counts if count)
        num_parameters += 2
    return np.array([2 * log_likelihood, num_parameters])


def additive_fit(data, var, parents):
    """The same as ``gaussian_fit``, but each variable is a block of four columns."""

    ranks = (stats.rankdata(data, axis=0) - 0.5) / len(data)
    blocks = np.stack([data, stats.norm.ppf(ranks), ranks, ranks**2], axis=2)
    blocks = (blocks - blocks.mean(axis=0)) / blocks.std(axis=0)
    given = blocks[:, parents].reshape(len(data), -1)
    residuals = blocks[:, var] - given @ np.linalg.lstsq(given, blocks[:, var])[0]
    dof = len(data) - 1 - np.arange(4 * len(parents))
    num_parameters = len(data) * (special.digamma(dof / 2) - special.digamma(dof / 2 - 2)).sum()
    return np.array([-len(data) * np.linalg.slogdet(np.cov(residuals.T))[1], num_parameters])


KINDS = {
    "gaussian": (fisher_z, gaussian_data, gaussian_fit),
    "discrete": (g_sq, discrete_data, discrete_fit),
    "additive": (additive_regression, curved_data, additive_fit),
}


@pytest.mark.parametrize("kind", KINDS)
def test_parent_gains(kind):
    ci_test, make_data, fit = KINDS[kind]
    np.random.seed(2308)
    data = make_data(nx.DiGraph([(0, 2), (1, 2), (2, 3), (2, 4)]), 2000)
    prepared = prepare_ci_test(ci_test, 2 * data)  # discrete data can also have the values 0, 2 and 4
    for parents in ([], [0], [4, 1]):
        gain = prepared._parent_gains(2, parents, [3])[:, 0]
        assert gain == pytest.approx(fit(data, 2, [*parents, 3]) - fit(data, 2, parents), abs=1e-3)


@pytest.mark.parametrize("kind", KINDS)
def test_finds_a_better_dag_with_the_same_edges(kind):
    ci_test, make_data, fit = KINDS[kind]
    np.random.seed(2308)
    rng = np.random.default_rng(2308)
    num_improved, num_exact = 0, 0
    for truth in random_graphs(20, num_vars=8, edge_prob=0.3):
        data = make_data(truth.dag, 5000)

        def score(dag):
            log_likelihood, num_parameters = sum(fit(data, var, list(dag.pred[var])) for var in dag)
            return log_likelihood - num_parameters

        position = rng.permutation(8)
        start = nx.empty_graph(8, create_using=nx.DiGraph)
        start.add_edges_from((a, b) if position[a] < position[b] else (b, a) for a, b in truth.skeleton.edges)
        prepared = prepare_ci_test(ci_test, data)
        dag = prepared.improve_directions(start)

        assert nx.is_directed_acyclic_graph(dag)
        assert set(prepared.improve_directions(dag).edges) == set(dag.edges)
        assert nx.utils.graphs_equal(dag.to_undirected(), truth.skeleton)
        is_changed = set(dag.edges) != set(start.edges)
        assert not is_changed or score(dag) > score(start) + np.log(5000)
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
    dag = nx.DiGraph([(0, 1), (1, 2), (0, 3), (3, 4), (1, 4), (4, 5), (1, 5)])
    search = _DirectionSearch(dag, parent_gains=None, num_samples=100, fixed=())
    assert [search.find_descendants(u, var=1) for u in (0, 2, 4, 5)] == [{4, 5}, set(), {5}, set()]
    search = _DirectionSearch(dag, parent_gains=None, num_samples=100, fixed=[(2, 6), (6, 4), (0, 7), (7, 1)])
    assert [search.find_descendants(u, var=1) for u in (0, 2, 4, 5)] == [{4, 5, 7}, {4, 5}, {5}, set()]


def test_parents_of_one_variable():
    """Variables 0, 1 and 3 are causes of 2, and 0 is also a cause of 1. We start with 0, 1 and 3 as effects of 2."""

    np.random.seed(2308)
    prepared = prepare_ci_test(fisher_z, gaussian_data(nx.DiGraph([(0, 1), (0, 2), (1, 2), (3, 2)]), 1000))
    start = nx.DiGraph([(2, 0), (2, 1), (0, 1), (2, 3)])
    assert _DirectionSearch(start, prepared._parent_gains, 1000, fixed=()).find_better_parents(2) == {0, 1, 3}


def test_one_better_parent():
    """The truth is 3 -> 2 -> 1 -> 0. At the start, 2 is an effect of 1. The effect 0 should not become a cause, too."""

    np.random.seed(2308)
    prepared = prepare_ci_test(fisher_z, gaussian_data(nx.DiGraph([(3, 2), (2, 1), (1, 0)]), 1000))
    start = nx.DiGraph([(3, 2), (1, 2), (1, 0)])
    assert _DirectionSearch(start, prepared._parent_gains, 1000, fixed=()).find_better_parents(1) == {2}


def test_true_children_do_not_hide_common_effects():
    """Variable 3 is a common effect of 1 and 2, and a cause of 0. The order of the columns has no influence."""

    np.random.seed(2308)
    data = gaussian_data(nx.DiGraph([(1, 3), (2, 3), (3, 0)]), 5000)
    for order in permutations(range(4)):
        dag = prepare_ci_test(fisher_z, data[:, order]).improve_directions(
            nx.DiGraph([(order.index(3), order.index(effect)) for effect in range(3)])
        )
        assert {(order[a], order[b]) for a, b in dag.edges} == {(1, 3), (2, 3), (3, 0)}


def test_looks_again_at_everything_around_a_change():
    """If an edge is reversed, there can also be better parents for the other neighbors of its other end."""

    truth = nx.DiGraph([(0, 2), (0, 3), (1, 2), (1, 4), (2, 4), (3, 4)])
    start = nx.DiGraph([(0, 2), (0, 3), (1, 2), (1, 4), (4, 2), (4, 3)])
    np.random.seed(372)
    dag = prepare_ci_test(fisher_z, gaussian_data(truth, 1000)).improve_directions(start)
    assert nx.utils.graphs_equal(dag_to_cpdag(dag), dag_to_cpdag(truth))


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


def test_no_indirect_causes_that_fixed_excludes():
    """The truth is 0 -> 2 <- 1 and 2 -> 3, and the search starts with 2 as the cause of all others."""

    np.random.seed(2308)
    prepared = prepare_ci_test(fisher_z, gaussian_data(nx.DiGraph([(0, 2), (1, 2), (2, 3)]), 1000))
    start = nx.DiGraph([(2, 0), (2, 1), (2, 3)])
    assert set(prepared.improve_directions(start).edges) == {(0, 2), (1, 2), (2, 3)}
    # if 0 cannot be a cause of 3, then either 2 is no effect of 0, or 3 is no effect of 2
    for fixed in ([(3, 0)], [(3, "an event in between"), ("an event in between", 0)]):
        dag = prepared.improve_directions(start, fixed)
        assert set(dag) == set(range(4)) and not nx.has_path(dag, 0, 3)


def test_two_parents_are_found_next_to_a_fixed_one():
    """Variable 0 says if the sum of 1, 2 and 3 is odd, so two of them alone say nothing. Variable 4 is an effect."""

    rng = np.random.default_rng(2308)
    start = nx.DiGraph([(1, 0), (0, 2), (0, 3), (0, 4)])
    for _ in range(20):
        causes = rng.integers(2, size=(1000, 3))
        var = (causes.sum(axis=1) + (rng.random(1000) < 0.1)) % 2
        effect = (var + (rng.random(1000) < 0.1)) % 2
        prepared = prepare_ci_test(g_sq, np.column_stack([var, causes, effect]))
        assert _DirectionSearch(start, prepared._parent_gains, 1000, fixed=[(1, 0)]).find_better_parents(0) == {1, 2, 3}


@pytest.mark.parametrize(
    "kind, module, arguments",
    [
        ("gaussian", rsl_d, {}),
        ("gaussian", rsl_w, {"clique_num": 3}),
        ("gaussian", marvel, {}),
        ("gaussian", rol_hc, {"max_iters": 10, "max_swaps": 5}),
        ("discrete", rsl_d, {}),
        ("additive", rsl_d, {}),
    ],
)
def test_fewer_mistakes_than_without_a_score(kind, module, arguments):
    ci_test, make_data, _ = KINDS[kind]
    np.random.seed(2308)
    num_wrong = {False: 0, True: 0}
    num_vars, num_samples = (30, 1000) if kind == "additive" else (60, 5000)  # it is much slower
    for _ in range(3):
        dag = nx.from_numpy_array(gen_er_dag_adj_mat(num_vars, 0.08), create_using=nx.DiGraph)
        data = make_data(dag, num_samples)
        for use_score in num_wrong:
            learned = module.learn_and_get_cpdag(
                partial(ci_test, significance_level=0.001), data, use_score=use_score, **arguments
            )
            is_wrong = nx.to_numpy_array(learned) != nx.to_numpy_array(dag_to_cpdag(dag))
            num_wrong[use_score] += np.triu(is_wrong | is_wrong.T).sum()
    assert num_wrong[True] < 0.95 * num_wrong[False], num_wrong


@pytest.mark.parametrize("strength", [0, 0.15])
def test_common_effects_of_variables_with_many_values_stay(strength):
    """A common effect has 125 parameters more here than a common cause. That is no reason to prefer the common cause,
    and neither is noise."""

    rng = np.random.default_rng(2308)
    dag = nx.DiGraph([(0, 2), (1, 2)])
    for _ in range(20):
        data = rng.integers(6, size=(8000, 3))
        for cause in dag.pred[2]:
            is_copied = rng.random(8000) < strength
            data[is_copied, 2] = data[is_copied, cause]
        assert set(prepare_ci_test(chi_square, data).improve_directions(dag).edges) == set(dag.edges)


def test_common_effects_of_variables_with_rare_values_stay():
    """Most combinations of the values are so rare that they do not need the parameters that they have."""

    rng = np.random.default_rng(2308)
    dag = nx.DiGraph([(0, 2), (1, 2)])
    num_changed = 0
    for _ in range(20):
        data = rng.choice(8, p=[0.65, 0.15, 0.08, 0.05, 0.03, 0.02, 0.01, 0.01], size=(5000, 3))
        copied = rng.choice(3, p=[0.2, 0.2, 0.6], size=5000)
        data[:, 2] = data[np.arange(5000), copied]
        num_changed += set(prepare_ci_test(chi_square, data).improve_directions(dag).edges) != set(dag.edges)
    assert num_changed <= 5


def test_finds_weak_common_effects():
    rng = np.random.default_rng(2308)
    num_found = 0
    for _ in range(20):
        data = rng.normal(size=(1000, 3))
        data[:, 2] += 0.4 * (data[:, 0] + data[:, 1])
        dag = prepare_ci_test(fisher_z, data).improve_directions(nx.DiGraph([(2, 0), (2, 1)]))
        num_found += set(dag.edges) == {(0, 2), (1, 2)}
    assert num_found > 15


@pytest.mark.parametrize("kind", KINDS)
@pytest.mark.parametrize(
    "dag",
    [
        nx.path_graph(8, create_using=nx.DiGraph),
        nx.DiGraph((0, v) for v in range(1, 15)),
        nx.DiGraph([(15, 0), *((0, v) for v in range(1, 15))]),
    ],
)
def test_noise_does_not_create_common_effects(kind, dag):
    """The effects are so weak that a graph with a common effect often fits a little better than the true one."""

    rng = np.random.default_rng(2308)
    num_changed, num_tempting = 0, 0
    for _ in range(20):
        data = rng.normal(size=(500, len(dag)))
        for cause, effect in dag.edges:
            data[:, effect] += 0.25 * data[:, cause]
        prepared = prepare_ci_test(KINDS[kind][0], (data > 0).astype(int) if kind == "discrete" else data)
        num_changed += set(prepared.improve_directions(dag).edges) != set(dag.edges)
        search = _DirectionSearch(dag, prepared._parent_gains, 500, fixed=())
        search.find_improvement = lambda gain, var, changed: gain[0] - 1e-6
        search.run()
        num_tempting += set(search.dag.edges) != set(dag.edges)
    assert num_changed <= 1 and num_tempting >= 10


@pytest.mark.parametrize("num_samples", [40, 100, 500])
@pytest.mark.parametrize("causes", [[], [51]])
def test_many_weak_effects_do_not_become_causes(num_samples, causes):
    """Variable 0 has 50 effects, and together they would explain a lot by chance if they were causes."""

    rng = np.random.default_rng(2308)
    dag = nx.DiGraph([(0, v) for v in range(1, 51)] + [(cause, 0) for cause in causes])
    num_changed = 0
    for _ in range(20):
        data = rng.normal(size=(num_samples, 52))
        data[:, 0] += 0.25 * data[:, causes].sum(axis=1)
        data[:, 1:51] += 0.25 * data[:, :1]
        num_changed += set(prepare_ci_test(fisher_z, data).improve_directions(dag).edges) != set(dag.edges)
    assert num_changed <= 1


def test_many_values_do_not_become_common_effects():
    """With 5 samples per cell, the additional parameters fit the noise about 10% better than with many samples."""

    rng = np.random.default_rng(2308)
    dag = nx.DiGraph([(2, 0), (2, 1)])
    for _ in range(5):
        data = rng.integers(15, size=(5 * 15**3, 3))
        assert set(prepare_ci_test(g_sq, data).improve_directions(dag).edges) == set(dag.edges)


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


def test_unknown_parents_stay_and_others_are_found():
    """The table of variables 2, 3 and 4 is too large to tell whether 4 is a cause or an effect of 2."""

    data = np.random.default_rng(2308).integers(3, size=(500, 5))
    data[:, 2] = (data[:, 0] + data[:, 1]) % 3
    data[:, 3] = np.arange(500) % 135
    dag = prepare_ci_test(g_sq, data).improve_directions(nx.DiGraph([(3, 4), (4, 2), (2, 0), (2, 1)]))
    assert set(dag.edges) == {(3, 4), (4, 2), (0, 2), (1, 2)}


def test_linearly_dependent_variables():
    np.random.seed(2308)
    data = np.random.normal(size=(100, 3))
    data = np.column_stack([data, data[:, 0], data[:, 0] + data[:, 1], data[:, 0]])
    dag = nx.DiGraph(combinations(range(6), 2))
    assert nx.is_directed_acyclic_graph(prepare_ci_test(fisher_z, data).improve_directions(dag))


def test_score_of_additive_regression_is_the_same_for_equivalent_graphs():
    """The effects are not linear and the noise is skewed, but CI tests cannot tell these directions apart."""

    rng = np.random.default_rng(2308)
    x, noise = rng.exponential(size=(2, 1000))
    z = np.where(x > 1, "a", rng.choice(list("bcdefghi"), 1000))
    z[:36] = np.repeat(list("xyz"), 12)  # rare
    data = pd.DataFrame({"x": x, "y": np.where(np.sqrt(x) + noise > 2, "yes", "no"), "z": z})
    prepared = prepare_ci_test(additive_regression, data)
    # values, normal scores, ranks and a U-shape. For categories all but the first, where the rare ones count as one
    assert [len(columns) for columns in prepared.score_columns] == [4, 1, 9]

    gain = prepared._parent_gains
    scores = [gain(b, [], [a]) + gain(c, [], [a]) + gain(c, [a], [b]) for a, b, c in permutations(range(3))]
    assert scores == pytest.approx(np.array([scores[0]] * 6))


def test_score_of_additive_regression_without_effects():
    """Then the number of parameters is by how much the likelihood increases on average."""

    rng = np.random.default_rng(2308)
    gains = []
    for _ in range(300):
        data = pd.DataFrame(rng.normal(size=(100, 3))).assign(category=rng.choice(list("abcdefgh"), 100))
        gains.append(prepare_ci_test(additive_regression, data)._parent_gains(0, [1, 2], [3])[:, 0])
    (log_likelihood, num_parameters), errors = np.mean(gains, axis=0), stats.sem(gains, axis=0)
    assert abs(log_likelihood - num_parameters) < 3 * errors[0]


def test_additive_regression_needs_five_samples_per_column():
    data = np.random.default_rng(2308).normal(size=(60, 4))
    gains = [prepare_ci_test(additive_regression, data[:n])._parent_gains(2, [0], [1, 3]) for n in (59, 60)]
    assert np.isnan(gains[0][0]).all() and np.isfinite(gains[1]).all()


def test_other_ci_tests_have_no_score():
    np.random.seed(2308)
    data = gen_gaussian_data(gen_er_dag_adj_mat(12, 0.3), 200)

    def my_ci_test(x, y, cond_set, data):
        return fisher_z(x, y, cond_set, data)

    assert type(prepare_ci_test(my_ci_test, data)) is PreparedCiTest
    cpdag = rsl_d.learn_and_get_cpdag(my_ci_test, data)
    assert nx.utils.graphs_equal(cpdag, rsl_d.learn_and_get_cpdag(my_ci_test, data, use_score=False))
    assert not nx.utils.graphs_equal(cpdag, rsl_d.learn_and_get_cpdag(fisher_z, data))

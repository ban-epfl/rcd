"""Tests of the search over causal orders."""

from functools import partial
from itertools import permutations

import networkx as nx
import numpy as np
import pandas as pd
import pytest
from test_pag import make_graph

from rcd import _core, rsl_d
from rcd.utilities.ci_tests import fisher_z
from rcd.utilities.data_graph_generation import gen_er_dag_adj_mat, gen_gaussian_data
from rcd.utilities.orientation import dag_to_cpdag
from rcd.utilities.order_search import search_orders


def find_parents(corr, num_samples, price, var, allowed):
    """Add the best parent and later remove the worst one, as long as that improves the BIC."""

    def score(parents):
        weights = np.linalg.solve(corr[np.ix_(parents, parents)], corr[parents, var])
        return num_samples * np.log(1 - weights @ corr[parents, var]) + price * len(parents)

    parents = []
    while longer := [[*parents, u] for u in sorted(allowed) if u not in parents]:
        lowest = min(map(score, longer))
        if lowest >= score(parents):
            break
        parents = next(p for p in longer if score(p) < lowest + 1e-8)  # the first of equally good ones
    while shorter := [[u for u in parents if u != left_out] for left_out in parents]:
        if score(min(shorter, key=score)) > score(parents):
            break
        parents = min(shorter, key=score)
    return parents, score(parents)


def search_slowly(corr, num_samples, price, order):
    """The same search without any savings: it finds the parents of all variables for each place in the order."""

    def find_all_parents(order):
        found = {var: find_parents(corr, num_samples, price, var, order[:i]) for i, var in enumerate(order)}
        return sum(score for _, score in found.values()), order, [set(found[var][0]) for var in range(len(order))]

    best = find_all_parents(order)
    is_better = True
    while is_better:
        is_better = False
        for var in order:
            others = [u for u in best[1] if u != var]
            results = [find_all_parents([*others[:i], var, *others[i:]]) for i in range(len(order))]
            lowest = min(score for score, _, _ in results)
            if lowest < best[0] - 1e-6:  # the first of equally good places, no matter the rounding errors
                best = next(result for result in results if result[0] < lowest + 1e-6)
                is_better = True
    return best


def test_is_the_same_as_a_slow_search():
    num_samples = 1000
    for seed in [*range(15), 26, 55]:  # with 26 and 55, more than two savings in a row have to be right
        np.random.seed(seed)
        corr = np.corrcoef(gen_gaussian_data(gen_er_dag_adj_mat(6, 0.8), num_samples, return_numpy=True), rowvar=False)
        arguments = corr, num_samples, np.log(num_samples), np.random.permutation(6).tolist()
        score, order, parents = _core.search_orders(*arguments)
        slow_score, slow_order, slow_parents = search_slowly(*arguments)
        assert score == pytest.approx(slow_score) and order == slow_order
        assert [set(p) for p in parents] == slow_parents


def test_ties():
    """Variables 0 and 1 explain variable 4 equally well, and which of them is chosen has an influence on the score."""

    vectors = np.array(
        [
            [0.96, 0.28, 0, 0, 0, 0],
            [0.96, -0.28, 0, 0, 0, 0],
            [0.5, -0.7, 0.4, np.sqrt(0.1), 0, 0],
            [0, 0, 0, 0, 1, 0],
            [0.5, 0, 0.28, 0, 0.6, np.sqrt(0.3116)],
        ]
    )
    corr = vectors @ vectors.T
    np.fill_diagonal(corr, 1)
    for order in permutations(range(5)):
        score, new_order, parents = _core.search_orders(corr, 100, 8.338, list(order))
        slow_score, slow_order, slow_parents = search_slowly(corr, 100, 8.338, list(order))
        assert score == pytest.approx(slow_score) and new_order == slow_order
        assert [set(p) for p in parents] == slow_parents


def test_comes_to_an_end_with_many_samples():
    """The score is so large that its rounding errors are, too. Variables 4 and 5 can change places again and again."""

    cov = np.eye(6)
    cov[4:, :4] = cov[:4, 4:] = 1
    cov[4:, 4:] = 4 + 1e-4 + 1e-6 * np.eye(2)
    corr = cov / np.sqrt(np.outer(np.diag(cov), np.diag(cov)))
    np.fill_diagonal(corr, 1)
    _, _, parents = _core.search_orders(corr, 10**9, np.log(10**9) + 2 * np.log(6), list(range(6)))
    assert sum(map(len, parents)) == 9


def test_finds_the_graph():
    adj_mat = gen_er_dag_adj_mat(20, 0.15)
    truth = dag_to_cpdag(nx.from_numpy_array(adj_mat, create_using=nx.DiGraph))
    data = gen_gaussian_data(adj_mat, 20_000)
    learned = rsl_d.learn_and_get_cpdag(partial(fisher_z, significance_level=0.001), data[:300])
    assert set(search_orders(learned, data).edges) == set(truth.edges) != set(learned.edges)


def test_restarts_find_better_graphs():
    rng = np.random.default_rng(2308)
    num_wrong = {0: 0, 20: 0}
    for _ in range(5):
        weights = rng.uniform(0.5, 2, (15, 15)) * rng.choice([-1, 1], (15, 15))
        weights = np.triu(np.where(rng.random((15, 15)) < 0.5, weights, 0), 1)
        data = rng.normal(size=(1000, 15)) @ np.linalg.inv(np.eye(15) - weights)
        truth = dag_to_cpdag(nx.from_numpy_array(weights != 0, create_using=nx.DiGraph))
        start = rsl_d.learn_and_get_cpdag(fisher_z, data)
        for num_restarts in num_wrong:
            found = search_orders(start, data, num_restarts=num_restarts)
            num_wrong[num_restarts] += len(set(found.edges) ^ set(truth.edges))
        assert nx.utils.graphs_equal(found, search_orders(start, data))
    assert num_wrong[20] < 0.5 * num_wrong[0], num_wrong


@pytest.mark.parametrize("columns", [["a", "b", "c"], [1, 0, 2]])
def test_nodes_are_column_names(columns):
    data = np.random.normal(size=(1000, 3))
    data[:, 1] += data[:, 0] + data[:, 2]
    data = pd.DataFrame(data, columns=columns)
    cpdag = search_orders(rsl_d.learn_and_get_cpdag(fisher_z, data), data)
    assert set(cpdag.edges) == {(columns[0], columns[1]), (columns[2], columns[1])}


def test_missing_values():
    data = np.random.normal(size=(1000, 3))
    data[:, 1] += data[:, 0] + data[:, 2]
    data[np.random.random(data.shape) < 0.2] = np.nan
    assert set(search_orders(nx.empty_graph(3, create_using=nx.DiGraph), data).edges) == {(0, 1), (2, 1)}


def test_wrong_arguments():
    data = np.random.normal(size=(100, 3))
    start = nx.empty_graph(3, create_using=nx.DiGraph)
    with pytest.raises(ValueError, match="must be the columns of data"):
        search_orders(start, data[:, :2])
    with pytest.raises(ValueError, match="larger than 0"):
        search_orders(start, data, penalty=0)
    for graph in (start.to_undirected(), make_graph("0o->1 2o->1")):
        with pytest.raises(ValueError, match="not a skeleton or a PAG"):
            search_orders(graph, data)
    data[:, 1] = 3
    with pytest.raises(ValueError, match="Column 1 has the same value in all rows"):
        search_orders(start, data)


def test_penalty():
    data = np.random.normal(size=(100, 30))
    start = nx.empty_graph(30, create_using=nx.DiGraph)
    assert search_orders(start, data, penalty=0.1).size() > search_orders(start, data, penalty=100).size() == 0
    default = np.log(100) + 2 * np.log(30)
    assert nx.utils.graphs_equal(search_orders(start, data), search_orders(start, data, penalty=default))


def test_linear_dependence():
    data = np.random.normal(size=(1000, 3))
    data = np.column_stack([data, data[:, 0], data[:, 1] + data[:, 2]])
    cpdag = search_orders(nx.empty_graph(5, create_using=nx.DiGraph), data)
    assert list(nx.weakly_connected_components(cpdag)) == [{0, 3}, {1, 2, 4}]
    score, _, _ = _core.search_orders(np.ones((2, 2)), 1000, 1, [0, 1])  # the unexplained variance is exactly 0
    assert np.isfinite(score)

import networkx as nx
import numpy as np
import pandas as pd
import pytest
from scipy.special import ndtri

from ground_truth import random_graphs
from rcd.utilities.ci_tests import fisher_z, pearsonr
from rcd.utilities.data_graph_generation import gen_er_dag_adj_mat, gen_gaussian_data
from rcd.utilities.utils import (
    compute_mb,
    compute_mb_discrete,
    compute_mb_gaussian,
    compute_mb_gaussian_local,
    f1_score_edges,
    get_clique_number,
    sanitize_data,
)


def test_sanitize_data():
    data = np.arange(6).reshape(3, 2)
    assert sanitize_data(data) is data
    assert np.array_equal(sanitize_data(pd.DataFrame(data, columns=["a", "b"])), data)
    with pytest.raises(ValueError):
        sanitize_data(np.arange(3))
    with pytest.raises(TypeError):
        sanitize_data([[1, 2], [3, 4]])


def test_get_clique_number():
    assert get_clique_number(nx.empty_graph(3)) == 1
    assert get_clique_number(nx.cycle_graph(5)) == 2
    assert get_clique_number(nx.complete_graph(4)) == 4


def test_f1_score_edges():
    true_graph = nx.Graph([(0, 1), (1, 2), (2, 3), (3, 4)])
    est_graph = nx.Graph([(0, 1), (1, 2), (0, 4)])
    precision, recall, f1_score = f1_score_edges(true_graph, est_graph, return_only_f1=False)
    assert (precision, recall, f1_score) == pytest.approx((2 / 3, 1 / 2, 4 / 7))
    assert f1_score_edges(true_graph, est_graph) == f1_score
    assert f1_score_edges(true_graph, nx.empty_graph(5)) == 0


def test_f1_score_edges_ignores_the_order_of_nodes():
    assert f1_score_edges(nx.Graph([(0, 1), (1, 2)]), nx.Graph([(2, 1), (1, 0)])) == 1


def test_compute_mb_finds_parents_children_and_co_parents():
    for truth in random_graphs(20, num_vars=8, edge_prob=0.3):
        expected = np.zeros((8, 8), dtype=bool)
        for var in range(8):
            children = set(truth.dag.successors(var))
            co_parents = {parent for child in children for parent in truth.dag.predecessors(child)}
            expected[var, list((set(truth.dag.predecessors(var)) | children | co_parents) - {var})] = True
        assert np.array_equal(compute_mb(truth.data, truth.ci_test), expected)


def test_compute_mb_gaussian_is_compute_mb_with_fisher_z():
    np.random.seed(2308)
    for num_samples in (30, 500):
        data = gen_gaussian_data(gen_er_dag_adj_mat(12, 0.2), num_samples, return_numpy=True)
        expected = compute_mb(data, lambda x, y, z, d: fisher_z(x, y, z, d, significance_level=0.05))
        assert np.array_equal(compute_mb_gaussian(data, sig_level=0.05), expected)
        assert np.array_equal(compute_mb_gaussian(data), compute_mb_gaussian(data, sig_level=1 / 12**2))

        # the pseudoinverse is only needed for variables that are linearly dependent
        data[:, 1] = data[:, 0]
        expected = compute_mb(data, lambda x, y, z, d: fisher_z(x, y, z, d, significance_level=0.05))
        assert np.array_equal(compute_mb_gaussian(data, sig_level=0.05), expected)


def test_compute_mb_gaussian_needs_enough_samples():
    data = np.random.default_rng(0).normal(size=(11, 10))
    with pytest.raises(ValueError, match="needs more than 11 samples"):
        compute_mb_gaussian(data)


def local_search_reference(data, add_level, keep_level):
    """The search of ``compute_mb_gaussian_local``, one partial correlation at a time."""

    num_samples, num_vars = data.shape

    def statistic(x, y, cond_set):
        partial_corr = pearsonr(x, y, cond_set, data, return_statistic=True)[0]
        return np.sqrt(num_samples - len(cond_set) - 3) * abs(np.arctanh(partial_corr))

    markov_boundaries = np.zeros((num_vars, num_vars), dtype=bool)
    for x in range(num_vars):
        mb, previous = [], None
        while mb != previous:
            previous = list(mb)
            while len(mb) < min(num_vars - 1, num_samples - 4):
                strongest = max((y for y in range(num_vars) if y not in (x, *mb)), key=lambda y: statistic(x, y, mb))
                if statistic(x, strongest, mb) <= ndtri(1 - add_level / 2):
                    break
                mb.append(strongest)
            while mb:
                weakest = min(mb, key=lambda y: statistic(x, y, [v for v in mb if v != y]))
                if statistic(x, weakest, [v for v in mb if v != weakest]) > ndtri(1 - keep_level / 2):
                    break
                mb.remove(weakest)
        markov_boundaries[x, mb] = markov_boundaries[mb, x] = True
    return markov_boundaries


@pytest.mark.parametrize("num_samples", [10, 200])
def test_compute_mb_gaussian_local(num_samples):
    np.random.seed(2308)
    for _ in range(5):
        data = gen_gaussian_data(gen_er_dag_adj_mat(12, 0.2), num_samples, return_numpy=True)
        assert np.array_equal(compute_mb_gaussian_local(data), local_search_reference(data, 0.5 / 12, 1 / 12**2))
        assert np.array_equal(compute_mb_gaussian_local(data, 0.2, 0.1), local_search_reference(data, 0.2, 0.1))


def test_compute_mb_gaussian_local_with_linear_dependencies():
    """Nothing is left to explain of the sum of two variables given both of them."""

    data = np.random.default_rng(0).normal(size=(50, 100))
    data[:, 2] = data[:, 0] + data[:, 1]
    assert np.flatnonzero(compute_mb_gaussian_local(data)[2]).tolist() == [0, 1]


def test_compute_mb_gaussian_local_rejects_unusable_data():
    data = np.random.default_rng(0).normal(size=(20, 3))
    with pytest.raises(ValueError, match="at least 5 samples"):
        compute_mb_gaussian_local(data[:4])
    data[:, 1] = 0
    with pytest.raises(ValueError, match="same value in all rows"):
        compute_mb_gaussian_local(data)


def test_compute_mb_discrete():
    """0 -> 2 <- 1 and 2 -> 3, where 2 is a noisy sum of 0 and 1, and 4 is a noisy copy of 5."""

    rng = np.random.default_rng(0)
    x, y, u = rng.integers(0, [[3], [4], [40]], (3, 20_000))
    noise = rng.integers(0, 2, (3, 20_000))
    z = x + y + noise[0]
    data = np.column_stack([x, y, z, z // 2 + noise[1], np.minimum(u + 3 * noise[2], 39), u, np.zeros_like(x)])
    expected = np.zeros((7, 7), dtype=bool)
    for i, j in ((0, 2), (1, 2), (0, 1), (2, 3), (4, 5)):
        expected[i, j] = expected[j, i] = True

    assert np.array_equal(compute_mb_discrete(data), expected)
    assert np.array_equal(compute_mb_discrete(data.astype(str)), expected)
    assert np.array_equal(compute_mb_discrete(data, sig_level=1e-6), expected)

    # floats cannot tell these values apart
    assert np.array_equal(compute_mb_discrete(data.astype(np.uint64) + 2**60), expected)

    # the differences of these values are too large for an integer
    large_data = (data[:, :4] - 3) * (np.iinfo(np.int64).max // 3)
    assert np.array_equal(compute_mb_discrete(large_data.astype(np.int64)), expected[:4, :4])

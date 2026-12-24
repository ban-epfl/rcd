"""Tests of the learning from Gaussian data with missing values."""

from functools import partial

import networkx as nx
import numpy as np
import pandas as pd
import pytest

from rcd import l_marvel, marvel, rol_hc, rsl_d, rsl_w
from rcd.linear_algebra import correlation_matrix
from rcd.missing_values import count_samples
from rcd.prepared_ci_test import PreparedCiTest, prepare_ci_test
from rcd.utilities.ci_tests import chi_square, fisher_z, pearsonr
from rcd.utilities.data_graph_generation import gen_er_dag_adj_mat, gen_gaussian_data
from rcd.utilities.utils import compute_mb, compute_mb_discrete, compute_mb_gaussian, compute_mb_gaussian_local

LEARNERS = {
    "rsl_d": rsl_d.learn_and_get_skeleton,
    "rsl_w": partial(rsl_w.learn_and_get_skeleton, clique_num=3),
    "marvel": marvel.learn_and_get_skeleton,
    "l_marvel": l_marvel.learn_and_get_skeleton,
    "rol_hc": partial(rol_hc.learn_and_get_skeleton, max_iters=20, max_swaps=2),
}


def remove_at_random(data, share, rng):
    return np.where(rng.random(data.shape) < share, np.nan, data)


def test_estimate_is_the_maximum_of_the_likelihood():
    """If only y has missing values, there is a formula: estimate x from all rows, and y given x from complete rows."""

    rng = np.random.default_rng(0)
    x = rng.normal(size=1000)
    y = x + rng.normal(size=1000)
    y[(x > 0) & (rng.random(1000) < 0.8)] = np.nan
    is_complete = ~np.isnan(y)

    slope, intercept = np.polyfit(x[is_complete], y[is_complete], 1)
    noise = np.mean((y - slope * x - intercept)[is_complete] ** 2)
    expected = slope * x.std() / np.sqrt(slope**2 * x.var() + noise)
    assert correlation_matrix(np.column_stack([x, y]))[0, 1] == pytest.approx(expected, abs=1e-4)
    assert abs(np.corrcoef(x[is_complete], y[is_complete])[0, 1] - expected) > 0.02


def test_number_of_samples_is_that_of_the_worst_pair():
    rng = np.random.default_rng(0)
    complete = rng.normal(size=(50, 6))
    data = remove_at_random(complete, 0.3, rng)
    present = ~np.isnan(data)
    pairs = [(present[:, i] & present[:, j]).sum() for i in range(6) for j in range(i)]
    assert count_samples(data) == min(pairs) < np.mean(pairs)
    assert count_samples(complete) == 50


@pytest.mark.parametrize("ci_test", [fisher_z, pearsonr])
@pytest.mark.parametrize("shares", [[0.1, 0.1, 0.1, 0.1], [0.8, 0, 0, 0]], ids=["equal", "one_variable"])
def test_error_rate(ci_test, shares):
    """The first two variables are independent given the third one."""

    rng = np.random.default_rng(0)
    rejections = 0
    for _ in range(500):
        data = rng.normal(size=(300, 4))
        data[:, :2] += data[:, [2]]
        data = remove_at_random(data, shares, rng)
        rejections += not prepare_ci_test(partial(ci_test, significance_level=0.05), data).is_independent(0, 1, [2])
    assert 0.02 < rejections / 500 < 0.08


@pytest.mark.parametrize("name", LEARNERS)
def test_learners_find_the_true_skeleton(name):
    """Whether a value is missing depends on the first variable, which is a cause of others."""

    rng = np.random.default_rng(0)
    dag = nx.DiGraph([(0, 1), (0, 2), (1, 3), (2, 3), (3, 4), (5, 4)])
    np.random.seed(0)
    data = gen_gaussian_data(nx.to_numpy_array(dag, nodelist=range(6)), 10_000, return_numpy=True)
    is_removed = rng.random((10_000, 5)) < np.where(data[:, [0]] > 0, 0.25, 0.05)
    data[:, 1:][is_removed] = np.nan
    skeleton = LEARNERS[name](partial(fisher_z, significance_level=1e-4), data)
    assert nx.utils.graphs_equal(skeleton, dag.to_undirected())


def test_markov_boundary_functions_agree():
    np.random.seed(0)
    data = gen_gaussian_data(gen_er_dag_adj_mat(8, 0.3), 500, return_numpy=True)
    data = remove_at_random(data, 0.05, np.random.default_rng(0))
    expected = prepare_ci_test(fisher_z, data).find_markov_boundaries()
    assert expected.any()
    np.testing.assert_array_equal(compute_mb_gaussian(data), expected)
    np.testing.assert_array_equal(compute_mb(data, partial(fisher_z, significance_level=1 / 64)), expected)
    np.testing.assert_array_equal(compute_mb_gaussian_local(data), expected)


@pytest.mark.parametrize("ci_test", [fisher_z, partial(pearsonr, return_statistic=True)])
def test_single_test_uses_rows_that_are_complete_in_its_variables(ci_test):
    rng = np.random.default_rng(0)
    data = remove_at_random(rng.normal(size=(100, 4)), 0.2, rng)
    is_complete = ~np.isnan(data[:, [0, 1, 3]]).any(axis=1)
    assert ci_test(0, 1, [3], data) == ci_test(0, 1, [3], data[is_complete])


def test_pandas_types_with_their_own_missing_value():
    rng = np.random.default_rng(0)
    data = pd.DataFrame(remove_at_random(rng.normal(size=(100, 3)), 0.1, rng))
    expected = compute_mb_gaussian_local(data)
    np.testing.assert_array_equal(compute_mb_gaussian_local(data.astype("Float64")), expected)
    assert fisher_z(0, 1, [2], data.astype("Float64")) == fisher_z(0, 1, [2], data)


def test_linearly_dependent_variables():
    rng = np.random.default_rng(0)
    x, y = rng.normal(size=(2, 500))
    data = remove_at_random(np.column_stack([x, 2 * x, x + y, y]), 0.1, rng)
    expected = np.corrcoef(np.column_stack([x, x, x + y, y]), rowvar=False)
    np.testing.assert_allclose(correlation_matrix(data), expected, atol=0.05)


def test_iterations_are_limited(monkeypatch):
    rng = np.random.default_rng(0)
    data = remove_at_random(rng.normal(size=(100, 1)) + rng.normal(size=(100, 6)), 0.2, rng)
    expected = correlation_matrix(data)
    monkeypatch.setattr("rcd.missing_values.MAX_ITERATIONS", 3)
    assert 1e-3 < np.abs(correlation_matrix(data) - expected).max() < 0.1


def test_needs_more_samples_than_variables():
    rng = np.random.default_rng(0)
    data = remove_at_random(rng.normal(size=(20, 20)), 0.05, rng)
    with pytest.raises(ValueError, match="more samples than variables"):
        rsl_d.learn_and_get_skeleton(fisher_z, data)


@pytest.mark.parametrize("use", [partial(rsl_d.learn_and_get_skeleton, fisher_z), compute_mb_gaussian_local])
@pytest.mark.parametrize("dtype", ["float", "Float64", "object"])
@pytest.mark.parametrize("share", [0, 0.1])
def test_errors_name_the_column(use, dtype, share):
    rng = np.random.default_rng(0)
    data = pd.DataFrame(rng.normal(size=(100, 3)), columns=["age", "city", "weight"])
    data = data.mask(rng.random(data.shape) < share).astype(dtype)
    use(data)

    with pytest.raises(ValueError, match="Column 'city' does not consist of numbers"):
        use(data.assign(city=["Geneva", "Zurich"] * 50))
    with pytest.raises(ValueError, match="Column 'city' has infinite values"):
        use(data.assign(city=data["city"].replace(data["city"].min(), -np.inf)))
    with pytest.raises(ValueError, match="Column 'city' has the same value in all rows"):
        use(data.assign(city=data["city"].where(data["city"].isna(), 0.1)))
    first_half = data.index < 50
    with pytest.raises(ValueError, match="Only 0 rows have a value in both column 'age' and column 'city'"):
        use(data.assign(age=data["age"].where(first_half), city=data["city"].where(~first_half)))


def test_other_ci_tests_reject_missing_values():
    data = remove_at_random(np.random.default_rng(0).integers(2, size=(100, 4)), 0.1, np.random.default_rng(0))
    text = np.where(np.isnan(data), None, data.astype(str))
    for values in (data, text):
        for function in (
            partial(rsl_d.learn_and_get_skeleton, chi_square),
            partial(chi_square, 0, 1, [2]),
            partial(compute_mb, ci_test=chi_square),
            compute_mb_discrete,
        ):
            with pytest.raises(ValueError, match="missing values"):
                function(values)


def test_own_ci_test_with_missing_values():
    def own_test(*args):
        return fisher_z(*args)

    rng = np.random.default_rng(0)
    x, y, z = rng.normal(size=(3, 500))
    data = remove_at_random(np.column_stack([x, x + y, x + y + z]), 0.1, rng)
    with pytest.raises(ValueError, match="find_markov_boundary_matrix_fun"):
        rsl_d.learn_and_get_skeleton(own_test, data)
    with pytest.raises(ValueError, match="Column 1 has the same value in all rows"):
        rsl_d.learn_and_get_skeleton(own_test, np.column_stack([x, np.ones(500), y]))
    skeleton = rsl_d.learn_and_get_skeleton(own_test, data, compute_mb_gaussian)
    assert set(skeleton.edges) == {(0, 1), (1, 2)}
    assert type(prepare_ci_test(own_test, data)) is PreparedCiTest


def test_score_has_the_number_of_samples_of_the_tests():
    rng = np.random.default_rng(0)
    data = remove_at_random(rng.normal(size=(1000, 1)) + rng.normal(size=(1000, 3)), 0.3, rng)
    prepared = prepare_ci_test(fisher_z, data)
    assert count_samples(data) < 600
    expected = -count_samples(data) * np.log(1 - prepared.corr[0, 1] ** 2)
    assert prepared._parent_gains(0, [], [1])[0, 0] == pytest.approx(expected)

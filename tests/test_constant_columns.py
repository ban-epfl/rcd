"""Columns with the same value in all rows are nodes without edges, and there is a warning."""

import networkx as nx
import numpy as np
import pandas as pd
import pytest
from algorithms import SKELETON_LEARNERS

from rcd import choose_ci_test, l_marvel, rsl_d, search_orders
from rcd.linear_algebra import correlation_matrix
from rcd.utilities.ci_tests import additive_regression


def gen_data(kind):
    """a -> b <- c, and b -> d"""

    noise = np.random.default_rng(0).normal(size=(4, 2000))
    a, c = noise[0], noise[1]
    b = a + c + noise[2]
    data = pd.DataFrame({"a": a, "b": b, "c": c, "d": b + noise[3]})
    if kind == "missing values":
        return data.mask(np.random.default_rng(1).random(data.shape) < 0.1)
    if kind == "categories":
        return data.apply(lambda column: np.digitize(column, [-1, 1]))
    return data.assign(c=np.where(c > 0, "yes", "no")) if kind == "mixed" else data


def add_constants(data):
    """The mean of 0.1 has a rounding error."""

    data = data.copy()
    data.insert(1, "k", data["a"].mask(data["a"].notna(), 1 if data["a"].dtype == int else 0.1))
    data["country"] = "Switzerland" if data["c"].dtype == object else 0
    return data


@pytest.mark.parametrize("name", SKELETON_LEARNERS)
@pytest.mark.parametrize(
    ("kind", "ci_test"),
    [
        ("numbers", "fisher_z"),
        ("numbers", "additive_regression"),
        ("numbers", "auto"),
        ("missing values", "fisher_z"),
        ("categories", "chi_square"),
        ("categories", "auto"),
        ("mixed", "auto"),
    ],
)
def test_graph_is_the_same_without_them(name, kind, ci_test):
    data = gen_data(kind)
    learn = SKELETON_LEARNERS[name]
    expected = learn(ci_test, data)
    with pytest.warns(UserWarning) as caught:
        skeleton = learn(ci_test, add_constants(data))

    assert {str(warning.message) for warning in caught} == {
        "No edges can be learned for columns with the same value in all rows: 'k', 'country'"
    }
    assert list(skeleton) == ["a", "k", "b", "c", "d", "country"]
    assert {frozenset(edge) for edge in skeleton.edges} == {frozenset(edge) for edge in expected.edges}
    assert skeleton.size() >= 3


@pytest.mark.filterwarnings("ignore:No edges can be learned")
def test_directions():
    data = gen_data("numbers")
    edges = {("a", "b"), ("c", "b"), ("b", "d")}
    cpdag = rsl_d.learn_and_get_cpdag("auto", add_constants(data))
    assert set(cpdag.edges) == set(search_orders(cpdag, add_constants(data)).edges) == edges
    pag = l_marvel.learn_and_get_pag("auto", add_constants(data))
    assert set(nx.isolates(pag)) == {"k", "country"}


@pytest.mark.filterwarnings("ignore:No edges can be learned")
def test_choice_and_single_tests_ignore_them():
    data = gen_data("numbers")
    assert choose_ci_test(add_constants(data)) == choose_ci_test(data)
    assert additive_regression(0, 1, [2], add_constants(data), return_p_value=True) > 0.9


@pytest.mark.parametrize("dtype", [float, object])
def test_correlations(dtype):
    data = np.random.default_rng(0).normal(size=(1000, 4))
    data[:, 1], data[:, 3] = 0.1, 1e9 + 1e-3 * data[:, 3]  # the last one is almost constant
    corr = correlation_matrix(data.astype(dtype))
    assert corr[1].tolist() == [0, 1, 0, 0]
    varying = [0, 2, 3]
    assert np.allclose(corr[np.ix_(varying, varying)], np.corrcoef(data[:, varying], rowvar=False), atol=1e-4)


def test_numbers_that_are_only_different_as_integers():
    ids = 10**18 + np.arange(50)
    assert correlation_matrix(np.column_stack([ids, np.arange(50)])).tolist() == [[1, 0], [0, 1]]


def test_missing_values_of_constant_columns_do_not_matter():
    """Otherwise the tests would only have the 100 samples for which ``k`` is known."""

    data = np.random.default_rng(0).normal(size=(2000, 3))
    data[:, 2] += 0.15 * data[:, 0]
    data[100:, 1], data[:100, 1] = np.nan, 5
    with pytest.warns(UserWarning, match="same value in all rows: 1$"):
        assert set(rsl_d.learn_and_get_skeleton("fisher_z", data).edges) == {(0, 2)}

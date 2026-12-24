import networkx as nx
import numpy as np
import pandas as pd
import pytest
from scipy import stats

from rcd.utilities import ci_tests
from rcd.utilities.ci_tests import (
    additive_regression,
    chi_square,
    choose_ci_test,
    fisher_z,
    get_perfect_ci_test,
    pearsonr,
    power_divergence,
)
from rcd.utilities.data_graph_generation import gen_er_dag_adj_mat, gen_gaussian_data
from rcd.utilities.utils import compute_mb_gaussian, compute_mb_gaussian_local

POWER_DIVERGENCE_TESTS = {
    "chi_square": "pearson",
    "g_sq": "log-likelihood",
    "log_likelihood": "log-likelihood",
    "freeman_tuckey": "freeman-tukey",
    "modified_log_likelihood": "mod-log-likelihood",
    "neyman": "neyman",
    "cressie_read": "cressie-read",
}


@pytest.mark.parametrize(
    "edges, cond_set, independent",
    [
        # chain 0 -> 2 -> 1 and fork 0 <- 2 -> 1: blocked by conditioning on the middle
        ([(0, 2), (2, 1)], [], False),
        ([(0, 2), (2, 1)], [2], True),
        ([(2, 0), (2, 1)], [], False),
        ([(2, 0), (2, 1)], [2], True),
        # collider 0 -> 2 <- 1, also with a child 3 of the collider: opened by conditioning on either of them
        ([(0, 2), (1, 2)], [], True),
        ([(0, 2), (1, 2)], [2], False),
        ([(0, 2), (1, 2), (2, 3)], [], True),
        ([(0, 2), (1, 2), (2, 3)], [3], False),
        ([(0, 1)], [2, 3], False),
        ([], [], True),
    ],
)
def test_perfect_ci_test(edges, cond_set, independent):
    dag = nx.DiGraph(edges)
    dag.add_nodes_from(range(4))
    ci_test = get_perfect_ci_test(nx.to_numpy_array(dag, nodelist=range(4)))
    assert ci_test(0, 1, cond_set, None) == independent
    assert ci_test(1, 0, cond_set, None) == independent


def gaussian_fork(rng, num_samples=300):
    """0 <- 2 -> 1, where no variable has mean zero."""

    parent = rng.normal(5, 1, num_samples)
    return np.column_stack([parent + rng.normal(3, 1, num_samples), parent + rng.normal(-2, 1, num_samples), parent])


@pytest.mark.parametrize("ci_test", [fisher_z, pearsonr])
def test_gaussian_tests_have_the_right_error_rate(ci_test):
    rng = np.random.default_rng(0)
    data_sets = [gaussian_fork(rng) for _ in range(400)]
    rejection_rate = np.mean([not ci_test(0, 1, [2], data, significance_level=0.05) for data in data_sets])
    assert 0.02 < rejection_rate < 0.09
    assert not any(ci_test(0, 1, [], data, significance_level=0.05) for data in data_sets)


def test_pearsonr_has_the_right_error_rate_with_many_conditioning_variables():
    rng = np.random.default_rng(0)
    rejections = [
        not pearsonr(0, 1, list(range(2, 10)), rng.normal(size=(15, 10)), significance_level=0.05) for _ in range(400)
    ]
    assert 0.02 < np.mean(rejections) < 0.09


def test_pearsonr_statistic():
    data = gaussian_fork(np.random.default_rng(0))
    assert pearsonr(0, 1, [], data, return_statistic=True) == pytest.approx(stats.pearsonr(data[:, 0], data[:, 1]))

    precision = np.linalg.inv(np.cov(data, rowvar=False))
    partial_corr = -precision[0, 1] / np.sqrt(precision[0, 0] * precision[1, 1])
    assert pearsonr(0, 1, [2], data, return_statistic=True)[0] == pytest.approx(partial_corr)


@pytest.mark.parametrize("ci_test", [fisher_z, pearsonr])
def test_gaussian_tests_do_not_depend_on_units(ci_test):
    """With a large and a small conditioning variable, the small one was ignored."""

    rng = np.random.default_rng(0)
    large, small = rng.normal(2e12, 1e12, 500), rng.normal(0.05, 0.01, 500)
    noise = rng.normal(size=(2, 500))
    x, y = large / 1e12 + small * 100 + noise
    data = np.column_stack([x, y, large, small])
    assert ci_test(0, 1, [2, 3], data)
    assert not ci_test(0, 1, [2], data)


def discrete_data(rng, num_samples=500, effect=0.0):
    """Two binary variables that depend on the parity of three others, and on each other if ``effect`` is not 0."""

    z = rng.integers(0, 2, (num_samples, 3))
    prob = 0.3 + 0.4 * (z.sum(axis=1) % 2)
    x = rng.random(num_samples) < prob
    y = rng.random(num_samples) < prob + effect * (x - 0.5)
    return np.column_stack([x, y, z]).astype(int)


@pytest.mark.parametrize("name", POWER_DIVERGENCE_TESTS)
def test_power_divergence_matches_scipy(name):
    ci_test, lambda_ = getattr(ci_tests, name), POWER_DIVERGENCE_TESTS[name]
    data = pd.DataFrame(discrete_data(np.random.default_rng(1)))

    def scipy_test(df):
        return stats.chi2_contingency(pd.crosstab(df[0], df[1]), correction=False, lambda_=lambda_)

    statistic, p_value, dof = ci_test(0, 1, [], data, return_statistic=True)
    expected = scipy_test(data)
    assert (statistic, p_value, dof) == pytest.approx((expected.statistic, expected.pvalue, expected.dof))

    statistic, p_value, dof = ci_test(0, 1, [2, 3], data, return_statistic=True)
    tables = [scipy_test(df) for _, df in data.groupby([2, 3])]
    assert statistic == pytest.approx(sum(table.statistic for table in tables))
    assert dof == sum(table.dof for table in tables)
    assert p_value == pytest.approx(stats.chi2.sf(statistic, dof))


@pytest.mark.parametrize("name", ["chi_square", "g_sq", "cressie_read"])
def test_tables_with_an_empty_cell_match_scipy(name):
    table = np.array([[6, 0], [82, 12]])
    data = np.repeat([[0, 0], [0, 1], [1, 0], [1, 1]], table.ravel(), axis=0)
    expected = stats.chi2_contingency(table, correction=False, lambda_=POWER_DIVERGENCE_TESTS[name])
    result = getattr(ci_tests, name)(0, 1, [], data, return_statistic=True)
    assert result == pytest.approx((expected.statistic, expected.pvalue, expected.dof))


def test_freeman_tukey_with_an_empty_cell():
    table = np.array([[6, 0], [82, 12]])
    data = np.repeat([[0, 0], [0, 1], [1, 0], [1, 1]], table.ravel(), axis=0)
    expected = table.sum(axis=1, keepdims=True) * table.sum(axis=0) / table.sum()
    statistic, _, _ = ci_tests.freeman_tuckey(0, 1, [], data, return_statistic=True)
    assert statistic == pytest.approx(4 * ((np.sqrt(table) - np.sqrt(expected)) ** 2).sum())


@pytest.mark.filterwarnings("ignore::RuntimeWarning")
@pytest.mark.parametrize("name", ["modified_log_likelihood", "neyman"])
def test_statistics_that_are_infinite_with_an_empty_cell(name):
    data = np.repeat([[0, 0], [1, 0], [1, 1]], [1, 9998, 1], axis=0)
    assert not getattr(ci_tests, name)(0, 1, [], data)


def test_chi_square_has_the_right_error_rate_and_finds_dependence():
    rng = np.random.default_rng(0)
    cond_set = [2, 3, 4]
    rejection_rate = np.mean([not chi_square(0, 1, cond_set, discrete_data(rng, 2000)) for _ in range(400)])
    assert 0.02 < rejection_rate < 0.09
    assert not any(chi_square(0, 1, cond_set, discrete_data(rng, 2000, effect=0.4)) for _ in range(50))


def test_discrete_tests_accept_text():
    numbers = pd.DataFrame(discrete_data(np.random.default_rng(0)))
    words = numbers.replace({0: "no", 1: "yes"})
    assert chi_square(0, 1, [2], words, return_statistic=True) == chi_square(0, 1, [2], numbers, return_statistic=True)


def test_unseen_values_do_not_count_as_degrees_of_freedom():
    # x has three values, but only two of them occur when z is 0
    x = np.array([0, 1] * 20 + [0, 1, 2] * 20)
    y = np.array([0, 0, 1, 1] * 25)
    z = np.array([0] * 40 + [1] * 60)
    _, _, dof = power_divergence(0, 1, [2], np.column_stack([x, y, z]), return_statistic=True)
    assert dof == 1 + 2


def test_constant_variable_is_independent_of_everything():
    data = np.column_stack([np.zeros(50, dtype=int), np.arange(50) % 2])
    assert chi_square(0, 1, [], data) is True
    assert chi_square(0, 1, [], data, return_statistic=True) == (0.0, 1.0, 0)


def gaussian_chain(num_samples=1000):
    """0 -> 1 -> 2"""

    noise = np.random.default_rng(0).normal(size=(3, num_samples))
    return pd.DataFrame(np.cumsum(noise, axis=0).T, columns=["a", "b", "c"])


def test_choose_ci_test():
    data = gaussian_chain()
    chosen = choose_ci_test(data)
    assert chosen.function is fisher_z
    assert str(chosen) == (
        "fisher_z with significance level 0.05, because all variables are numbers, and straight lines describe their "
        "relations."
    )
    assert chosen(0, 2, [1], data) and not chosen(0, 2, [], data)

    chosen = choose_ci_test(data.assign(c=data["b"] ** 2), significance_level=0.01)
    assert chosen.function is additive_regression
    assert str(chosen) == (
        "additive_regression with significance level 0.01, because for 1 of 3 variables, straight lines do not "
        "describe how they depend on others, such as 'c' on 'b'."
    )
    assert chosen(0, 2, [1], data) and not chosen(0, 2, [], data)

    rounded = data.round().clip(-2, 2)
    chosen = choose_ci_test(data.assign(b=rounded["b"], c=np.where(data["c"] > 0, "yes", "no")))
    assert str(chosen) == (
        "additive_regression with significance level 0.05, because 1 of 3 variables are categorical, such as 'c'. 'b' "
        "counts as an amount. If its numbers are codes for categories, store them as text."
    )

    chosen = choose_ci_test(rounded)
    assert chosen.function is chi_square
    assert str(chosen) == (
        "chi_square with significance level 0.05, because all variables have few different values for this number of "
        "samples."
    )
    assert not chosen(0, 2, [], rounded)

    # categories need more samples if a typical variable has many of them, but not for a single such variable
    categories = np.random.default_rng(0).integers([20, *[4] * 9], size=(200, 10)).astype(str)
    assert choose_ci_test(categories).function is chi_square
    assert str(choose_ci_test(categories[:100])) == (
        "additive_regression with significance level 0.02, because 5.6 categories per variable are too many for "
        "chi_square with 100 samples."
    )


def test_choice_for_skewed_numbers():
    """Even if all effects are linear, causes depend on their effects in curves. This must not change the choice."""

    def generate(rng, effect):
        columns = [rng.exponential(size=1000)]
        for _ in range(19):
            columns.append(effect(columns[rng.integers(len(columns))]) + rng.exponential(size=1000))
        return np.column_stack(columns)

    rng = np.random.default_rng(0)
    assert all(choose_ci_test(generate(rng, lambda x: x)).function is fisher_z for _ in range(10))
    assert all(choose_ci_test(generate(rng, np.tanh)).function is additive_regression for _ in range(10))


@pytest.mark.parametrize("effect, function", [(lambda x: x, fisher_z), (np.tanh, additive_regression)])
def test_choice_does_not_depend_on_the_order_of_the_columns(effect, function):
    """CI tests do not tell the direction of a single edge of this graph 0 -> 1 -> 2 -> ... Some effects are weak."""

    rng = np.random.default_rng(0)
    data = rng.exponential(size=(1000, 20))
    for i in range(1, 20):
        data[:, i] += rng.choice([0.2, 1]) * effect(data[:, i - 1])
        data[:, i] /= data[:, i].std()
    orders = [np.arange(20), np.arange(20)[::-1], *(rng.permutation(20) for _ in range(3))]
    assert all(choose_ci_test(data[:, order]).function is function for order in orders)


def test_choice_with_a_dense_graph():
    """The graph learned with ``fisher_z`` has wrong directions that look like curves here, but not the better one."""

    np.random.seed(15)
    adj_mat = gen_er_dag_adj_mat(20, 0.3)
    data = np.random.default_rng(15).exponential(size=(2000, 20))
    for var in nx.topological_sort(nx.from_numpy_array(adj_mat, create_using=nx.DiGraph)):
        data[:, var] += data @ adj_mat[:, var]
        data[:, var] /= data[:, var].std()
    assert choose_ci_test(data).function is fisher_z


def test_choice_with_a_single_curve():
    data = pd.DataFrame(np.random.default_rng(0).normal(size=(1000, 20)))
    data[1] += np.exp(data[0]) + 2 * data[2]
    assert str(choose_ci_test(data)) == (
        "fisher_z with significance level 0.005, because all variables are numbers, and straight lines describe their "
        "relations, except for 1 of 20 variables, such as 1."
    )


def test_reason_mentions_the_time_for_many_variables():
    data = np.random.default_rng(0).normal(size=(200, 1000))
    data[:, 500:] += data[:, :500] ** 2
    reason = str(choose_ci_test(data))
    assert "of 500 checked variables" in reason
    assert reason.endswith("If you know that all relations are linear, fisher_z takes seconds.")


def test_automatic_choice_accepts_columns_of_any_type():
    data = gaussian_chain()
    numbers = data.astype({"a": object, "b": "Float64"})
    chosen = choose_ci_test(numbers)
    assert chosen.function is fisher_z
    assert chosen(0, 2, [1], numbers) and not chosen(0, 2, [], numbers)
    assert not chosen.prepare(numbers).is_independent(0, 2, [])

    # numbers and text in one column
    categories = (data > 0).replace({True: 1, False: "no"})
    categories.loc[data["a"] > 1, "a"] = 2
    chosen = choose_ci_test(categories)
    assert chosen.function is chi_square
    assert not chosen(0, 1, [], categories)
    assert not chosen.prepare(categories).is_independent(0, 1, [])


def test_choice_for_one_variable():
    assert choose_ci_test(gaussian_chain()[["a"]]).function is fisher_z


def test_significance_level_of_the_automatic_choice():
    assert choose_ci_test(np.random.default_rng(0).normal(size=(100, 20))).significance_level == 2 / 20**2


def test_markov_boundaries_of_the_automatic_choice():
    """With few samples for each variable it searches locally, otherwise it does the same as for ``fisher_z``."""

    np.random.seed(0)
    adj_mat = gen_er_dag_adj_mat(30, 0.1)
    for num_samples, expected in [(100, compute_mb_gaussian_local), (1000, compute_mb_gaussian)]:
        data = gen_gaussian_data(adj_mat, num_samples)
        prepared = choose_ci_test(data).prepare(data)
        assert np.array_equal(prepared.find_markov_boundaries(range(30)), expected(data))

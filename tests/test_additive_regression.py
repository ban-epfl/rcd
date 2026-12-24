import time
import weakref
from _thread import interrupt_main
from itertools import permutations
from threading import Timer

import networkx as nx
import numpy as np
import pandas as pd
import pytest
from scipy import stats

from rcd.additive_regression import PreparedAdditiveRegression, _prepare, _test_curves, find_curves, read_columns
from rcd.utilities.ci_tests import additive_regression, pearsonr


def curved_data(rng, num_samples, effect=0.0):
    """X and Y are curved functions of Z, and Y is also one of X if ``effect`` is not 0. X and Z are skewed."""

    z = rng.exponential(size=num_samples)
    x = np.sqrt(z) + rng.exponential(0.5, num_samples)
    return pd.DataFrame({"x": x, "y": (z - 1) ** 2 + effect * x**2 + rng.normal(size=num_samples), "z": z})


def mixed_data(rng, num_samples, effect=0.0):
    """X has three categories, Y is a number, and both depend on a category and on a number."""

    z = rng.normal(size=(num_samples, 2))
    group = np.where(z[:, 0] > 0.5, "high", "low")
    x = np.floor(3 * stats.norm.cdf(z[:, 1] + (group == "high") + rng.normal(size=num_samples)))
    y = np.cos(z[:, 1]) + (group == "high") + effect * (x == 1) + rng.normal(size=num_samples)
    return pd.DataFrame({"x": np.array(["a", "b", "c"])[x.astype(int)], "y": y, "group": group, "z": z[:, 1]})


def categorical_data(rng, num_samples, effect=0.0):
    """X and Y depend on whether two other categories are equal, which is not a sum of effects."""

    z = rng.integers(0, 3, (num_samples, 2))
    equal = z[:, 0] == z[:, 1]
    x = rng.random(num_samples) < 0.2 + 0.6 * equal
    y = rng.random(num_samples) < 0.2 + 0.5 * equal + effect * x
    return pd.DataFrame({"x": x, "y": y, "z": z[:, 0], "w": z[:, 1]})


def count_data(rng, num_samples, effect=0.0):
    """Small numbers. A test that treats them as categories finds dependencies that do not exist."""

    z, w = rng.poisson(3, (2, num_samples))
    x = rng.poisson(1 + z + w)
    return pd.DataFrame({"x": x, "y": rng.poisson(1 + z + w + effect * x), "z": z, "w": w})


@pytest.mark.parametrize("generate", [curved_data, mixed_data, categorical_data, count_data])
@pytest.mark.parametrize("num_samples", [100, 1000])
def test_error_rate(generate, num_samples):
    rng = np.random.default_rng(0)
    data_sets = [generate(rng, num_samples) for _ in range(400)]
    cond_set = list(range(2, data_sets[0].shape[1]))
    rejections = [not additive_regression(0, 1, cond_set, data, significance_level=0.05) for data in data_sets]
    assert 0.005 < np.mean(rejections) < 0.09


@pytest.mark.parametrize(
    "generate, effect", [(curved_data, 0.5), (mixed_data, 0.6), (categorical_data, 0.25), (count_data, 0.3)]
)
def test_finds_dependence(generate, effect):
    rng = np.random.default_rng(0)
    data_sets = [generate(rng, 1000, effect) for _ in range(50)]
    cond_set = list(range(2, data_sets[0].shape[1]))
    assert np.mean([not additive_regression(0, 1, cond_set, data) for data in data_sets]) > 0.9


def test_error_rate_with_rare_categories():
    """If they are not treated with care, more than 2% of the p-values are below 0.001."""

    rng = np.random.default_rng(0)
    p_values = []
    for _ in range(5):
        categories = rng.choice(["a", "b", "c", "d", "e"], (1000, 25), p=[0.55, 0.4, 0.03, 0.01, 0.01])
        data = pd.concat([pd.DataFrame(categories), pd.DataFrame(np.exp(rng.normal(size=(1000, 25))))], axis=1)
        prepared = additive_regression.prepare(data)
        p_values += [np.exp(prepared.log_p_values(x, range(x + 1, 50), [])) for x in range(25)]
    assert np.mean(np.concatenate(p_values) < 0.001) < 0.003


@pytest.mark.parametrize("outliers, num_outliers", [([-999], 3), ([1e6], 3), ([997, 998, 999], 60)])
def test_outliers_do_not_hide_a_dependence(outliers, num_outliers):
    rng = np.random.default_rng(0)
    x, noise = rng.normal(size=(2, 500))
    data = np.column_stack([x, x + noise])
    for column in data.T:
        column[rng.choice(500, num_outliers, replace=False)] = rng.choice(outliers, num_outliers)
    assert additive_regression(0, 1, [], data, return_p_value=True) < 1e-10
    assert find_curves(list(data.T), graph(2)) != []


def far_values(rng, num_samples):
    z = np.where(rng.random(num_samples) < 0.03, 30, rng.normal(size=num_samples))
    return z, z


def rare_categories(rng, num_samples):
    z = rng.choice(12, num_samples, p=[0.5, 0.4] + 10 * [0.01])
    return z.astype(str), rng.normal(size=12)[z]


@pytest.mark.parametrize("generate", [far_values, rare_categories])
def test_effects_of_outliers_and_rare_categories(generate):
    """X and Y depend on Z, also in the few samples in which Z has an extreme value or a rare category."""

    rng = np.random.default_rng(0)

    def is_dependent():
        z, effect = generate(rng, 5000)
        w, *noise = rng.normal(size=(3, 5000))
        data = pd.DataFrame({"x": effect + w + noise[0], "y": effect + w + noise[1], "z": z, "w": w})
        return not additive_regression(0, 1, [2, 3], data)

    assert np.mean([is_dependent() for _ in range(40)]) < 0.1


def test_a_level_far_from_the_others_stays_a_level():
    counts = [[360, 120, 120], [120, 80, 0], [120, 0, 80]]
    data = np.array([0, 1, 6])[np.repeat(np.indices((3, 3)).reshape(2, -1), np.ravel(counts), axis=1).T]
    assert not additive_regression(0, 1, [], data)


def test_two_separate_groups_of_values_are_not_outliers():
    """X and Y are only related within the smaller group, which is far away from the other one."""

    rng = np.random.default_rng(0)
    is_far = rng.random(5000) < 0.2
    x, noise = rng.normal(size=(2, 5000))
    y = is_far * x + noise
    data = pd.DataFrame({"x": 50 * is_far + x, "y": 50 * is_far + y, "is_far": is_far})
    assert additive_regression(0, 1, [2], data, return_p_value=True) < 1e-6


def many_categories(rng, num_samples, effect=0.0):
    """X and Y have so many categories that the compiled code splits their matrices."""

    z = rng.normal(size=num_samples)
    x, y = rng.integers(0, num_samples // 8, (2, num_samples))
    y = np.where(rng.random(num_samples) < effect, x, np.where(z > 1, 0, y))
    return pd.DataFrame({"x": x.astype(str), "y": y.astype(str), "z": z})


def reference_log_p_value(data, x, y, cond_set):
    """The same test, with a separate regression for each question."""

    blocks, weights, num_curve_responses, categories = zip(*map(_prepare, read_columns(data)))
    given = [blocks[v] for v in cond_set]
    grouping = [v for v in cond_set if categories[v] is not None]
    if len(grouping) > 1:
        combinations = np.column_stack([categories[v] for v in grouping])
        groups = np.unique(combinations, axis=0, return_inverse=True)[1]
        if 5 * (max(groups) + 1) <= len(data):
            given = [np.eye(max(groups) + 1)[groups], *(blocks[v] for v in cond_set if v not in grouping)]
    given = np.column_stack([np.ones(len(data)), *given])

    def log_p_value(responses, before, new, num_new):
        rests = []
        for predictors in (np.column_stack([before, new]), before):
            rest = responses - predictors @ np.linalg.lstsq(predictors, responses)[0]
            rests.append(np.linalg.det(rest.T @ rest / len(data)))
        num_responses = responses.shape[1]
        dof = len(data) - np.linalg.matrix_rank(before)
        if dof < 1.5 * (num_new + num_responses):
            return 0
        # Rao's approximation for Wilks' lambda
        product, squares = num_new * num_responses, num_new**2 + num_responses**2
        root = np.sqrt((product**2 - 4) / (squares - 5)) if squares > 5 else 1
        dof = root * (dof - (num_new + num_responses + 1) / 2) - product / 2 + 1
        return stats.f.logsf(((rests[1] / rests[0]) ** (1 / root) - 1) * dof / product, product, dof)

    def combined_p_value(scale):
        tested, responses = {}, {}
        for v in (x, y):
            weights_on_scale = weights[v][min(scale, len(weights[v]) - 1)]
            tested[v] = blocks[v][:, : weights_on_scale.shape[1]]
            responses[v] = tested[v] @ weights_on_scale.T
        log_p_values = [log_p_value(responses[y], given, responses[x], responses[x].shape[1])]
        for v, w in [(x, y), (y, x)]:
            num_curves = tested[v].shape[1] - responses[v].shape[1]
            if num_curves > 0 and num_curve_responses[w] > 0:
                before = np.column_stack([given, responses[v]])
                log_p_values.append(
                    log_p_value(responses[w][:, : num_curve_responses[w]], before, tested[v], num_curves)
                )
        p_values = np.minimum(np.exp(log_p_values), 0.99)
        return np.arctan2(1, np.mean(1 / np.tan(np.pi * p_values))) / np.pi

    return np.log(max(combined_p_value(0), combined_p_value(1)))


@pytest.mark.parametrize("num_samples", [30, 60, 500])
@pytest.mark.parametrize("generate", [curved_data, mixed_data, categorical_data, count_data, many_categories])
def test_same_p_values_as_separate_regressions(generate, num_samples):
    data = generate(np.random.default_rng(0), num_samples, 0.1)
    prepared = additive_regression.prepare(data)
    variables = range(data.shape[1])
    for x, y in permutations(variables, 2):
        others = [v for v in variables if v not in (x, y)]
        for cond_set in ([], others[:1], others):
            expected = reference_log_p_value(data, x, y, cond_set)
            assert prepared.log_p_values(x, [y], cond_set)[0] == pytest.approx(expected, rel=1e-4, abs=1e-4)


def test_binary_variables_give_a_t_test():
    """With two categories the test is a linear regression, also on all combinations of several binary variables."""

    data = (np.random.default_rng(0).random((300, 4)) < 0.4).astype(int)
    data[:, 1] |= data[:, 0] & data[:, 2]
    with_product = np.column_stack([data, data[:, 2] * data[:, 3]])
    for cond_set, same_cond_set in [([], []), ([2], [2]), ([2, 3], [2, 3, 4])]:
        expected = pearsonr(0, 1, same_cond_set, with_product, return_statistic=True)[1]
        assert additive_regression(0, 1, cond_set, data, return_p_value=True) == pytest.approx(expected, rel=1e-5)


def test_three_categories_give_wilks_lambda():
    """For two responses, the distribution of Wilks' lambda is known exactly."""

    rng = np.random.default_rng(0)
    x = rng.integers(0, 3, 200)
    y = np.where(rng.random(200) < 0.2, x, rng.integers(0, 3, 200))
    y_columns = np.eye(3)[y][:, 1:]
    means = np.array([y_columns[x == category].mean(axis=0) for category in range(3)])[x]
    residual_cov, cov = np.cov(y_columns - means, rowvar=False), np.cov(y_columns, rowvar=False)
    unexplained = np.linalg.det(residual_cov) / np.linalg.det(cov)
    expected = stats.f.sf((1 / np.sqrt(unexplained) - 1) * 196 / 2, 4, 2 * 196)
    p_value = additive_regression(0, 1, [], np.column_stack([x, y]).astype(str), return_p_value=True)
    assert p_value == pytest.approx(expected, rel=1e-5)


def test_units_and_order_do_not_matter():
    data = curved_data(np.random.default_rng(0), 300, effect=0.05)
    p_value = additive_regression(0, 1, [2], data, return_p_value=True)
    assert 1e-6 < p_value < 0.9
    assert additive_regression(1, 0, [2], data, return_p_value=True) == pytest.approx(p_value)
    assert additive_regression(0, 1, [2], 1e6 * data - 7, return_p_value=True) == pytest.approx(p_value)


def test_every_combination_equally_often():
    """This is what a designed experiment looks like. There is not the slightest dependence."""

    data = np.indices((13, 13)).reshape(2, -1).T.astype(str)
    assert additive_regression(0, 1, [], data, return_p_value=True) > 0.9


def test_nothing_is_left_of_a_variable_that_is_known():
    """X is a temperature in Celsius, Z the same in Fahrenheit, and Y has nothing to do with it."""

    rng = np.random.default_rng(0)
    celsius = rng.normal(20, 5, 1000)
    departments = rng.choice([f"department {i}" for i in range(8)], 1000)
    data = pd.DataFrame({"celsius": celsius, "department": departments, "fahrenheit": 1.8 * celsius + 32})
    assert additive_regression(0, 1, [2], data, return_p_value=True) > 0.05


def test_order_of_rows_does_not_matter():
    """Z has balanced levels, for which most functions of the ranks are combinations of the others."""

    rng = np.random.default_rng(0)
    z = np.repeat([-1, 0, 1], 40)
    data = np.column_stack([z**2 + 0.25 * rng.normal(size=120), z**2 + 0.25 * rng.normal(size=120), z])
    p_values = [additive_regression(0, 1, [2], rng.permutation(data), return_p_value=True) for _ in range(20)]
    assert min(p_values) > 0.05
    assert p_values == pytest.approx([p_values[0]] * 20)

    # one of the three most frequent categories is merged with the rare ones
    data = np.column_stack([np.repeat(list("abcdef"), [16, 16, 16, 5, 5, 2]), rng.integers(3, size=60)])
    p_values = [additive_regression(0, 1, [], rng.permutation(data), return_p_value=True) for _ in range(20)]
    assert p_values == pytest.approx([p_values[0]] * 20)


def test_levels_can_have_any_effect():
    rng = np.random.default_rng(0)
    level = np.repeat(np.arange(5), 12)
    data = np.array([0, 2, -1, 2, 0])[level, None] + 0.5 * rng.normal(size=(60, 3))
    data[:, 2] = level
    assert additive_regression(0, 1, [2], data, return_p_value=True) > 0.05


def test_functions_of_other_variables_add_nothing():
    rng = np.random.default_rng(0)
    group = np.arange(40) % 8
    x, noise = rng.normal(size=(2, 40))
    data = np.column_stack([x, 0.45 * x + noise, group % 2, group // 2, group**1.4])
    p_value = additive_regression(0, 1, [2, 3], data, return_p_value=True)
    assert additive_regression(0, 1, [2, 3, 4], data, return_p_value=True) == pytest.approx(p_value)


@pytest.mark.parametrize("transform", [lambda x: x, np.exp])
def test_effects_may_add_up_on_either_scale(transform):
    """Skewed variables with linear effects, and exponentials of Gaussian variables. One scale alone fails for one."""

    rng = np.random.default_rng(0)

    def is_dependent():
        if transform is np.exp:
            z, w, *noise = rng.normal(size=(4, 1000))
        else:
            z, w, *noise = rng.exponential(size=(4, 1000))
        data = transform(np.column_stack([z + w + noise[0], z - w + noise[1], z, w]))
        return not additive_regression(0, 1, [2, 3], data, significance_level=0.05)

    assert np.mean([is_dependent() for _ in range(400)]) < 0.09


def test_tiny_p_values_can_be_compared():
    """The search for a Markov boundary adds the variable with the smallest p-value, also if they would round to 0."""

    rng = np.random.default_rng(0)
    x = rng.normal(size=5000)
    data = np.column_stack([x, x + 0.2 * rng.normal(size=5000), x + 0.1 * rng.normal(size=5000)])
    weaker, stronger = PreparedAdditiveRegression(additive_regression, data).log_p_values(0, [1, 2], [])
    assert -np.inf < stronger < weaker < -1000


def test_copies_of_a_variable():
    data = curved_data(np.random.default_rng(0), 300)
    data["copy"] = data["z"]
    assert not additive_regression(2, 3, [], data)
    assert additive_regression(0, 3, [2], data)


def test_order_of_the_samples_does_not_matter():
    """Z only has 9 different values, so some functions of it are combinations of others, up to rounding errors."""

    rng = np.random.default_rng(0)
    z = np.repeat([-1, 0, 1, 2, 3, 4, 5, 6, 15], [89, 367, 30, 5, 1, 3, 2, 2, 1])
    data = np.column_stack([z + rng.normal(size=500), 0.1 * z + rng.normal(size=500), z])
    p_values = [additive_regression(0, 1, [2], d, return_p_value=True) for d in (data, data[::-1])]
    assert p_values[0] == pytest.approx(p_values[1], rel=1e-6)


def test_too_few_samples_mean_no_evidence():
    data = np.random.default_rng(0).normal(size=(20, 10))
    data[:, 1] = data[:, 0]
    assert additive_regression(0, 1, [], data, return_p_value=True) < 1e-6
    assert additive_regression(0, 1, [2, 3, 4], data, return_p_value=True) < 1e-3
    for num_given in (4, 8):
        assert additive_regression(0, 1, list(range(2, 2 + num_given)), data, return_p_value=True) > 0.9


def test_large_blocks_need_more_samples():
    """With 12 numbers in Z, 100 samples are not enough for the 15 columns of X and those of Y."""

    rng = np.random.default_rng(0)
    data = pd.DataFrame(rng.normal(size=(100, 14)))
    for column in (0, 1):
        data[column] = rng.permutation(np.arange(100) % 16).astype(str)
    assert additive_regression(0, 1, list(range(2, 14)), data, return_p_value=True) > 0.9


def test_markov_boundaries():
    """In A -> C <- B and C -> D, A and B are only in each other's Markov boundary because of C."""

    rng = np.random.default_rng(2)
    a, b, noise, other_noise, e = rng.normal(size=(5, 2000))
    c = np.where(a**2 + b + noise > 1, "yes", "no")
    data = pd.DataFrame({"a": a, "b": b, "c": c, "d": (c == "yes") + other_noise, "e": e})
    prepared = additive_regression.prepare(data)
    markov_boundaries = nx.from_numpy_array(prepared.find_markov_boundaries(range(5)), create_using=nx.Graph)
    assert set(markov_boundaries.edges) == {(0, 1), (0, 2), (1, 2), (2, 3)}
    assert np.array_equal(prepared.find_markov_boundaries([0, 1, 3]), [[0, 0, 1], [0, 0, 1], [1, 1, 0]])


def test_markov_boundary_search_removes_variables():
    """D is the best predictor of C, but C only depends on A and B, and D is independent of C given those two."""

    rng = np.random.default_rng(0)
    a, b, noise, other_noise = rng.normal(size=(4, 2000))
    prepared = additive_regression.prepare(np.column_stack([a, b, a + b + noise, a + b + 0.5 * other_noise]))
    assert np.argmin(prepared.log_p_values(2, [0, 1, 3], [])) == 2
    markov_boundaries = nx.from_numpy_array(prepared.find_markov_boundaries(range(4)), create_using=nx.Graph)
    assert set(markov_boundaries.edges) == {(0, 1), (0, 2), (0, 3), (1, 2), (1, 3)}


def reference_search(prepared, x, variables):
    """Search with one test after the other. Returns the Markov boundary, and all variables that were in it."""

    num_vars = prepared.data.shape[1]
    boundary, ever_chosen = [], []
    for _ in range(5):
        before = set(boundary)
        while candidates := [v for v in variables if v != x and v not in boundary]:
            log_p_values = prepared.log_p_values(x, candidates, boundary)
            if min(log_p_values) >= np.log(0.5 / num_vars):
                break
            boundary.append(candidates[np.argmin(log_p_values)])
            ever_chosen.append(boundary[-1])
        while boundary:
            log_p_values = [prepared.log_p_values(x, [v], [w for w in boundary if w != v])[0] for v in boundary]
            if max(log_p_values) < np.log(1 / num_vars**2):
                break
            boundary.pop(np.argmax(log_p_values))
        if set(boundary) == before:
            break
    return boundary, ever_chosen


def test_same_markov_boundaries_as_one_test_after_the_other():
    rng = np.random.default_rng(0)
    num_removed = 0
    for _ in range(5):
        data = categorical_data(rng, 400, 0.1).join(mixed_data(rng, 400, 0.5).add_suffix("2"))
        effect_of_two = 2.0 * (data["z"] == data["w"]) + data["z"] + data["w"]
        data["sum"] = effect_of_two + data["y2"] + rng.normal(size=400)
        data["sum2"] = data["sum"] + (data["group2"] == "high") + 0.5 * rng.normal(size=400)
        prepared = additive_regression.prepare(data)
        for num_vars in range(10, 1, -1):
            variables = sorted(rng.permutation(10)[:num_vars].tolist())
            expected = [reference_search(prepared, x, variables) for x in variables]
            assert prepared.searches.search(variables, variables) == expected
            num_removed += sum(set(boundary) != set(ever_chosen) for boundary, ever_chosen in expected)

            found = {x: boundary for x, (boundary, _) in zip(variables, expected)}
            for x in variables:
                boundary = [y for y in variables if y in found[x] or x in found[y]]
                assert prepared.find_markov_boundary(x, variables) == boundary
    assert num_removed > 5


def test_memory_is_freed_at_once():
    prepared = additive_regression.prepare(np.random.default_rng(0).normal(size=(50, 3)))
    reference = weakref.ref(prepared)
    del prepared
    assert reference() is None


def test_long_boundary_search_can_be_interrupted(monkeypatch):
    monkeypatch.setenv("OMP_NUM_THREADS", "1")
    prepared = additive_regression.prepare(np.random.default_rng(0).normal(size=(200, 1000)))
    start = time.perf_counter()
    Timer(0.2, interrupt_main).start()
    with pytest.raises(KeyboardInterrupt):
        prepared.find_markov_boundaries(range(1000))
    assert time.perf_counter() - start < 2  # the whole search takes much longer


def test_read_columns():
    numbers = np.arange(100.0)
    data = pd.DataFrame({"a": numbers.astype(object), "b": numbers % 2, "c": numbers % 3, "d": numbers % 3 == 0})
    assert [column.dtype.kind for column in read_columns(data)] == ["f", "i", "f", "i"]
    assert [column.dtype.kind for column in read_columns(data.convert_dtypes().astype({"c": str}))] == [
        "f",
        "i",
        "i",
        "i",
    ]
    for bad_value in (np.nan, np.inf):
        with pytest.raises(ValueError, match="'income' has missing or infinite values"):
            read_columns(pd.DataFrame({"income": np.append(numbers, bad_value)}))
    with pytest.raises(ValueError, match="'country' has the same value in all rows"):
        read_columns(pd.DataFrame({"number": numbers, "country": "Switzerland"}))
    with pytest.raises(ValueError, match="'id' has the same value in all rows"):
        read_columns(pd.DataFrame({"id": 10**18 + np.arange(50)}))  # these are the same number as floats
    with pytest.raises(ValueError, match="'id' has 100 categories in 100 rows"):
        read_columns(pd.DataFrame({"id": [f"person {i}" for i in range(100)]}))


def graph(num_vars, *edges):
    dag = nx.empty_graph(num_vars, create_using=nx.DiGraph)
    dag.add_edges_from(edges)
    return dag


def test_find_curves():
    rng = np.random.default_rng(0)
    x, noise = rng.exponential(size=(2, 1000))
    line = [x, x + noise]
    assert find_curves(line, graph(2, (0, 1))) == []
    assert find_curves(line, graph(2, (1, 0))) == [(1, 0)]  # the best prediction of X from X + noise is a curve
    # so this tells the direction of the edge
    undirected = graph(2, (0, 1), (1, 0))
    assert find_curves(line, undirected) == find_curves(line[::-1], undirected) == []
    assert len(find_curves([x, np.tanh(x) + noise], undirected)) == 1

    # a test for straight lines finds no relation between a variable and its square, so the graph has no edge
    x, noise = rng.normal(size=(2, 1000))
    assert find_curves([x, x**2 + noise], graph(2)) == [(0, 1)]


def test_find_curves_of_several_causes():
    """What the parents explain together has to be subtracted, although they depend on each other."""

    rng = np.random.default_rng(0)
    x, noise_y, noise_z = rng.exponential(size=(3, 2000))
    y = x + noise_y
    dag = graph(3, (0, 1), (0, 2), (1, 2))
    assert find_curves([x, y, y - x + noise_z], dag) == []
    assert [z for _, z in find_curves([x, y, y - x**2 + noise_z], dag)] == [2]


def test_effects_of_effects_are_not_curves():
    x, noise_y, noise_z = np.random.default_rng(0).exponential(size=(3, 1000))
    assert find_curves([x, x + noise_y, x + noise_y + noise_z], graph(3, (0, 1), (1, 2))) == []


def test_error_rate_of_find_curves():
    rng = np.random.default_rng(0)

    def straight_lines():
        x = rng.normal(5, 2, 200)
        return [x, 3 - x + rng.normal(size=200), 2 * x, *rng.standard_cauchy((2, 200)), *rng.normal(size=(10, 200))]

    assert sum(find_curves(straight_lines(), graph(15, (0, 1), (0, 2))) != [] for _ in range(300)) < 10


def test_find_curves_with_few_rows():
    """The ranks of a rating with equally frequent values are a straight line, and there are few other functions."""

    x, rating = np.linspace(0, 6, 15), np.repeat([1.0, 2.0, 3.0], 5)
    assert {(0, 1), (1, 0)} <= set(find_curves([x, np.exp(x), rating], graph(3)))
    assert {(1, 2), (2, 1)} <= set(find_curves([rating, x, np.exp(x)], graph(3)))

    # more neighbors than rows
    data = np.random.default_rng(0).normal(size=(15, 20))
    assert np.all(_test_curves(list(data.T), graph(20, *((i, 0) for i in range(1, 20))), [0]) == 1)


def test_find_curves_with_many_variables(monkeypatch):
    """Only some variables are checked, but for curves of all others."""

    monkeypatch.setattr("rcd.additive_regression.MAX_TARGETS", 5)
    rng = np.random.default_rng(0)
    data = rng.normal(size=(500, 40))
    data[:, 20:] += data[:, :20] ** 2
    curves = find_curves(list(data.T), graph(40))
    assert 0 < len(curves) <= 5 and all(y == x + 20 for x, y in curves)

    # Both directions of these edges lead to a curve. To see that, it also has to look at the neighbors of the checked
    # variables. Without them, it would only find the 7 edges between two checked ones.
    monkeypatch.setattr("rcd.additive_regression.MAX_TARGETS", 20)
    data[:, 20:] = np.sign(data[:, :20]) + 0.5 * rng.normal(size=(500, 20))
    edges = [(i, i + 20) for i in range(20)]
    assert len(find_curves(list(data.T), graph(40, *edges, *((j, i) for i, j in edges)))) > 8

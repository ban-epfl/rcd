"""The fast versions of the CI tests must give the same answers as one ordinary test after another."""

import multiprocessing
import signal
import sys
from _thread import interrupt_main
from functools import partial, wraps
from threading import Timer

import numpy as np
import pandas as pd
import pytest

from rcd import _core, linear_algebra
from rcd.discrete import PreparedPowerDivergenceTest
from rcd.gaussian import PreparedPartialCorrelationTest
from rcd.prepared_ci_test import PreparedCiTest, prepare_ci_test
from rcd.utilities import ci_tests
from rcd.utilities.data_graph_generation import gen_er_dag_adj_mat, gen_gaussian_data
from rcd.utilities.utils import compute_mb, compute_mb_discrete, compute_mb_gaussian, compute_mb_gaussian_local

NUM_VARS = 6


def gaussian_data(rng):
    np.random.seed(rng.integers(2**32))
    return gen_gaussian_data(gen_er_dag_adj_mat(NUM_VARS, 0.5), int(rng.integers(20, 200)), return_numpy=True)


def almost_dependent_data(rng):
    """Two pairs of variables are almost equal, so rounding errors would decide some of the tests."""

    data = gaussian_data(rng)
    data[:, 1] = data[:, 0] + 1e-6 * data[:, 1]
    data[:, 4] = data[:, 3] + 1e-6 * data[:, 4]
    return data


def discrete_data(rng):
    """Between 1 and 12 different values per variable, which are not always 0, 1, 2, ..."""

    data = rng.integers(0, rng.integers(1, 13, NUM_VARS), (int(rng.integers(5, 2000)), NUM_VARS))
    for i, j in ((0, 1), (1, 2), (3, 2), (3, 4), (4, 5)):
        is_copied = rng.random(len(data)) < 0.4
        data[is_copied, j] = data[is_copied, i]
    return data * rng.choice([1, 0.5]) - 3


def assert_same_sep_set(slow, fast, x, y, candidates, given=()):
    """The smallest set has to be the same. Otherwise any set will do, if there is one."""

    sep_set = slow.find_sep_set(x, y, candidates, given, smallest=True)
    assert fast.find_sep_set(x, y, candidates, given, smallest=True) == sep_set
    any_sep_set = fast.find_sep_set(x, y, candidates, given)
    assert (any_sep_set is None) == (sep_set is None)
    assert any_sep_set is None or fast.is_independent(x, y, [*any_sep_set, *given])
    return sep_set


POWER_DIVERGENCE_TESTS = ("chi_square", "g_sq", "freeman_tuckey", "modified_log_likelihood", "neyman", "cressie_read")


@pytest.mark.filterwarnings("ignore:divide by zero", "ignore:invalid value")
@pytest.mark.parametrize(
    "name, make_data, prepared_class",
    [
        ("fisher_z", gaussian_data, PreparedPartialCorrelationTest),
        ("pearsonr", gaussian_data, PreparedPartialCorrelationTest),
        ("fisher_z", almost_dependent_data, PreparedPartialCorrelationTest),
        *((name, discrete_data, PreparedPowerDivergenceTest) for name in POWER_DIVERGENCE_TESTS),
    ],
)
def test_same_answers(name, make_data, prepared_class):
    rng = np.random.default_rng(0)
    for _ in range(40):
        data = make_data(rng)
        ci_test = partial(getattr(ci_tests, name), significance_level=float(rng.choice([0.01, 0.2])))
        slow, fast = PreparedCiTest(ci_test, data), prepare_ci_test(ci_test, data)
        assert type(fast) is prepared_class
        x, y, *rest = rng.permutation(NUM_VARS).tolist()
        k = int(rng.integers(len(rest) + 1))
        assert slow.is_independent(x, y, rest[:k]) == fast.is_independent(x, y, rest[:k])
        assert slow.any_independent([x, y, *rest[:k]], rest[k:]) == fast.any_independent([x, y, *rest[:k]], rest[k:])
        assert_same_sep_set(slow, fast, x, y, rest[:k], given=tuple(rest[k:]))
        for num_left_out in range(4):
            assert slow.find_co_parents(x, rest, num_left_out) == fast.find_co_parents(x, rest, num_left_out)


def test_search_starts_from_total_conditioning():
    """Variable 2 is almost independent of 0 and of 1, but not of the difference between them."""

    data = np.random.default_rng(0).normal(size=(200, 20))
    difference = data[:, 1].copy()
    data[:, 1] = data[:, 0] + 0.01 * difference
    data[:, 2] += 2 * difference
    prepared = prepare_ci_test(ci_tests.fisher_z, data)
    assert not prepared.searches_from_nothing.find([2], range(20))[2]
    assert sorted(prepared.find_markov_boundary(2, [0, 1, *range(3, 20)])) == [0, 1]


def test_first_markov_boundaries_find_more_than_each_method_alone():
    np.random.seed(2308)
    recalls = []
    for _ in range(10):
        adj_mat = gen_er_dag_adj_mat(40, 0.2)
        data = gen_gaussian_data(adj_mat, 400, return_numpy=True)
        truth = compute_mb(np.zeros((1, 40)), ci_tests.get_perfect_ci_test(adj_mat))
        found = prepare_ci_test(ci_tests.fisher_z, data).find_markov_boundaries()
        recalls += [mb[truth].mean() for mb in (found, compute_mb_gaussian_local(data), compute_mb_gaussian(data))]
    both, local_search, total_conditioning = np.reshape(recalls, (-1, 3)).mean(axis=0)
    assert both > local_search + 0.03
    assert local_search > total_conditioning + 0.1


def test_search_drops_variables_also_with_near_copies():
    """The boundary of 2 is {0, 1, 4}, where 1 is almost a copy of 0."""

    rng = np.random.default_rng(7)
    data = rng.normal(size=(200, 60))
    difference = rng.normal(size=200)
    data[:, 1] = data[:, 0] + 1e-5 * difference
    data[:, 2] = 2 * difference + rng.normal(size=200)
    data[:, 4] = 0.8 * data[:, 2] + rng.normal(size=200)
    boundaries = prepare_ci_test(ci_tests.fisher_z, data).find_markov_boundaries()
    assert np.flatnonzero(boundaries[2]).tolist() == [0, 1, 4]


def test_hidden_variable_that_influences_all_others():
    """With many samples, the search does not connect variables that only depend on each other because of it."""

    rng = np.random.default_rng(0)
    for num_samples, is_correct in ((1100, False), (1200, True)):
        data = rng.normal(size=(num_samples, 40)) + 0.3 * rng.normal(size=(num_samples, 1))
        boundaries = prepare_ci_test(ci_tests.fisher_z, data).find_markov_boundaries()
        assert (boundaries.mean() < 0.01) == is_correct


def test_search_still_helps_near_copies_with_many_samples():
    """Variable 0 influences 1. Given 2, which is almost a copy of 1, this is hard to see."""

    data = np.random.default_rng(0).normal(size=(1000, 4))
    difference = data[:, 2].copy()
    data[:, 1] += 0.5 * data[:, 0]
    data[:, 2] = data[:, 1] + 0.01 * difference
    data[:, 3] += 2 * difference
    prepared = prepare_ci_test(ci_tests.fisher_z, data)
    assert not compute_mb_gaussian(data)[0].any()
    assert prepared.find_markov_boundaries()[0].any()
    assert prepared.find_markov_boundary(0, [1, 2, 3])
    assert prepared.find_markov_boundaries_along([0, 1, 2, 3])[0]


def test_total_conditioning_needs_two_samples_per_variable():
    np.random.seed(2308)
    is_local_search = []
    for _ in range(10):
        data = gen_gaussian_data(gen_er_dag_adj_mat(40, 0.1), 80, return_numpy=True)
        for num_samples in (79, 80):
            prepared = prepare_ci_test(ci_tests.fisher_z, data[:num_samples])
            assert prepared.searches_again == (num_samples == 80)
            local_search = compute_mb_gaussian_local(data[:num_samples])
            is_local_search.append(np.array_equal(prepared.find_markov_boundaries(), local_search))
    assert all(is_local_search[::2])
    assert not all(is_local_search[1::2])


def test_search_starts_from_nothing_if_total_conditioning_is_arbitrary():
    """With the same rows many times, as after resampling, the correlation matrix has no inverse."""

    data = np.repeat(np.random.default_rng(0).normal(size=(15, 20)), 10, axis=0)
    prepared = prepare_ci_test(ci_tests.fisher_z, data)
    assert np.array_equal(prepared.find_markov_boundaries(), compute_mb_gaussian_local(data))


def test_markov_boundaries_along_an_order():
    rng = np.random.default_rng(0)
    for _ in range(20):
        data = gaussian_data(rng)
        order = rng.permutation(NUM_VARS).tolist()
        prepared = prepare_ci_test(ci_tests.fisher_z, data)
        boundaries = prepared.find_markov_boundaries_along(order)
        assert boundaries == PreparedCiTest(ci_tests.fisher_z, data).find_markov_boundaries_along(order)


def test_pearsonr_with_significance_level_zero():
    data = gaussian_data(np.random.default_rng(0))
    assert prepare_ci_test(partial(ci_tests.pearsonr, significance_level=0), data).is_independent(0, 1, [2])


def test_wrapped_test_is_used():
    """``wraps`` copies the attribute ``prepare``, but the fast version does not know what the new function does."""

    @wraps(ci_tests.fisher_z)
    def stricter_test(*args):
        return ci_tests.fisher_z(*args, significance_level=1e-12)

    data = gaussian_data(np.random.default_rng(0))
    for ci_test in (stricter_test, partial(stricter_test), wraps(stricter_test)(lambda *args: stricter_test(*args))):
        prepared = prepare_ci_test(ci_test, data)
        assert type(prepared) is PreparedCiTest and prepared.ci_test is ci_test

    stricter_test.prepare = lambda data: PreparedCiTest("its own fast version", data)
    assert prepare_ci_test(stricter_test, data).ci_test == "its own fast version"


def test_prepared_test_only_works_with_its_data():
    data = np.random.default_rng(0).normal(size=(50, 3))
    data[0, 0] = np.nan
    mixed_data = pd.DataFrame({"a": [*"xyz"] * 20, "b": range(60)})
    for test, given in ((ci_tests.fisher_z, data), (ci_tests.choose_ci_test(mixed_data), mixed_data)):
        prepared = prepare_ci_test(test, given)
        assert prepare_ci_test(prepared, given) is prepared
        with pytest.raises(ValueError, match="prepared for other data"):
            prepare_ci_test(prepared, given[1:])


@pytest.mark.parametrize("name", ["fisher_z", "pearsonr", "power_divergence", "additive_regression"])
def test_wrong_options_are_not_ignored(name):
    with pytest.raises(TypeError, match="sig_level"):
        prepare_ci_test(partial(getattr(ci_tests, name), sig_level=0.1), np.eye(5))


def test_find_sep_set_with_many_candidates():
    """The branch and bound also has to find the first one of the smallest sets when these are not tiny."""

    np.random.seed(0)
    sizes = set()
    for _ in range(30):
        data = gen_gaussian_data(gen_er_dag_adj_mat(12, 0.7), 60, return_numpy=True)
        slow, fast = PreparedCiTest(ci_tests.fisher_z, data), prepare_ci_test(ci_tests.fisher_z, data)
        for x, y in ((0, 11), (3, 4), (10, 11)):
            candidates = [v for v in range(12) if v not in (x, y)][:8]
            sep_set = assert_same_sep_set(slow, fast, x, y, candidates)
            sizes.add(None if sep_set is None else len(sep_set))
    assert len(sizes) > 4


def test_long_search_with_threads():
    """All candidates are equally good copies of a common cause, so nearly all sets of five have to be tried."""

    rng = np.random.default_rng(0)
    data = rng.normal(size=(100_000, 1)) + rng.normal(size=(100_000, 22))
    # the partial correlation given k candidates is about 1 / (k + 2)
    prepared = PreparedPartialCorrelationTest(ci_tests.fisher_z, data, len(data), critical=np.full(22, 1 / 7.5))
    assert prepared.find_sep_set(0, 21, list(range(1, 21)), smallest=True) == set(range(1, 7))


def test_markov_boundary_among_some_of_the_variables():
    """Searches among other variables are used again, and must not change the result."""

    rng = np.random.default_rng(0)
    np.random.seed(0)
    data = gen_gaussian_data(gen_er_dag_adj_mat(30, 0.1), 30, return_numpy=True)
    prepared = prepare_ci_test(ci_tests.fisher_z, data)
    num_not_empty = 0
    for num_vars in range(30, 1, -1):
        for _ in range(3):
            var, *candidates = variables = rng.permutation(30)[:num_vars].tolist()
            is_in_boundary = compute_mb_gaussian_local(data[:, variables], 0.5 / 30, 1 / 30**2)[0]
            boundary = prepared.find_markov_boundary(var, candidates)
            assert boundary == [variables[i] for i in np.flatnonzero(is_in_boundary)]
            num_not_empty += len(boundary) > 0
    assert num_not_empty > 20


def test_long_search_can_be_interrupted():
    """There are 2^50 subsets of equally good candidates, so this would never end."""

    rng = np.random.default_rng(0)
    data = rng.normal(size=(100_000, 1)) + rng.normal(size=(100_000, 52))
    prepared = PreparedPartialCorrelationTest(ci_tests.fisher_z, data, len(data), critical=np.full(52, 1 / 27))
    Timer(0.5, interrupt_main).start()
    with pytest.raises(KeyboardInterrupt):
        prepared.find_sep_set(0, 51, list(range(1, 51)), smallest=True)


@pytest.mark.skipif(sys.platform == "win32", reason="Windows has no timer that sends a signal")
def test_long_discrete_search_can_be_interrupted():
    """The first two variables are equal, so that none of the 2^40 sets of candidates separates them."""

    data = np.zeros((100, 42))
    data[:50, :2] = 1
    signal.signal(signal.SIGALRM, signal.default_int_handler)
    signal.setitimer(signal.ITIMER_REAL, 0.5)
    with pytest.raises(KeyboardInterrupt):
        prepare_ci_test(ci_tests.chi_square, data).find_sep_set(0, 1, list(range(2, 42)))


def test_discrete_variable_with_many_values():
    """The fast version does not support them, so the algorithms use the ordinary test."""

    data = pd.DataFrame({"sick": np.zeros(300), "age": np.arange(300) / 2})
    assert type(prepare_ci_test(ci_tests.chi_square, data)) is PreparedCiTest
    with pytest.raises(ValueError, match="Column 'age' has 300 different values"):
        compute_mb_discrete(data)


def test_correlation_matrix():
    data = np.random.default_rng(0).normal(5, 2, (900, 2500)).astype(np.float32)  # this is more than one chunk
    corr = linear_algebra.correlation_matrix(data)
    assert np.allclose(corr, np.corrcoef(data, rowvar=False, dtype=np.float64), rtol=0, atol=1e-13)
    assert np.array_equal(corr, corr.T) and corr.flags.c_contiguous


@pytest.mark.parametrize("kernel", range(_core.num_kernels()))
@pytest.mark.parametrize("num_rows, num_vars", [(1, 1), (5, 7), (400, 25), (800, 500)])
def test_products(kernel, num_rows, num_vars):
    """Most processors only use one of the kernels, so the others need a test of their own."""

    rng = np.random.default_rng(0)
    rows, means, sums = rng.normal(size=(num_rows, num_vars)), rng.normal(size=num_vars), np.ones((num_vars, num_vars))
    _core.add_products(sums, rows, means, kernel)
    assert np.allclose(np.triu(sums), np.triu(1 + (rows - means).T @ (rows - means)), rtol=1e-12)


def test_gpu_is_only_used_if_it_can_do_the_work(monkeypatch):
    data = gaussian_data(np.random.default_rng(0))
    expected = compute_mb_gaussian(data)
    monkeypatch.setattr(linear_algebra.gpu, "_MIN_MULTIPLICATIONS", 0)
    assert np.array_equal(compute_mb_gaussian(data), expected)

    monkeypatch.setattr(linear_algebra.gpu, "_is_available", lambda: True)
    monkeypatch.setattr(linear_algebra.gpu, "correlation_matrix", lambda data: None)
    monkeypatch.setattr(linear_algebra.gpu, "strong_partial_correlations", lambda *args: None)
    assert np.array_equal(compute_mb_gaussian(data), expected)

    monkeypatch.setattr(linear_algebra.gpu, "correlation_matrix", lambda data: np.eye(NUM_VARS))
    monkeypatch.setattr(
        linear_algebra.gpu, "strong_partial_correlations", lambda corr, *args: (corr > 0, np.ones(NUM_VARS))
    )
    assert np.array_equal(compute_mb_gaussian(data), np.eye(NUM_VARS, dtype=bool))


@pytest.mark.parametrize("num_vars", [1, 5, 64, 65, 700])
def test_inverse_cholesky_factor(num_vars):
    data = np.random.default_rng(0).normal(size=(3000, num_vars))
    data[:, 1:] += 0.5 * data[:, :-1]
    corr = np.corrcoef(data, rowvar=False).reshape(num_vars, num_vars)
    factor = _core.inverse_cholesky_factor(corr, 1e10)
    assert np.allclose(factor, np.linalg.inv(np.linalg.cholesky(corr)), rtol=0, atol=1e-13)
    assert np.array_equal(factor, np.tril(factor))

    corr[-1], corr[:, -1] = corr[0], corr[:, 0]  # the last variable is a copy of the first one
    corr[-1, -1] = 1
    assert num_vars == 1 or _core.inverse_cholesky_factor(corr, 1e10) is None
    assert _core.inverse_cholesky_factor(np.eye(num_vars), 1) is None  # the limit itself is too much


@pytest.mark.skipif(not linear_algebra.gpu._is_available(), reason="needs PyTorch and an NVIDIA GPU")
def test_gpu(monkeypatch):
    np.random.seed(0)
    data = gen_gaussian_data(gen_er_dag_adj_mat(300, 0.02), 1000, return_numpy=True)
    corr = linear_algebra.correlation_matrix(data)
    strong, inflation = linear_algebra.strong_partial_correlations_if_regular(corr, 0.1)
    monkeypatch.setattr(linear_algebra.gpu, "_MIN_MULTIPLICATIONS", 0)
    assert np.allclose(linear_algebra.gpu.correlation_matrix(data), corr, rtol=0, atol=1e-12)
    strong_on_gpu, inflation_on_gpu = linear_algebra.gpu.strong_partial_correlations(corr, 0.1, 1e10)
    assert np.array_equal(strong_on_gpu, strong) and np.allclose(inflation_on_gpu, inflation)
    assert linear_algebra.gpu.strong_partial_correlations(np.ones((3, 3)), 0.1, 1e10) is None


def _boundaries(data):
    return prepare_ci_test(ci_tests.fisher_z, data).find_markov_boundaries()


@pytest.mark.skipif(sys.platform != "linux", reason="a copy of a process with threads is only safe on Linux")
def test_threads_after_fork():
    """The compiled code uses threads, which do not exist in a process that was copied from another one."""

    data = np.random.default_rng(0).normal(size=(20, 300))
    expected = _boundaries(data)
    with multiprocessing.get_context("fork").Pool(2) as pool:
        assert np.array_equal(pool.map_async(_boundaries, [data] * 2).get(timeout=60), [expected] * 2)

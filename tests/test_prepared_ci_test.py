"""The fast versions of the CI tests must give the same answers as one ordinary test after another."""

import multiprocessing
from functools import partial

import numpy as np
import pytest

from rcd import linear_algebra
from rcd.discrete import PreparedPowerDivergenceTest
from rcd.gaussian import PreparedPartialCorrelationTest
from rcd.prepared_ci_test import PreparedCiTest, prepare_ci_test
from rcd.utilities import ci_tests
from rcd.utilities.data_graph_generation import gen_er_dag_adj_mat, gen_gaussian_data
from rcd.utilities.utils import compute_mb_gaussian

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
        assert slow.find_sep_set(x, y, rest[:k], tuple(rest[k:])) == fast.find_sep_set(x, y, rest[:k], tuple(rest[k:]))
        for num_left_out in range(4):
            assert slow.find_co_parents(x, rest, num_left_out) == fast.find_co_parents(x, rest, num_left_out)


def test_find_sep_set_with_many_candidates():
    """The branch and bound also has to find the first one of the smallest sets when these are not tiny."""

    np.random.seed(0)
    sizes = set()
    for _ in range(30):
        data = gen_gaussian_data(gen_er_dag_adj_mat(12, 0.7), 60, return_numpy=True)
        slow, fast = PreparedCiTest(ci_tests.fisher_z, data), prepare_ci_test(ci_tests.fisher_z, data)
        for x, y in ((0, 11), (3, 4), (10, 11)):
            candidates = [v for v in range(12) if v not in (x, y)][:8]
            sep_set = slow.find_sep_set(x, y, candidates)
            assert fast.find_sep_set(x, y, candidates) == sep_set
            sizes.add(None if sep_set is None else len(sep_set))
    assert len(sizes) > 4


def test_discrete_test_that_is_not_prepared():
    data = discrete_data(np.random.default_rng(0))
    test = prepare_ci_test(partial(ci_tests.power_divergence, lambda_=0.3), data)
    assert type(test) is PreparedCiTest
    with pytest.raises(ValueError, match="Column 1 has 300 different values"):
        prepare_ci_test(ci_tests.chi_square, np.column_stack([np.zeros(300), np.arange(300) / 2]))


def test_correlation_matrix_of_large_data(monkeypatch):
    """Large data are processed in chunks, and the matrix as well."""

    data = np.random.default_rng(0).normal(5, 2, (300, 2500)).astype(np.float32)
    expected = linear_algebra.correlation_matrix(data)
    monkeypatch.setattr(linear_algebra, "CHUNK_SIZE", 100_000)
    corr = linear_algebra.correlation_matrix(data)
    assert np.allclose(corr, expected, rtol=0, atol=1e-13)
    assert np.array_equal(corr, corr.T) and corr.flags.c_contiguous


def test_gpu_is_only_used_if_it_can_do_the_work(monkeypatch):
    data = gaussian_data(np.random.default_rng(0))
    expected = compute_mb_gaussian(data)
    monkeypatch.setattr(linear_algebra, "CHUNK_SIZE", 0)
    monkeypatch.setattr(linear_algebra.gpu, "_MIN_MULTIPLICATIONS", 0)
    assert np.array_equal(compute_mb_gaussian(data), expected)

    monkeypatch.setattr(linear_algebra.gpu, "_is_available", lambda: True)
    monkeypatch.setattr(linear_algebra.gpu, "correlation_matrix", lambda data: None)
    monkeypatch.setattr(linear_algebra.gpu, "strong_partial_correlations", lambda *args: None)
    assert np.array_equal(compute_mb_gaussian(data), expected)

    monkeypatch.setattr(linear_algebra.gpu, "correlation_matrix", lambda data: np.eye(NUM_VARS))
    monkeypatch.setattr(linear_algebra.gpu, "strong_partial_correlations", lambda corr, *args: corr > 0)
    assert np.array_equal(compute_mb_gaussian(data), np.eye(NUM_VARS, dtype=bool))


@pytest.mark.skipif(not linear_algebra.gpu._is_available(), reason="needs PyTorch and an NVIDIA GPU")
def test_gpu(monkeypatch):
    np.random.seed(0)
    data = gen_gaussian_data(gen_er_dag_adj_mat(300, 0.02), 1000, return_numpy=True)
    corr = linear_algebra.correlation_matrix(data)
    strong = linear_algebra.strong_partial_correlations(corr, 0.1)
    monkeypatch.setattr(linear_algebra.gpu, "_MIN_MULTIPLICATIONS", 0)
    assert np.allclose(linear_algebra.gpu.correlation_matrix(data), corr, rtol=0, atol=1e-12)
    assert np.array_equal(linear_algebra.gpu.strong_partial_correlations(corr, 0.1, 1e10), strong)
    assert linear_algebra.gpu.strong_partial_correlations(np.ones((3, 3)), 0.1, 1e10) is None


def _boundaries(data):
    return prepare_ci_test(ci_tests.fisher_z, data).find_markov_boundaries(range(data.shape[1]))


def test_threads_after_fork():
    """The compiled code uses threads, which do not exist in a process that was copied from another one."""

    data = np.random.default_rng(0).normal(size=(20, 300))
    expected = _boundaries(data)
    for method in multiprocessing.get_all_start_methods():
        with multiprocessing.get_context(method).Pool(2) as pool:
            assert np.array_equal(pool.map_async(_boundaries, [data] * 2).get(timeout=60), [expected] * 2)

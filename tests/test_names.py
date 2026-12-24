"""Tests of the nodes of the learned graphs, which are the column names of a DataFrame."""

import networkx as nx
import numpy as np
import pandas as pd
import pytest

from rcd import l_marvel, marvel, rol_hc, rsl_d, rsl_w
from rcd.utilities.ci_tests import fisher_z
from rcd.utilities.data_graph_generation import gen_er_dag_adj_mat, gen_gaussian_data
from rcd.utilities.orientation import dag_to_cpdag
from rcd.utilities.pag import dag_to_mag, mag_to_pag
from rcd.utilities.utils import f1_score_edges, name_nodes

LEARNERS = {
    "rsl_d": (rsl_d, {}),
    "rsl_w": (rsl_w, {"clique_num": 3}),
    "marvel": (marvel, {}),
    "rol_hc": (rol_hc, {"max_iters": 5, "max_swaps": 3}),
    "l_marvel": (l_marvel, {}),
}
FUNCTIONS = [
    pytest.param(getattr(module, function), arguments, id=f"{name}-{function}")
    for name, (module, arguments) in LEARNERS.items()
    for function in ("learn_and_get_skeleton", "learn_and_get_cpdag", "learn_and_get_pag")
    if hasattr(module, function)
]
NAMES = {
    "text": ["bmi", "age", "sex", "smoking", "stroke", "asthma", "income", "sport"],
    "other integers": [3, 1, 0, 2, 7, 6, 10, 4],
    "no names": range(8),
}


@pytest.fixture(scope="module")
def data():
    np.random.seed(2308)
    return gen_gaussian_data(gen_er_dag_adj_mat(8, 0.3), 300, return_numpy=True)


@pytest.mark.parametrize("names", NAMES.values(), ids=NAMES)
@pytest.mark.parametrize(("learn", "arguments"), FUNCTIONS)
def test_nodes_are_the_column_names(learn, arguments, names, data):
    graph = learn(fisher_z, data, **arguments)
    named_graph = learn(fisher_z, pd.DataFrame(data, columns=names), **arguments)

    assert list(graph) == list(range(8))
    assert list(named_graph) == list(names)
    edges = [(names[a], names[b], marks) for a, b, marks in graph.edges(data=True)]
    assert edges and list(named_graph.edges(data=True)) == edges


def test_ci_test_and_markov_boundary_function_get_an_array_and_column_indices(data):
    def ci_test(x, y, cond_set, data):
        assert isinstance(data, np.ndarray) and {x, y, *cond_set} <= set(range(8))
        return fisher_z(x, y, cond_set, data)

    def find_markov_boundaries(data):
        assert isinstance(data, np.ndarray)
        return ~np.eye(8, dtype=bool)

    rsl_d.learn_and_get_cpdag(ci_test, pd.DataFrame(data, columns=NAMES["text"]), find_markov_boundaries)


@pytest.mark.parametrize("ci_test", [fisher_z, "auto"], ids=["fisher_z", "auto"])
@pytest.mark.parametrize(("learn", "arguments"), FUNCTIONS)
def test_columns_with_the_same_name(learn, arguments, ci_test, data):
    with pytest.raises(ValueError, match="Several columns are called 'age'"):
        learn(ci_test, pd.DataFrame(data, columns=["bmi", "age", "sex", "age", "x", "y", "z", "w"]), **arguments)


def test_true_graphs_with_names():
    """The functions that describe the true graph give the same result for named variables."""

    dag = nx.from_numpy_array(gen_er_dag_adj_mat(8, 0.4), create_using=nx.DiGraph)
    names = pd.DataFrame(columns=NAMES["text"])
    named_dag = name_nodes(dag, names)

    named_cpdag = dag_to_cpdag(named_dag)
    assert nx.utils.graphs_equal(named_cpdag, name_nodes(dag_to_cpdag(dag), names))
    assert f1_score_edges(named_dag, named_cpdag) == 1

    named_pag = mag_to_pag(dag_to_mag(named_dag, NAMES["text"][:6]))
    assert nx.utils.graphs_equal(named_pag, name_nodes(mag_to_pag(dag_to_mag(dag, range(6))), names))

import os
from functools import partial

import networkx as nx
import numpy as np
import pandas as pd
import pytest
from test_pag import make_graph

from rcd import l_marvel, rsl_d
from rcd.stability import _learn_from_resample, _start_worker, _work, link_stability
from rcd.utilities.ci_tests import additive_regression, fisher_z
from rcd.utilities.data_graph_generation import gen_gaussian_data

# W -> Y <- X, and Y -> Z
ADJ_MAT = nx.to_numpy_array(nx.DiGraph([(0, 2), (1, 2), (2, 3)]), nodelist=range(4))


@pytest.fixture
def data():
    np.random.seed(2308)
    return gen_gaussian_data(ADJ_MAT, 500).set_axis([*"WXYZ"], axis=1)


@pytest.mark.parametrize(
    ("graph", "edges"),
    [
        (nx.Graph([(0, 1)]), {(0, 1): "---"}),
        (nx.DiGraph([(0, 1), (1, 0), (2, 1)]), {(0, 1): "---", (1, 2): "<--"}),
        (nx.DiGraph([("x", "y")]), {("x", "y"): "-->"}),
        (make_graph("0o->1 1<->2 2-->3 3o-o0"), {(0, 1): "o->", (0, 3): "o-o", (1, 2): "<->", (2, 3): "-->"}),
    ],
    ids=["skeleton", "CPDAG", "names", "PAG"],
)
def test_edge_types(graph, edges):
    data = pd.DataFrame(np.random.default_rng(0).normal(size=(5, 6)), columns=[0, 1, 2, 3, "x", "y"])
    table = link_stability(lambda data: graph, data, num_resamples=3, num_processes=1)
    assert (table["link"] == 1).all()
    assert {(row["a"], row["b"]): table.columns[3:][row.iloc[3:] == 1].item() for _, row in table.iterrows()} == edges


@pytest.mark.parametrize("data_type", [np.asarray, pd.DataFrame])
def test_shares_of_different_graphs(data_type):
    """The learned graph has an edge if row 0 is in the resample, and the edge has either direction equally often."""

    def learn(data):
        values = np.asarray(data)[:, 0]
        graph = nx.empty_graph(2, create_using=nx.DiGraph)
        if 0 in values:
            graph.add_edge(*((0, 1) if values[0] < values[1] else (1, 0)))
        return graph

    table = link_stability(learn, data_type(np.arange(24).reshape(12, 2)), num_resamples=2000, num_processes=1)
    assert table.columns.tolist() == ["a", "b", "link", "-->", "<--"]
    a, b, link, forward, backward = table.iloc[0]
    assert (a, b) == (0, 1)
    assert link == pytest.approx(2 / 3, abs=0.04)
    assert forward + backward == pytest.approx(link)
    assert forward == pytest.approx(link / 2, abs=0.05)


@pytest.mark.parametrize(("replace", "num_rows"), [(False, 40), (True, 60)])
def test_rows_of_a_resample(data, replace, num_rows):
    def learn(resample):
        assert len(resample) == num_rows and resample.index.is_unique != replace
        return nx.empty_graph(4)

    link_stability(learn, data[:60], num_resamples=3, replace=replace)


def test_repeated_rows_give_false_links():
    """X and Y are independent causes of Z, but additive_regression links them in many resamples with repeated rows."""

    x, y, noise = np.random.default_rng(3).normal(size=(3, 300))
    learn = partial(rsl_d.learn_and_get_skeleton, partial(additive_regression, significance_level=0.05))
    tables = [
        link_stability(learn, np.stack([x, y, x + y + noise], 1), 20, replace=replace) for replace in (True, False)
    ]
    with_replacement, without = (table.set_index(["a", "b"])["link"].get((0, 1), 0) for table in tables)
    assert without <= 0.1 and with_replacement >= 0.4


@pytest.mark.parametrize("value", [0, np.nan], ids=["complete", "with a missing value"])
def test_rare_category(data, value):
    """Only row 0 is sick. In the resamples without this row, about a third, the column has no edges."""

    data["sick"] = 0.0
    data.loc[1, "sick"] = value
    data.loc[0, ["X", "sick"]] = 50, 1
    table = link_stability(partial(rsl_d.learn_and_get_skeleton, fisher_z), data, num_resamples=30)
    links = table.set_index(["a", "b"])["link"]
    assert links["Y", "Z"] == 1 and links["X", "sick"] == pytest.approx(2 / 3, abs=0.2)


def test_no_links():
    """No variable varies in these resamples, and the algorithms cannot learn from an empty table."""

    table = link_stability(partial(rsl_d.learn_and_get_cpdag, fisher_z), np.zeros((5, 4)), num_resamples=3)
    assert table.empty and table.columns.tolist() == ["a", "b", "link"]


def test_order_of_the_nodes_does_not_matter(data):
    def learn(resample):
        return nx.Graph([("W", "X") if resample.index[0] % 2 else ("X", "W")])

    table = link_stability(learn, data, num_resamples=20)
    assert table.values.tolist() == [["W", "X", 1, 1]]


@pytest.mark.parametrize("learn", [rsl_d.learn_and_get_cpdag, l_marvel.learn_and_get_pag], ids=["rsl_d", "l_marvel"])
def test_real_links_come_first(learn, data):
    table = link_stability(partial(learn, fisher_z), data, num_resamples=20, num_processes=2)
    assert set(zip(table["a"][:3], table["b"][:3])) == {("W", "Y"), ("X", "Y"), ("Y", "Z")}
    assert table["link"].is_monotonic_decreasing and table["link"][2] > 0.9 and table["link"][0] == 1
    pd.testing.assert_frame_equal(
        table, link_stability(partial(learn, fisher_z), data, num_resamples=20, num_processes=1)
    )


def test_worker_uses_one_thread(data, monkeypatch):
    """This runs in other processes, so do it here once more, where errors and coverage are visible."""

    monkeypatch.setenv("OMP_NUM_THREADS", "4")
    learn, seed = partial(rsl_d.learn_and_get_skeleton, fisher_z), np.random.SeedSequence(0)
    _start_worker(learn, data, True)
    assert os.environ["OMP_NUM_THREADS"] == "1"
    assert _work(seed) == _learn_from_resample(learn, data, True, seed)

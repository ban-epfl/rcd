from itertools import chain, combinations, product

import networkx as nx
import numpy as np
import pytest

from ground_truth import random_graphs
from rcd.utilities.ci_tests import is_m_separated
from rcd.utilities.pag import dag_to_mag, mag_to_pag, orient_skeleton_with_latents

# skeletons that need a certain orientation rule, or on which contradicting CI tests do not lead to a valid PAG directly
SKELETONS = {
    "R3": [(0, 1), (0, 2), (0, 3), (1, 2), (2, 3)],
    "R9": [(0, 1), (1, 2), (2, 3), (3, 0)],
    "R4 with two colliders": [(0, 1), (1, 2), (2, 3), (1, 4), (2, 4), (3, 4)],
    "contradictions": [(0, 1), (0, 2), (1, 2), (1, 3), (1, 4), (2, 3), (2, 4)],
}


def make_graph(edges):
    """Build a MAG or PAG from text like ``"0o->1 1-->2"``."""

    graph = nx.DiGraph()
    for a, mark_a, _, mark_b, b in edges.split():
        graph.add_edge(int(a), int(b), mark=mark_b)
        graph.add_edge(int(b), int(a), mark=mark_a.replace("<", ">"))
    return graph


def add_latent_variables(mag):
    """Return a DAG with the same independencies, in which every ``<->`` edge is a latent common cause."""

    dag = nx.empty_graph(mag.nodes, create_using=nx.DiGraph)
    for a, b in nx.Graph(mag).edges:
        if mag[a][b]["mark"] == mag[b][a]["mark"]:
            latent = len(dag)
            dag.add_edges_from([(latent, a), (latent, b)])
        else:
            dag.add_edge(*((a, b) if mag[a][b]["mark"] == ">" else (b, a)))
    return dag


def get_independencies(mag):
    """Return all sets that separate each pair of non-adjacent variables, or ``None`` if this is not a MAG."""

    dag = add_latent_variables(mag)
    if not nx.is_directed_acyclic_graph(dag):
        return None
    if any(mag[a][b]["mark"] == ">" and b in nx.ancestors(dag, a) for a, b in mag.edges):
        return None  # not ancestral

    independencies = {}
    for x, y in nx.non_edges(nx.Graph(mag)):
        others = [v for v in mag if v not in (x, y)]
        sets = [set(z) for size in range(len(mag) - 1) for z in combinations(others, size)]
        independencies[x, y] = [z for z in sets if nx.is_d_separator(dag, {x}, {y}, z)]
        if not independencies[x, y]:
            return None  # not maximal
    return independencies


def get_equivalence_classes(skeleton):
    """Yield the MAGs, the independencies and the PAG of every equivalence class with this skeleton.

    This lists all graphs instead of using orientation rules, so it does not depend on the code that we test.
    """

    classes = {}
    for edges in product(["-->", "<--", "<->"], repeat=len(skeleton)):
        mag = make_graph(" ".join(f"{a}{edge}{b}" for (a, b), edge in zip(skeleton, edges)))
        independencies = get_independencies(mag)
        if independencies is not None:
            classes.setdefault(str(independencies), (independencies, []))[1].append(mag)

    for independencies, mags in classes.values():
        pag = nx.DiGraph()
        for a, b in mags[0].edges:
            marks = {mag[a][b]["mark"] for mag in mags}
            pag.add_edge(a, b, mark=marks.pop() if len(marks) == 1 else "o")
        yield mags, independencies, pag


@pytest.fixture(scope="module", params=SKELETONS)
def equivalence_classes(request):
    return list(get_equivalence_classes(SKELETONS[request.param]))


def test_pag_of_every_equivalence_class(equivalence_classes):
    rng = np.random.default_rng(2308)
    for mags, independencies, pag in equivalence_classes:
        for mag in mags:
            assert nx.utils.graphs_equal(mag_to_pag(mag), pag)

        # any separating sets give the same result
        sep_sets = {frozenset(pair): rng.choice(sets) for pair, sets in independencies.items()}
        learned = orient_skeleton_with_latents(nx.Graph(pag), lambda x, y: sep_sets[frozenset((x, y))])
        assert nx.utils.graphs_equal(learned, pag)


def test_contradicting_separating_sets_give_a_valid_pag(equivalence_classes):
    pags = [pag for _, _, pag in equivalence_classes]
    skeleton = nx.Graph(pags[0])
    pairs = [frozenset(pair) for pair in nx.non_edges(skeleton)]
    for seed in range(100):
        rng = np.random.default_rng(seed)
        sep_sets = {pair: {v for v in skeleton if rng.random() < 0.5} for pair in pairs}
        learned = orient_skeleton_with_latents(skeleton, lambda x, y: sep_sets[frozenset((x, y))])
        assert any(nx.utils.graphs_equal(learned, pag) for pag in pags)


@pytest.mark.parametrize(
    ("mag", "pag"),
    [
        (
            "0-->3 1-->3 2-->3 1-->4 2-->4 4-->3 4-->5 5-->3 5-->0 6-->0",
            "0-->3 1o->3 2o->3 1o->4 2o->4 4-->3 4-->5 5-->3 5-->0 6o->0",
        ),
        ("0-->1 2-->1 4-->1 3-->0 4-->0 3-->2 2-->4 3-->4", "0-->1 2-->1 4-->1 3o-o0 4o-o0 3o-o2 2o-o4 3o-o4"),
    ],
    ids=["R8", "R10"],
)
def test_rules_that_need_many_edges(mag, pag):
    """Listing all graphs with these skeletons takes too long here, so we did that once to find the correct PAGs."""

    assert nx.utils.graphs_equal(mag_to_pag(make_graph(mag)), make_graph(pag))


def test_mag_has_the_independencies_of_the_dag():
    for truth in random_graphs(30, num_vars=5, edge_prob=0.35, num_latent=3):
        mag = dag_to_mag(truth.dag, range(truth.num_observed))
        assert nx.utils.edges_equal(nx.Graph(mag).edges, truth.skeleton.edges)
        for x, y in combinations(mag, 2):
            others = [v for v in mag if v not in (x, y)]
            for z in chain.from_iterable(combinations(others, size) for size in range(len(others) + 1)):
                assert is_m_separated(mag, x, y, z) == truth.ci_test(x, y, z)


def test_is_m_separated_needs_a_mag():
    with pytest.raises(ValueError):
        is_m_separated(make_graph("0o->1 1-->2"), 0, 2, [1])

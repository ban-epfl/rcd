"""Tests of what the learned graphs look like with background knowledge."""

import networkx as nx
import numpy as np
import pytest

from ground_truth import agrees, find_cpdag, random_graphs, random_knowledge
from rcd.background_knowledge import BackgroundKnowledge
from rcd.utilities.orientation import dag_to_cpdag, orient_skeleton
from rcd.utilities.pag import _get_directed_edges, mag_to_pag, orient_skeleton_with_latents
from test_pag import SKELETONS, get_equivalence_classes, make_graph

ALL_IN_TIERS = {"tiered": 1}
SOME_IN_TIERS = {"tiered": 0.6, "known_links": 0.2}
LINKS = {"tiered": 0, "known_links": 0.2}


def random_sep_sets(skeleton, rng):
    """Return random separating sets, which mostly contradict each other and the background knowledge."""

    sep_sets = {frozenset(pair): {v for v in skeleton if rng.random() < 0.5} for pair in nx.non_edges(skeleton)}
    return lambda x, y: sep_sets[frozenset((x, y))]


def test_forbidden_directions():
    knowledge = BackgroundKnowledge(tiers=[["a", "b"], ["c"]], required=[("a", "b")], forbidden=[("b", "d")])
    variables = ["a", "b", "c", "d"]
    forbidden = {(x, y) for x in variables for y in variables if knowledge.forbids(x, y)}
    assert forbidden == {("c", "a"), ("c", "b"), ("b", "a"), ("b", "d")}
    assert knowledge.find_possibly_last(variables) == ["c", "d"]
    assert knowledge.find_possibly_last(["a", "d"]) == ["a", "d"]
    assert knowledge.find_possibly_last(["d"]) == ["d"]


def test_names_become_column_indices():
    knowledge = BackgroundKnowledge([["age"], ["bmi", "smoking"]], [("age", "bmi")], [("bmi", "smoking")])
    indexed = knowledge.with_column_indices(["bmi", "age", "smoking"])
    assert (indexed.tiers, indexed.required, indexed.forbidden) == ([[1], [0, 2]], {(1, 0)}, {(0, 2)})
    with pytest.raises(ValueError, match="smoking"):
        knowledge.with_column_indices(["bmi", "age"])


@pytest.mark.parametrize(
    "arguments",
    [
        {"tiers": [["a"], ["a", "b"]]},
        {"required": [("a", "b")], "forbidden": [("a", "b")]},
        {"required": [("a", "b"), ("b", "c"), ("c", "a")]},
        {"tiers": [["a"], [], ["b"]], "required": [("b", "c"), ("c", "a")]},
    ],
    ids=["two tiers", "required and forbidden", "cycle", "back in time"],
)
def test_knowledge_that_contradicts_itself(arguments):
    with pytest.raises(ValueError):
        BackgroundKnowledge(**arguments)


@pytest.mark.parametrize("kind", [ALL_IN_TIERS, LINKS, SOME_IN_TIERS], ids=["tiers", "links", "both"])
def test_cpdag_has_all_directions_that_follow(kind):
    rng = np.random.default_rng(2308)
    for edge_prob in (0.4, 0.7):
        for truth in random_graphs(60, num_vars=6, edge_prob=edge_prob):
            knowledge = random_knowledge(truth.dag, rng, **kind)
            cpdag = dag_to_cpdag(truth.dag, knowledge)
            correct = find_cpdag(truth.dag, knowledge)
            if kind is SOME_IN_TIERS:  # all directions are correct, but some can be missing
                assert cpdag.edges >= correct.edges
            else:
                assert nx.utils.graphs_equal(cpdag, correct)


def test_fourth_meek_rule():
    """0 - 1 must be 0 -> 1, because 1 -> 0 needs 2 -> 0 to avoid a cycle, and that is a new v-structure."""

    dag = nx.DiGraph([(0, 1), (0, 2), (0, 3), (2, 3), (3, 1)])
    cpdag = dag_to_cpdag(dag, BackgroundKnowledge(required=[(2, 3), (3, 1)]))
    assert cpdag.has_edge(0, 1) and not cpdag.has_edge(1, 0)


@pytest.mark.parametrize("kind", [ALL_IN_TIERS, LINKS, SOME_IN_TIERS], ids=["tiers", "links", "both"])
def test_knowledge_wins_against_the_tests_in_a_cpdag(kind):
    rng = np.random.default_rng(2308)
    for truth in random_graphs(60, num_vars=6, edge_prob=0.5):
        knowledge = random_knowledge(truth.dag, rng, **kind)
        cpdag = orient_skeleton(
            truth.skeleton, random_sep_sets(truth.skeleton, rng), lambda x, y, cond_set: rng.random() < 0.5, knowledge
        )
        assert nx.utils.edges_equal(cpdag.to_undirected().edges, truth.skeleton.edges)
        assert agrees(nx.DiGraph([(a, b) for a, b in cpdag.edges if not cpdag.has_edge(b, a)]), knowledge)


def test_no_graph_has_these_edges_and_agrees_with_the_knowledge():
    knowledge = BackgroundKnowledge(forbidden=[(0, 1), (1, 2), (2, 0)])
    with pytest.raises(ValueError, match="cycle"):
        orient_skeleton(nx.complete_graph(3), None, None, knowledge)


@pytest.fixture(scope="module", params=SKELETONS)
def equivalence_classes(request):
    return [mags for mags, _, _ in get_equivalence_classes(SKELETONS[request.param])]


@pytest.mark.parametrize("kind", [ALL_IN_TIERS, LINKS, SOME_IN_TIERS], ids=["tiers", "links", "both"])
def test_pag_has_no_wrong_marks(equivalence_classes, kind):
    rng = np.random.default_rng(2308)
    for index in rng.integers(len(equivalence_classes), size=30):
        mags = equivalence_classes[index]
        mag = mags[rng.integers(len(mags))]
        knowledge = random_knowledge(_get_directed_edges(mag), rng, **kind)
        pag = mag_to_pag(mag, knowledge)
        possible_mags = [other for other in mags if agrees(_get_directed_edges(other), knowledge)]
        for a, b, mark in pag.edges(data="mark"):
            possible_marks = {other[a][b]["mark"] for other in possible_mags}
            # with links, all marks are correct, but some can be missing
            assert possible_marks == {mark} or (mark == "o" and (len(possible_marks) == 2 or kind is not ALL_IN_TIERS))


@pytest.mark.parametrize("kind", [ALL_IN_TIERS, LINKS, SOME_IN_TIERS], ids=["tiers", "links", "both"])
def test_knowledge_wins_against_the_tests_in_a_pag(equivalence_classes, kind):
    rng = np.random.default_rng(2308)
    skeleton = nx.Graph(equivalence_classes[0][0])
    for index in rng.integers(len(equivalence_classes), size=60):
        knowledge = random_knowledge(_get_directed_edges(equivalence_classes[index][0]), rng, **kind)
        pag = orient_skeleton_with_latents(skeleton, random_sep_sets(skeleton, rng), knowledge)
        # the PAG must represent at least one MAG that agrees with the knowledge
        assert any(
            agrees(_get_directed_edges(mag), knowledge)
            and all(mark in ("o", mag[a][b]["mark"]) for a, b, mark in pag.edges(data="mark"))
            for mags in equivalence_classes
            for mag in mags
        )


def test_no_mag_has_these_edges_and_agrees_with_the_knowledge():
    knowledge = BackgroundKnowledge(required=[(0, 1), (1, 2)], forbidden=[(0, 2)])
    with pytest.raises(ValueError, match="No graph"):
        orient_skeleton_with_latents(nx.complete_graph(3), None, knowledge)


def test_a_forbidden_link_can_still_have_a_latent_common_cause():
    """If neither of two neighbors is a cause of the other, they keep their edge, unlike in a CPDAG."""

    knowledge = BackgroundKnowledge(forbidden=[(0, 1), (1, 0)])
    pag = orient_skeleton_with_latents(nx.path_graph(3), lambda x, y: set(), knowledge)
    assert nx.utils.graphs_equal(pag, make_graph("0<->1 1<-o2"))

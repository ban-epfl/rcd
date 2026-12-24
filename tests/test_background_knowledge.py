"""Tests of what the learned graphs look like with background knowledge."""

from functools import partial

import networkx as nx
import numpy as np
import pandas as pd
import pytest
from ground_truth import agrees, find_cpdag, random_graphs, random_knowledge
from test_orientation import ALGORITHMS
from test_pag import SKELETONS, get_equivalence_classes, make_graph

from rcd import l_marvel, rsl_d
from rcd.background_knowledge import BackgroundKnowledge
from rcd.l_marvel.l_marvel import _LMarvel
from rcd.marvel.marvel import _Marvel
from rcd.rsl.rsl_d import _RSLDiamondFree
from rcd.rsl.rsl_w import _RSLBoundedClique
from rcd.utilities.ci_tests import fisher_z
from rcd.utilities.data_graph_generation import gen_er_dag_adj_mat, gen_gaussian_data
from rcd.utilities.orientation import dag_to_cpdag, orient_skeleton
from rcd.utilities.pag import _get_directed_edges, dag_to_mag, mag_to_pag, orient_skeleton_with_latents
from rcd.utilities.utils import get_clique_number

ALL_IN_TIERS = {"tiered": 1}
SOME_IN_TIERS = {"tiered": 0.6, "known_edges": 0.2}
EDGES = {"tiered": 0, "known_edges": 0.2}


def random_sep_sets(skeleton, rng):
    """Return random separating sets, which mostly contradict each other and the background knowledge."""

    sep_sets = {frozenset(pair): {v for v in skeleton if rng.random() < 0.5} for pair in nx.non_edges(skeleton)}
    return lambda x, y: sep_sets[frozenset((x, y))]


def test_forbidden_directions():
    knowledge = BackgroundKnowledge(tiers=[["a", "b"], ["c"]], required=[("a", "b")], forbidden=[("b", "d")])
    variables = ["a", "b", "c", "d"]
    forbidden = {(x, y) for x in variables for y in variables if knowledge.forbids(x, y)}
    assert forbidden == {("c", "a"), ("c", "b"), ("b", "a"), ("b", "d")}


def test_complete_tiers():
    knowledge = BackgroundKnowledge(tiers=[["a", "b"], [], ["c"]])
    assert knowledge.get_complete_tiers(["a", "b", "c"]) == [{"a", "b"}, {"c"}]
    assert knowledge.get_complete_tiers(["a", "b", "c", "d"]) == [{"a", "b", "c", "d"}]


def test_names_become_column_indices():
    knowledge = BackgroundKnowledge([["age"], ["bmi", "smoking"]], [("age", "bmi")], [("bmi", "smoking")])
    indexed = knowledge.with_column_indices(pd.DataFrame(columns=["bmi", "age", "smoking"]))
    assert (indexed.tiers, indexed.required, indexed.forbidden) == ([[1], [0, 2]], {(1, 0)}, {(0, 2)})
    with pytest.raises(ValueError, match="smoking"):
        knowledge.with_column_indices(pd.DataFrame(columns=["bmi", "age"]))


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


@pytest.mark.parametrize("kind", [ALL_IN_TIERS, EDGES, SOME_IN_TIERS], ids=["tiers", "edges", "both"])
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


@pytest.mark.parametrize("kind", [ALL_IN_TIERS, EDGES, SOME_IN_TIERS], ids=["tiers", "edges", "both"])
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


@pytest.mark.parametrize("kind", [ALL_IN_TIERS, EDGES, SOME_IN_TIERS], ids=["tiers", "edges", "both"])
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
            # with edges, all marks are correct, but some can be missing
            assert possible_marks == {mark} or (mark == "o" and (len(possible_marks) == 2 or kind is not ALL_IN_TIERS))


@pytest.mark.parametrize("kind", [ALL_IN_TIERS, EDGES, SOME_IN_TIERS], ids=["tiers", "edges", "both"])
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
    with pytest.raises(ValueError, match="does not fit"):
        orient_skeleton_with_latents(nx.complete_graph(3), None, knowledge)


def test_a_forbidden_edge_can_still_have_a_latent_common_cause():
    """If neither of two neighbors is a cause of the other, they keep their edge, unlike in a CPDAG."""

    knowledge = BackgroundKnowledge(forbidden=[(0, 1), (1, 0)])
    pag = orient_skeleton_with_latents(nx.path_graph(3), lambda x, y: set(), knowledge)
    assert nx.utils.graphs_equal(pag, make_graph("0<->1 1<-o2"))


@pytest.mark.parametrize("name", ALGORITHMS)
def test_cpdag_with_a_perfect_ci_test(name):
    module, arguments = ALGORITHMS[name]
    rng = np.random.default_rng(2308)
    num_graphs = 0
    for truth in random_graphs(40, num_vars=7, edge_prob=0.3):
        if name in ("rsl_d", "rol_hc") and truth.has_diamond():
            continue
        if name == "rsl_w":
            arguments = {"clique_num": get_clique_number(truth.skeleton)}
        knowledge = random_knowledge(truth.dag, rng, **SOME_IN_TIERS)
        learned = module.learn_and_get_cpdag(
            truth.prepare_fast_ci_test(), truth.data, background_knowledge=knowledge, **arguments
        )
        assert nx.utils.graphs_equal(learned, dag_to_cpdag(truth.dag, knowledge))
        num_graphs += 1
    assert num_graphs > 20


def test_pag_with_a_perfect_ci_test():
    rng = np.random.default_rng(2308)
    for truth in random_graphs(40, num_vars=8, edge_prob=0.3, num_latent=2):
        mag = dag_to_mag(truth.dag, range(truth.num_observed))
        knowledge = random_knowledge(_get_directed_edges(mag), rng, **SOME_IN_TIERS)
        pag = l_marvel.learn_and_get_pag(truth.prepare_fast_ci_test(), truth.data, background_knowledge=knowledge)
        assert nx.utils.graphs_equal(pag, mag_to_pag(mag, knowledge))


@pytest.mark.parametrize(
    "learner_class", [_RSLDiamondFree, partial(_RSLBoundedClique, clique_num=3), _Marvel, _LMarvel]
)
def test_the_last_tier_is_removed_first(learner_class):
    rng = np.random.default_rng(2308)
    num_graphs = 0
    for truth in random_graphs(60, num_vars=8, edge_prob=0.3, num_latent=2 if learner_class is _LMarvel else 0):
        if truth.has_diamond() or get_clique_number(truth.skeleton) > 3:
            continue
        mag = dag_to_mag(truth.dag, range(truth.num_observed))
        knowledge = random_knowledge(_get_directed_edges(mag), rng, **ALL_IN_TIERS)
        learner = learner_class(truth.prepare_fast_ci_test(), truth.data, background_knowledge=knowledge)
        order = learner.run()
        assert [knowledge.tier_of[var] for var in order] == sorted(knowledge.tier_of.values(), reverse=True)
        assert truth.is_removal_order(order)
        assert nx.utils.edges_equal(learner.skeleton.edges, truth.skeleton.edges)
        num_graphs += 1
    assert num_graphs > 20


def test_tiers_prevent_false_edges():
    np.random.seed(2308)
    num_false = {"without": 0, "with": 0}
    for _ in range(10):
        adj_mat = gen_er_dag_adj_mat(30, 0.13)
        data = gen_gaussian_data(adj_mat, 300)
        order = list(nx.topological_sort(nx.from_numpy_array(adj_mat, create_using=nx.DiGraph)))
        tiers = [order[:10], order[10:20], order[20:]]
        for name, knowledge in [("without", BackgroundKnowledge()), ("with", BackgroundKnowledge(tiers))]:
            skeleton = rsl_d.learn_and_get_skeleton(fisher_z, data, background_knowledge=knowledge)
            num_false[name] += sum(not (adj_mat[a, b] or adj_mat[b, a]) for a, b in skeleton.edges)
    assert num_false["with"] < num_false["without"]


@pytest.mark.parametrize("name", [*ALGORITHMS, "l_marvel"])
def test_edges_that_contradict_the_data(name):
    """In the data, a -> b, and c has nothing to do with them. We require c -> b, and forbid any edge of a and b."""

    module, arguments = ALGORITHMS.get(name, (l_marvel, {}))
    np.random.seed(2308)
    adj_mat = np.array([[0, 1, 0], [0, 0, 0], [0, 0, 0]])
    data = gen_gaussian_data(adj_mat, 1000).set_axis(["a", "b", "c"], axis=1)
    knowledge = BackgroundKnowledge(required=[("c", "b")], forbidden=[("a", "b"), ("b", "a")])
    learned = module.learn_and_get_skeleton(fisher_z, data, background_knowledge=knowledge, **arguments)
    assert learned.has_edge("b", "c") and not learned.has_edge("a", "c")
    assert learned.has_edge("a", "b") == (name == "l_marvel")

    if name == "l_marvel":
        pag = l_marvel.learn_and_get_pag(fisher_z, data, background_knowledge=knowledge)
        assert pag["a"]["b"]["mark"] == pag["b"]["a"]["mark"] == ">"
    else:
        cpdag = module.learn_and_get_cpdag(fisher_z, data, background_knowledge=knowledge, **arguments)
        assert list(cpdag.edges) == [("c", "b")]

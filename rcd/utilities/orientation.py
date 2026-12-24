"""Edge directions: from a skeleton to a CPDAG.

CI tests only determine a causal graph up to its Markov equivalence class: all graphs with the same independencies.
These have the same skeleton and the same v-structures ``x -> z <- y``, where ``x`` and ``y`` are not adjacent. The
CPDAG represents the class. An edge is directed if it has the same direction in all graphs of the class, and undirected
otherwise.

Background knowledge excludes some graphs of the class, so more edges can be directed. The graph that represents the
remaining ones is called an MPDAG (maximally oriented partially directed acyclic graph). It looks like a CPDAG.

We store a CPDAG as a ``networkx.DiGraph``, in which an undirected edge ``a - b`` is the two edges ``a -> b`` and
``b -> a``.
"""

from __future__ import annotations

from collections import Counter
from collections.abc import Callable, Collection, Iterable, Iterator
from heapq import heappop, heappush
from itertools import combinations

import networkx as nx

from rcd.background_knowledge import NO_KNOWLEDGE, BackgroundKnowledge


def orient_skeleton(
    skeleton: nx.Graph,
    get_sep_set: Callable[[int, int], set[int]],
    ci_test: Callable[[int, int, list[int]], bool],
    background_knowledge: BackgroundKnowledge = NO_KNOWLEDGE,
    improve_directions: Callable[[nx.DiGraph, Collection[tuple[int, int]]], nx.DiGraph] | None = None,
) -> nx.DiGraph:
    """Turn a skeleton into a CPDAG.

    With perfect CI tests, this is the CPDAG of the causal graph. On real data the tests make mistakes, and there may
    be no causal graph that agrees with all of them. The result is then still the CPDAG of some graph with the given
    skeleton. When two v-structures contradict each other, the one that contradicts the fewest others is kept. When no
    graph without cycles has the remaining v-structures and no others, we change some edge directions or accept some
    other v-structures.

    With background knowledge, it is the MPDAG of a graph that agrees with the knowledge. V-structures that contradict
    the knowledge are ignored. An edge that is forbidden in both directions is left out. A ``ValueError`` is raised if
    the knowledge directs edges in a cycle or back in time.

    Parameters
    ----------
    skeleton : nx.Graph
        The skeleton.
    get_sep_set : Callable[[int, int], set[int]]
        ``get_sep_set(x, y)`` returns a set that separates ``x`` and ``y``. It is only called for variables that are
        not adjacent.
    ci_test : Callable[[int, int, list[int]], bool]
        Conditional independence test, called as ``ci_test(x, y, cond_set)``. We only use it for variables that are not
        adjacent, and ``cond_set`` is empty or one of their common neighbors.
    background_knowledge : BackgroundKnowledge, optional
        Knowledge about the variables in the skeleton, which has to contain all required edges.
    improve_directions : Callable[[nx.DiGraph, Collection[tuple[int, int]]], nx.DiGraph], optional
        Function that reverses some edges of the graph that we found with the tests, before we turn it into a CPDAG. It
        is called with this graph and with the pairs ``(a, b)`` such that ``b`` cannot be a cause of ``a``.

    Returns
    -------
    nx.DiGraph
        The CPDAG. An undirected edge is stored as two edges, one in each direction.
    """

    # Conditioning on z makes x and y dependent if z is their common child, and is needed to separate them otherwise.
    # If the effects of x and y on z are weak, a test given z and many other variables can miss the dependence, and z
    # ends up in the separating set. So we also accept z if x and y are independent without conditioning, and dependent
    # given z alone.
    v_structures = [
        (x, z, y)
        for x, z, y in _unshielded_triples(skeleton)
        if z not in get_sep_set(x, y) or (ci_test(x, y, []) and not ci_test(x, y, [z]))
    ]

    v_structures = [
        (x, z, y)
        for x, z, y in v_structures
        if not background_knowledge.forbids(x, z) and not background_knowledge.forbids(y, z)
    ]

    # the v-structures that contradict the fewest others go first
    votes = Counter(edge for x, z, y in v_structures for edge in [(x, z), (y, z)])
    v_structures.sort(key=lambda triple: votes[triple[1], triple[0]] + votes[triple[1], triple[2]])

    dag = _find_dag(_orient(skeleton, v_structures, background_knowledge), background_knowledge)
    if improve_directions is not None:
        dag = improve_directions(dag, background_knowledge.get_order(dag).edges)
    return dag_to_cpdag(dag, background_knowledge)


def dag_to_cpdag(dag: nx.DiGraph, background_knowledge: BackgroundKnowledge = NO_KNOWLEDGE) -> nx.DiGraph:
    """Return the CPDAG of a causal graph, for example to compare it with a learned one.

    With background knowledge, this is the MPDAG. The knowledge has to agree with ``dag``.
    """

    skeleton = nx.empty_graph(dag.nodes)
    skeleton.add_edges_from(dag.edges)
    v_structures = [(x, z, y) for x, z, y in _unshielded_triples(skeleton) if dag.has_edge(x, z) and dag.has_edge(y, z)]
    return _orient(skeleton, v_structures, background_knowledge)


def _unshielded_triples(skeleton: nx.Graph) -> Iterator[tuple[int, int, int]]:
    """Yield all ``(x, z, y)`` where ``z`` is adjacent to ``x`` and ``y``, which are not adjacent to each other."""

    for z in skeleton:
        for x, y in combinations(skeleton[z], 2):
            if not skeleton.has_edge(x, y):
                yield x, z, y


def _orient(
    skeleton: nx.Graph, v_structures: list[tuple[int, int, int]], background_knowledge: BackgroundKnowledge
) -> nx.DiGraph:
    """Orient the v-structures and what we know, and then all edges whose direction follows from them.

    These are the rules of Meek (1995), "Causal inference and causal explanation with background knowledge". They find
    all such edges (Theorem 4). The fourth rule is only needed with background knowledge.
    """

    graph = nx.DiGraph(skeleton)
    for x, z, y in v_structures:
        if graph.has_edge(x, z) and graph.has_edge(y, z):  # otherwise it contradicts an earlier v-structure
            graph.remove_edges_from([(z, x), (z, y)])
    known = [(a, b) for a, b in graph.edges if background_knowledge.forbids(a, b)]
    graph.remove_edges_from(known)

    def parents(v: int) -> list[int]:
        return [u for u in graph.pred[v] if not graph.has_edge(v, u)]

    def must_be_directed(a: int, b: int) -> bool:
        """Return whether ``a - b`` must be ``a -> b``, because ``b -> a`` is impossible."""

        # rule 1: c -> a <- b would be a new v-structure
        if any(not skeleton.has_edge(c, b) for c in parents(a)):
            return True
        # rule 2: a -> c -> b -> a would be a cycle
        if any(a in parents(c) for c in parents(b)):
            return True
        # rule 3: with b -> a, both c -> a and d -> a are needed to avoid a cycle, which is a new v-structure
        into_b = set(parents(b)) & set(graph[a])
        if any(not skeleton.has_edge(c, d) for c, d in combinations(into_b, 2)):
            return True
        # rule 4: with b -> a and c -> d -> b, c -> a is needed to avoid a cycle, which is a new v-structure
        return len(known) > 0 and any(c in graph[a] and not skeleton.has_edge(c, b) for d in into_b for c in parents(d))

    changed = True
    while changed:
        changed = False
        for a, b in list(graph.edges):
            if graph.has_edge(a, b) and graph.has_edge(b, a) and must_be_directed(a, b):
                graph.remove_edge(b, a)
                changed = True
    return graph


def _find_dag(graph: nx.DiGraph, background_knowledge: BackgroundKnowledge = NO_KNOWLEDGE) -> nx.DiGraph:
    """Direct the undirected edges without new v-structures or cycles (Dor and Tarsi, 1992).

    We repeatedly take a variable that can come last in the causal order, direct its edges towards it, and leave it
    out. If no variable can come last, there is no such DAG. We then take the one that needs the fewest changes, among
    those that background knowledge allows to come last.
    """

    dag = nx.empty_graph(graph.nodes, create_using=nx.DiGraph)
    rest = graph.copy()

    def count_changes(v: int) -> int:
        """Return how many edges would be reversed and v-structures added if ``v`` came last."""

        num_reversed = sum(not rest.has_edge(u, v) for u in rest[v])
        num_v_structures = sum(
            # if v has edges from u and w only, then they are a v-structure already
            (u in rest[v] or w in rest[v]) and not (rest.has_edge(u, w) or rest.has_edge(w, u))
            for u, w in combinations(set(nx.all_neighbors(rest, v)), 2)
        )
        return num_reversed + num_v_structures

    position = {v: i for i, v in enumerate(rest)}  # to choose the first one of equally good variables
    changes, queue = {}, []  # the queue also has old entries, with a number that is wrong by now

    def enqueue(variables: Iterable[int]) -> None:
        for v in variables:
            changes[v] = count_changes(v)
            heappush(queue, (changes[v], position[v], v))

    # Variables without a tier can always come last, and those of a tier as soon as the later tiers are empty.
    enqueue(v for v in rest if v not in background_knowledge.tier_of)
    tiers = [{v for v in tier if v in rest} for tier in background_knowledge.tiers]
    tier = set()
    while len(rest) > 0:
        while tiers and not tier:
            tier = tiers.pop()
            enqueue(tier)
        if not queue:
            raise ValueError(
                f"The background knowledge directs edges between the variables {set(rest)} in a cycle or back in time."
            )
        num_changes, _, last = heappop(queue)
        neighbors = set(nx.all_neighbors(rest, last)) if last in rest else set()
        if changes.get(last) != num_changes or any(background_knowledge.forbids(u, last) for u in neighbors):
            continue  # if a neighbor cannot be a cause, last gets into the queue again when a neighbor is removed
        dag.add_edges_from((u, last) for u in neighbors)
        rest.remove_node(last)
        tier.discard(last)
        del changes[last]
        enqueue(neighbors & changes.keys())
    return dag

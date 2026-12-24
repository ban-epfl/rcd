"""Edge directions when there may be latent variables: from a skeleton to a PAG.

With latent variables, a causal graph over the observed variables is a maximal ancestral graph (MAG). It has two types
of edges:

- ``a --> b``: ``a`` is a direct or indirect cause of ``b``.
- ``a <-> b``: neither is a cause of the other. They have a latent common cause.

CI tests only determine a MAG up to its Markov equivalence class: all MAGs with the same independencies. The partial
ancestral graph (PAG) represents the class. It has an arrowhead or a tail where all MAGs of the class have one, and a
circle where they differ. For example, ``a o-> b`` means that ``b`` is not a cause of ``a``, while ``a`` may or may not
be a cause of ``b``.

We store MAGs and PAGs as a ``networkx.DiGraph``. It has both edges ``(a, b)`` and ``(b, a)`` for every two variables
that are adjacent, and ``graph[a][b]["mark"]`` is the mark at the end of ``b``: ``">"``, ``"-"`` or ``"o"``. So
``a o-> b`` has the mark ``">"`` on ``(a, b)`` and the mark ``"o"`` on ``(b, a)``. NetworkX does not know what the marks
mean, so functions about directions or paths, such as ``nx.ancestors``, do not give the right answer for these graphs.

We assume that there is no selection bias, so there are no undirected edges.
"""

from __future__ import annotations

from collections.abc import Callable, Collection
from itertools import chain, combinations, pairwise

import networkx as nx

from rcd.background_knowledge import NO_KNOWLEDGE, BackgroundKnowledge
from rcd.utilities.ci_tests import is_d_separated
from rcd.utilities.orientation import _find_dag, _unshielded_triples


def orient_skeleton_with_latents(
    skeleton: nx.Graph,
    get_sep_set: Callable[[int, int], set[int]],
    background_knowledge: BackgroundKnowledge = NO_KNOWLEDGE,
) -> nx.DiGraph:
    """Turn a skeleton into a PAG.

    With a perfect CI test, this is the PAG of the causal graph. On real data the tests make mistakes, and there may be
    no causal graph that agrees with all of them. The result is then still a valid PAG with the given skeleton: we look
    for a MAG that is close to what the tests say, and return its PAG.

    Parameters
    ----------
    skeleton : nx.Graph
        The skeleton.
    get_sep_set : Callable[[int, int], set[int]]
        ``get_sep_set(x, y)`` returns a set that separates ``x`` and ``y``. It is only called for variables that are
        not adjacent.
    background_knowledge : BackgroundKnowledge, optional
        Knowledge about the variables in the skeleton.

    Returns
    -------
    nx.DiGraph
        The PAG, with the marks as edge attributes.
    """

    mag = _find_mag(_orient(skeleton, get_sep_set, background_knowledge), background_knowledge)
    return mag_to_pag(mag, background_knowledge)


def dag_to_mag(dag: nx.DiGraph, observed: Collection[int]) -> nx.DiGraph:
    """Return the MAG of a causal graph, in which only the variables in ``observed`` are observed."""

    mag = nx.empty_graph(observed, create_using=nx.DiGraph)
    for a, b in combinations(observed, 2):
        causes_a, causes_b = nx.ancestors(dag, a), nx.ancestors(dag, b)
        # if any set of observed variables separates a and b, then their observed ancestors do too
        if not is_d_separated(dag, a, b, (causes_a | causes_b) & set(observed) - {a, b}):
            mag.add_edge(a, b, mark="-" if b in causes_a else ">")
            mag.add_edge(b, a, mark="-" if a in causes_b else ">")
    return mag


def mag_to_pag(mag: nx.DiGraph, background_knowledge: BackgroundKnowledge = NO_KNOWLEDGE) -> nx.DiGraph:
    """Return the PAG of a MAG, for example to compare it with a learned one."""

    skeleton = nx.empty_graph(mag.nodes)
    skeleton.add_edges_from(mag.edges)

    # in a MAG, two variables that are not adjacent are separated by their ancestors
    ancestors = _get_ancestors(mag)
    return _orient(skeleton, lambda x, y: ancestors[x] | ancestors[y], background_knowledge)


def _orient(
    skeleton: nx.Graph, get_sep_set: Callable[[int, int], set[int]], background_knowledge: BackgroundKnowledge
) -> nx.DiGraph:
    """Apply the orientation rules of the FCI algorithm until nothing changes.

    These are the rules R0 to R4 and R8 to R10 of Zhang (2008), "On the completeness of orientation rules for causal
    discovery in the presence of latent confounders and selection bias". They find all arrowheads and tails that the
    MAGs of the class have in common. R5 to R7 are only needed with selection bias.
    """

    graph = nx.empty_graph(skeleton.nodes, create_using=nx.DiGraph)
    graph.add_edges_from(skeleton.to_directed().edges, mark="o")
    pag = dict(graph.adjacency())  # the same edges and marks, which are found faster in a dictionary

    def is_edge(a: int, edge: str, b: int) -> bool:
        """Return whether ``a`` and ``b`` have this type of edge, where ``*`` stands for any mark."""

        return edge[0].replace("<", ">") in ("*", pag[b][a]["mark"]) and edge[-1] in ("*", pag[a][b]["mark"])

    def find_discriminating_path(b: int, c: int) -> int | None:
        """Return the start ``x`` of a discriminating path ``x, ..., a, b, c`` for ``b``, if there is one.

        This means that ``x`` and ``c`` are not adjacent, and that every variable between ``x`` and ``b`` is a collider
        on the path and a parent of ``c``. As in an unshielded triple, ``b`` is a collider on the path if and only if
        it is not in the separating set of ``x`` and ``c``.
        """

        colliders = [a for a in pag[b] if a in pag[c] and is_edge(b, "*->", a) and is_edge(a, "-->", c)]
        for a in colliders:
            for x in pag[a]:
                if is_edge(x, "*->", a) and x not in pag[c]:
                    return x
                if is_edge(x, "<->", a) and is_edge(x, "-->", c) and x not in colliders:
                    colliders.append(x)
        return None

    def get_path_ends(a: int, b: int) -> set[int]:
        """Return where the uncovered potentially directed paths that start with ``a, b`` can lead.

        On such a path, no edge has an arrowhead at its first variable, and two variables with one other variable in
        between are not adjacent. If ``a --> b``, all of its edges point away from ``a``, since otherwise there would be
        an unshielded collider that R0 did not find.
        """

        steps = [(a, b)]
        seen = {(a, b)}
        for u, v in steps:
            for w in pag[v]:
                is_uncovered = w != u and w not in pag[u]
                if is_uncovered and not is_edge(v, "<-*", w) and (v, w) not in seen:
                    seen.add((v, w))
                    steps.append((v, w))
        return {v for _, v in steps}

    def is_cause(a: int, b: int) -> bool:
        """Return whether ``a o-> b`` must be ``a --> b``, because ``a <-> b`` is impossible."""

        common = pag[a].keys() & pag[b].keys()

        # R8: a is a cause of b
        if any(is_edge(a, "-->", c) and is_edge(c, "-->", b) for c in common):
            return True

        path_ends = {c: get_path_ends(a, c) for c in pag[a] if c != b and not is_edge(a, "<-*", c)}

        # R9: a is not a collider between c and b, so a <-> b needs a --> c, and then a is a cause of b
        if any(c not in pag[b] and b in ends for c, ends in path_ends.items()):
            return True

        # R10: a is not a collider between c and d, so a is a cause of one of them, and both lead to a cause of b
        causes = {c for c in pag[b] if is_edge(c, "-->", b)}
        starts = [c for c, ends in path_ends.items() if ends & causes]
        return any(d not in pag[c] for c, d in combinations(starts, 2))

    def get_mark(a: int, b: int) -> str:
        """Return what the circle in ``a *-o b`` must be, or ``"o"`` if it can still be both."""

        common = pag[a].keys() & pag[b].keys()

        # R2: with a tail at b, one of these arrowheads would point at a cause
        if any(
            is_edge(a, "*->", c) and is_edge(c, "*->", b) and (is_edge(a, "-->", c) or is_edge(c, "-->", b))
            for c in common
        ):
            return ">"

        # R3: with a tail at b, R2 would make a an unshielded collider that R0 did not find
        into_b = [c for c in common if is_edge(c, "*->", b) and is_edge(c, "*-o", a)]
        if any(d not in pag[c] for c, d in combinations(into_b, 2)):
            return ">"

        # R1: with an arrowhead at b, there would be an unshielded collider that R0 did not find
        if any(c != a and c not in pag[a] and is_edge(c, "*->", b) for c in pag[b]):
            return "-"

        # R4: the separating set tells if b is a collider on a discriminating path
        x = find_discriminating_path(b, a)
        if x is not None:
            return "-" if b in get_sep_set(x, a) else ">"

        return "-" if is_edge(b, "o->", a) and is_cause(b, a) else "o"

    for a, b in graph.edges:
        if background_knowledge.forbids(a, b):
            pag[b][a]["mark"] = ">"
        elif (a, b) in background_knowledge.required:
            pag[b][a]["mark"] = "-"

    # R0: if b is a collider, conditioning on it makes a and c dependent. If not, they are dependent without it.
    for a, b, c in _unshielded_triples(skeleton):
        if b not in get_sep_set(a, c) and not is_edge(a, "*--", b) and not is_edge(c, "*--", b):
            pag[a][b]["mark"] = pag[c][b]["mark"] = ">"

    changed = True
    while changed:
        changed = False
        for a, b in graph.edges:
            if pag[a][b]["mark"] == "o" and (mark := get_mark(a, b)) != "o":
                pag[a][b]["mark"] = mark
                if mark == "-":
                    pag[b][a]["mark"] = ">"  # without selection bias, the other end of a tail is an arrowhead
                changed = True
    return graph


def _find_mag(pag: nx.DiGraph, background_knowledge: BackgroundKnowledge = NO_KNOWLEDGE) -> nx.DiGraph:
    """Return a MAG of the class, or a MAG that is close to ``pag`` if that is not a valid PAG.

    For a valid PAG, it is enough to turn ``o->`` into ``-->`` and to direct the ``o-o`` edges without cycles or new
    unshielded colliders (Zhang, 2008). If ``pag`` is not valid, this can put a second arrowhead on some edges, which
    makes them ``<->``. We then direct ``<->`` edges, along the causal order if possible, until the graph is a MAG. If
    background knowledge does not allow that, we make an edge ``<->`` that causes the problem.
    """

    not_bidirected = nx.empty_graph(pag.nodes, create_using=nx.DiGraph)
    not_bidirected.add_edges_from((a, b) for a, b in pag.edges if pag[b][a]["mark"] != ">")
    # forbidden edges are left out here, because they never need a certain order: an edge can always be <->
    dag = _find_dag(not_bidirected, BackgroundKnowledge(background_knowledge.tiers, background_knowledge.required))

    mag = pag.copy()
    for a, b in pag.edges:
        if pag[a][b]["mark"] != ">":
            mag[a][b]["mark"] = ">" if dag.has_edge(a, b) else "-"

    ancestors = _get_ancestors(mag)
    latent = nx.empty_graph(mag.nodes)
    latent.add_edges_from((a, b) for a, b in mag.edges if mag[a][b]["mark"] == mag[b][a]["mark"] == ">")
    position = {v: i for i, v in enumerate(nx.topological_sort(dag))}
    required = nx.empty_graph(mag.nodes, create_using=nx.DiGraph)
    required.add_edges_from(background_knowledge.required)
    undone = set()  # never direct an edge again in the same way, so that this comes to an end
    while (problem := _find_problem(mag, ancestors, latent)) is not None:
        solutions, causal_edges = problem
        solutions = [
            (cause, effect)
            for cause, effect in solutions
            if not background_knowledge.forbids(cause, effect)
            and (cause, effect) not in undone
            and effect not in ancestors[cause]
        ]
        if solutions:
            cause, effect = min(solutions, key=lambda edge: position[edge[0]] > position[edge[1]])
            mag[effect][cause]["mark"] = "-"
            latent.remove_edge(cause, effect)
            for causes in ancestors.values():
                if effect in causes:
                    causes |= ancestors[cause]
            continue

        not_required = [(cause, effect) for cause, effect in causal_edges if not nx.has_path(required, cause, effect)]
        if not not_required:
            raise ValueError(
                f"The background knowledge does not fit the learned edges. {causal_edges} are required, but with these "
                "edges between columns, a forbidden one has to exist too."
            )
        cause, effect = not_required[0]
        mag[effect][cause]["mark"] = ">"
        latent.add_edge(cause, effect)
        ancestors = _get_ancestors(mag)
        undone.add((cause, effect))
    return mag


def _find_problem(
    mag: nx.DiGraph, ancestors: dict[int, set[int]], latent: nx.Graph
) -> tuple[list[tuple[int, int]], list[tuple[int, int]]] | None:
    """Return why a graph without directed cycles is not a MAG, or ``None`` if it is one.

    The reason consists of some ``<->`` edges and some ``-->`` edges. We return all ``(a, b)`` for which it helps to turn
    ``a <-> b`` into ``a --> b``, and all ``(a, b)`` for which it helps to turn ``a --> b`` into ``a <-> b``. ``latent``
    has the ``<->`` edges of the graph.
    """

    def get_causal_edges(cause: int, effect: int) -> list[tuple[int, int]]:
        return list(pairwise(nx.shortest_path(_get_directed_edges(mag), cause, effect)))

    # ancestral: a and b cannot have a <-> edge if one is a cause of the other
    for a, b in latent.edges:
        if a in ancestors[b] or b in ancestors[a]:
            cause, effect = (a, b) if a in ancestors[b] else (b, a)
            return [(cause, effect)], get_causal_edges(cause, effect)

    # maximal: variables that are not adjacent can be separated. This fails if there is an inducing path between them,
    # on which all other variables are colliders and causes of x or y.
    components = {v: component for component in nx.connected_components(latent) for v in component}
    for x in mag:
        # The first variable v on the path cannot be a cause of x, so it is one of y. The last one is a cause of x.
        possible = {
            y
            for v in mag[x]
            if mag[x][v]["mark"] == ">"
            for last in components[v] & ancestors[x]
            for y in mag[last]
            if mag[y][last]["mark"] == ">" and v in ancestors[y] and y not in mag[x]
        }
        for y in sorted(possible):
            colliders = latent.subgraph((ancestors[x] | ancestors[y]) - {x, y})
            starts = [v for v in mag[x] if v in colliders and mag[x][v]["mark"] == ">"]
            ends = {v for v in mag[y] if v in colliders and mag[y][v]["mark"] == ">"}
            for start in starts:
                for end in ends & nx.node_connected_component(colliders, start):
                    path = nx.shortest_path(colliders, start, end)
                    edges = [edge for a, b in pairwise(path) for edge in [(a, b), (b, a)]] + [(start, x), (end, y)]
                    causal_edges = chain.from_iterable(get_causal_edges(v, x if v in ancestors[x] else y) for v in path)
                    return [edge for edge in edges if latent.has_edge(*edge)], list(causal_edges)
    return None


def _get_directed_edges(mag: nx.DiGraph) -> nx.DiGraph:
    """Return the graph of all ``-->`` edges."""

    directed = nx.empty_graph(mag.nodes, create_using=nx.DiGraph)
    directed.add_edges_from((a, b) for a, b in mag.edges if mag[b][a]["mark"] == "-")
    return directed


def _get_ancestors(mag: nx.DiGraph) -> dict[int, set[int]]:
    """Return the direct and indirect causes of every variable, including the variable itself."""

    directed = _get_directed_edges(mag)
    ancestors = {}
    for v in nx.topological_sort(directed):
        ancestors[v] = {v}.union(*(ancestors[u] for u in directed.pred[v]))
    return ancestors

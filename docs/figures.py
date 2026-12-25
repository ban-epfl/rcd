"""Draw the figures of the documentation. Run `python docs/figures.py` after a change.

The pages include the SVG files as text, so that the colors in `extra.css` apply to them. The graphs and the correlations
come from the data of the quickstart, and those of the beach from the cookbook.
"""

import re
from functools import partial
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from rcd import BackgroundKnowledge, l_marvel, link_stability, rsl_d

FOLDER = Path(__file__).parent / "figures"
POSITIONS = {
    "age": (46, 16),
    "exercise": (46, 74),
    "calories": (150, 74),
    "weight": (98, 132),
    "blood_pressure": (98, 190),
}
BEACH = {
    "temperature": (112, 16),
    "ice_cream": (47, 88),
    "drownings": (177, 88),
    "price": (47, 160),
    "lifeguards": (177, 160),
}
HALF_HEIGHT = 13
PANEL = 230  # width and height of a scatter plot


def quickstart_data():
    rng = np.random.default_rng(0)
    data = pd.DataFrame(rng.normal(size=(1000, 5)), columns=["age", "exercise", "calories", "weight", "blood_pressure"])
    data["exercise"] -= data["age"]
    data["weight"] += data["calories"] - data["exercise"]
    data["blood_pressure"] += data["weight"]
    return data


def people():
    """Return the same data in units of daily life. This does not change the graph."""

    means, scales = [50, 5, 2400, 75, 120], [10, 1, 250, 6, 6]
    return (quickstart_data() * scales + means).round({"age": 0, "exercise": 1, "calories": 0, "weight": 0, "blood_pressure": 0})


def save(name, label, width, height, shapes):
    svg = f'<svg class="figure" viewBox="0 0 {width} {height}" role="img" aria-label="{label}">{"".join(shapes)}</svg>\n'
    (FOLDER / f"{name}.svg").write_text(svg, encoding="utf-8")


def half_width(variable):
    return len(variable) * 3.7 + 10


def end_of_edge(a, b, positions):
    """Return where the edge between a and b leaves the box of a."""

    (x, y), (x2, y2) = positions[a], positions[b]
    dx, dy = x2 - x, y2 - y
    share = min((half + 2) / abs(d) for half, d in ((half_width(a), dx), (HALF_HEIGHT, dy)) if d)
    return np.array([x + dx * share, y + dy * share])


def draw_edge(start, end, marks="--"):
    """Draw an edge with a mark at each end: "-", ">" for an arrowhead or "o" for a circle."""

    direction = (end - start) / np.linalg.norm(end - start)
    side = np.array([-direction[1], direction[0]])
    line, shapes = [start, end], []
    for i, (tip, inwards) in enumerate(((start, direction), (end, -direction))):
        if marks[i] == ">":
            corners = [tip, tip + 9 * inwards + 4 * side, tip + 9 * inwards - 4 * side]
            shapes.append(f'<polygon class="tip" points="{" ".join(f"{x:.1f},{y:.1f}" for x, y in corners)}"/>')
            line[i] = tip + 6 * inwards
        elif marks[i] == "o":
            x, y = tip + 4 * inwards
            shapes.append(f'<circle class="circle" cx="{x:.1f}" cy="{y:.1f}" r="3.6"/>')
            line[i] = tip + 7.6 * inwards
    (x, y), (x2, y2) = line
    css = "weak" if marks == ".." else ""
    return f'<line class="edge {css}" x1="{x:.1f}" y1="{y:.1f}" x2="{x2:.1f}" y2="{y2:.1f}"/>' + "".join(shapes)


def draw_share(start, end, share):
    """Write how often an edge was found next to it."""

    x, y = (start + end) / 2
    dx, dy = end - start
    if dy == 0:
        return f'<text class="weak" x="{x:.1f}" y="{y - 17:.1f}">{share:.0%}</text>'
    side = "right" if dx * dy <= 0 else "left"
    return f'<text class="{side}" x="{x + (7 if side == "right" else -7):.1f}" y="{y + 4.5:.1f}">{share:.0%}</text>'


def draw_graph(name, label, edges, gone=(), without=(), positions=POSITIONS, marked=(), shares=None):
    """Edges are pairs of variables with their marks. The variables in `gone` are grey."""

    shapes = []
    for (a, b), marks in edges.items():
        start, end = end_of_edge(a, b, positions), end_of_edge(b, a, positions)
        if (a, b) in marked:
            (x, y), (x2, y2) = start, end
            shapes.append(f'<line class="marker" x1="{x:.1f}" y1="{y:.1f}" x2="{x2:.1f}" y2="{y2:.1f}"/>')
        shapes.append(draw_edge(start, end, marks))
        if shares:
            shapes.append(draw_share(start, end, shares[a, b]))
    for variable, (x, y) in positions.items():
        if variable in without:
            continue
        css, half = "gone" if variable in gone else "", half_width(variable)
        shapes.append(
            f'<g class="node {css}"><rect x="{x - half:.1f}" y="{y - HALF_HEIGHT}" width="{2 * half:.1f}" '
            f'height="{2 * HALF_HEIGHT}" rx="{HALF_HEIGHT}"/><text x="{x}" y="{y + 4.5}">{variable}</text></g>'
        )
    width = max(int(x + half_width(variable)) for variable, (x, _) in positions.items()) + 7
    height = max(y for _, y in positions.values()) + 16
    save(name, label, width, height, shapes)


def cpdag_marks(cpdag):
    return {(a, b): "--" if cpdag.has_edge(b, a) else "->" for a, b in cpdag.edges if (b, a) not in cpdag.edges or a < b}


def pag_marks(pag):
    return {(a, b): pag[b][a]["mark"] + pag[a][b]["mark"] for a, b in pag.to_undirected().edges}


def read_code(page):
    text = (FOLDER.parent / f"docs/guide/{page}.md").read_text(encoding="utf-8")
    return "\n".join(re.findall(r"```python\n(.*?)```", text, re.DOTALL))


def draw_beach():
    """Run the code of the cookbook, and compare its graph with the one of RSL-D and the true one."""

    names = {"data": quickstart_data()}
    exec(read_code("cookbook"), names)
    causes = {"ice_cream": ("temperature", "price"), "drownings": ("temperature", "lifeguards")}
    edges = {(cause, effect): "->" for effect in causes for cause in causes[effect]}
    draw_graph("beach-true", "The true graph", edges, gone=["temperature"], positions=BEACH)
    marks = cpdag_marks(rsl_d.learn_and_get_cpdag("fisher_z", names["beach"]))
    draw_graph("beach-cpdag", "The CPDAG of RSL-D", marks, without=["temperature"], positions=BEACH)
    draw_graph("beach-pag", "The PAG", pag_marks(names["pag"]), without=["temperature"], positions=BEACH)


def draw_graphs(data):
    skeleton = rsl_d.learn_and_get_skeleton("fisher_z", data)
    draw_graph("skeleton", "The skeleton", {edge: "--" for edge in skeleton.edges})

    cpdag = rsl_d.learn_and_get_cpdag("fisher_z", data)
    marks = cpdag_marks(cpdag)
    draw_graph("cpdag", "The CPDAG", marks)
    draw_graph("age-first", "The same graph with age -> exercise", {**marks, ("age", "exercise"): "->"})
    draw_graph("exercise-first", "The same graph with exercise -> age", {**marks, ("age", "exercise"): ">-"})

    knowledge = BackgroundKnowledge(time_order=[["age"], ["exercise", "calories", "weight", "blood_pressure"]])
    known = rsl_d.learn_and_get_cpdag("fisher_z", data, background_knowledge=knowledge)
    draw_graph("known", "The graph with the order in time", cpdag_marks(known), marked=[("age", "exercise")])

    pag = l_marvel.learn_and_get_pag("fisher_z", data.drop(columns="weight"))
    draw_graph("pag", "The PAG without the weight", pag_marks(pag), without=["weight"])

    marks = pag_marks(l_marvel.learn_and_get_pag("fisher_z", data))
    circles = [edge for edge, ends in marks.items() if "o" in ends]
    draw_graph("pag-all", "The PAG, with a circle where the data cannot tell", marks, marked=circles)

    table = link_stability(partial(rsl_d.learn_and_get_cpdag, "fisher_z"), data)
    shares = {(a, b): share for a, b, share in zip(table["a"], table["b"], table["link"], strict=True) if share >= 0.1}
    marks = {edge: marks for edge, marks in cpdag_marks(cpdag).items() if edge in shares}
    draw_graph("stability", "How often each edge was found", marks | dict.fromkeys(shares.keys() - marks, ".."), shares=shares)

    for name, marks in {"cause": "->", "latent": ">>", "not-a-cause": "o>", "unknown": "oo"}.items():
        ends = "".join(f'<text class="end" x="{x}" y="14.5">{variable}</text>' for variable, x in (("a", 7), ("b", 83)))
        save(f"mark-{name}", name, 90, 20, [ends, draw_edge(np.array([17.0, 10]), np.array([73.0, 10]), marks)])


def draw_people():
    """Write the first rows of the data as a table, and draw the graph learned from all rows."""

    data = people()
    head = "".join(f"<th>{name}</th>" for name in data.columns)
    rows = "".join("<tr>" + "".join(f"<td>{value:g}</td>" for value in row) + "</tr>" for row in data.head(5).to_numpy())
    foot = f'<tr><td colspan="5">{len(data):,} simulated people</td></tr>'
    table = f'<table class="data"><thead><tr>{head}</tr></thead><tbody>{rows}</tbody><tfoot>{foot}</tfoot></table>\n'
    (FOLDER / "people.html").write_text(table, encoding="utf-8")
    draw_graph("people", "The causal graph learned from the table", cpdag_marks(rsl_d.learn_and_get_cpdag("auto", data)))


def draw_panel(name, label, x, y, x_label, y_label, line=None):
    """Draw a scatter plot, and optionally a line through it."""

    limits = [(values.min() - 0.06 * np.ptp(values), values.max() + 0.06 * np.ptp(values)) for values in (x, y)]

    def scale(x, y):
        left, bottom = ((values - low) / (high - low) for values, (low, high) in zip((x, y), limits, strict=True))
        return 22 + left * (PANEL - 24), (1 - bottom) * (PANEL - 24) + 2

    dots = "".join(f"M{px:.0f} {py:.0f}h0" for px, py in zip(*scale(x, y), strict=True))
    shapes = [
        f'<path class="axis" d="M22 2V{PANEL - 22}H{PANEL - 2}"/><path class="dots" d="{dots}"/>',
        f'<text class="axis-label" x="{PANEL / 2 + 10}" y="{PANEL - 5}">{x_label}</text>',
        f'<text class="axis-label" transform="translate(13 {PANEL / 2 - 10}) rotate(-90)">{y_label}</text>',
    ]
    if line is not None:
        points = " ".join(f"{px:.1f},{py:.1f}" for px, py in zip(*scale(*line), strict=True))
        shapes.append(f'<polyline class="trend" points="{points}"/>')
    save(name, label, PANEL, PANEL, shapes)


def draw_correlations(data):
    """Two variables before and after subtracting what the weight explains."""

    def without_weight(variable):
        return data[variable] - np.polyval(np.polyfit(data["weight"], data[variable], 1), data["weight"])

    for a, b in (("age", "blood_pressure"), ("exercise", "calories")):
        for name, x, y in (("all", data[a], data[b]), ("same-weight", without_weight(a), without_weight(b))):
            print(f"{a} and {b}, {name}: correlation {np.corrcoef(x, y)[0, 1]:.2f}")
            x, y = x.to_numpy()[:400], y.to_numpy()[:400]
            ends = np.array([x.min(), x.max()])
            line = ends, np.polyval(np.polyfit(x, y, 1), ends)
            draw_panel(f"{a}-{name}", f"{a} and {b}, {name}", x, y, a, b, line)


def draw_kinds_of_data():
    """One example for each kind of data in the guide about CI tests."""

    rng = np.random.default_rng(1)
    x, noise = rng.normal(size=250), rng.normal(size=250)
    jitter_x, jitter_y = rng.uniform(-0.3, 0.3, size=(2, 250))
    ends = np.linspace(x.min(), x.max(), 60)
    group = rng.integers(0, 3, size=250)
    answer = np.where(rng.random(250) < 0.65, group, rng.integers(0, 3, size=250))
    draw_panel("data-linear", "Points around a straight line", x, x + 0.6 * noise, "number", "number", (ends, ends))
    draw_panel("data-curved", "Points around a curve", x, x**2 + 0.6 * noise, "number", "number", (ends, ends**2))
    draw_panel("data-categories", "Points in nine groups", group + jitter_x, answer + jitter_y, "category", "category")
    draw_panel("data-mixed", "Points in three groups", group + jitter_x, group + 0.6 * noise, "category", "number")


def draw_missing():
    rng = np.random.default_rng(3)
    cells = [
        f'<rect class="{"missing" if rng.random() < 0.15 else "value"}" x="{22 + 42 * column}" y="{4 + 30 * row}" '
        'width="34" height="20" rx="3"/>'
        for row in range(7)
        for column in range(5)
    ]
    save("data-missing", "A table with missing values", PANEL, PANEL, cells)


def draw_with_networkx():
    """Run the code of the quickstart, and keep its picture."""

    plt.figure(figsize=(6, 4), layout="constrained")
    exec(read_code("quickstart").replace("plt.show()", ""), {})
    plt.savefig(FOLDER.parent / "docs/assets/quickstart.png", dpi=200)


if __name__ == "__main__":
    FOLDER.mkdir(exist_ok=True)
    draw_people()
    draw_graphs(quickstart_data())
    draw_correlations(quickstart_data())
    draw_kinds_of_data()
    draw_missing()
    draw_beach()
    draw_with_networkx()

"""Run the code in the README, on the home page of the documentation, in the guides, and the examples."""

import re
import runpy
from functools import partial
from pathlib import Path

import matplotlib
import networkx as nx
import numpy as np
import pytest

from rcd import rsl_d
from rcd.prepared_ci_test import PreparedCiTest, prepare_ci_test
from rcd.utilities.data_graph_generation import gen_er_dag_adj_mat, gen_gaussian_data
from rcd.utilities.utils import compute_mb

ROOT = Path(__file__).parent.parent
README = ROOT / "README.md"
DOCS = ROOT / "docs/docs"
EXAMPLES = sorted((ROOT / "examples").rglob("*.py"))

EDGES = "('exercise', 'weight'), ('calories', 'weight'), ('weight', 'blood_pressure')]"
# how some of the lines start that the code of each guide prints
OUTPUT = {
    "causal-discovery": [],
    "cookbook": [],
    "quickstart": ["Chosen CI test: fisher_z"],
    "advanced": ["Precision 1.00, recall 1.00, F1 1.00", "0 wrong edges"],
    "ci-tests": [f"[('age', 'exercise'), {EDGES}"],
    "graphs": [f"[{EDGES}", "[('age', 'exercise')]", "age o-o exercise", "calories o-> blood_pressure"],
    "knowledge-and-stability": [
        f"[('age', 'exercise'), {EDGES}",
        "4  exercise        calories   0.4  0.005  0.325  0.07",
    ],
}


def read_code_blocks(path):
    """Skips blocks that start with ```py instead of ```python. They use packages that the tests do not install."""

    return re.findall(r"```python\n(.*?)```", path.read_text(encoding="utf-8"), re.DOTALL)


def run(blocks):
    """Run code blocks as one script, because they build on each other. Returns its variables."""

    namespace = {}
    exec("\n".join(blocks), namespace)
    return namespace


def test_readme(capsys):
    run(read_code_blocks(README))
    assert f"[('age', 'exercise'), ('exercise', 'age'), {EDGES}" in capsys.readouterr().out.splitlines()


def test_home_page():
    """The code next to the figures uses the data of the README, too."""

    page = DOCS / "index.md"
    short = [re.sub("<.*?>", "", code) for code in re.findall(r'<code class="py">(.*?)</code>', page.read_text("utf-8"))]
    learn = """from rcd import l_marvel, link_stability

def learn(part):
    return rsl_d.learn_and_get_cpdag("fisher_z", part)
"""
    names = run([*read_code_blocks(README), *read_code_blocks(page), learn, *short])
    assert len(short) == 8
    assert names["time_order"] == [["age"], ["exercise"]]


def test_pages_in_navigation():
    """The build of the docs does not complain about a page that does not exist."""

    navigation = (ROOT / "docs/mkdocs.yml").read_text(encoding="utf-8").split("\nnav:")[1]
    pages = re.findall(r"[\w/-]+\.md", navigation)
    assert sorted(pages) == sorted(path.relative_to(DOCS).as_posix() for path in DOCS.rglob("*.md"))


def test_links_from_readme_to_guides():
    text = README.read_text(encoding="utf-8")
    links = re.findall(r"https://rcdpackage\.com/(guide/[\w-]+)/(?:#([\w-]+))?\)", text)
    for page, anchor in links:
        headings = re.findall("^#+ (.*)$", (DOCS / f"{page}.md").read_text(encoding="utf-8"), re.MULTILINE)
        assert anchor in ["", *(re.sub(r"\W+", "-", heading.lower()).strip("-") for heading in headings)]
    assert {page for page, _ in links} <= {f"guide/{name}" for name in OUTPUT}


@pytest.mark.filterwarnings("ignore:FigureCanvasAgg is non-interactive")
@pytest.mark.parametrize("page", sorted((DOCS / "guide").glob("*.md")), ids=lambda path: path.stem)
def test_guide(page, capsys):
    """The guides use the data of the quickstart in the README."""

    matplotlib.use("agg")
    run(read_code_blocks(README) + read_code_blocks(page))
    lines = capsys.readouterr().out.splitlines()
    assert all(any(line.startswith(start) for line in lines) for start in OUTPUT[page.stem])


def test_own_fast_ci_test():
    """The test in the documentation gives the same skeleton with and without its fast version."""

    spearman = run(read_code_blocks(DOCS / "code-reference/prepared-ci-tests.md"))["spearman"]
    np.random.seed(0)
    data = np.exp(gen_gaussian_data(gen_er_dag_adj_mat(8, 0.3), 200, return_numpy=True))
    fast, slow = (
        rsl_d.learn_and_get_skeleton(prepare(spearman, data), data, partial(compute_mb, ci_test=spearman))
        for prepare in (prepare_ci_test, PreparedCiTest)
    )
    assert fast.edges and nx.utils.graphs_equal(fast, slow)


@pytest.mark.filterwarnings("ignore:FigureCanvasAgg is non-interactive")
@pytest.mark.parametrize("path", EXAMPLES, ids=lambda path: path.stem)
def test_example(path, capsys):
    matplotlib.use("agg")
    runpy.run_path(str(path), run_name="__main__")

    f1_scores = [float(score) for score in re.findall(r"F1 ([\d.]+)", capsys.readouterr().out)]
    assert f1_scores and min(f1_scores) > 0.75

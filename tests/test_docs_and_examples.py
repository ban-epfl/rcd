"""Run the code in the README, which is also the home page of the documentation, in other pages, and the examples."""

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
EXAMPLES = sorted((ROOT / "examples").rglob("*.py"))


def run_code_blocks(path):
    """Run the code blocks of a page as one script, because they build on each other. Returns its variables.

    Skips blocks that start with ```py instead of ```python. They use packages that the tests do not install.
    """

    blocks = re.findall(r"```python\n(.*?)```", (ROOT / path).read_text(encoding="utf-8"), re.DOTALL)
    namespace = {}
    exec("\n".join(blocks), namespace)
    return namespace


def test_readme(capsys):
    namespace = run_code_blocks("README.md")
    assert namespace["f1"] == 1
    output = capsys.readouterr().out.splitlines()
    assert "0 wrong edges" in output
    assert "82 of 82 marks are correct" in output
    assert output[-1] == "[(0, 2), (1, 2)]"


def test_own_fast_ci_test():
    """The test in the documentation gives the same skeleton with and without its fast version."""

    spearman = run_code_blocks("docs/docs/code-reference/prepared-ci-tests.md")["spearman"]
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

"""Run the code in the README, which is also the home page of the documentation, and the example scripts."""

import re
import runpy
from pathlib import Path

import matplotlib
import pytest

ROOT = Path(__file__).parent.parent
EXAMPLES = sorted((ROOT / "examples").rglob("*.py"))


def test_readme(capsys):
    """The code blocks build on each other, so run them as one script."""

    blocks = re.findall(r"```python\n(.*?)```", (ROOT / "README.md").read_text(encoding="utf-8"), re.DOTALL)
    assert len(blocks) == 6
    namespace = {}
    exec("\n".join(blocks), namespace)

    assert namespace["f1"] == 1
    output = capsys.readouterr().out.splitlines()
    assert "0 wrong edges" in output
    assert "82 of 82 marks are correct" in output
    assert output[-1] == "[(0, 2), (1, 2)]"


@pytest.mark.filterwarnings("ignore:FigureCanvasAgg is non-interactive")
@pytest.mark.parametrize("path", EXAMPLES, ids=lambda path: path.stem)
def test_example(path, capsys):
    matplotlib.use("agg")
    runpy.run_path(str(path), run_name="__main__")

    f1_scores = [float(score) for score in re.findall(r"F1 ([\d.]+)", capsys.readouterr().out)]
    assert f1_scores and min(f1_scores) > 0.75

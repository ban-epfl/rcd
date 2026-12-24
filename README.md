# Recursive Causal Discovery (RCD)

RCD is a Python package that learns a causal graph from observational data: which variables are connected by an edge
(the skeleton), and the directions of the edges as far as CI tests can determine them (the CPDAG, or the PAG if there
are latent variables). It implements the algorithms of our paper
[*Recursive Causal Discovery*](https://www.jmlr.org/papers/v26/24-0384.html) (JMLR 2025).

The algorithms find a variable that can be removed without changing the rest of the graph, learn its neighbors, remove
it, and repeat on the remaining variables. The problem gets smaller with every step, so they need fewer conditional
independence (CI) tests, with smaller conditioning sets.

- Documentation, with guides and the code reference: <https://sepehrelahi.com/rcd/>
- Source code: <https://github.com/ban-epfl/rcd>

## Install

```bash
pip install rcd
```

RCD needs Python 3.11 or newer. The fast parts are written in Rust, but you do not need a compiler on Linux, macOS or
Windows.

## Quickstart

RCD learns from a table with one row per sample and one column per variable:

```python
import numpy as np
import pandas as pd

from rcd import rsl_d

# age -> exercise -> weight <- calories, and weight -> blood_pressure
rng = np.random.default_rng(0)
data = pd.DataFrame(rng.normal(size=(1000, 5)), columns=["age", "exercise", "calories", "weight", "blood_pressure"])
data["exercise"] -= data["age"]
data["weight"] += data["calories"] - data["exercise"]
data["blood_pressure"] += data["weight"]

cpdag = rsl_d.learn_and_get_cpdag("auto", data)
print(cpdag.edges)
# [('age', 'exercise'), ('exercise', 'age'), ('exercise', 'weight'), ('calories', 'weight'),
#  ('weight', 'blood_pressure')]
```

The result is a [networkx](https://networkx.org) graph whose nodes are the column names:

- **One direction:** `('exercise', 'weight')` is an edge `exercise -> weight`. Exercise is a direct cause of weight.
- **Both directions:** `('age', 'exercise')` and `('exercise', 'age')` are one edge without a direction. The data fit
  both, so you need [other knowledge](https://sepehrelahi.com/rcd/guide/knowledge-and-stability/) to decide.

If you only need the edges, use `learn_and_get_skeleton`. Without column names, for example for a NumPy array, node `i`
is the variable in column `i`.

## Which CI test?

The algorithms ask many times: are X and Y independent given Z? The CI test answers this from the data, so it has to suit
them. `"auto"` chooses one of these, and prints which one and why:

| Data | Test |
| --- | --- |
| Numbers with linear relations | `"fisher_z"` |
| Categories, with enough rows | `"chi_square"` |
| Curved relations, extreme values, counts, categories with fewer rows, or numbers and categories together | `"additive_regression"`, which is slower: about a minute for 1,000 variables |

Numbers count as amounts. If yours are codes for categories, such as 1 for Geneva and 2 for Zurich, store them as text.
See [Choose a CI test and prepare the data](https://sepehrelahi.com/rcd/guide/ci-tests/) for the details, missing values,
and other significance levels than 0.01.

## Which algorithm?

Every algorithm is a module with the same functions as `rsl_d`:

| Module | Assumptions | Notes |
| --- | --- | --- |
| `rsl_d` | no latent variables, no diamonds | The fastest one, and a good first choice. If there are diamonds, it can find extra edges and wrong directions. |
| `rsl_w` | no latent variables, no clique with more than `clique_num` variables | You have to pass `clique_num`. The larger it is, the slower. |
| `marvel` | no latent variables | Works for any graph structure. Slow if some variables have many neighbors. |
| `l_marvel` | latent variables are allowed | Has `learn_and_get_pag` instead of `learn_and_get_cpdag`. Even slower than `marvel`. |
| `rol_hc` | same as `rsl_d` | You have to pass `max_iters` and `max_swaps`. Slower than `rsl_d`, and rarely more accurate. |

A latent variable is a common cause that is not in the data. A diamond consists of two non-adjacent causes of the same
variable, and a third cause that is adjacent to both.

## What else it can do

- **[Use what you already know](https://sepehrelahi.com/rcd/guide/knowledge-and-stability/):** the order in time, and
  edges that must or cannot exist.
- **[Show how stable each edge is](https://sepehrelahi.com/rcd/guide/knowledge-and-stability/#how-stable-is-each-edge):**
  `link_stability` learns the graph from many random parts of the data, and counts.
- **[Improve the graph](https://sepehrelahi.com/rcd/guide/graphs/#search-for-a-better-graph):** `search_orders`
  corrects edges, for numbers with linear relations.
- **[Allow latent variables](https://sepehrelahi.com/rcd/guide/graphs/#graphs-with-latent-variables):** the result of
  `l_marvel` shows where there may be hidden common causes.
- **[Continue in other packages](https://sepehrelahi.com/rcd/guide/graphs/#use-the-graph-in-other-packages),** for
  example to estimate the size of an effect with DoWhy.
- **[Work with missing values](https://sepehrelahi.com/rcd/guide/ci-tests/#missing-values),** if the relations are
  linear.
- **[Learn large graphs](https://sepehrelahi.com/rcd/guide/advanced/):** with `"fisher_z"` and 1,000 samples, `rsl_d`
  takes seconds for 1,000 variables, and less than a minute for 10,000.
- **[Use your own CI test](https://sepehrelahi.com/rcd/guide/advanced/#your-own-ci-test),** which can be any function.

## What it cannot do

- **The rows have to be independent samples.** For time series or repeated measurements, no test in this package is
  valid.
- **Hidden common causes** can lead to wrong edges and directions, except with `l_marvel`.
- **Cycles and selection bias** are not allowed. If X and Y influence each other, or if the rows were selected by a
  variable that depends on both, the result can be wrong.
- **The data cannot determine all directions,** even with an infinite number of samples.
- **CI tests make mistakes,** above all with few samples or weak effects. Take the result as a hypothesis, not as a
  proof.

Table 1 of the paper lists the exact assumptions and guarantees of each algorithm.

## Examples

The [`examples`](https://github.com/ban-epfl/rcd/tree/main/examples) folder has a script for each algorithm, one for
edge directions, and one for data with numbers and categories. Clone the repository and run, for example,
`python examples/rsl/rsl_d_demo.py`. The RSL-W example also needs matplotlib.

## Contributing

Pull requests are welcome. Please open an issue first to describe what you want to change. You need
[Poetry](https://python-poetry.org) and [Rust](https://rustup.rs). To set up the project and run the tests:

```bash
poetry install
poetry run pytest
```

After a change in `src`, run `poetry install` again to compile it.

## Citation

```bibtex
@article{JMLR:v26:24-0384,
  author  = {Ehsan Mokhtarian and Sepehr Elahi and Sina Akbari and Negar Kiyavash},
  title   = {Recursive Causal Discovery},
  journal = {Journal of Machine Learning Research},
  year    = {2025},
  volume  = {26},
  number  = {61},
  pages   = {1--65},
  url     = {https://www.jmlr.org/papers/v26/24-0384.html}
}
```

## License

BSD 2-Clause, see [LICENSE](https://github.com/ban-epfl/rcd/blob/main/LICENSE).

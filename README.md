# Recursive Causal Discovery (RCD)

RCD is a Python package that learns a causal graph from observational data: which variables are connected by an edge
(the skeleton), and the directions of the edges as far as CI tests can determine them (the CPDAG, or the PAG if there
are latent variables). It implements the algorithms of our paper
[*Recursive Causal Discovery*](https://www.jmlr.org/papers/v26/24-0384.html) (JMLR 2025).

The algorithms find a variable that can be removed without changing the rest of the graph, learn its neighbors, remove
it, and repeat on the remaining variables. The problem gets smaller with every step, so they need fewer conditional
independence (CI) tests, with smaller conditioning sets.

- Documentation: <https://sepehrelahi.com/rcd/>
- Source code: <https://github.com/ban-epfl/rcd>

## Install

```bash
pip install rcd
```

RCD needs Python 3.11 or newer. The fast parts are written in Rust, but you do not need a compiler on Linux, macOS or
Windows.

## Quickstart

```python
from functools import partial

import networkx as nx
import numpy as np

from rcd import rsl_d
from rcd.utilities.ci_tests import fisher_z
from rcd.utilities.data_graph_generation import gen_er_dag_adj_mat, gen_gaussian_data
from rcd.utilities.utils import f1_score_edges

# generate a random causal graph and data from it
np.random.seed(2308)
n = 60
adj_mat = gen_er_dag_adj_mat(n, edge_prob=n**-0.85)
data = gen_gaussian_data(adj_mat, num_samples=5000)

# learn the skeleton from the data, with the significance level that we use in the paper
ci_test = partial(fisher_z, significance_level=2 / n**2)
skeleton = rsl_d.learn_and_get_skeleton(ci_test, data)

# compare it with the true one
true_skeleton = nx.from_numpy_array(adj_mat, create_using=nx.Graph)
precision, recall, f1 = f1_score_edges(true_skeleton, skeleton, return_only_f1=False)
print(f"Precision {precision:.2f}, recall {recall:.2f}, F1 {f1:.2f}")
```

To use your own data, pass a NumPy array or a pandas DataFrame with one row per sample and one column per variable. The
result is a [networkx](https://networkx.org) graph whose node `i` is the variable in column `i`. To get column names or
an adjacency matrix:

```python
named_skeleton = nx.relabel_nodes(skeleton, dict(enumerate(data.columns)))
adjacency_matrix = nx.to_numpy_array(skeleton)
```

## Edge directions

`learn_and_get_cpdag` takes the same arguments as `learn_and_get_skeleton`, but also returns the directions of the
edges. It needs some additional CI tests, all given at most one variable:

```python
from rcd.utilities.orientation import dag_to_cpdag

cpdag = rsl_d.learn_and_get_cpdag(ci_test, data)

directed_edges = [(a, b) for a, b in cpdag.edges if not cpdag.has_edge(b, a)]
undirected_edges = cpdag.to_undirected(reciprocal=True).edges
skeleton = cpdag.to_undirected()

# compare it with the true one: how many edges are missing, extra, or have the wrong direction?
true_cpdag = dag_to_cpdag(nx.from_numpy_array(adj_mat, create_using=nx.DiGraph))
wrong_edges = nx.to_numpy_array(cpdag) != nx.to_numpy_array(true_cpdag)
print(np.triu(wrong_edges | wrong_edges.T).sum(), "wrong edges")
```

Several causal graphs can have exactly the same independencies, for example `X -> Y -> Z` and `X <- Y <- Z`, and no CI
test can tell them apart. The CPDAG (completed partially directed acyclic graph) represents all of them. An edge is
directed if it has the same direction in all of these graphs, and undirected if it does not. The result is a networkx
`DiGraph`, in which an undirected edge is stored as two edges, one in each direction.

On real data the CI tests make mistakes, and their results can contradict each other. You still get a CPDAG that belongs
to at least one causal graph, but not all of its edges then agree with all tests.

## Latent variables

If some common causes of your variables are not in the data, use `l_marvel`. A CPDAG cannot represent latent variables,
so it has `learn_and_get_pag` instead of `learn_and_get_cpdag`:

```python
from rcd import l_marvel
from rcd.utilities.pag import dag_to_mag, mag_to_pag

# the algorithm only gets to see the first 50 variables
observed = range(50)
pag = l_marvel.learn_and_get_pag(ci_test, data.iloc[:, observed])
skeleton = pag.to_undirected()

for a, b in skeleton.edges:
    mark_a, mark_b = pag[b][a]["mark"], pag[a][b]["mark"]
    print(f"{a} {mark_a.replace('>', '<')}-{mark_b} {b}")  # for example 3 o-> 41

# compare it with the true one
true_dag = nx.from_numpy_array(adj_mat, create_using=nx.DiGraph)
true_pag = mag_to_pag(dag_to_mag(true_dag, observed))
correct_marks = set(pag.edges(data="mark")) & set(true_pag.edges(data="mark"))
print(f"{len(correct_marks)} of {true_pag.number_of_edges()} marks are correct")
```

In a PAG (partial ancestral graph), each end of an edge has a mark. An arrowhead at `b` means that `b` is not a cause of
`a`, a tail at `a` means that `a` is a cause of `b`, and a circle means that CI tests cannot tell:

| Edge | Meaning |
| --- | --- |
| `a --> b` | `a` is a cause of `b`, directly or through other variables. They may also have a latent common cause. |
| `a <-> b` | Neither is a cause of the other. They have a latent common cause. |
| `a o-> b` | `b` is not a cause of `a`. We cannot tell if it is `a --> b` or `a <-> b`. |
| `a o-o b` | We cannot tell which of the above it is, in either direction. |

The result is a networkx `DiGraph` with the two edges `(a, b)` and `(b, a)` for every two neighbors, and
`pag[a][b]["mark"]` is the mark at the end of `b`: `">"`, `"-"` or `"o"`. Networkx itself ignores the marks, so do not use
functions about directions or paths, such as `nx.ancestors`, on a PAG.

This does the same CI tests as `learn_and_get_skeleton`. If their results contradict each other, you still get a PAG that
belongs to at least one causal graph with latent variables.

## Algorithms

Every algorithm is a module with the functions `learn_and_get_skeleton(ci_test, data, ...)` and
`learn_and_get_cpdag(ci_test, data, ...)`, or `learn_and_get_pag(ci_test, data, ...)` for `l_marvel`.

| Module | Assumptions | Notes |
| --- | --- | --- |
| `rsl_d` | no latent variables, no diamonds in the graph | The fastest one, and a good first choice. If the graph does have diamonds, it can return extra edges, and then also wrong directions. |
| `rsl_w` | no latent variables, clique number at most `clique_num` | Pass an upper bound on the clique number as `clique_num`. The larger it is, the more CI tests are done. |
| `marvel` | no latent variables | Works for any graph structure. The number of CI tests grows exponentially with the size of the Markov boundaries. |
| `l_marvel` | latent variables are allowed | Learns the maximal ancestral graph (MAG) over the observed variables, as far as CI tests can determine it. Needs even more CI tests than `marvel`. |
| `rol_hc` | same as `rsl_d` | Starts from the result of `rsl_d` and looks for a removal order that gives fewer edges. In our simulations with sparse graphs, it was slightly more accurate than `rsl_d` with 50 or more samples per variable, and less accurate with fewer than 10. In denser graphs it can be much less accurate. It is slower, and very slow with fewer samples than variables. |

All algorithms also assume that the causal graph has no cycles, that there is no selection bias, and that the data are
faithful to the graph (every independence in the data follows from the graph). A diamond consists of two non-adjacent
parents of the same variable, and a third parent that is adjacent to both. Table 1 of the paper lists the assumptions,
guarantees and complexity of each algorithm. For ROL-HC it lists no assumptions, but this implementation finds neighbors
like RSL-D.

Besides `ci_test` and `data`, `rsl_w` needs `clique_num`, and `rol_hc` needs `max_iters` (how many swaps to make) and
`max_swaps` (how far apart in the order the two variables of a swap can be). For example, to use RSL-W instead of RSL-D:

```python
from rcd import rsl_w

skeleton = rsl_w.learn_and_get_skeleton(ci_test, data, clique_num=3)
```

## CI tests

The tests are in `rcd.utilities.ci_tests`:

- `fisher_z` and `pearsonr` test for zero partial correlation, for Gaussian data.
- `chi_square`, `g_sq`, `freeman_tuckey`, `modified_log_likelihood`, `neyman` and `cressie_read` are for discrete data.
- `get_perfect_ci_test(adj_mat)` returns a test that reads the answers from the true causal graph, which is useful to
  check an algorithm without statistical errors.

You can also write your own: any function `ci_test(x, y, cond_set, data)` that returns `True` if columns `x` and `y` of
the NumPy array `data` are independent given the columns in the list `cond_set`.

## Missing values

`fisher_z` and `pearsonr` also work if some values are missing (`NaN`), with every algorithm. You do not have to remove
rows or to fill in values. In simulations with 30 variables, 500 samples and 10% missing values in all variables, the F1
score of `rsl_d` was 0.95, almost the same as without missing values (0.96). It was 0.86 when we filled in the means, and
0.67 when we removed all rows with missing values.

RCD estimates the correlation matrix from all values that are there. This assumes that the data are Gaussian, and that
whether a value is missing may depend on the values that are there, but not on the missing value itself. For example, the
result can be wrong if people with a high income often do not answer the question about their income.

- **Leave out columns in which most values are missing.** All tests count only as many samples as there are for the two
  variables with the fewest common rows, because variables with many missing values would otherwise get false links. One
  such column therefore hides links between all variables. With 80% missing in one of 30 variables, the F1 score was 0.81,
  and 0.93 without this variable. With 60% missing it made no difference. But if you leave out a common cause of other
  variables, it becomes a [latent variable](#latent-variables).
- **Many missing values in all variables** lead to more false links, from about 20% on.
- **Few samples.** The data need more rows than variables. With only a few times as many, the result is clearly worse than
  without missing values.
- **Time.** The estimate took 0.2 to 3 seconds for 100 variables, and 2 to 23 seconds for 300 variables, with 5% to 20%
  missing values.
- **Discrete data.** The tests for discrete data raise an error if values are missing.

## Markov boundaries

All algorithms start from the Markov boundary of every variable. How these are found depends on the CI test:

- For Gaussian data with more samples than variables, `compute_mb_gaussian` tests every pair of variables given all the
  others.
- For Gaussian data with fewer samples, `compute_mb_gaussian_local` searches for the variables that matter, one after
  the other.
- For discrete data, `compute_mb_discrete` does a similar search. If a variable has more than 256 different values, the
  Gaussian functions are used.
- For your own CI tests, the Gaussian functions are used as well. If your data are not Gaussian, pass your own function
  as `find_markov_boundary_matrix_fun`. `compute_mb` builds one from any CI test, but it conditions on all other
  variables at once, which only works for a small number of variables.

For example, with binary data:

```python
from rcd.utilities.ci_tests import chi_square

# X -> Z <- Y, where Z is X or Y, but flipped in 10% of the samples
x, y = np.random.random((2, 5000)) < 0.5
z = (x | y) ^ (np.random.random(5000) < 0.1)
binary_data = np.column_stack([x, y, z])

skeleton = rsl_d.learn_and_get_skeleton(chi_square, binary_data)
print(skeleton.edges)  # [(0, 2), (1, 2)]
```

## Large problems

- **Cores.** RCD uses all cores. To use fewer, set the environment variable `OMP_NUM_THREADS`.
- **GPU.** With more samples than variables, most of the time goes into the correlation matrix and its inverse. RCD
  computes large ones on an NVIDIA GPU, if you have one and [PyTorch](https://pytorch.org) is installed. It uses double
  precision, in which consumer GPUs are much slower than data center GPUs.
- **Memory.** The correlation matrix of 20,000 variables takes 3.2 GB. Besides the data, RCD needs about twice as much
  in total, and `rol_hc` four times as much.
- **Few samples.** RCD also works with fewer samples than variables. In our simulations that went well for sparse graphs,
  but in denser graphs it missed many edges. With only a few more samples than variables, `compute_mb_gaussian` misses
  nearly all dependencies. Pass `compute_mb_gaussian_local` as `find_markov_boundary_matrix_fun` then.
- **Your own CI tests.** They are called once for every question, which can take most of the time. To make a test faster,
  see [`PreparedCiTest`](https://sepehrelahi.com/rcd/code-reference/prepared-ci-tests/).

## Examples

The [`examples`](https://github.com/ban-epfl/rcd/tree/main/examples) folder has a script for each algorithm, and
one for edge directions. Clone the repository and run, for example, `python examples/rsl/rsl_d_demo.py`. The RSL-W
example also needs matplotlib.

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

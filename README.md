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

To use your own data, pass a pandas DataFrame or a NumPy array with one row per sample and one column per variable. If
you don't know which CI test suits your data, pass `"auto"` as `ci_test`, see [below](#ci-tests). The result is a
[networkx](https://networkx.org) graph whose nodes are the column names of the DataFrame. If you pass an array, or a
DataFrame without names, node `i` is the variable in column `i`. To get an adjacency matrix, with the names as labels:

```python
adjacency_matrix = nx.to_pandas_adjacency(skeleton)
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

## What you already know

If you know the order in time of your variables, or that some edges must or cannot exist, pass this as
`background_knowledge`. All algorithms take it:

```python
import pandas as pd

from rcd.background_knowledge import BackgroundKnowledge

# age -> exercise -> weight -> blood_pressure
patients = pd.DataFrame(np.random.normal(size=(5000, 4)), columns=["age", "exercise", "weight", "blood_pressure"])
patients["exercise"] -= patients["age"]
patients["weight"] -= patients["exercise"]
patients["blood_pressure"] += patients["weight"]

knowledge = BackgroundKnowledge(tiers=[["age"], ["exercise", "weight", "blood_pressure"]])
cpdag = rsl_d.learn_and_get_cpdag(ci_test, patients, background_knowledge=knowledge)
print(cpdag.edges)  # [('age', 'exercise'), ('exercise', 'weight'), ('weight', 'blood_pressure')]
```

Without the knowledge, all three edges would be undirected. We only said that age comes first, but the other two
directions follow from that. For example, with `weight -> exercise`, age and weight would be two unrelated causes of
exercise, and the data show that they are related.

| Argument | Meaning |
| --- | --- |
| `tiers` | Groups of variables in the order of time. A variable is not a cause of any variable in an earlier group. Variables in the same group can cause each other. Leave out the variables whose place you do not know. |
| `required` | Pairs `(a, b)` for which the edge `a -> b` exists. |
| `forbidden` | Pairs `(a, b)` for which the edge `a -> b` does not exist. The edge `b -> a` is still possible, unless you forbid it too. |

The edges are still learned from the data. Required ones are then added, and those that are forbidden in both
directions are removed. The main gain is in the directions. We simulated 30 variables with 5,000 samples and used
`rsl_d`: of the true edges that it found, 72% got the right direction without knowledge, and 97% when we gave the order
in time as three groups.

If every variable is in a group, there are also fewer false edges, because the algorithms then remove the variables of
the last group first. Only `rol_hc` does not use this. With 50 variables, 100 true edges and 500 samples, `rsl_d` found
4.5 false edges on average without knowledge, and 0.6 with five groups. It also missed slightly fewer true ones.

The algorithms trust your knowledge more than the data, so only pass what you are sure of. When 3 of the 30 variables
were in a wrong group, 6% of these edges got a wrong direction, instead of 1% without any knowledge.

With `l_marvel`, `a -> b` means that `a` is a cause of `b`, directly or through other variables, which may not be in the
data. So only forbid it if `a` has no effect on `b` at all. Even if you forbid both directions, the two variables can
have a latent common cause, and then they keep their edge:

```python
# hot days increase both ice cream sales and drowning accidents, but the temperature is not in the data
temperature = np.random.normal(size=5000)
summer = pd.DataFrame(
    {
        "ice_cream": temperature + np.random.normal(size=5000),
        "drowning": temperature + np.random.normal(size=5000),
    }
)
knowledge = BackgroundKnowledge(forbidden=[("ice_cream", "drowning"), ("drowning", "ice_cream")])
pag = l_marvel.learn_and_get_pag(ci_test, summer, background_knowledge=knowledge)
print(pag.edges(data="mark"))  # ">" at both ends: ice_cream <-> drowning
```

If only some of the variables are in `tiers`, an edge can sometimes stay undirected although its direction follows from
your knowledge. With `l_marvel` this can also happen with `required` and `forbidden`.

## Algorithms

Every algorithm is a module with the functions `learn_and_get_skeleton(ci_test, data, ...)` and
`learn_and_get_cpdag(ci_test, data, ...)`, or `learn_and_get_pag(ci_test, data, ...)` for `l_marvel`.

| Module | Assumptions | Notes |
| --- | --- | --- |
| `rsl_d` | no latent variables, no diamonds in the graph | The fastest one, and a good first choice. If the graph does have diamonds, it can return extra edges, and then also wrong directions. |
| `rsl_w` | no latent variables, clique number at most `clique_num` | Pass an upper bound on the clique number as `clique_num`. The larger it is, the more CI tests are done. |
| `marvel` | no latent variables | Works for any graph structure. The number of CI tests grows exponentially with the size of the Markov boundaries. |
| `l_marvel` | latent variables are allowed | Learns the maximal ancestral graph (MAG) over the observed variables, as far as CI tests can determine it. Needs even more CI tests than `marvel`. |
| `rol_hc` | same as `rsl_d` | Starts from the result of `rsl_d` and looks for a removal order that gives fewer edges. In our simulations, it was as accurate as `rsl_d` or slightly better with 50 or more samples per variable, and usually less accurate with fewer. It is slower, above all with fewer samples than variables. |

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

All algorithms ask the same kind of question many times: are X and Y independent given Z? The CI test answers it from
the data, so it has to suit the data. If you don't know which one does, use `"auto"`:

```python
skeleton = rsl_d.learn_and_get_skeleton("auto", data)
```

This also works with `learn_and_get_cpdag` and `learn_and_get_pag`. It prints which test it chose and why. For the data
above it is `fisher_z`, "because all variables are numbers, and straight lines describe their relations". The rule is:

1. If all variables have few different values, use `chi_square`. Numbers can have at most 6, and there have to be at
   least `5 * m**2` rows if a variable has `m` different values on average. For 10 categories, that is 500 rows.
2. If some variables are categorical, or if a straight line does not describe the relation between two variables, use
   `additive_regression`.
3. Otherwise use `fisher_z`.

A variable is categorical if it does not consist of numbers, or if it has only two values. Other numbers count as
amounts. If yours are codes for categories, such as 1 for Geneva and 2 for Zurich, store them as text.

The significance level is 0.01. The choice only depends on the data and is always the same for the same data. To see it
without learning a graph, or to set the significance level yourself, use
`choose_ci_test(data, significance_level=0.05)`. Its result is a CI test that you can pass to the algorithms.

### Which test for my data?

The tests are in `rcd.utilities.ci_tests`:

| Data | Test | Notes |
| --- | --- | --- |
| Numbers with linear relations | `fisher_z` or `pearsonr` | They can miss relations like a U-shape, or relations that a few extreme values hide. If the effects of Z are curved, they find dependencies that do not exist. |
| Categories, with enough rows (see above) | `chi_square` or `g_sq` | They compare X and Y within every combination of values of Z, so they need several samples for each. Otherwise they are not reliable. |
| Numbers with curved relations or extreme values, counts, categories with fewer rows, or a mix of numbers and categories | `additive_regression` | Assumes that the effects of the variables in Z add up. Much slower than the others: with 1,000 samples and one core, `rsl_d` took 1 s for 30 variables, 5 to 9 s for 100 and 30 to 75 s for 300, and with `fisher_z` less than 0.1 s. Graphs with many edges take longer. Memory grows with the square of the number of variables, to a few GB for 1,000. |
| The true causal graph, to check an algorithm | `get_perfect_ci_test(adj_mat)` | Reads the answers from the graph and makes no mistakes. |

No CI test works for all data ([Shah and Peters, 2020](https://doi.org/10.1214/19-AOS1857)), so `"auto"` can be wrong
too. Look at your variables first:

- `additive_regression` looks for changes of the average. It can miss a variable that only changes the spread of
  another, or that only has an effect in combination with others. It can also miss that something rare, such as an
  illness, is more common at both very low and very high values of a number. Rare means in less than about 10% of 1,000
  rows, or 3% of 10,000.
- It finds dependencies that do not exist if the effects of Z do not add up. For example, Z contains the price and the
  number of items, and X and Y both depend on their product. Or Z contains age and sex, and the effect of age on X and Y
  differs between men and women. The same can happen if the effect of a number in Z jumps at one value, such as
  the effect of age at 18, if Z changes the spread of both X and Y, if many values of X or Y are cut off at a lowest or
  highest value, or if X or Y is a yes/no variable with two strong causes in Z.
- If you know that the relations are linear, use `fisher_z`, also for skewed numbers, rating scales, and causes that are
  0 or 1. `"auto"` often chooses another test for these. In our simulations with 1,000 to 5,000 samples, its F1 score was
  then 0.02 to 0.07 lower on average, and the share of correct edge directions was up to 0.2 lower.
- No test is reliable for two values that are so rare that you would expect them in the same row only about once or
  less, such as two values that each occur in 10 of 100 rows. A few coincidences, or a single one for even rarer values,
  then look like a strong dependence.
- Rows have to be independent samples. For time series or repeated measurements, no test in this package is valid.
- Rows with missing values have to be removed or filled in first.

You can also write your own: any function `ci_test(x, y, cond_set, data)` that returns `True` if columns `x` and `y` of
the NumPy array `data` are independent given the columns in the list `cond_set`.

## Markov boundaries

All algorithms start from the Markov boundary of every variable. How these are found depends on the CI test:

- For Gaussian data, `compute_mb_gaussian_local` searches for the variables that matter, one after the other. With at
  least two samples per variable, the search starts from the result of `compute_mb_gaussian`, which tests every pair of
  variables given all the others. With at least 30, this result is nearly complete. The search then only adds a pair if
  the other variables explain more than 90% of the variance of one of the two.
- For discrete data, `compute_mb_discrete` does a similar search. If a variable has more than 256 different values, the
  Gaussian functions are used.
- `additive_regression` does this search as well, with its own tests.
- For your own CI tests, the Gaussian functions are used as well. If your data are not Gaussian, pass your own function
  as `find_markov_boundary_matrix_fun`. `compute_mb` builds one from any CI test, but it conditions on all other
  variables at once, which only works for a small number of variables.

When a variable is removed, the Markov boundaries of the variables around it can change. With at least two samples per
variable, and always for discrete data and `additive_regression`, RCD then repeats the search for them. Otherwise, and
for your own CI tests, it updates them with the CI test, as in the paper. `rol_hc` does not update them but finds them
again for each order.

In the paper, the Markov boundaries come from `compute_mb_gaussian` and are updated with the CI test. To get that, pass
`compute_mb_gaussian` as `find_markov_boundary_matrix_fun`. In `rol_hc` this is much slower, and the significance level
then depends on the number of remaining variables. In our simulations with Gaussian data, the default was more accurate,
above all with fewer than 10 samples per variable. The exception is a hidden variable that influences many of the
others, such as a batch effect, if there are fewer than 30 samples per variable. The default then finds many false edges.
On single-cell gene expression data, it found 3 to 37 times as many edges as `compute_mb_gaussian`, and usually a
smaller share of them agreed with experiments (44% instead of 59% on one data set, and 51% with a significance level of
1e-9). On some of these data, `l_marvel` did not finish within 30 minutes. With `compute_mb_gaussian`, it took a second.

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
- **GPU.** With at least two samples per variable, most of the time goes into the correlation matrix and its inverse. RCD
  computes large ones on an NVIDIA GPU, if you have one and [PyTorch](https://pytorch.org) is installed. It uses double
  precision, in which consumer GPUs are much slower than data center GPUs.
- **Memory.** The correlation matrix of 20,000 variables takes 3.2 GB. Besides the data, RCD needs about twice as much
  in total, and `rol_hc` four times as much.
- **Few samples.** RCD also works with fewer samples than variables. In our simulations that went well for sparse graphs,
  but in denser graphs it missed many edges.
- **Your own CI tests.** They are called once for every question, which can take most of the time. To make a test faster,
  see [`PreparedCiTest`](https://sepehrelahi.com/rcd/code-reference/prepared-ci-tests/).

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

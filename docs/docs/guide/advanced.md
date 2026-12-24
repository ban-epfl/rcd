# Large problems and advanced use

## Large problems

- **Cores.** RCD uses all cores. To use fewer, set the environment variable `OMP_NUM_THREADS`.
- **Graphics card (GPU).** With at least two rows per variable, most of the time goes into the correlation matrix and its inverse. RCD
  computes large ones on an NVIDIA GPU, if you have one and [PyTorch](https://pytorch.org) is installed. It uses double
  precision, in which consumer GPUs are much slower than data center GPUs.
- **Memory.** The correlation matrix of 20,000 variables takes 3.2 GB. Besides the data, RCD needs about twice as much
  in total, and `rol_hc` four times as much. `additive_regression` needs much more: about 100 GB for 10,000 variables.
- **Few rows.** RCD also works with fewer rows than variables. In our simulations that went well for graphs with few
  edges, but in denser graphs it missed many.

## Test an algorithm on simulated data

With simulated data, you know the true graph. This is how we did it in the paper. The F1 score combines the share of the
true edges that were found (recall) with the share of the found edges that are true (precision):

```python
from functools import partial

import networkx as nx
import numpy as np

from rcd import rsl_d
from rcd.utilities.ci_tests import fisher_z
from rcd.utilities.data_graph_generation import gen_er_dag_adj_mat, gen_gaussian_data
from rcd.utilities.orientation import dag_to_cpdag
from rcd.utilities.utils import f1_score_edges

# generate a random causal graph and data from it
np.random.seed(2308)
n = 60
adj_mat = gen_er_dag_adj_mat(n, edge_prob=n**-0.85)
data = gen_gaussian_data(adj_mat, num_samples=5000)

# learn the graph from the data, with the significance level that we use in the paper
ci_test = partial(fisher_z, significance_level=2 / n**2)
cpdag = rsl_d.learn_and_get_cpdag(ci_test, data)

# compare the edges with the true ones
true_dag = nx.from_numpy_array(adj_mat, create_using=nx.DiGraph)
precision, recall, f1 = f1_score_edges(true_dag.to_undirected(), cpdag.to_undirected(), return_only_f1=False)
print(f"Precision {precision:.2f}, recall {recall:.2f}, F1 {f1:.2f}")

# how many edges are missing, extra, or have the wrong direction?
wrong_edges = nx.to_numpy_array(cpdag) != nx.to_numpy_array(dag_to_cpdag(true_dag))
print(np.triu(wrong_edges | wrong_edges.T).sum(), "wrong edges")
```

For graphs with latent variables, `mag_to_pag(dag_to_mag(true_dag, observed))` from `rcd.utilities.pag` is the true
partial ancestral graph (PAG) of the variables in the list `observed`.

To see what an algorithm does without the mistakes of a conditional independence test (CI test), use
`get_perfect_ci_test`. It reads the answers from the true graph. The values in the data do not matter then, only the
number of columns:

```python
from rcd.utilities.ci_tests import get_perfect_ci_test

cpdag = rsl_d.learn_and_get_cpdag(get_perfect_ci_test(adj_mat), data)
```

## Your own CI test

Any function `ci_test(x, y, cond_set, data)` works that returns `True` if columns `x` and `y` of the NumPy array `data`
are independent given the columns in the list `cond_set`. It is called once for every question, which can take most of
the time. [`PreparedCiTest`](../code-reference/prepared-ci-tests.md) explains how to make it faster.

If your data are not Gaussian, you also have to pass a function that finds the Markov boundaries, see below.

## Markov boundaries

All algorithms start from the Markov boundary of every variable. This is the smallest set of variables that makes it
independent of all others: its direct causes and effects, and the other causes of its effects
([Pellet and Elisseeff, 2008](https://www.jmlr.org/papers/v9/pellet08a.html), who call it the Markov blanket). How the
boundaries are found depends on the CI test:

- For `fisher_z` and `pearsonr`, `compute_mb_gaussian_local` searches for the variables that matter, one after the
  other. With at least two rows per variable, it starts from the result of `compute_mb_gaussian`, which tests every pair
  of variables given all the others.
- For `chi_square` and `g_sq`, `compute_mb_discrete` does a similar search, unless a variable has more than 256
  different values.
- `additive_regression` does this search with its own tests.
- For your own CI tests, the functions for Gaussian data are used. If your data are not Gaussian, pass another function
  as `find_markov_boundary_matrix_fun`. `compute_mb` builds one from any CI test, but it conditions on all other
  variables at once, which only works for a small number of variables:

```python
from rcd.utilities.utils import compute_mb


def my_ci_test(x, y, cond_set, data):
    return fisher_z(x, y, cond_set, data, significance_level=0.001)


find_markov_boundaries = partial(compute_mb, ci_test=my_ci_test)
skeleton = rsl_d.learn_and_get_skeleton(my_ci_test, data, find_markov_boundaries)
```

When a variable is removed, the Markov boundaries of the variables around it can change. RCD then searches for them
again. For Gaussian data with fewer than two rows per variable, and for your own CI tests, it updates them with the CI
test instead, as in the paper.

In the paper, the Markov boundaries come from `compute_mb_gaussian`. To get that, pass this function as
`find_markov_boundary_matrix_fun`. The default is usually more accurate, above all with few rows. The exception is a
hidden variable that influences many of the others, such as a batch effect in gene expression data. If there are fewer
than 30 rows per variable, the default then finds many false edges, and `l_marvel` can take very long.

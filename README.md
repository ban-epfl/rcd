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

## CI tests

All algorithms ask the same kind of question many times: are X and Y independent given Z? The CI test answers it from
the data, so it has to suit the data. If you don't know which one does, use `"auto"`:

```python
skeleton = rsl_d.learn_and_get_skeleton("auto", data)
```

This also works for [edge directions](#edge-directions) and [latent variables](#latent-variables). It prints which test it
chose and why. For the data above it is `fisher_z`, "because all variables are numbers, and straight lines describe their
relations". The rule is:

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

The tests are in `rcd.utilities.ci_tests`. You can also pass the name of a test, for example `"fisher_z"`, to use it
with its default significance level. This is 0.05 for `pearsonr`, `chi_square` and `g_sq`, and 0.01 for the others.

| Data | Test | Notes |
| --- | --- | --- |
| Numbers with linear relations | `fisher_z` or `pearsonr` | They can miss relations like a U-shape, or relations that a few extreme values hide. If the effects of Z are curved, they find dependencies that do not exist. |
| Categories, with enough rows (see above) | `chi_square` or `g_sq` | They compare X and Y within every combination of values of Z, so they need several samples for each. Otherwise they are not reliable. |
| Numbers with curved relations or extreme values, counts, categories with fewer rows, or a mix of numbers and categories | `additive_regression` | Assumes that the effects of the variables in Z add up. Slower than the others: with 1,000 rows and sparse graphs, `rsl_d` takes about 1 s for 100 variables and a minute for 1,000 on one core. Graphs with many edges take a few times as long. Memory grows with the square of the number of variables. For 1,000 it is about 1 GB, and 7 GB with 10,000 rows. |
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
- Rows with missing values have to be removed or filled in first, unless you use `fisher_z` or `pearsonr`, see
  [Missing values](#missing-values).

You can also write your own: any function `ci_test(x, y, cond_set, data)` that returns `True` if columns `x` and `y` of
the NumPy array `data` are independent given the columns in the list `cond_set`.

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

One wrong answer can cause several wrong directions. With `fisher_z`, `pearsonr` and the tests for discrete data, we
therefore reverse edges afterwards, if that improves a score by more than noise can explain. The score measures how well
the whole graph fits the data. The edges themselves stay the same. This usually gives better directions, and takes a few
more seconds for thousands of variables. The result still agrees with what you [already know](#what-you-already-know).
Pass `use_score=False` to only use the CI tests. `additive_regression` and your own CI tests have no such score, so
nothing changes for them.

### Search for a better graph

For numbers with linear relations, a search can improve the CPDAG further. It also adds and removes edges:

```python
from rcd.utilities.order_search import search_orders

better_cpdag = search_orders(cpdag, data)
```

- **When to use it:** if `fisher_z` suits your data. In our tests, the F1 score of the edges with their directions rose
  from 0.86 to 0.97 on average for simulated linear data with 20 to 1,000 variables, and from 0.30 to 0.36 for data
  simulated from four networks from genetics. For three real systems with known answers, it rose from 0.49 to 0.61 (a
  light tunnel) and from 0.22 to 0.27 (a wind tunnel, but it fell for 4 of 10 data sets), and stayed at 0.52 (the cell
  data of Sachs et al.).
- **When not to use it:** if relations are curved, or if variables are categories. It then adds edges that do not exist.
  The result can also be worse if there are few variables and their effects are weak: with 10 variables in a chain and
  200 samples, the F1 score fell from 0.80 to 0.69. The search does not always find the best graph.
- **Time:** with 1,000 samples and up to 4 neighbors on average, learning and searching together took less than a second
  for 100 variables, and up to 6 seconds for 1,000. For 10,000 it was up to 3 minutes, but 13 if some variables have
  very many neighbors. Up to 400 variables, the search is repeated 20 times, so 400 take almost as long as 1,000. More
  samples also take longer: 3,000 such variables with 30,000 samples took up to 45 minutes.

If you let RCD choose the CI test, only search if it chose `fisher_z`:

```python
from rcd.utilities.ci_tests import choose_ci_test

chosen_test = choose_ci_test(data)
cpdag = rsl_d.learn_and_get_cpdag(chosen_test, data)
if chosen_test.name == "fisher_z":
    cpdag = search_orders(cpdag, data)
```

The search over orders is an idea of [Teyssier and Koller (2005)](https://arxiv.org/abs/1207.1429). Moving variables to
their best place in the order is from [BOSS](https://arxiv.org/abs/2310.17679), and the restarts are from
[FLOP](https://arxiv.org/abs/2510.04970).

### Use the graph in other packages

Other packages can continue from the learned CPDAG, for example to estimate the size of an effect. This code uses the
`directed_edges` and `undirected_edges` from above, for a DataFrame `data` with columns that are called `"weight"` and
`"pressure"`. We ran it with pgmpy 1.1.2 and DoWhy 0.14, which you have to install yourself:

```py
from dowhy import CausalModel
from pgmpy.base import PDAG

# one causal graph that belongs to the CPDAG, as a graph of pgmpy
dag = PDAG(directed_edges, undirected_edges).to_dag()

# how much does the pressure change if the weight is increased by 1?
model = CausalModel(data, treatment="weight", outcome="pressure", graph=dag)
effect = model.estimate_effect(model.identify_effect(), method_name="backdoor.linear_regression")
print(effect.value)
```

If the CPDAG has undirected edges, several causal graphs belong to it, and `to_dag` picks one of them. With another one,
the effect can be different. DoWhy needs column names that are texts. This does not work for the graphs with latent
variables in the next section.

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
`background_knowledge`:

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

The edges are still learned from the data. Required ones are then added, and those that do not fit your knowledge are
removed, for example if you forbid both directions. The main gain is in the directions. We simulated 30 variables with
5,000 samples and used `rsl_d`: of the true edges that it found, 72% got the right direction without knowledge, and 98%
when we gave the order in time as three groups.

If every variable is in a group, there are also fewer false edges, because the algorithms then remove the variables of
the last group first. Only `rol_hc` does not use this. With 50 variables, 100 true edges and 500 samples, `rsl_d` found
about 4 false edges on average without knowledge, and 0.6 with five groups. It also missed slightly fewer true ones.

The algorithms trust your knowledge more than the data, so only pass what you are sure of. When 3 of the 30 variables
were in a wrong group, 6% of these edges got a wrong direction, instead of 1% without any knowledge.

All algorithms take background knowledge, but `l_marvel` only takes `tiers`. With latent variables, an edge can also
stand for an indirect effect, so it is not clear what a required or forbidden edge would mean. The
[search for a better graph](#search-for-a-better-graph) does not take your knowledge into account, so its result can
contradict it.

If only some of the variables are in `tiers`, an edge can sometimes stay undirected, or keep a circle, although its
direction follows from your knowledge.

## How stable is each edge?

The learned graph does not show which of its edges were a close call. `link_stability` learns the graph 200 times from
random resamples of your data, and counts how often it finds each edge and each direction:

```python
from rcd.stability import link_stability

learn = partial(rsl_d.learn_and_get_cpdag, ci_test)
table = link_stability(learn, data, replace=True)  # replace=True is only for fisher_z and pearsonr
print(table.head())
```

| a | b | link | `---` | `-->` | `<--` |
| --- | --- | --- | --- | --- | --- |
| 2 | 26 | 1.0 | 0.005 | 0.995 | 0.0 |

The most frequent edges come first. This row says that all graphs have an edge between variables 2 and 26, and that it
is `2 --> 26` in 99.5% of the graphs. It works in the same way with every algorithm, and with `learn_and_get_skeleton`
and `learn_and_get_pag`.

In our simulations with `rsl_d` and 20 variables, more than 99% of the edges with a share of at least 95% were real. Of
the edges that one run on all the data found, but fewer than half of the resamples, at most 44% were real.

- **The shares are not probabilities.** They show how much an edge depends on the samples that you happen to have. A
  mistake that all resamples have in common, for example because of a latent variable, can have a share of 100%.
- **Leave out `replace=True` with other CI tests.** It draws as many samples as you have, and some of them several
  times, which is known as the bootstrap. To a CI test, repeated samples look like new evidence. In a simulation with
  two independent variables, a test at level 5% found a dependence in 16% of these resamples with `fisher_z`, and in 61%
  with `additive_regression`. By default, each resample is therefore a random two thirds of your samples, without
  repeats. The false alarms then stay at about 5%, but weak edges have lower shares. For `fisher_z` and `pearsonr`, the
  larger number of samples was worth more than the false alarms.
- **Choose the CI test only once.** With `"auto"`, different resamples could get different tests. Choose the test with
  all the data instead, and pass `choose_ci_test(data)` from `rcd.utilities.ci_tests` as `ci_test`.
- **Use more cores** with `link_stability(learn, data, num_processes=8)`. In a script, this has to be inside
  `if __name__ == "__main__":`.

## Missing values

`fisher_z` and `pearsonr` also work if some values are missing (`NaN`), with every algorithm, and so does
`search_orders`. You do not have to remove rows or to fill in values. In simulations with 30 variables, 500 samples and
10% missing values in all variables, the F1 score of `rsl_d` was 0.975, almost the same as without missing values
(0.977). It was 0.82 when we filled in the means, and 0.69 when we removed all rows with missing values.

RCD estimates the correlation matrix from all values that are there. This assumes that the data are Gaussian, and that
whether a value is missing may depend on the values that are there, but not on the missing value itself. For example, the
result can be wrong if people with a high income often do not answer the question about their income.

- **Leave out columns with few values**, if these are only a few columns. All tests count only as many samples as there
  are for the two variables with the fewest common rows, because variables with many missing values would otherwise get
  false edges. One such column therefore hides edges between all variables. In our simulations, a column was worth
  keeping if it had at least five times as many values as there are variables. With 50 variables, 1,000 samples and 85%
  missing in one variable, the F1 score was 0.89, and 0.94 without this variable. But if you leave out a common cause of
  other variables, it becomes a [latent variable](#latent-variables). If only one column has missing values, you can also
  fill in its mean, which was at least as good as leaving it out.
- **Edges between two columns that both have many missing values are less certain**, because few rows contain both. With
  60% missing in half of 30 columns, the F1 score was 0.88 with 500 samples, and 0.97 with 2,000.
- **Many missing values in all variables** lead to more false edges, from about 20% on.
- **Few samples.** The data need more rows than variables. With only three times as many, the result is clearly worse than
  without missing values.
- **Time.** The estimate took 0.2 to 3 seconds for 100 variables, and 2 to 23 seconds for 300 variables, with 5% to 20%
  missing values.
- **Other tests**, and `"auto"`, raise an error if values are missing.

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

For example, with binary data:

```python
# X -> Z <- Y, where Z is X or Y, but flipped in 10% of the samples
x, y = np.random.random((2, 5000)) < 0.5
z = (x | y) ^ (np.random.random(5000) < 0.1)
binary_data = np.column_stack([x, y, z])

skeleton = rsl_d.learn_and_get_skeleton("chi_square", binary_data)
print(skeleton.edges)  # [(0, 2), (1, 2)]
```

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

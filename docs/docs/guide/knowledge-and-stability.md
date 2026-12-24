# Background knowledge and edge stability

The code on this page uses `data` from the [quickstart](quickstart.md#2-load-your-data).

## What you already know

If you know the order in time of your variables, or that some edges must or cannot exist, pass this as
`background_knowledge`. In the quickstart, the edge between age and exercise had no direction. But exercise cannot
change the age:

```python
from rcd import BackgroundKnowledge

knowledge = BackgroundKnowledge(time_order=[["age"], ["exercise", "calories", "weight", "blood_pressure"]])
cpdag = rsl_d.learn_and_get_cpdag("fisher_z", data, background_knowledge=knowledge)
print(cpdag.edges)
# [('age', 'exercise'), ('exercise', 'weight'), ('calories', 'weight'), ('weight', 'blood_pressure')]
```

<div class="figures two-graphs">
<figure>
--8<-- "docs/figures/cpdag.svg"
<figcaption><strong>Without</strong> what you know</figcaption>
</figure>
<figure>
--8<-- "docs/figures/known.svg"
<figcaption><strong>With</strong> it</figcaption>
</figure>
</div>

| Argument | Meaning |
| --- | --- |
| `time_order` | Groups of variables, the earliest one first. Other packages call them tiers. A variable is not a cause of any variable in an earlier group. Variables in the same group can cause each other. Leave out the variables whose place you do not know. |
| `required` | Pairs `(a, b)` for which the edge `a -> b` exists. |
| `forbidden` | Pairs `(a, b)` for which the edge `a -> b` does not exist. The edge `b -> a` is still possible, unless you forbid it too. |

Only pass what you are sure of. The algorithms trust your knowledge more than the data.

??? info "More about background_knowledge"

    - **The edges are still learned from the data.** Required ones are then added, and those that do not fit your knowledge
      are removed, for example if you forbid both directions.
    - **`l_marvel` only takes `time_order`.** With latent variables, an edge can also stand for an indirect effect, so it is
      not clear what a required or forbidden edge would mean.
    - **The [search for a better graph](graphs.md#search-for-a-better-graph) ignores your knowledge,** so its result can
      contradict it.

## How stable is each edge?

The learned graph does not show which of its edges were a close call. `link_stability` learns the graph 200 times from
random parts of your data, and counts how often it finds each edge and each direction. It takes any function that learns
a graph from data, here with the knowledge from above:

```python
from functools import partial

from rcd import link_stability

learn = partial(rsl_d.learn_and_get_cpdag, "fisher_z", background_knowledge=knowledge)
table = link_stability(learn, data, replace=True)  # replace=True is only for fisher_z and pearsonr
print(table.head())
```

| a | b | link | `---` | `-->` | `<--` |
| --- | --- | --- | --- | --- | --- |
| age | exercise | 1.0 | 0.000 | 1.000 | 0.00 |
| exercise | weight | 1.0 | 0.050 | 0.950 | 0.00 |
| calories | weight | 1.0 | 0.310 | 0.680 | 0.01 |
| weight | blood_pressure | 1.0 | 0.075 | 0.925 | 0.00 |
| exercise | calories | 0.4 | 0.005 | 0.325 | 0.07 |

All graphs have the first four edges, but `calories --> weight` has this direction only in 68% of them. The last edge is
in 40% of the graphs. It does not exist.

- **The shares are not probabilities.** They show how much an edge depends on the samples that you happen to have. A
  mistake that all graphs have in common, for example because of a latent variable, can have a share of 100%.

??? info "More about link_stability"

    - **Leave out `replace=True` with other conditional independence tests (CI tests).** It draws as many rows as you have, and some of them several times,
      which is known as the bootstrap ([Friedman et al., 1999](https://arxiv.org/abs/1301.6695)). To a CI test, repeated rows look like new evidence, so it finds
      dependencies that do not exist. By default, each graph is therefore learned from a random two thirds of your rows,
      without repeats. For `fisher_z` and `pearsonr`, the larger number of rows was worth more than the false alarms.
    - **Choose the CI test only once.** With `"auto"`, different parts of the data could get different tests. Pass
      `choose_ci_test(data)` instead, which chooses with all the data.
    - **Use more cores** with `link_stability(learn, data, num_processes=8)`. In a script, this has to be inside
      `if __name__ == "__main__":`.

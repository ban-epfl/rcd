# Cookbook

This page is for Python. The Julia package has [its own documentation](https://sepehrelahi.com/RecursiveCausalDiscovery.jl/).

## Which algorithm?

There are five, but you only need two:

- **Use `rsl_d`** if you are new, or do not know what to use.
- **Use `l_marvel`** if you think that something you have not measured influences several of your variables.

| | `rsl_d` | `l_marvel` |
| --- | --- | --- |
| Short for | Recursive Structure Learning, for graphs without diamonds | Latent Markov boundary-based recursive variable elimination |
| Common causes that are not in the data | lead to wrong arrows | are allowed |
| You get | a completed partially directed acyclic graph ([CPDAG](causal-discovery.md#skeleton-cpdag-and-pag)) | a partial ancestral graph ([PAG](causal-discovery.md#how-to-read-a-pag)) |
| Paper | [Mokhtarian et al. (2022)](https://arxiv.org/abs/2112.10884) | [Akbari et al. (2021)](https://arxiv.org/abs/2110.12036) |
| It tells you | most directions | fewer directions, and where a common cause may be hidden |
| Rows | works with few | needs many, better 100 or more per variable |

## Nothing important is missing

```python
from rcd import rsl_d

cpdag = rsl_d.learn_and_get_cpdag("auto", data)
```

The [quickstart](quickstart.md) shows how to load `data` and how to draw the graph.

## A common cause may be missing

On hot days, people buy more ice cream, and more people drown. Here, nobody has written down the temperature:

```python
import numpy as np
import pandas as pd

rng = np.random.default_rng(0)
columns = ["price", "ice_cream", "drownings", "lifeguards"]
beach = pd.DataFrame(rng.normal(size=(1000, 4)), columns=columns)
temperature = rng.normal(size=1000)
beach["ice_cream"] += temperature - beach["price"]
beach["drownings"] += temperature - beach["lifeguards"]
```

`rsl_d` has to explain why ice cream and drownings are correlated, and draws a wrong arrow. `l_marvel` finds that neither
is a cause of the other:

<div class="figures three-graphs">
<figure>
--8<-- "docs/figures/beach-true.svg"
<figcaption><strong>The truth.</strong> The temperature is not in the data.</figcaption>
</figure>
<figure>
--8<-- "docs/figures/beach-cpdag.svg"
<figcaption><strong><code>rsl_d</code></strong> says that drownings are a cause of ice cream sales.</figcaption>
</figure>
<figure>
--8<-- "docs/figures/beach-pag.svg"
<figcaption><strong><code>l_marvel</code></strong> says that they have a hidden common cause.</figcaption>
</figure>
</div>

```python
from rcd import l_marvel

pag = l_marvel.learn_and_get_pag("auto", beach)
```

`l_marvel` does not add the hidden variables to the graph. It only marks which edges they may explain, and cannot say what
they are.

- **More rows do not help `rsl_d` here.** We hid a tenth of the variables in simulated data. Even with 100,000 rows, more
  than a quarter of its arrows were wrong.
- **With few rows, `l_marvel` is not better.** With 40 variables and 500 rows, its arrows were wrong more often than
  those of `rsl_d`. With 5,000 rows, it drew less than half as many wrong arrows, but also less than half as many right
  ones.
- **Take `<->` as a hint.** With 5,000 rows, only about half of them were right.

## Recipes

| You have, or want | Use |
| --- | --- |
| Numbers, categories, or both | `"auto"`, which [chooses the conditional independence test](ci-tests.md) |
| Missing values | `"fisher_z"`, [if the relations are linear](ci-tests.md#missing-values) |
| Variables of which you know the order in time | [Background knowledge](knowledge-and-stability.md#what-you-already-know) |
| Numbers with linear relations, and a better graph | [`search_orders`](graphs.md#search-for-a-better-graph) after `rsl_d` |
| To know which edges to trust | [`link_stability`](knowledge-and-stability.md#how-stable-is-each-edge) |
| The size of an effect | the graph [in the package DoWhy](graphs.md#use-the-graph-in-other-packages) |
| Thousands of variables | `rsl_d`, and read [what it needs](advanced.md#large-problems) |

## The other three algorithms

`marvel`, `rsl_w` and `rol_hc` are in the package because they are in the paper. They also assume that no common cause is
missing. In our simulations, none of them was better than `rsl_d` overall:

- **`marvel`** ([Mokhtarian et al., 2021](https://arxiv.org/abs/2010.04992)) is as accurate if the graph has few edges,
  and less accurate if it has many. It can then also be much slower. In theory, it is right for every graph, while
  `rsl_d` can draw extra edges in some.
- **`rsl_w`** ([Mokhtarian et al., 2022](https://arxiv.org/abs/2112.10884)) was a bit more accurate in dense graphs with
  hubs, and a bit less in the others. You have to know how many variables can all be connected to each other.
- **`rol_hc`** ([Mokhtarian et al., 2023](https://arxiv.org/abs/2208.06935)) was at best slightly more accurate, and
  less accurate with few rows. You have to set two more numbers.

# Read and improve the graph

The code on this page uses `data` from the [quickstart](quickstart.md#2-load-your-data).

## What the edges mean

Several causal graphs can have exactly the same independencies, for example `X -> Y -> Z` and `X <- Y <- Z`, and no
conditional independence test (CI test) can tell them apart
([Verma and Pearl, 1990](https://arxiv.org/abs/1304.1108)). The completed partially directed acyclic graph (CPDAG)
represents all of them. An edge has a direction if it is the same in all of these graphs.
[An example with figures](causal-discovery.md#why-some-edges-have-no-direction) explains why. The result is a networkx
`DiGraph`, in which an edge without a direction is stored as two edges, one in each direction:

```python
cpdag = rsl_d.learn_and_get_cpdag("fisher_z", data)

directed_edges = [(a, b) for a, b in cpdag.edges if not cpdag.has_edge(b, a)]
undirected_edges = cpdag.to_undirected(reciprocal=True).edges

print(directed_edges)  # [('exercise', 'weight'), ('calories', 'weight'), ('weight', 'blood_pressure')]
print(undirected_edges)  # [('age', 'exercise')]
```

`cpdag.to_undirected()` is the graph without any directions, and `nx.to_pandas_adjacency(cpdag)` is a table of the edges.

<span id="how-the-directions-are-found"></span>

??? info "How the directions are found"

    The directions come from the CI tests that found the edges, and from some additional ones. On real data, CI tests make
    mistakes, and their results can contradict each other. You still get a CPDAG that belongs to at least one causal graph,
    but not all of its edges then agree with all tests.

    One wrong answer can cause several wrong directions. RCD therefore reverses edges afterwards, if that improves a score by
    more than noise can explain. The score measures how well the whole graph fits the data. For `additive_regression`, it is
    only an approximation. The edges themselves stay the same. Pass `use_score=False` to only use the CI tests. There is no
    score for your own CI tests.

## Search for a better graph

For numbers with linear relations, a search can improve the CPDAG further. It also adds and removes edges:

```python
from rcd import search_orders

better_cpdag = search_orders(cpdag, data)
```

- **When to use it:** if `fisher_z` suits your data. In our tests, it then almost always improved the graph for simulated
  data, and more often than not for real data.
- **When not to use it:** if relations are curved, or if variables are categories. It then adds edges that do not exist.
  The result can also be worse if there are only about 10 variables and their effects are weak.
- **It ignores [what you already know](knowledge-and-stability.md),** so its result can contradict it.
- **Time:** with 1,000 rows, learning and searching take a few seconds for 1,000 variables, and minutes for 10,000. More
  rows take longer.

If you let RCD choose the CI test, only search if it chose `fisher_z`:

```python
from rcd import choose_ci_test

chosen_test = choose_ci_test(data)
cpdag = rsl_d.learn_and_get_cpdag(chosen_test, data)
if chosen_test.name == "fisher_z":
    cpdag = search_orders(cpdag, data)
```

??? info "Where the search comes from"

    The search over orders is an idea of [Teyssier and Koller (2005)](https://arxiv.org/abs/1207.1429). Moving variables to
    their best place in the order is from [Andrews et al. (2023)](https://arxiv.org/abs/2310.17679), and the restarts are
    from [Wienöbst et al. (2025)](https://arxiv.org/abs/2510.04970).

## Graphs with latent variables

If some common causes of your variables are not in the data, use `l_marvel`. A CPDAG cannot represent latent variables,
so it returns a partial ancestral graph ([PAG](causal-discovery.md#how-to-read-a-pag),
[Zhang, 2008](https://www.jmlr.org/papers/v9/zhang08a.html)) instead. In this example, nobody has measured the weight:

<div class="figures one-graph">
<figure>
--8<-- "docs/figures/pag.svg"
</figure>
</div>

```python
from rcd import l_marvel

pag = l_marvel.learn_and_get_pag("fisher_z", data.drop(columns="weight"))

for a, b in pag.to_undirected().edges:
    mark_a, mark_b = pag[b][a]["mark"], pag[a][b]["mark"]
    print(a, f"{mark_a.replace('>', '<')}-{mark_b}", b)
# age o-o exercise
# exercise o-> blood_pressure
# calories o-> blood_pressure
```

In a PAG, each end of an edge has a mark. An arrowhead at `b` means that `b` is not a cause of `a`, a tail at `a` means
that `a` is a cause of `b`, and a circle means that CI tests cannot tell:

| Edge | Meaning |
| --- | --- |
| `a --> b` | `a` is a cause of `b`, directly or through other variables. They may also have a latent common cause. |
| `a <-> b` | Neither is a cause of the other. They have a latent common cause. |
| `a o-> b` | `b` is not a cause of `a`. We cannot tell if it is `a --> b` or `a <-> b`. |
| `a o-o b` | We cannot tell which of the above it is, in either direction. |

The result is a networkx `DiGraph` with the two edges `(a, b)` and `(b, a)` for every two neighbors, and
`pag[a][b]["mark"]` is the mark at the end of `b`: `">"`, `"-"` or `"o"`. Networkx itself ignores the marks, so do not
use functions about directions or paths, such as `nx.ancestors`, on a PAG.

If the results of the CI tests contradict each other, you still get a PAG that belongs to at least one causal graph with
latent variables.

## Use the graph in other packages

Other packages can continue from the CPDAG, for example to estimate the size of an effect. This code uses the
`directed_edges` and `undirected_edges` from above. We ran it with pgmpy 1.1.2 and
[DoWhy](https://arxiv.org/abs/2011.04216) 0.14, which you have to install
yourself:

```py
from dowhy import CausalModel
from pgmpy.base import PDAG

# one causal graph that belongs to the CPDAG, as a graph of pgmpy
dag = PDAG(directed_edges, undirected_edges).to_dag()

# how much does the blood pressure change if the weight is increased by 1?
model = CausalModel(data, treatment="weight", outcome="blood_pressure", graph=dag)
effect = model.estimate_effect(model.identify_effect(), method_name="backdoor.linear_regression")
print(effect.value)
```

If the CPDAG has undirected edges, several causal graphs belong to it, and `to_dag` picks one of them. With another one,
the effect can be different. DoWhy needs column names that are texts. This does not work for a PAG.

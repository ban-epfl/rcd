# Quickstart

This page is for Python. The Julia package has [its own documentation](https://sepehrelahi.com/RecursiveCausalDiscovery.jl/).

## 1. Install

```bash
pip install rcd matplotlib
```

You need Python 3.11 or newer. Recursive Causal Discovery (RCD) itself does not need matplotlib, it is only for the
picture below.

## 2. Load your data

You need a table with one row per sample and one column per variable:

```py
import pandas as pd

data = pd.read_csv("my_data.csv")
```

Leave out names and IDs. If numbers are codes for categories, store them as text.

To try it out, use these simulated data. All guides use them:

```python
import numpy as np
import pandas as pd

rng = np.random.default_rng(0)
columns = ["age", "exercise", "calories", "weight", "blood_pressure"]
data = pd.DataFrame(rng.normal(size=(1000, 5)), columns=columns)
data["exercise"] -= data["age"]
data["weight"] += data["calories"] - data["exercise"]
data["blood_pressure"] += data["weight"]
```

## 3. Learn the graph

```python
from rcd import rsl_d

cpdag = rsl_d.learn_and_get_cpdag("auto", data)
# Chosen CI test: fisher_z with significance level 0.01, because all
# variables are numbers, and straight lines describe their relations.
```

- **`rsl_d`** is the fastest algorithm, and a good first choice. The [cookbook](cookbook.md) says when to
  use another one.
- **`"auto"`** chooses a conditional independence test (CI test) that suits the data. You can also
  [choose it yourself](ci-tests.md).
- **`cpdag`** is a completed partially directed acyclic graph (CPDAG). It has an arrow
  [wherever the data show the direction](causal-discovery.md#skeleton-cpdag-and-pag), and is stored as a
  [networkx](https://networkx.org) graph. Its nodes are the names of your columns.

## 4. Draw it

An edge without a direction is stored as two edges, one in each direction. This code draws it as a line:

```python
import matplotlib.pyplot as plt
import networkx as nx

arrows = [(a, b) for a, b in cpdag.edges if not cpdag.has_edge(b, a)]
lines = [(a, b) for a, b in cpdag.edges if cpdag.has_edge(b, a)]

positions = nx.kamada_kawai_layout(cpdag.to_undirected())
nx.draw_networkx_labels(cpdag, positions)
nx.draw_networkx_edges(cpdag, positions, arrows, node_size=2000)
nx.draw_networkx_edges(
    cpdag, positions, lines, node_size=2000, arrowstyle="-"
)
plt.margins(0.2)
plt.axis("off")
plt.show()
```

![The learned graph: a line between age and exercise, arrows from exercise and calories to weight, and from weight to blood pressure](../assets/quickstart.png){ .plot }

Exercise and calories are direct causes of weight, and weight is a direct cause of blood pressure. The data cannot tell
the direction between age and exercise. [Why?](causal-discovery.md#why-some-edges-have-no-direction)

## 5. What next?

- **Some directions are missing?** [Tell RCD what you know](knowledge-and-stability.md), for example that age comes
  first.
- **Do you trust every edge?** [Check how stable they are](knowledge-and-stability.md#how-stable-is-each-edge).
- **Could a common cause be missing?** [Use `l_marvel`](cookbook.md#a-common-cause-may-be-missing).
- **How large is an effect?** [Continue in DoWhy](graphs.md#use-the-graph-in-other-packages).

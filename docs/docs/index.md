---
title: Recursive Causal Discovery
hide: [navigation, toc, footer]
---

<section class="hero"><div class="wrap">
<input type="radio" name="language" id="python" aria-label="Python" checked><input type="radio" name="language" id="julia" aria-label="Julia">
<script>
  for (const language of document.getElementsByName("language")) {
    if (language.id === localStorage.getItem("language")) language.checked = true;
    language.addEventListener("change", () => localStorage.setItem("language", language.id));
  }
</script>
<h1>Learn a causal graph from&nbsp;observational data</h1>
<div class="lead" id="install">
<p>You have a table of measurements, and want to know which variables influence which others. Recursive Causal Discovery (RCD) learns this from the data, in Python or Julia.</p>
<p class="switch"><label for="python">Python</label><label for="julia">Julia</label></p>
<p class="py"><code class="pip">pip install rcd</code></p>
<p class="jl"><code class="pip">]add RecursiveCausalDiscovery</code></p>
<p><a href="guide/causal-discovery/">What is causal discovery?</a> <a class="py" href="guide/quickstart/">Quickstart</a> <a class="jl" href="https://sepehrelahi.com/RecursiveCausalDiscovery.jl/">Julia documentation</a></p>
</div>
<ol class="steps">
<li>
--8<-- "docs/figures/step-1.svg"
<p><b>1</b> Remove <code>age</code>. Its neighbor is <code>exercise</code>.</p></li>
<li>
--8<-- "docs/figures/step-2.svg"
<p><b>2</b> Remove <code>blood_pressure</code>. Its neighbor is <code>weight</code>.</p></li>
<li>
--8<-- "docs/figures/step-3.svg"
<p><b>3</b> Remove <code>exercise</code>. Its neighbor is <code>weight</code>.</p></li>
<li>
--8<-- "docs/figures/step-4.svg"
<p><b>4</b> Remove <code>calories</code>. Its neighbor is <code>weight</code>.</p></li>
<li class="last">
--8<-- "docs/figures/cpdag.svg"
<p><b>5</b> Find the directions. The data fit both for <code>age</code> and <code>exercise</code>.</p></li>
</ol>
<p class="how">Our methodology revolves around identifying removable variables, learning their neighbors, discarding them, and then recursively learning the graph of the remaining variables. <a href="https://www.jmlr.org/papers/v26/24-0384.html">Read the paper</a></p>
</div></section>

<section class="wrap claim">
<h2 id="50000-variables">50,000 variables,<br>one CPU core,<br><b>under 4 minutes</b></h2>
<div>
<p>Measured with the Python package. None of the other packages we tested returned a graph within ten minutes.</p>
<dl>
<div><dt>99.5%</dt><dd>of the links that RCD drew are in the true graph</dd></div>
<div><dt>97.9%</dt><dd>of the true links were found</dd></div>
</dl>
</div>
<p class="small"><code>rsl_d</code> with <code>"fisher_z"</code>, 197 s. The F1 score is 0.97 if the directions count, too. One simulated data set: a random graph with linear relations, Gaussian noise, 1,000 samples and 2 neighbors per variable on average. One core of an Intel Xeon Platinum 8360Y. Some of the other packages stopped earlier, because they ran out of memory or refused the data.</p>
</section>

<section class="wrap bars">
<h2 id="compared-with-other-packages">10,000 variables in 11 seconds</h2>
<p>Measured with the Python package.</p>
<div class="head"><span>Time on one core</span><span>F1</span></div>
<div class="ours"><span><code>rsl_d</code></span><span><i style="width: 8.4%"></i>11 s</span><span>0.972</span></div>
<div class="ours"><span><code>rsl_d</code>, then <a href="guide/graphs/#search-for-a-better-graph"><code>search_orders</code></a></span><span><i style="width: 38.3%"></i>52 s</span><span>0.987</span></div>
<div><span>PC in <a href="https://github.com/Abel-ai-lab/Andrey">Andrey</a></span><span><i style="width: 25.3%"></i>34 s</span><span>0.859</span></div>
<div><span>XGES in <a href="https://github.com/Abel-ai-lab/Andrey">Andrey</a></span><span><i style="width: 84%"></i>113 s</span><span>0.990</span></div>
<div><span>XGES, <a href="https://github.com/ANazaret/XGES">original version</a></span><span>no graph</span></div>
<div><span><a href="https://arxiv.org/abs/2510.04970">FLOP</a></span><span>no graph</span></div>
<div><span><a href="https://arxiv.org/abs/2310.17679">BOSS</a> in Tetrad</span><span>no graph</span></div>
<p class="small">The F1 score combines the share of the true edges that were found with the share of the found edges that are true. An edge only counts if its direction is right, too. A perfect graph has 1.</p>
<p class="small">Means of 3 data sets of the same kind as above. No graph: not finished after ten minutes, out of memory, or data refused. For the other packages, this is the most accurate setting that we ran. PC is named after its authors, Peter Spirtes and Clark Glymour. XGES is short for <a href="https://arxiv.org/abs/2502.19551">Extremely Greedy Equivalence Search</a>, FLOP for Fast Learning of Order and Parents, and BOSS for Best Order Score Search.</p>
</section>

<section class="wrap row" markdown>
<div markdown>

## What you get { #what-you-get }

[What the three mean](guide/causal-discovery.md#skeleton-cpdag-and-pag)

</div>
<div class="figures three-graphs">
<figure>
--8<-- "docs/figures/skeleton.svg"
<figcaption><strong>Skeleton.</strong> Which variables are directly connected.</figcaption>
</figure>
<figure>
--8<-- "docs/figures/cpdag.svg"
<figcaption><strong>CPDAG,</strong> completed partially directed acyclic graph. The same, with an arrow wherever the data show the direction.</figcaption>
</figure>
<figure>
--8<-- "docs/figures/pag.svg"
<figcaption><strong>PAG,</strong> partial ancestral graph. For data in which a common cause may be missing, here the weight.</figcaption>
</figure>
</div>
</section>

<section class="wrap row" markdown>
<div markdown>

## Quickstart { #quickstart }

RCD learns from a table with one row per sample and one column per variable.

[Step by step](guide/quickstart.md){ .py }
[More examples](https://sepehrelahi.com/RecursiveCausalDiscovery.jl/guide/){ .jl }

<p class="switch"><label for="python">Python</label><label for="julia">Julia</label></p>

</div>
<div markdown>

<div class="py" markdown>

```python
import numpy as np
import pandas as pd

from rcd import rsl_d

# age -> exercise -> weight <- calories, and weight -> blood_pressure
rng = np.random.default_rng(0)
columns = ["age", "exercise", "calories", "weight", "blood_pressure"]
data = pd.DataFrame(rng.normal(size=(1000, 5)), columns=columns)
data["exercise"] -= data["age"]
data["weight"] += data["calories"] - data["exercise"]
data["blood_pressure"] += data["weight"]

cpdag = rsl_d.learn_and_get_cpdag("auto", data)
print(cpdag.edges)
# [('age', 'exercise'), ('exercise', 'age'), ('exercise', 'weight'),
#  ('calories', 'weight'), ('weight', 'blood_pressure')]
```

</div>
<div class="jl" markdown>

```julia
using RecursiveCausalDiscovery, Random

# age -> exercise -> weight <- calories, and weight -> blood_pressure
rng = Xoshiro(0)
age = randn(rng, 1000)
exercise = randn(rng, 1000) - age
calories = randn(rng, 1000)
weight = randn(rng, 1000) + calories - exercise
blood_pressure = randn(rng, 1000) + weight
data = (; age, exercise, calories, weight, blood_pressure)

cpdag = learn_cpdag(FisherZ(data))
# CPDAG with 5 variables and 4 edges:
#   age --- exercise
#   exercise --> weight
#   calories --> weight
#   weight --> blood_pressure
```

</div>

</div>
</section>

<section class="wrap row" markdown>
<div markdown>

## Which data? { #which-ci-test }

<div class="py" markdown>

`"auto"` chooses the test, and prints which one and why.

[Choose it yourself](guide/ci-tests.md)

</div>
<div class="jl" markdown>

You choose the test.

[Which one?](https://sepehrelahi.com/RecursiveCausalDiscovery.jl/#Which-CI-test?)

</div>

</div>
<div class="kinds py">
<div><strong>Numbers with linear relations</strong><code>"fisher_z"</code><b>F1 0.97</b><p class="small">10,000 variables, 1,000 samples, 2 neighbors per variable. With 10 neighbors, 0.88, or 0.99 with <code>search_orders</code> (1,000 variables)</p></div>
<div><strong>Categories</strong><span><code>"chi_square"</code>, <code>"g_sq"</code></span><b>F1 0.73</b><p class="small">Mean of 33 known networks with 5 to 801 variables, from 0.01 to 1.00, 10,000 samples, <code>"chi_square"</code>. Only 0.58 with 2,000 samples</p></div>
<div><strong>Curved relations</strong><code>"additive_regression"</code><b>F1 0.95</b><p class="small">Waves, 100 variables, 2,000 samples, 3 neighbors per variable. Only 0.62 if the effects do not add up</p></div>
<div><strong>Numbers and categories together</strong><code>"additive_regression"</code><b>F1 0.97</b><p class="small">Simulated random graphs, 100 variables, 2,000 samples, 3 neighbors per variable. Only 0.48 on three known networks with 7 to 24 variables, 10,000 samples</p></div>
<div><strong>Missing values, if the relations are linear</strong><code>"fisher_z"</code><b>F1 0.88</b><p class="small">10% missing, 30 variables, 500 samples, 2 neighbors per variable. 0.90 if nothing is missing</p></div>
<div><strong>Missing common causes</strong><code>l_marvel</code><b>F1 0.87</b><p class="small">10% of the variables missing, 1,000 variables, 10,000 samples, 2 neighbors per variable. Only 0.70 with 1,000 samples</p></div>
</div>
<div class="kinds jl">
<div><strong>Numbers with linear relations</strong><code>FisherZ</code></div>
<div><strong>Categories</strong><span><code>ChiSquare</code>, <code>GTest</code></span></div>
<div><strong>Missing values, if the relations are linear</strong><code>FisherZ</code></div>
<div><strong>Missing common causes</strong><code>LMARVEL</code></div>
<div><strong>Curved relations</strong><span>only in Python</span></div>
<div><strong>Numbers and categories together</strong><span>only in Python</span></div>
<p class="small">On the same data, the Julia package learns the same graph as the Python package, except for a few directions in rare cases.</p>
</div>
</section>

<section class="wrap row" markdown>
<div markdown>

## Which algorithm? { #which-algorithm }

Start with <code class="py">rsl_d</code><code class="jl">RSLD()</code>.

[Cookbook](guide/cookbook.md){ .py }
[Read more](https://sepehrelahi.com/RecursiveCausalDiscovery.jl/#Which-algorithm?){ .jl }

</div>
<div markdown>

<div class="py" markdown>

| Use | If | You get |
| --- | --- | --- |
| [`rsl_d`](code-reference/rsl-d.md) | you are new, or do not know what to use | CPDAG |
| [`l_marvel`](code-reference/l-marvel.md) | something you have not measured may influence several of your variables, and you have many rows | PAG |

The package also has the other algorithms of the paper: [`rsl_w`](code-reference/rsl-w.md),
[`marvel`](code-reference/marvel.md) and [`rol_hc`](code-reference/rol-hc.md). You will rarely need them.
{ .small }

</div>
<div class="jl" markdown>

| Use | If | You get |
| --- | --- | --- |
| [`RSLD()`](https://sepehrelahi.com/RecursiveCausalDiscovery.jl/reference/#RecursiveCausalDiscovery.RSLD) | you are new, or do not know what to use | CPDAG, with `learn_cpdag` |
| [`LMARVEL()`](https://sepehrelahi.com/RecursiveCausalDiscovery.jl/reference/#RecursiveCausalDiscovery.LMARVEL) | something you have not measured may influence several of your variables, and you have many rows | PAG, with `learn_pag` |

The package also has the other algorithms of the paper: `RSLW()`, `MARVEL()` and `ROLHC()`. You will rarely need them.
{ .small }

</div>

</div>
</section>

<section class="wrap row" markdown>
<div markdown>

## What else it can do { #what-else-it-can-do }

</div>
<div markdown>

<div class="py" markdown>

- [Use what you already know](guide/knowledge-and-stability.md): the order in time, and edges that must or cannot exist.
- [Show how stable each edge is](guide/knowledge-and-stability.md#how-stable-is-each-edge).
- [Improve the graph](guide/graphs.md#search-for-a-better-graph) with a search, for numbers with linear relations.
- [Continue in other packages](guide/graphs.md#use-the-graph-in-other-packages), for example to estimate the size of an
  effect with DoWhy.
- [Use your own conditional independence test](guide/advanced.md#your-own-ci-test) (CI test), which can be any function.

</div>
<div class="jl" markdown>

- [Use what you already know](https://sepehrelahi.com/RecursiveCausalDiscovery.jl/guide/#Use-what-you-already-know): the order in time, and edges that must or cannot exist.
- [Show how stable each edge is](https://sepehrelahi.com/RecursiveCausalDiscovery.jl/guide/#How-stable-is-each-edge?).
- [Use your own conditional independence test](https://sepehrelahi.com/RecursiveCausalDiscovery.jl/guide/#Your-own-CI-test) (CI test), which can be any function.
- Continue in [Graphs.jl](https://juliagraphs.org/Graphs.jl/stable/): the result is one of its graphs.

Only the Python package can [improve the graph with a search](guide/graphs.md#search-for-a-better-graph).

</div>

</div>
</section>

<section class="wrap row" markdown>
<div markdown>

## What it cannot do { #what-it-cannot-do }

</div>
<div markdown>

- **The rows have to be independent samples.** For time series or repeated measurements, no test in this package is
  valid.
- **Hidden common causes** can lead to wrong edges and directions, except with <code class="py">l_marvel</code><code class="jl">LMARVEL()</code>.
- **Cycles and selection bias** are not allowed.
- **CI tests make mistakes,** above all with few samples or weak effects. Take the result as a hypothesis, not as a
  proof.

</div>
</section>

<section class="wrap row" markdown>
<div markdown>

## In the paper { #in-the-paper }

</div>
<div markdown>

> In almost all cases, our methods are the fastest, with RSL~D~ being the fastest in every instance. Regarding accuracy,
> our methods generally outperform others, with the difference being more significant in larger graphs.

[Section 9.2.4](https://www.jmlr.org/papers/v26/24-0384.html): 16 real-world graphs with 8 to 724 variables, simulated
linear Gaussian data, compared with seven other algorithms. RSL~D~ is <code class="py">rsl_d</code><code class="jl">RSLD()</code>, short for Recursive Structure Learning,
for graphs without diamonds. The paper used an older version of the code.
{ .small }

</div>
</section>

<section class="wrap row" markdown>
<div markdown>

## Citation { #citation }

</div>
<div markdown>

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

<p class="small links py"><a id="examples" href="https://github.com/ban-epfl/rcd/tree/main/examples">Examples</a> <a id="contributing" href="https://github.com/ban-epfl/rcd#contributing">Contributing</a> <a id="license" href="https://github.com/ban-epfl/rcd/blob/main/LICENSE">BSD 2-Clause license</a></p>
<p class="small links jl"><a href="https://sepehrelahi.com/RecursiveCausalDiscovery.jl/">Documentation</a> <a href="https://github.com/sepehr78/RecursiveCausalDiscovery.jl">GitHub</a> <a href="https://github.com/sepehr78/RecursiveCausalDiscovery.jl/tree/main/examples">Examples</a></p>

</div>
</section>

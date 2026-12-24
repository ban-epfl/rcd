---
title: Recursive Causal Discovery
hide: [navigation, toc, footer]
---

<section class="hero"><div class="wrap">
<h1>Learn a causal graph from&nbsp;observational data</h1>
<div class="lead" id="install">
<p>You have a table of measurements, and want to know which variables influence which others. RCD is a Python package that learns this from the data.</p>
<p><code class="pip">pip install rcd</code></p>
<p><a href="guide/causal-discovery/">What is causal discovery?</a> <a href="guide/quickstart/">Quickstart</a></p>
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

<section class="wrap numbers">
<div><p class="number">4.6 s</p><p>for 10,000 variables on one core, with an F1 score of 0.998.</p><p class="small">Linear relations, Gaussian data, 1,000 samples, sparse graphs with 1 neighbor per variable on average.</p></div>
<div><p class="number">0.986</p><p>F1 score for 1,000 variables, numbers and categories together, in 49 s on one core.</p><p class="small">Lines and curves, 1,000 samples, a quarter of the variables categorical, 2 neighbors per variable on average.</p></div>
<div><p class="number"><span class="placeholder">XX×</span></p><p>faster than <span class="placeholder">other package</span>, with an F1 score of <span class="placeholder">0.XX</span> against <span class="placeholder">0.XX</span>.</p><p class="small"><span class="placeholder">placeholder</span> The final benchmark is still running.</p></div>
<p class="note">An F1 score of 1 means that all edges were found, and no false ones. Denser graphs are harder: with 7 neighbors per variable on average instead of 1, the F1 score is 0.74 (1,000 variables, 1,000 samples). All with <code>rsl_d</code> on simulated data, on an Intel Xeon Platinum 8360Y.</p>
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
<figcaption><strong>CPDAG.</strong> The same, with an arrow wherever the data show the direction.</figcaption>
</figure>
<figure>
--8<-- "docs/figures/pag.svg"
<figcaption><strong>PAG.</strong> For data in which a common cause may be missing, here the weight.</figcaption>
</figure>
</div>
</section>

<section class="wrap row" markdown>
<div markdown>

## Quickstart { #quickstart }

RCD learns from a table with one row per sample and one column per variable.

[Step by step](guide/quickstart.md)

</div>
<div markdown>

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
</section>

<section class="wrap row" markdown>
<div markdown>

## Which data? { #which-ci-test }

`"auto"` chooses the test, and prints which one and why.

[Choose it yourself](guide/ci-tests.md)

</div>
<div class="kinds">
<div><strong>Numbers with linear relations</strong><code>"fisher_z"</code><b>F1 0.998</b><p class="small">10,000 variables, 1,000 samples, 1 neighbor per variable</p></div>
<div><strong>Categories</strong><span><code>"chi_square"</code>, <code>"g_sq"</code></span><b>F1 0.89</b><p class="small">15 networks from bnlearn with up to 109 variables, 10,000 samples, <code>"g_sq"</code></p></div>
<div><strong>Curved relations, or numbers and categories together</strong><code>"additive_regression"</code><b>F1 0.986</b><p class="small">1,000 variables, 1,000 samples, 2 neighbors per variable</p></div>
<div><strong>Missing values, if the relations are linear</strong><code>"fisher_z"</code><b>F1 0.95</b><p class="small">10% missing, 30 variables, 500 samples, 2 neighbors per variable</p></div>
<div><strong>Missing common causes</strong><code>l_marvel</code><b>F1 0.91</b><p class="small">10% of the variables missing, 50 variables, 2,500 samples, 2 neighbors per variable</p></div>
</div>
</section>

<section class="wrap row" markdown>
<div markdown>

## Which algorithm? { #which-algorithm }

Start with `rsl_d`. Every algorithm is a module with the same functions.

</div>
<div markdown>

| Module | Assumptions | Notes |
| --- | --- | --- |
| [`rsl_d`](code-reference/rsl-d.md) | no latent variables, no diamonds | The fastest one, and a good first choice. If there are diamonds, it can find extra edges and wrong directions. |
| [`rsl_w`](code-reference/rsl-w.md) | no latent variables, no clique with more than `clique_num` variables | You have to pass `clique_num`. The larger it is, the slower. |
| [`marvel`](code-reference/marvel.md) | no latent variables | Works for any graph structure. Slow if some variables have many neighbors. |
| [`l_marvel`](code-reference/l-marvel.md) | latent variables are allowed | Has `learn_and_get_pag` instead of `learn_and_get_cpdag`. Even slower than `marvel`. |
| [`rol_hc`](code-reference/rol-hc.md) | same as `rsl_d` | You have to pass `max_iters` and `max_swaps`. Slower than `rsl_d`, and rarely more accurate. |

A latent variable is a common cause that is not in the data. A diamond consists of two non-adjacent causes of the same
variable, and a third cause that is adjacent to both.
{ .small }

</div>
</section>

<section class="wrap row" markdown>
<div markdown>

## What else it can do { #what-else-it-can-do }

</div>
<div markdown>

- [Use what you already know](guide/knowledge-and-stability.md): the order in time, and edges that must or cannot exist.
- [Show how stable each edge is](guide/knowledge-and-stability.md#how-stable-is-each-edge).
- [Improve the graph](guide/graphs.md#search-for-a-better-graph) with a search, for numbers with linear relations.
- [Continue in other packages](guide/graphs.md#use-the-graph-in-other-packages), for example to estimate the size of an
  effect with DoWhy.
- [Use your own CI test](guide/advanced.md#your-own-ci-test), which can be any function.

</div>
</section>

<section class="wrap row" markdown>
<div markdown>

## What it cannot do { #what-it-cannot-do }

</div>
<div markdown>

- **The rows have to be independent samples.** For time series or repeated measurements, no test in this package is
  valid.
- **Hidden common causes** can lead to wrong edges and directions, except with `l_marvel`.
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
linear Gaussian data, compared with PC, FCI, CD-NOD, GRaSP, GES, fGES and SparseRC. The paper used an older version of
the code.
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

<p class="small"><a id="examples" href="https://github.com/ban-epfl/rcd/tree/main/examples">Examples</a> <a id="contributing" href="https://github.com/ban-epfl/rcd#contributing">Contributing</a> <a id="license" href="https://github.com/ban-epfl/rcd/blob/main/LICENSE">BSD 2-Clause license</a></p>

</div>
</section>

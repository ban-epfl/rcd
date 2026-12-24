---
title: Recursive Causal Discovery
hide: [navigation, toc, footer]
---

<input type="radio" name="language" id="python" aria-label="Python" checked><input type="radio" name="language" id="julia" aria-label="Julia">
<script>
  for (const language of document.getElementsByName("language")) {
    if (language.id === localStorage.getItem("language")) language.checked = true;
    language.addEventListener("change", () => localStorage.setItem("language", language.id));
  }
</script>

<section class="home first" markdown>
<div markdown>

<h1 id="install">Recursive Causal Discovery</h1>

Learn a causal graph from observational data.
{ .lead }

<p class="switch" id="quickstart"><label for="python">Python</label><label for="julia">Julia</label></p>

<div class="py code" markdown>

```bash
pip install rcd
```

```python
from rcd import rsl_d

rsl_d.learn_and_get_cpdag("auto", data)
```

</div>
<div class="jl code" markdown>

```julia
]add RecursiveCausalDiscovery
```

```julia
using RecursiveCausalDiscovery

learn_cpdag(FisherZ(data))
```

</div>

<p class="links"><a class="py" href="guide/quickstart/">Quickstart</a><a class="jl" href="https://sepehrelahi.com/RecursiveCausalDiscovery.jl/">Quickstart</a><a href="guide/causal-discovery/">What is causal discovery?</a></p>

</div>
<div class="learn">
--8<-- "docs/figures/people.html"
<svg class="figure arrow" viewBox="-15 0 90 44" aria-hidden="true"><line class="edge" x1="30" y1="2" x2="30" y2="34"/><polygon class="tip" points="30,42 25,32 35,32"/><text class="right" x="39" y="24">rcd</text></svg>
--8<-- "docs/figures/people.svg"
</div>
</section>

<section class="home bench">
<table class="bars">
<thead><tr><th><h2 id="compared-with-other-packages">Benchmark</h2></th><th>Correct edges (F1)</th><th>Time</th></tr></thead>
<tbody>
<tr class=ours><th scope="row"><a href="guide/graphs/#search-for-a-better-graph">rcd</a> <span>RSL-D, <code>search_orders</code></span></th><td><i style="--share: 0.992"></i>0.99</td><td><i style="--share: 0.010"></i>4 s</td></tr>
<tr><th scope="row"><a href="https://arxiv.org/abs/2510.04970">FLOP</a> </th><td><i style="--share: 0.986"></i>0.99</td><td><i style="--share: 0.016"></i>14 s</td></tr>
<tr><th scope="row"><a href="https://github.com/ANazaret/XGES">XGES</a> </th><td><i style="--share: 0.974"></i>0.97</td><td><i style="--share: 0.010"></i>4 s</td></tr>
<tr><th scope="row"><a href="https://github.com/Abel-ai-lab/Andrey">Andrey</a> <span>XGES</span></th><td><i style="--share: 0.972"></i>0.97</td><td><i style="--share: 0.010"></i>4 s</td></tr>
<tr><th scope="row"><a href="https://cran.r-project.org/package=pcalg">pcalg</a> <span>GES</span></th><td><i style="--share: 0.879"></i>0.88</td><td><i style="--share: 0.010"></i>8 s</td></tr>
<tr><th scope="row"><a href="https://github.com/cmu-phil/tetrad">Tetrad</a> <span>BOSS, <abbr title="Took over 15 minutes, and count as 0.">6 unfinished</abbr></span></th><td><i style="--share: 0.874"></i>0.87</td><td><i style="--share: 0.019"></i>17 s</td></tr>
<tr><th scope="row"><a href="https://www.bnlearn.com">bnlearn</a> <span>tabu</span></th><td><i style="--share: 0.721"></i>0.72</td><td><i style="--share: 0.025"></i>22 s</td></tr>
<tr><th scope="row"><a href="https://github.com/py-why/causal-learn">causal-learn</a> <span>GRaSP, <abbr title="Took over 15 minutes, and count as 0.">25 unfinished</abbr></span></th><td><i style="--share: 0.705"></i>0.71</td><td><i style="--share: 0.445"></i>7 min</td></tr>
<tr><th scope="row"><a href="https://pgmpy.org">pgmpy</a> <span>PC, <abbr title="Took over 15 minutes, and count as 0.">59 unfinished</abbr></span></th><td><i style="--share: 0.249"></i>0.25</td><td><i style="--share: 1.000"></i>&gt; 15 min</td></tr>
</tbody>
</table>
<p class="small">100 simulated graphs with 300 variables, linear data, one CPU core. Mean F1 of the edges with their directions, and median time. Each library with its most accurate algorithm and setting. <span class="jl">Measured with the Python package.</span></p>
</section>

<section class="home three">
<h2 id="what-else-it-can-do">Other features</h2>
<div>
<h3 id="which-algorithm"><a class="py" href="guide/cookbook/#a-common-cause-may-be-missing">Hidden common causes</a><a class="jl" href="https://sepehrelahi.com/RecursiveCausalDiscovery.jl/guide/#Latent-variables">Hidden common causes</a></h3>
<p><code class="py"><mark>l_marvel</mark>.learn_and_get_<mark>pag</mark>("auto", data)</code><code class="jl">learn_<mark>pag</mark>(FisherZ(data))</code></p>
--8<-- "docs/figures/pag-all.svg"
</div>
<div>
<h3><a class="py" href="guide/knowledge-and-stability/">Known order in time</a><a class="jl" href="https://sepehrelahi.com/RecursiveCausalDiscovery.jl/guide/#Use-what-you-already-know">Known order in time</a></h3>
<p><code class="py">time_order=<mark>[["age"], ["exercise"]]</mark></code><code class="jl">time_order = <mark>[[:age], [:exercise]]</mark></code></p>
--8<-- "docs/figures/known.svg"
</div>
<div>
<h3><a class="py" href="guide/knowledge-and-stability/#how-stable-is-each-edge">Stability of each edge</a><a class="jl" href="https://sepehrelahi.com/RecursiveCausalDiscovery.jl/guide/#How-stable-is-each-edge?">Stability of each edge</a></h3>
<p><code class="py"><mark>link_stability</mark>(learn, data)</code><code class="jl"><mark>link_stability</mark>(learn, data)</code></p>
--8<-- "docs/figures/stability.svg"
</div>
</section>

<section class="home five">
<h2 id="which-ci-test">Conditional independence tests for different data</h2>
<div>
<h3><a class="py" href="guide/ci-tests/">Linear relations</a><a class="jl" href="https://sepehrelahi.com/RecursiveCausalDiscovery.jl/#Which-CI-test?">Linear relations</a></h3>
--8<-- "docs/figures/data-linear.svg"
<p><code class="py">"fisher_z"</code><code class="jl">FisherZ</code></p>
</div>
<div class="py">
<h3><a class="py" href="guide/ci-tests/">Nonlinear relations</a></h3>
--8<-- "docs/figures/data-curved.svg"
<p><code class="py">"additive_regression"</code></p>
</div>
<div>
<h3><a class="py" href="guide/ci-tests/">Categorical data</a><a class="jl" href="https://sepehrelahi.com/RecursiveCausalDiscovery.jl/#Which-CI-test?">Categorical data</a></h3>
--8<-- "docs/figures/data-categories.svg"
<p><code class="py">"chi_square"</code><code class="jl">ChiSquare</code></p>
</div>
<div class="py">
<h3><a class="py" href="guide/ci-tests/">Mixed data</a></h3>
--8<-- "docs/figures/data-mixed.svg"
<p><code class="py">"additive_regression"</code></p>
</div>
<div>
<h3><a class="py" href="guide/ci-tests/#missing-values">Missing values</a><a class="jl" href="https://sepehrelahi.com/RecursiveCausalDiscovery.jl/guide/#Prepare-the-data">Missing values</a></h3>
--8<-- "docs/figures/data-missing.svg"
<p><code class="py">"fisher_z"</code><code class="jl">FisherZ</code></p>
</div>
</section>

<section class="home cite" markdown>

## Citation { #citation }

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

</section>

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

<section class="home first" id="install" markdown>
<div markdown>

<h1>Recursive Causal Discovery</h1>

Learn a causal graph from observational data.
{ .lead }

<p class="switch"><label for="python">Python</label><label for="julia">Julia</label></p>

<div class="py code" id="quickstart" markdown>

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

<p class="small"><span class="py">Fast parts in Rust, no compiler needed.</span><span class="jl">Pure Julia.</span></p>
<p class="links"><a class="py" href="guide/quickstart/">Quickstart</a><a class="jl" href="https://sepehrelahi.com/RecursiveCausalDiscovery.jl/">Quickstart</a><a href="guide/causal-discovery/">What is causal discovery?</a></p>

</div>
<div class="method">
<div class="frames">
--8<-- "docs/figures/step-1.svg"
--8<-- "docs/figures/step-2.svg"
--8<-- "docs/figures/step-3.svg"
--8<-- "docs/figures/step-4.svg"
--8<-- "docs/figures/cpdag.svg"
</div>
<div class="steps"><button aria-label="Step 1 of 5"></button><button aria-label="Step 2 of 5"></button><button aria-label="Step 3 of 5"></button><button aria-label="Step 4 of 5"></button><button aria-label="Step 5 of 5" aria-current="step"></button></div>
</div>
</section>
<script>
  const frames = document.querySelectorAll(".frames svg"), buttons = document.querySelectorAll(".steps button");
  let timer;
  function show(step, play) {
    clearTimeout(timer);
    frames.forEach((frame, i) => frame.classList.toggle("on", i === step));
    buttons.forEach((button, i) => i === step ? button.setAttribute("aria-current", "step") : button.removeAttribute("aria-current"));
    if (play && step < 4) timer = setTimeout(show, 1300, step + 1, true);
  }
  buttons.forEach((button, i) => button.addEventListener("click", () => show(i)));
  if (!matchMedia("(prefers-reduced-motion: reduce)").matches) show(0, true);
</script>

<section class="home bench" id="compared-with-other-packages">
<table class="bars">
<thead><tr><th>300 variables, linear data</th><th>Correct edges (F1)</th><th>Time</th></tr></thead>
<tbody>
<tr class=ours><th scope="row"><a href="guide/graphs/#search-for-a-better-graph">rcd</a> <span>RSL-D, <code>search_orders</code></span></th><td><i style="--share: 0.992"></i>0.99</td><td><i style="--share: 0.011"></i>4 s</td></tr>
<tr><th scope="row"><a href="https://github.com/Abel-ai-lab/Andrey">Andrey</a> <span>XGES</span></th><td><i style="--share: 0.972"></i>0.97</td><td><i style="--share: 0.010"></i>4 s</td></tr>
<tr><th scope="row"><a href="https://arxiv.org/abs/2510.04970">FLOP</a> <span></span></th><td><i style="--share: 0.957"></i>0.96</td><td><i style="--share: 0.051"></i>18 s</td></tr>
<tr><th scope="row"><a href="https://github.com/ANazaret/XGES">XGES</a> <span></span></th><td><i style="--share: 0.929"></i>0.93</td><td><i style="--share: 0.012"></i>4 s</td></tr>
<tr><th scope="row"><a href="https://github.com/cmu-phil/tetrad">Tetrad</a> <span>BOSS</span></th><td><i style="--share: 0.874"></i>0.87</td><td><i style="--share: 0.048"></i>17 s</td></tr>
<tr><th scope="row"><a href="https://github.com/py-why/causal-learn">causal-learn</a> <span>GRaSP</span></th><td><i style="--share: 0.776"></i>0.78</td><td><i style="--share: 1.000"></i>6 min</td></tr>
<tr><th scope="row"><a href="https://cran.r-project.org/package=pcalg">pcalg</a> <span>GES</span></th><td><i style="--share: 0.467"></i>0.47</td><td><i style="--share: 0.070"></i>25 s</td></tr>
<tr><th scope="row"><a href="https://www.bnlearn.com">bnlearn</a> <span>MMHC</span></th><td><i style="--share: 0.440"></i>0.44</td><td><i style="--share: 0.197"></i>70 s</td></tr>
<tr><th scope="row"><a href="https://pgmpy.org">pgmpy</a> <span>PC</span></th><td><i style="--share: 0.315"></i>0.32</td><td><i style="--share: 0.196"></i>70 s</td></tr>
</tbody>
</table>
<p class="small">100 simulated graphs, one CPU core. Mean F1 of the edges with their directions, and median time. Each library with its most accurate algorithm. A run over ten minutes counts as 0. <span class="jl">Measured with the Python package.</span></p>
</section>

<section class="home three" id="what-else-it-can-do">
<div>
<h2 id="which-algorithm"><a class="py" href="guide/cookbook/#a-common-cause-may-be-missing">A common cause may be missing</a><a class="jl" href="https://sepehrelahi.com/RecursiveCausalDiscovery.jl/guide/#Latent-variables">A common cause may be missing</a></h2>
<p><code class="py"><mark>l_marvel</mark>.learn_and_get_<mark>pag</mark>("auto", data)</code><code class="jl">learn_<mark>pag</mark>(FisherZ(data))</code></p>
--8<-- "docs/figures/pag-all.svg"
</div>
<div>
<h2><a class="py" href="guide/knowledge-and-stability/">Known order in time</a><a class="jl" href="https://sepehrelahi.com/RecursiveCausalDiscovery.jl/guide/#Use-what-you-already-know">Known order in time</a></h2>
<p><code class="py">time_order=<mark>[["age"], ["exercise"]]</mark></code><code class="jl">time_order = <mark>[[:age], [:exercise]]</mark></code></p>
--8<-- "docs/figures/known.svg"
</div>
<div>
<h2><a class="py" href="guide/knowledge-and-stability/#how-stable-is-each-edge">Stability of each edge</a><a class="jl" href="https://sepehrelahi.com/RecursiveCausalDiscovery.jl/guide/#How-stable-is-each-edge?">Stability of each edge</a></h2>
<p><code class="py"><mark>link_stability</mark>(learn, data)</code><code class="jl"><mark>link_stability</mark>(learn, data)</code></p>
--8<-- "docs/figures/stability.svg"
</div>
</section>

<section class="home five" id="which-ci-test">
<div>
<h2><a class="py" href="guide/ci-tests/">Linear relations</a><a class="jl" href="https://sepehrelahi.com/RecursiveCausalDiscovery.jl/#Which-CI-test?">Linear relations</a></h2>
--8<-- "docs/figures/data-linear.svg"
<p><code class="py">"fisher_z"</code><code class="jl">FisherZ</code></p>
</div>
<div class="py">
<h2><a class="py" href="guide/ci-tests/">Curves</a></h2>
--8<-- "docs/figures/data-curved.svg"
<p><code class="py">"additive_regression"</code></p>
</div>
<div>
<h2><a class="py" href="guide/ci-tests/">Categories</a><a class="jl" href="https://sepehrelahi.com/RecursiveCausalDiscovery.jl/#Which-CI-test?">Categories</a></h2>
--8<-- "docs/figures/data-categories.svg"
<p><code class="py">"chi_square"</code><code class="jl">ChiSquare</code></p>
</div>
<div class="py">
<h2><a class="py" href="guide/ci-tests/">Numbers with categories</a></h2>
--8<-- "docs/figures/data-mixed.svg"
<p><code class="py">"additive_regression"</code></p>
</div>
<div>
<h2><a class="py" href="guide/ci-tests/#missing-values">Missing values</a><a class="jl" href="https://sepehrelahi.com/RecursiveCausalDiscovery.jl/guide/#Prepare-the-data">Missing values</a></h2>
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

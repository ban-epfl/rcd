# What is causal discovery?

You have a table of measurements, and want to know which variables influence which others. Causal discovery learns this
from the data, as a graph:

<div class="figures from-table" markdown>

| age | exercise | calories | weight | blood_pressure |
| --: | --: | --: | --: | --: |
| 0.1 | -0.3 | 0.6 | 1.0 | 0.5 |
| 0.4 | 0.9 | 0.9 | -0.7 | -2.0 |
| -0.6 | 0.7 | -2.3 | -3.2 | -4.5 |
| ... | ... | ... | ... | ... |

<figure>
--8<-- "docs/figures/age-first.svg"
</figure>
</div>

Each row is a person. The numbers are simulated, and 0 is the average. The arrow from exercise to weight means that
exercise is a direct cause of weight: if you change how much people exercise, their weight changes.

The best way to find this out is an experiment. Causal discovery is for when you do not have one: you have measured
things, but not changed any of them. Such data are called observational.

## Why correlations are not enough

Age and blood pressure are correlated here, but age has no arrow to blood pressure. It only has an influence through
exercise and weight. You can see that if you compare people with the same weight:

<div class="figures two-panels">
<figure>
--8<-- "docs/figures/age-all.svg"
<figcaption><strong>Everybody.</strong> Correlation 0.44.</figcaption>
</figure>
<figure>
--8<-- "docs/figures/age-same-weight.svg"
<figcaption><strong>Same weight.</strong> Correlation -0.02.</figcaption>
</figure>
</div>

This is a conditional independence test, or CI test: are two variables independent, given some others? Recursive Causal
Discovery (RCD) asks many of these questions. If it finds a set of variables that makes two others independent, there is
no edge between them.

## Skeleton, CPDAG and PAG

These are the three kinds of graphs that you can get:

<div class="figures three-graphs">
<figure>
--8<-- "docs/figures/skeleton.svg"
<figcaption><strong>Skeleton.</strong> Which variables are directly connected, without directions.<br>
<code>rsl_d.<wbr>learn_and_get_skeleton</code></figcaption>
</figure>
<figure>
--8<-- "docs/figures/cpdag.svg"
<figcaption><strong>CPDAG,</strong> completed partially directed acyclic graph. The same edges, with an arrow wherever the data show the direction.<br>
<code>rsl_d.<wbr>learn_and_get_cpdag</code></figcaption>
</figure>
<figure>
--8<-- "docs/figures/pag.svg"
<figcaption><strong>PAG,</strong> partial ancestral graph. For data in which a common cause may be missing. Here, nobody has measured the weight.<br>
<code>l_marvel.<wbr>learn_and_get_pag</code></figcaption>
</figure>
</div>

Start with the CPDAG. Use the PAG if you think that something important is missing in your table. It is more careful,
but slower to learn, and it says less.

Partially directed means that some edges have no arrow. Acyclic means that no variable is a cause of itself, not even
through others.

## Why some edges have no direction

Both of these graphs fit the data equally well, so no amount of data can tell which one is right:

<div class="figures two-graphs">
<figure>
--8<-- "docs/figures/age-first.svg"
</figure>
<figure>
--8<-- "docs/figures/exercise-first.svg"
</figure>
</div>

But you can: exercise does not change your age. [Tell RCD what you know](knowledge-and-stability.md), and the edge gets
its direction.

Other directions are in the data. Exercise and calories have almost nothing to do with each other. But among people with
the same weight they do, because those who eat more also have to exercise more:

<div class="figures two-panels">
<figure>
--8<-- "docs/figures/exercise-all.svg"
<figcaption><strong>Everybody.</strong> Correlation 0.07.</figcaption>
</figure>
<figure>
--8<-- "docs/figures/exercise-same-weight.svg"
<figcaption><strong>Same weight.</strong> Correlation 0.59.</figcaption>
</figure>
</div>

This happens if both are causes of weight, and not if weight is a cause of one of them. So both arrows point to weight.

## How to read a PAG

Each end of an edge has a mark. A circle means that the data cannot tell.

<dl class="marks">
<dt>
--8<-- "docs/figures/mark-cause.svg"
</dt><dd><code>a</code> is a cause of <code>b</code>, directly or through other variables.</dd>
<dt>
--8<-- "docs/figures/mark-latent.svg"
</dt><dd>Neither is a cause of the other. Something that you have not measured influences both.</dd>
<dt>
--8<-- "docs/figures/mark-not-a-cause.svg"
</dt><dd><code>b</code> is not a cause of <code>a</code>. It is one of the two above.</dd>
<dt>
--8<-- "docs/figures/mark-unknown.svg"
</dt><dd>It can be any of the above, in either direction.</dd>
</dl>

## Before you trust a graph

- **Take it as a hypothesis, not as a proof.** The tests make mistakes, above all with few samples or weak effects.
- **The rows have to be independent samples.** Time series and repeated measurements do not work.
- **A missing common cause can lead to wrong edges,** unless you learn a PAG.

Next: the [quickstart](quickstart.md).

## Read more

- **Overview of causal discovery:** [Glymour, Zhang and Spirtes (2019)](https://doi.org/10.3389/fgene.2019.00524),
  an introduction with examples.
- **What causes and effects are, and how to estimate them:** [Pearl (2009)](https://doi.org/10.1214/09-SS057).
- **Why several graphs fit the same data:** [Verma and Pearl (1990)](https://arxiv.org/abs/1304.1108).
- **CPDAG:** [Andersson, Madigan and Perlman (1997)](https://doi.org/10.1214/aos/1031833662), who call it the essential
  graph.
- **PAG:** [Zhang (2008)](https://www.jmlr.org/papers/v9/zhang08a.html).
- **The method of this package:** [Mokhtarian, Elahi, Akbari and Kiyavash
  (2025)](https://www.jmlr.org/papers/v26/24-0384.html). The [cookbook](cookbook.md) links to the paper of each algorithm.

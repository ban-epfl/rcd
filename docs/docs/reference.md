# Code reference

Every algorithm is a module with the public functions `learn_and_get_skeleton` and `learn_and_get_cpdag`, or
`learn_and_get_pag` for L-MARVEL:

- [RSL-D](code-reference/rsl-d.md), Recursive Structure Learning for graphs without diamonds
- [RSL-W](code-reference/rsl-w.md), Recursive Structure Learning for graphs with a bounded clique number
- [MARVEL](code-reference/marvel.md), Markov boundary-based recursive variable elimination, for any graph without latent variables
- [L-MARVEL](code-reference/l-marvel.md), the same for graphs with latent variables
- [ROL-HC](code-reference/rol-hc.md), removable-order learning with hill climbing

The functions they work with:

- [Background knowledge](code-reference/background-knowledge.md), the order in time, and edges that must or cannot exist
- [Edge directions](code-reference/orientation.md), from a skeleton to a completed partially directed acyclic graph
  (CPDAG)
- [Search over orders](code-reference/order-search.md), to improve the CPDAG of linear data
- [Edge directions with latent variables](code-reference/pag.md), from a skeleton to a partial ancestral
  graph (PAG)
- [Stability of the edges](code-reference/stability.md), how often each edge is found in random parts of the data
- [CI tests](code-reference/ci-tests.md), conditional independence tests for numeric and categorical data, and the
  automatic choice between them
- [Prepared CI tests](code-reference/prepared-ci-tests.md), which make the algorithms fast, and can do that for your own tests
- [Missing values](code-reference/missing-values.md), how the tests for Gaussian data handle them
- [Data generation](code-reference/data-generation.md), random graphs and synthetic data
- [Utilities](code-reference/utilities.md), Markov boundaries and evaluation

RSL-D, RSL-W, MARVEL and L-MARVEL share the same recursion, the [recursive learner](code-reference/recursive-learner.md).
A new recursive algorithm only has to define when a variable is removable, and optionally a faster way to find its
neighbors. That method also has to fill in `sep_sets`: a separating set for each variable in the Markov boundary that is
not a neighbor. The edge directions depend on it.

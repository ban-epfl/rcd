# Code reference

Every algorithm is a module with one public function, `learn_and_get_skeleton`:

- [RSL-D](code-reference/rsl-d.md), for graphs without diamonds
- [RSL-W](code-reference/rsl-w.md), for graphs with a bounded clique number
- [MARVEL](code-reference/marvel.md), for any graph without latent variables
- [L-MARVEL](code-reference/l-marvel.md), for graphs with latent variables
- [ROL-HC](code-reference/rol-hc.md), hill climbing over removal orders

The functions they work with:

- [CI tests](code-reference/ci-tests.md), for numeric and categorical data, and the automatic choice between them
- [Prepared CI tests](code-reference/prepared-ci-tests.md), which make the algorithms fast, and can do that for your own tests
- [Data generation](code-reference/data-generation.md), random graphs and synthetic data
- [Utilities](code-reference/utilities.md), Markov boundaries and evaluation

RSL-D, RSL-W, MARVEL and L-MARVEL share the same recursion, the [recursive learner](code-reference/recursive-learner.md).
A new recursive algorithm only has to define when a variable is removable and how to find its neighbors.

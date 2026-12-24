# Changelog

## [Unreleased]
### Changed
- The documentation is at https://rcdpackage.com/ again. The old address leads there.

## [0.4.0] - 2026-12-24
### Added
- `learn_and_get_cpdag` for `rsl_d`, `rsl_w`, `marvel` and `rol_hc`: returns the CPDAG, that is, the skeleton with the
  edge directions that CI tests can determine. Compared with `learn_and_get_skeleton`, it needs some additional CI
  tests, all given at most one variable. A score then improves the directions, unless you use your own CI test. Pass
  `use_score=False` to only use the CI tests.
- `l_marvel.learn_and_get_pag`: returns the PAG, that is, the skeleton with all arrowheads and tails that CI
  tests can determine when there may be latent variables. It does the same CI tests as `learn_and_get_skeleton`.
- `search_orders`: improves the CPDAG of linear data with a search that also adds and removes edges.
- `link_stability`: learns the graph many times from random parts of the data, and returns how often it finds each edge
  and each direction.
- All algorithms accept `background_knowledge`: the order of the variables in time, and edges that must or cannot exist,
  as a `BackgroundKnowledge`. It determines the directions of more edges. If the place in time of every variable is
  known, all algorithms except `rol_hc` also find fewer false edges. `l_marvel` only takes the order in time.
- `additive_regression`, a CI test for numbers with any distribution, categories, and any mix of them. It can follow
  curves.
- All algorithms accept the name of a test as `ci_test`, for example `"fisher_z"`, or `"auto"`. This chooses between
  `fisher_z`, `chi_square` and `additive_regression`, and prints the choice and the reason. `choose_ci_test` makes the
  same choice without learning a graph.
- All algorithms work with missing values (`NaN`) if the CI test is `fisher_z` or `pearsonr`. They estimate the
  correlation matrix from all values that are there. Before, this raised an error.
- All algorithms work with fewer samples than variables. They then find the Markov boundaries of Gaussian data with the
  new function `compute_mb_gaussian_local`. Before, this raised a `ValueError`.
- `compute_mb_discrete` finds the Markov boundaries of discrete data, also with many variables.
- The time-critical parts are compiled now. They are written in Rust, and `pip install rcd` needs no compiler on Linux,
  macOS and Windows. The skeletons are the same as before, except where a change below says otherwise, or when
  variables are almost linearly dependent and rounding errors decide a test.
- Large correlation matrices and their inverses are computed on an NVIDIA GPU, if there is one and PyTorch is installed.
- `rcd.prepared_ci_test.PreparedCiTest` answers the questions of the algorithms. Your own CI tests work as before. The
  documentation explains how to make them fast, too.
- To compare a learned graph with a known causal graph: `dag_to_cpdag` in `rcd.utilities.orientation` returns the true
  CPDAG, and `dag_to_mag` and `mag_to_pag` in `rcd.utilities.pag` return the true PAG. `is_m_separated` is d-separation
  for graphs with latent variables.
- `BackgroundKnowledge`, `choose_ci_test`, `link_stability` and `search_orders` can be imported directly from `rcd`.
- The documentation has four guides: CI tests and data, reading and improving the graph, background knowledge and
  stability, and advanced use. One of them shows how to use the learned CPDAG in pgmpy and DoWhy.

### Changed
- If the data are a DataFrame with column names, these names are the nodes of the learned graph. Before, the nodes were
  the column indices, as they still are for arrays and for DataFrames without names. The old way to get names,
  `nx.relabel_nodes(skeleton, dict(enumerate(data.columns)))`, does no harm if the names are texts, but it does if they
  are integers. CI tests and `find_markov_boundary_matrix_fun` still get an array and column indices. Two columns with
  the same name raise a `ValueError`.
- The algorithms find the Markov boundaries in a more accurate way, which changes the results. Your own CI tests are
  used as before.
    - For Gaussian data with at least two samples per variable, they start from the result of `compute_mb_gaussian` as
      before, and then search for variables that it missed. With fewer, they only search. This needs at least 5 samples.
      Pass `compute_mb_gaussian` as `find_markov_boundary_matrix_fun` to get the version of the paper.
    - With the tests for discrete data, they use `compute_mb_discrete` by default instead of `compute_mb_gaussian`, which
      is meant for Gaussian data. This can be less accurate if the data are Gaussian variables that were divided into a
      few categories. Pass `compute_mb_gaussian` for these.
    - With at least two samples per variable, and always for discrete data and `additive_regression`, they repeat the
      search after each removal, instead of testing with `ci_test` which variables are still in the Markov boundaries.
- `get_perfect_ci_test` also finds the Markov boundaries in the true graph. Before, they came from the data, unless you
  passed a `find_markov_boundary_matrix_fun`.
- The default significance level is 0.01 for all CI tests. Before, it was 0.05 for `pearsonr` and the tests for discrete
  data, such as `chi_square` and `g_sq`.
- Data that do not suit the CI test raise a `ValueError` that says what is wrong.
    - The tests for discrete data and `compute_mb_discrete` do not accept missing values. Before, they silently treated
      them as one more category, which can add false edges.
    - `fisher_z` and `pearsonr` do not accept infinite values, or something other than numbers. Before, the message did
      not say what was wrong. A pandas `Categorical` that contains numbers worked before, and now has to be converted to
      a numeric type.
- Columns with the same value in all rows are nodes without edges in the learned graph, and a warning lists them. Before,
  only the tests for discrete data could be used with such columns, and there was no warning.
- `rsl_d`, `rsl_w`, `marvel` and `l_marvel` raise a `ValueError` if the Markov boundary matrix is not symmetric.
- `power_divergence` can also be used with a `lambda_` between -1 and 0 when a table has an empty cell.
- In `RecursiveLearner`, `markov_boundaries` replaces `markov_boundary_matrix` and contains sets, and `find_neighbors`
  is the neighbor search that MARVEL and L-MARVEL had in common.

### Removed
- `update_markov_boundary_matrix` from `rcd.utilities.utils`.
- `find_neighbors_diamond_free` from `rcd.rsl.rsl_d`. `PreparedCiTest.find_co_parents` replaces it.

## [0.3.0] - 2026-12-23
### Fixed
- `rol_hc`: the learned skeleton did not depend on the removal order that the hill climbing had found, and the costs of
  the orders were computed incorrectly. ROL-HC now follows Algorithms 3 and 10 of the paper. This changes its results.
- `get_perfect_ci_test` and `is_d_separated` gave wrong answers for some conditioning sets.
- `pearsonr` ignored the means of the variables, so it was only valid for centered data, did not count the conditioning
  set in the degrees of freedom, and could ignore conditioning variables with a much smaller scale than others.
- The tests for discrete data applied Yates' correction to every 2x2 table, which made them miss dependencies. Without
  it they are more accurate on average, but they find more false dependencies when many tables have few samples.
- `freeman_tuckey` always found a dependence when a table had an empty cell.
- `gen_gaussian_data` gave all outgoing edges of a variable the same weight. Each edge now has its own weight, as in
  Section 9.1.2 of the paper. The data for a given seed are different from before.
- `f1_score_edges` missed edges that were stored in the opposite direction.
- `compute_mb_gaussian` silently found no dependencies when there were too few samples. It now raises a `ValueError`.
- `l_marvel` could keep variables in a Markov boundary that no longer belonged there when there are latent variables,
  and could try to remove the same variable twice.
- `marvel` returned a false edge for a few graphs (34 of 1.1 million random graphs with a perfect CI test), because it
  used separating sets with variables that had left the Markov boundary. It also overlooked some v-structures.
- Because of these fixes, `marvel` and `l_marvel` can return slightly different skeletons than before. Their accuracy on
  simulated data is the same or slightly better.
- `rsl_w` did more CI tests than needed. Its results can differ slightly from 0.2.1.
- When no variable was removable, which happens on real data, all removability checks were repeated.

### Changed
- Python 3.11 or newer, networkx 3.4, NumPy 2.0, pandas 2.2 and SciPy 1.13 are now required, without upper limits.
- `tqdm` is no longer a dependency.
- The CI tests have the same argument names everywhere (`x_idx`, `y_idx`, `cond_set`, `data`), and variables are always
  given by their column index, not by their name. `return_statistic=True` replaces `boolean=False`.
- `gen_er_dag_adj_mat` returns a different graph than before for a given seed.
- RSL-D, RSL-W, MARVEL and L-MARVEL share the class `rcd.recursive_learner.RecursiveLearner`. It replaces `_RSLBase`.
- `update_markov_boundary_matrix` takes the affected variables instead of the neighbors and `is_diamond_free`, and
  `skip_check` is required.
- The README and the documentation were rewritten, and the tests now run all their code and all examples.

### Removed
- `sort_vars_by_mkb_size` and `REMOVABLE_NOT_FOUND` from `rcd.utilities.utils`, and `rcd.utilities.Independencies`.

## [0.2.1.post1] - 2026-11-19
- Docs link moved to https://sepehrelahi.com/rcd/ (no code changes from 0.2.1).

## [0.2.1] - 2025-01-08
- Dependency updates.
- Bug fixes.

## [0.2.0] - 2024-11-12
- Refactored all algorithms to not require instantiation of a class.
- Fixed multiple bugs in all algorithms.

## [0.1.3] - 2024-07-10
### Fixed
- Changed to stable sort in RSL.


## [0.1.2] - 2024-04-10
### Fixed
- Fixed bug in MARVEL (thanks to @Matyasch).

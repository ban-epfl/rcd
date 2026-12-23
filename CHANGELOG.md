# Changelog

## [Unreleased]
### Fixed
- `rol_hc`: the learned skeleton did not depend on the removal order that the hill climbing had found, and the costs of
  the orders were computed incorrectly. ROL-HC now follows Algorithms 3 and 10 of the paper. This changes its results.
- `get_perfect_ci_test` and `is_d_separated` gave wrong answers for some conditioning sets.
- `pearsonr` ignored the means of the variables, so it was only valid for centered data, and did not count the
  conditioning set in the degrees of freedom.
- The tests for discrete data applied Yates' correction to every 2x2 table, which made them miss dependencies.
- `gen_gaussian_data` gave all incoming edges of a variable the same weight. Each edge now has its own weight, as in
  Section 9.1.2 of the paper. The data for a given seed are different from before.
- `f1_score_edges` missed edges that were stored in the opposite direction.
- `compute_mb_gaussian` silently found no dependencies when there were too few samples. It now raises a `ValueError`.
- `l_marvel` could keep variables in a Markov boundary that no longer belonged there when there are latent variables,
  and could try to remove the same variable twice.
- `marvel` returned a false edge for a few graphs (34 of 1.1 million random graphs with a perfect CI test), because it
  used separating sets with variables that had left the Markov boundary. It also overlooked some v-structures.
- `rsl_w` did more CI tests than needed.

### Changed
- Python 3.11 or newer, networkx 3.4, NumPy 2.0, pandas 2.2 and SciPy 1.13 are now required, without upper limits.
- `tqdm` is no longer a dependency.
- The CI tests and data generators have type hints and consistent argument names (`x_idx`, `y_idx`, `cond_set`, `data`).
  `return_statistic=True` replaces `boolean=False`.
- RSL-D, RSL-W, MARVEL and L-MARVEL share the class `rcd.recursive_learner.RecursiveLearner`. It replaces `_RSLBase`.
- `update_markov_boundary_matrix` takes the affected variables as an argument.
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

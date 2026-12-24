# Prepared CI tests

Any function can be used as a CI test, but then it is called once for every question of the algorithm. If a test does
the same work in every call, it is faster to do this work once. Give the test an attribute `prepare` for this: a
function that gets the data, and the options that were set with `functools.partial`, and returns an object of a
subclass of `PreparedCiTest`.

For example, Spearman's partial correlation is the partial correlation of the ranks, so the fast version of `fisher_z`
can do the rest:

```python
from scipy.stats import rankdata

from rcd.utilities.ci_tests import fisher_z


def spearman(x, y, cond_set, data, significance_level=0.01):
    return fisher_z(x, y, cond_set, rankdata(data, axis=0), significance_level)


def prepare_spearman(data, **options):
    return fisher_z.prepare(rankdata(data, axis=0), **options)


spearman.prepare = prepare_spearman
```

If there is no such shortcut for your test, write a subclass of `PreparedCiTest`. It only has to override what it can do
better:

- `is_independent` for a single question, and `find_co_parents`, `find_sep_set` and `any_independent` for many questions
  at once.
- `find_markov_boundaries` for the Markov boundaries of all variables. Otherwise they come from the correlation matrix,
  which is only right for Gaussian data.
- `find_markov_boundary`, with `searches_again = True`, to search for them again after a variable was removed. Otherwise
  they are updated with the CI test.
- `improve_directions` for a score that corrects edge directions. It can call the function with the same name in
  `rcd.utilities.directions`, which needs to know what a parent adds to the log-likelihood. For several parents, the sum
  must not depend on their order, or else the search may never end.

::: rcd.prepared_ci_test
    options:
      show_root_heading: false
      show_root_toc_entry: false

::: rcd.gaussian
    options:
      show_root_heading: false
      show_root_toc_entry: false

::: rcd.additive_regression
    options:
      show_root_heading: false
      show_root_toc_entry: false

::: rcd.discrete
    options:
      show_root_heading: false
      show_root_toc_entry: false

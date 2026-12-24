# Choose a test and prepare the data

Recursive Causal Discovery (RCD) asks many times: are X and Y independent given Z? A conditional independence test (CI
test) answers this, so it has to suit your data. Look at how your variables depend on each other:

<div class="figures four-panels">
<figure>
--8<-- "docs/figures/data-linear.svg"
<figcaption><strong>Straight lines</strong><br><code>"fisher_z"</code></figcaption>
</figure>
<figure>
--8<-- "docs/figures/data-curved.svg"
<figcaption><strong>Curves</strong><br><code>"additive_regression"</code></figcaption>
</figure>
<figure>
--8<-- "docs/figures/data-categories.svg"
<figcaption><strong>Categories</strong><br><code>"chi_square"</code></figcaption>
</figure>
<figure>
--8<-- "docs/figures/data-mixed.svg"
<figcaption><strong>Numbers and categories</strong><br><code>"additive_regression"</code></figcaption>
</figure>
</div>

If you are not sure, use `"auto"`. It prints which test it chose and why. The code uses `data` from the
[quickstart](quickstart.md#2-load-your-data):

```python
cpdag = rsl_d.learn_and_get_cpdag("auto", data)
# Chosen CI test: fisher_z with significance level 0.01, because all
# variables are numbers, and straight lines describe their relations.
```

??? info "How it chooses"

    1. If all variables have few different values, use `chi_square`. Numbers can have at most 6, and there have to be at
       least `5 * m**2` rows if a variable has `m` different values on average. For 10 categories, that is 500 rows.
    2. If some variables are categorical, use `additive_regression`.
    3. Otherwise learn a graph with `fisher_z`, and check for each variable if straight lines describe how it depends on
       the variables that are not its effects. If they do not for more than 10% of the variables, use `additive_regression`.
    4. Otherwise use `fisher_z`.

    A variable is categorical if it does not consist of numbers, or if it has only two values.

    - **Why it needs a graph:** if the noise is not Gaussian, a cause depends on its effect in a curve, even if the effect
      is linear. Such curves do not count.
    - **If the reason ends with "except for 2 of 30 variables, such as 'weight'",** `fisher_z` is the better choice for most
      of the graph, but it can miss edges of these 2 variables or find wrong ones.
    - **With more than 500 variables,** it only checks 500 of them, chosen at random. This takes a few seconds for 1,000
      variables, and about 25 for 10,000. If many variables seem to have curves, it looks for a better graph and checks
      again, which can take a minute for 1,000 variables.
    - **The choice is always the same for the same data.** If you change the order of the columns, it can be different in
      close cases.

## Prepare the data

- **The rows have to be independent samples.** For time series or repeated measurements, no test in this package is
  valid.
- **Numbers count as amounts.** If yours are codes for categories, such as 1 for Geneva and 2 for Zurich, store them as
  text.
- **Leave out columns such as names or IDs,** which are different in every row. Columns with the same value in all rows
  can stay. They are nodes without edges in the graph, and a warning lists them.
- **Merge very rare categories.** No test is reliable for two values that you would expect in the same row only about
  once or less. A few coincidences then look like a strong dependence.

## Set the significance level

A lower significance level gives fewer edges. To set it, pass the function instead of its name:

```python
from functools import partial

from rcd.utilities.ci_tests import fisher_z

ci_test = partial(fisher_z, significance_level=0.001)
cpdag = rsl_d.learn_and_get_cpdag(ci_test, data)
```

The default is 0.01 for `"auto"`, `fisher_z` and `additive_regression`, and 0.05 for `pearsonr`, `chi_square` and
`g_sq`. To let RCD choose the test, but with another level, use `choose_ci_test`. Its result is a CI test, too:

```python
from rcd import choose_ci_test

ci_test = choose_ci_test(data, significance_level=0.001)
cpdag = rsl_d.learn_and_get_cpdag(ci_test, data)
```

## What each test can and cannot do

No CI test works for all data ([Shah and Peters, 2020](https://doi.org/10.1214/19-AOS1857)), so `"auto"` can be wrong,
too. Look at your variables first.

??? info "The limits of each test"

    - **`fisher_z`** is for numbers with linear relations. It also works for skewed numbers, rating scales, and causes that
      are 0 or 1. If a variable is 0 or 1, `"auto"` always chooses another test, which is slightly less accurate for linear
      relations. So if you know that yours are linear, choose `fisher_z` yourself. It can miss relations like a U-shape, or
      relations that a few extreme values hide. If the effects of Z are curved, it finds dependencies that do not exist.
      `pearsonr` is almost the same test.
    - **`chi_square`** is for categories. It compares X and Y within every combination of values of Z, so it needs several
      rows for each. `g_sq` is almost the same test.
    - **`additive_regression`** is for everything else: curved relations, extreme values, counts, categories with fewer
      rows, and numbers and categories together. It assumes that the effects of the variables in Z add up.
        - If they do not, it finds dependencies that do not exist. For example, Z contains the price and the number of
          items, and X and Y both depend on their product. Or the effect of age on X and Y differs between men and women. The
          same can happen if an effect jumps at one value, if Z changes the spread of both X and Y, or if many values of X or
          Y are cut off at a lowest or highest value.
        - It looks for changes of the average. It can miss a variable that only changes the spread of another, or that only
          has an effect in combination with others.
        - It is slower. With 1,000 rows and few edges, `rsl_d` takes about 1 second for 100 variables and a minute for 1,000.
          Graphs with many edges take a few times as long. For 1,000 variables, it needs 1 GB of memory. With 10,000 rows, it
          takes 5 minutes and 7 GB.

## Missing values

`fisher_z` and `pearsonr` also work if some values are missing (`NaN`), and so does
[`search_orders`](graphs.md#search-for-a-better-graph). You do not have to remove rows or to fill in values, which would
give worse results. Other tests, and `"auto"`, raise an error.

```python
# remove 10% of the values
data_with_gaps = data.mask(rng.random(data.shape) < 0.1)

skeleton = rsl_d.learn_and_get_skeleton("fisher_z", data_with_gaps)
print(skeleton.edges)
# [('age', 'exercise'), ('exercise', 'weight'), ('calories', 'weight'), ('weight', 'blood_pressure')]
```

RCD estimates the correlations from all values that are there. This assumes that the data are Gaussian, and that
whether a value is missing may depend on the values that are there, but not on the missing value itself. For example, the
result can be wrong if people with a high income often do not answer the question about their income.

??? info "What to look out for"

    - **Leave out a column if it has fewer than about five times as many values as there are variables.** The tests count
      only as many rows as there are for the two variables with the fewest common rows, so one such column hides edges
      between all variables. But if you leave out a common cause of other variables, it becomes a
      [latent variable](graphs.md#graphs-with-latent-variables). If only one column has missing values, you can also fill in
      its mean.
    - **There are more false edges** if more than about 20% of the values are missing in all variables.
    - **Edges between two columns that both have many missing values are less certain,** because few rows contain both.
    - **You need more rows than variables.** With only three times as many, the result is clearly worse than without missing
      values.
    - **It takes longer:** seconds for hundreds of variables.

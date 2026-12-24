//! The compiled part of rcd: the tests, and the searches that need very many of them. The recursion is in Python.

use pyo3::prelude::*;

mod additive_regression;
mod discrete;
mod discrete_boundaries;
mod f_test;
mod gaussian;
mod linear_algebra;
mod local_search;
mod order_search;
mod products;
mod removal_order;
mod sep_set;
mod threads;

#[pymodule]
mod _core {
    #[pymodule_export]
    use crate::additive_regression::AdditiveRegression;
    #[pymodule_export]
    use crate::discrete::PowerDivergenceTest;
    #[pymodule_export]
    use crate::discrete_boundaries::DiscreteBoundarySearch;
    #[pymodule_export]
    use crate::gaussian::{any_independent, find_co_parents, is_independent};
    #[pymodule_export]
    use crate::linear_algebra::{
        add_products, inverse_cholesky_factor, num_kernels, scale_to_correlations, strong_partial_correlations,
    };
    #[pymodule_export]
    use crate::local_search::{local_markov_boundary, search_markov_boundaries};
    #[pymodule_export]
    use crate::order_search::search_orders;
    #[pymodule_export]
    use crate::removal_order::{improve_removal_order, markov_boundaries_along};
    #[pymodule_export]
    use crate::sep_set::find_sep_set;
}

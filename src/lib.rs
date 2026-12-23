//! The compiled part of rcd: the tests, and the searches that need very many of them. The recursion is in Python.

use pyo3::prelude::*;

mod discrete;
mod discrete_boundaries;
mod gaussian;
mod local_search;
mod removal_order;
mod sep_set;
mod threads;

#[pymodule]
mod _core {
    #[pymodule_export]
    use crate::discrete::PowerDivergenceTest;
    #[pymodule_export]
    use crate::discrete_boundaries::discrete_markov_boundaries;
    #[pymodule_export]
    use crate::gaussian::{any_independent, find_co_parents, is_independent, strong_pairs};
    #[pymodule_export]
    use crate::local_search::local_markov_boundaries;
    #[pymodule_export]
    use crate::removal_order::{improve_removal_order, markov_boundaries_along};
    #[pymodule_export]
    use crate::sep_set::find_sep_set;
}

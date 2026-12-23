//! The compiled part of rcd. It only does arithmetic: the algorithms themselves are in Python.

use pyo3::prelude::*;

mod gaussian;
mod removal_order;

#[pymodule]
mod _core {
    #[pymodule_export]
    use crate::gaussian::{any_independent, find_co_parents, find_sep_set, is_independent, strong_pairs};
    #[pymodule_export]
    use crate::removal_order::{improve_removal_order, markov_boundaries_along};
}

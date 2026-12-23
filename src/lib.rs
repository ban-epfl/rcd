//! The compiled part of rcd. It only does arithmetic: the algorithms themselves are in Python.

use pyo3::prelude::*;

mod gaussian;

#[pymodule]
mod _core {
    #[pymodule_export]
    use crate::gaussian::{any_independent, find_sep_set, independent_of, is_independent, strong_pairs};
}

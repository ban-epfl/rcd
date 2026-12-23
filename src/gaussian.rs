//! Tests of zero partial correlation, read from the correlation matrix of all variables.
//!
//! `critical[k]` is the largest absolute partial correlation given `k` variables that still counts as independent.
//!
//! A kernel returns `None` when the variables are almost linearly dependent. Small rounding errors then matter, so the
//! caller repeats the question with the ordinary CI test.

use std::collections::{HashMap, HashSet};

use numpy::ndarray::ArrayView2;
use numpy::{PyArray2, PyArrayMethods, PyReadonlyArray1, PyReadonlyArray2};
use pyo3::prelude::*;

use crate::threads;

/// Smallest part of a variable's variance that the other variables may leave unexplained.
pub const MIN_VARIANCE: f64 = 1e-8;
/// Enough rows of a large matrix to be worth starting a thread.
const ROWS_PER_TASK: usize = 256;

/// A symmetric matrix of partial covariances, stored as a full square.
pub struct Block {
    size: usize,
    values: Vec<f64>,
}

impl Block {
    pub fn new(corr: ArrayView2<f64>, variables: &[usize]) -> Self {
        let values = variables.iter().flat_map(|&i| variables.iter().map(move |&j| (i, j)));
        Block { size: variables.len(), values: values.map(|index| corr[index]).collect() }
    }

    pub fn size(&self) -> usize {
        self.size
    }

    pub fn get(&self, i: usize, j: usize) -> f64 {
        self.values[i * self.size + j]
    }

    /// Sweep operator. Sweeping all variables turns a covariance matrix into minus its inverse.
    /// Returns `None` if the variables that were swept before explain almost all variance of variable `k`.
    pub fn sweep(&mut self, k: usize) -> Option<()> {
        let size = self.size;
        let pivot_row: Vec<f64> = self.values[k * size..(k + 1) * size].to_vec();
        let pivot = pivot_row[k];
        if !(pivot > MIN_VARIANCE) {
            return None;
        }
        for (i, row) in self.values.chunks_exact_mut(size).enumerate() {
            let factor = pivot_row[i] / pivot;
            for (value, &p) in row.iter_mut().zip(&pivot_row) {
                *value -= factor * p;
            }
            row[k] = factor;
        }
        for (j, &p) in pivot_row.iter().enumerate() {
            self.values[k * size + j] = p / pivot;
        }
        self.values[k * size + k] = -1.0 / pivot;
        Some(())
    }

    /// The same for all variables. Afterwards, entry (i, j) belongs to the partial correlation given all others.
    pub fn invert(&mut self) -> Option<()> {
        (0..self.size).try_for_each(|k| self.sweep(k))?;
        self.is_accurate_inverse().then_some(())
    }

    /// Whether every variable has enough variance that the others do not explain, after all were swept.
    pub fn is_accurate_inverse(&self) -> bool {
        (0..self.size).all(|k| -self.get(k, k) < 1.0 / MIN_VARIANCE)
    }

    /// Finds the co-parents of variable 0 among the others, where `self` is an inverse without the variables in
    /// `chosen`. `left_out[y]` becomes the first set of variables without which y is independent of variable 0.
    pub fn co_parents(
        &self,
        critical: f64,
        num_left_out: usize,
        chosen: &mut Vec<usize>,
        left_out: &mut [Option<Vec<usize>>],
    ) {
        if num_left_out == 0 {
            for y in 1..self.size {
                if left_out[y].is_none() && !chosen.contains(&y) && self.is_weak(0, y, critical) {
                    left_out[y] = Some(chosen.clone());
                }
            }
            return;
        }
        for z in chosen.last().map_or(1, |last| last + 1)..self.size {
            chosen.push(z);
            if num_left_out == 1 {
                // only the entries of the smaller inverse that are needed
                let row = &self.values[z * self.size..(z + 1) * self.size];
                let without_z = |i: usize, j: usize| self.get(i, j) - row[i] * row[j] / row[z];
                for y in 1..self.size {
                    if left_out[y].is_none() && !chosen.contains(&y) {
                        let covariance = without_z(0, y);
                        if covariance * covariance < critical * critical.abs() * without_z(0, 0) * without_z(y, y) {
                            left_out[y] = Some(chosen.clone());
                        }
                    }
                }
            } else {
                self.without(z).co_parents(critical, num_left_out - 1, chosen, left_out);
            }
            chosen.pop();
        }
    }

    /// The inverse when variable `z` does not exist. Its own row and column become zero.
    pub fn without(&self, z: usize) -> Block {
        let row = &self.values[z * self.size..(z + 1) * self.size];
        let entry = |i: usize, j: usize| self.get(i, j) - row[i] * row[j] / row[z];
        let values = (0..self.size).flat_map(|i| (0..self.size).map(move |j| entry(i, j))).collect();
        Block { size: self.size, values }
    }

    fn is_weak(&self, i: usize, j: usize, critical: f64) -> bool {
        let covariance = self.get(i, j);
        covariance * covariance < critical * critical.abs() * self.get(i, i) * self.get(j, j)
    }
}

/// Is any pair of `variables` independent given the other `variables` and `given`?
#[pyfunction]
pub fn any_independent(
    corr: PyReadonlyArray2<f64>,
    critical: PyReadonlyArray1<f64>,
    variables: Vec<usize>,
    given: Vec<usize>,
) -> Option<bool> {
    let num_variables = variables.len();
    if num_variables < 2 {
        return Some(false);
    }
    let all = [variables, given].concat();
    let critical = critical.as_array()[all.len() - 2];
    let mut block = Block::new(corr.as_array(), &all);
    block.invert()?;
    Some((0..num_variables).any(|i| (0..i).any(|j| block.is_weak(i, j, critical))))
}

/// For each variable of `mb` that some set of `num_left_out` others makes independent of `x` when it is left out of the
/// conditioning set: the first set that separates the two.
#[pyfunction]
pub fn find_co_parents(
    corr: PyReadonlyArray2<f64>,
    critical: PyReadonlyArray1<f64>,
    x: usize,
    mb: Vec<usize>,
    num_left_out: usize,
) -> Option<HashMap<usize, HashSet<usize>>> {
    if num_left_out >= mb.len() {
        return Some(HashMap::new());
    }
    let mut inverse = Block::new(corr.as_array(), &[&[x], &mb[..]].concat());
    inverse.invert()?;
    let mut left_out = vec![None; mb.len() + 1];
    inverse.co_parents(critical.as_array()[mb.len() - 1 - num_left_out], num_left_out, &mut Vec::new(), &mut left_out);

    let sep_set = |y: usize, left_out: &[usize]| {
        (1..=mb.len()).filter(|v| *v != y && !left_out.contains(v)).map(|v| mb[v - 1]).collect()
    };
    let co_parents = left_out.iter().enumerate().filter_map(|(y, left_out)| Some((y, left_out.as_ref()?)));
    Some(co_parents.map(|(y, left_out)| (mb[y - 1], sep_set(y, left_out))).collect())
}

/// Are `x` and `y` independent given `cond_set`?
#[pyfunction]
pub fn is_independent(
    corr: PyReadonlyArray2<f64>,
    critical: PyReadonlyArray1<f64>,
    x: usize,
    y: usize,
    cond_set: Vec<usize>,
) -> Option<bool> {
    let critical = critical.as_array()[cond_set.len()];
    let mut block = Block::new(corr.as_array(), &[&cond_set[..], &[x, y]].concat());
    block.invert()?;
    Some(block.is_weak(cond_set.len(), cond_set.len() + 1, critical))
}

/// Which pairs have a partial correlation above `critical`? Only the lower triangle of `precision`, an inverse
/// covariance matrix, is used.
#[pyfunction]
pub fn strong_pairs<'py>(
    py: Python<'py>,
    precision: PyReadonlyArray2<f64>,
    critical: f64,
) -> PyResult<Bound<'py, PyArray2<bool>>> {
    let size = precision.as_array().nrows();
    let values = precision.as_slice()?;
    let scale: Vec<f64> = (0..size).map(|i| values[i * size + i].sqrt()).collect();
    let result = PyArray2::<bool>::zeros(py, [size, size], false);
    // SAFETY: the array was just created, so nobody else has a reference to it
    let out = unsafe { result.as_slice_mut()? };
    let fill_row = |i: usize, out: &mut [bool]| {
        for (j, out) in out.iter_mut().enumerate() {
            let value = if j < i { values[i * size + j] } else { values[j * size + i] };
            *out = i != j && value.abs() > critical * scale[i] * scale[j];
        }
    };
    py.detach(|| {
        threads::for_each(out.chunks_mut(ROWS_PER_TASK * size).enumerate(), |(task, out)| {
            for (i, out) in out.chunks_mut(size).enumerate() {
                fill_row(task * ROWS_PER_TASK + i, out);
            }
        })
    });
    Ok(result)
}

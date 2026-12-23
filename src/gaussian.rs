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
use rayon::prelude::*;

/// Smallest part of a variable's variance that the other variables may leave unexplained.
pub const MIN_VARIANCE: f64 = 1e-8;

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

    pub fn get(&self, i: usize, j: usize) -> f64 {
        self.values[i * self.size + j]
    }

    /// Sweep operator. Sweeping all variables turns a covariance matrix into minus its inverse.
    /// Returns `None` if the variables that were swept before explain almost all variance of variable `k`.
    fn sweep(&mut self, k: usize) -> Option<()> {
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
        (0..self.size).all(|k| -self.get(k, k) < 1.0 / MIN_VARIANCE).then_some(())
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

/// Partial covariances given the variables chosen so far. The first two rows belong to x and y.
#[derive(Clone)]
struct Reduced {
    size: usize,
    values: Vec<f64>,
}

impl Reduced {
    fn row(&self, i: usize) -> &[f64] {
        &self.values[i * self.size..(i + 1) * self.size]
    }

    /// Condition on variable `s` as well, for x, y and the variables after `s`.
    fn condition_on(&self, s: usize, out: &mut Reduced) {
        let pivot_row = self.row(s);
        let inverse = 1.0 / pivot_row[s];
        for i in [0, 1].into_iter().chain(s + 1..self.size) {
            let factor = pivot_row[i] * inverse;
            let from = &self.values[i * self.size..(i + 1) * self.size];
            let to = &mut out.values[i * self.size..(i + 1) * self.size];
            for ((to, from), p) in to.iter_mut().zip(from).zip(pivot_row) {
                *to = from - factor * p;
            }
        }
    }
}

struct Search<'a> {
    levels: Vec<Reduced>,
    chosen: Vec<usize>,
    /// Decides the subsets that are too close to linearly dependent.
    fallback: &'a mut dyn FnMut(&[usize]) -> PyResult<bool>,
}

impl Search<'_> {
    /// Go through all subsets with `left` more variables, which come after the last chosen one.
    fn search(&mut self, depth: usize, first: usize, left: usize, critical: f64, ill: bool) -> PyResult<bool> {
        let size = self.levels[0].size;
        if ill {
            // some chosen variable is almost a combination of the others
            if left == 0 {
                return (self.fallback)(&self.chosen);
            }
        } else if left == 0 {
            let (x, y) = (self.levels[depth].row(0), self.levels[depth].row(1));
            if !(x[0] > MIN_VARIANCE && y[1] > MIN_VARIANCE) {
                return (self.fallback)(&self.chosen);
            }
            return Ok(x[1] * x[1] < critical * critical.abs() * x[0] * y[1]);
        }
        for s in first..=size - left {
            self.chosen.push(s);
            let mut ill = ill;
            if !ill {
                let (before, after) = self.levels.split_at_mut(depth + 1);
                ill = !(before[depth].row(s)[s] > MIN_VARIANCE);
                if !ill {
                    before[depth].condition_on(s, &mut after[0]);
                }
            }
            if self.search(depth + 1, s + 1, left - 1, critical, ill)? {
                return Ok(true);
            }
            self.chosen.pop();
        }
        Ok(false)
    }
}

/// The first subset of `candidates`, smallest first, that separates `x` and `y` together with `given`.
#[pyfunction]
pub fn find_sep_set(
    corr: PyReadonlyArray2<f64>,
    critical: PyReadonlyArray1<f64>,
    x: usize,
    y: usize,
    candidates: Vec<usize>,
    given: Vec<usize>,
    fallback: Bound<'_, PyAny>,
) -> PyResult<Option<Vec<usize>>> {
    let mut fallback = |chosen: &[usize]| -> PyResult<bool> {
        let mut cond_set: Vec<usize> = chosen.iter().map(|&s| candidates[s - 2]).collect();
        cond_set.extend(&given);
        fallback.call1((x, y, cond_set))?.extract()
    };

    let variables = [&[x, y], &candidates[..], &given[..]].concat();
    let size = candidates.len() + 2;
    let mut block = Block::new(corr.as_array(), &variables);
    let ill = (size..variables.len()).any(|k| block.sweep(k).is_none());
    let start = Reduced {
        size,
        values: (0..size).flat_map(|i| (0..size).map(move |j| (i, j))).map(|(i, j)| block.get(i, j)).collect(),
    };

    let mut search = Search { levels: vec![start; size - 1], chosen: Vec::new(), fallback: &mut fallback };
    for num_chosen in 0..=candidates.len() {
        let critical = critical.as_array()[num_chosen + given.len()];
        if search.search(0, 2, num_chosen, critical, ill)? {
            return Ok(Some(search.chosen.iter().map(|&s| candidates[s - 2]).collect()));
        }
    }
    Ok(None)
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
    py.detach(|| {
        out.par_chunks_mut(size).enumerate().for_each(|(i, out)| {
            for (j, out) in out.iter_mut().enumerate() {
                let value = if j < i { values[i * size + j] } else { values[j * size + i] };
                *out = i != j && value.abs() > critical * scale[i] * scale[j];
            }
        })
    });
    Ok(result)
}

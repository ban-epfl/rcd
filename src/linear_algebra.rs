//! Correlation matrices and their inverses.
//!
//! The matrices are split into tiles, and each thread takes the next tile when it is done with one.

use std::iter::zip;
use std::ops::Range;

use multiversion::multiversion;
use numpy::{PyArray2, PyArrayMethods, PyReadonlyArray1, PyReadonlyArray2, PyReadwriteArray2};
use pyo3::prelude::*;

use crate::products::{Kernel, MAX_DEPTH, Packed, Part, blocks, kernels};
use crate::threads;

/// One core does this many multiplications in the time that it takes to start the threads.
const MULTIPLICATIONS_PER_START: usize = 10_000_000;

/// The kernels compute up to 8 rows and 24 columns at a time, so this is a multiple of both.
const TILE_LENGTH: usize = 144;

/// Values that several threads change at the same time.
struct Shared<T>(*mut T);

// SAFETY: only unsafe functions read or write values. Their callers make sure that no other thread uses these
unsafe impl<T: Send> Sync for Shared<T> {}

impl<T: Copy> Shared<T> {
    unsafe fn get(&self, index: usize) -> T {
        unsafe { *self.0.add(index) }
    }

    unsafe fn set(&self, index: usize, value: T) {
        unsafe { *self.0.add(index) = value }
    }
}

/// Tiles that are large enough for fast products, and small enough to keep all threads busy.
fn tiles(size: usize) -> Vec<Range<usize>> {
    (0..size).step_by(TILE_LENGTH).map(|start| start..size.min(start + TILE_LENGTH)).collect()
}

/// All pairs of tiles in the upper triangle.
fn upper_pairs(tiles: &[Range<usize>]) -> Vec<(&Range<usize>, &Range<usize>)> {
    tiles.iter().enumerate().flat_map(|(j, columns)| tiles[..=j].iter().map(move |rows| (rows, columns))).collect()
}

/// Calls `work` for each item, on several threads if that is faster.
fn for_each<T: Send>(num_multiplications: usize, items: Vec<T>, work: impl Fn(T) + Sync) {
    if num_multiplications < MULTIPLICATIONS_PER_START {
        items.into_iter().for_each(work)
    } else {
        threads::for_each(items.into_iter(), work)
    }
}

/// The results of `work` for all items.
fn map<T: Send, U: Send>(num_multiplications: usize, items: Vec<T>, work: impl Fn(T) -> U + Sync) -> Vec<U> {
    let mut results: Vec<Option<U>> = items.iter().map(|_| None).collect();
    let work = |(item, result): (T, &mut Option<U>)| *result = Some(work(item));
    for_each(num_multiplications, zip(items, &mut results).collect(), work);
    results.into_iter().flatten().collect()
}

/// Turns a covariance matrix into the inverse W of its Cholesky factor. W is lower triangular, and W^T W is the inverse
/// of the covariance matrix. Returns `None` if a variable depends linearly on the ones before.
#[multiversion(targets = "simd")]
fn invert_small_factor(values: &mut [f64], size: usize) -> Option<()> {
    for k in 0..size {
        let (row, below) = values[k * size..].split_at_mut(size);
        if !(row[k] > 0.0) {
            return None;
        }
        // row k of W, followed by row k of the transposed Cholesky factor
        let scale = 1.0 / row[k].sqrt();
        row.iter_mut().for_each(|value| *value *= scale);
        row[k] = scale;
        for (i, out) in zip(k + 1.., below.chunks_exact_mut(size)) {
            let factor = row[i];
            out[k] = 0.0;
            zip(&mut out[..=k], &row[..=k]).for_each(|(out, value)| *out -= factor * value);
            zip(&mut out[i..], &row[i..]).for_each(|(out, value)| *out -= factor * value);
        }
    }
    (0..size).for_each(|k| values[k * size + k + 1..(k + 1) * size].fill(0.0));
    Some(())
}

/// The same for a large matrix, with tiles instead of single values. Only the upper triangle of `covariance` is used, and
/// the result is only valid in the lower triangle of `out`, where all values must be zero at the start.
fn invert_factor(kernel: Kernel, covariance: Part, out: Part) -> Option<()> {
    let size = out.num_rows;
    let tiles = tiles(size);
    // SAFETY: each thread only changes its own tile
    for_each(size * size, upper_pairs(&tiles), |(i, j)| unsafe { out.part(i, j).copy(covariance.part(i, j)) });

    for (k, tile) in tiles.iter().enumerate() {
        let length = tile.len();
        let mut diagonal = vec![0.0; length * length];
        // SAFETY: no thread is running
        unsafe { Part::all(diagonal.as_mut_ptr(), length, length).copy(out.part(tile, tile)) };
        invert_small_factor(&mut diagonal, length)?;
        unsafe { out.part(tile, tile).copy(Part::all(diagonal.as_mut_ptr(), length, length)) };
        let mut transposed: Vec<f64> =
            (0..length).flat_map(|i| diagonal[i..].iter().step_by(length).copied()).collect();
        let transposed = Part::all(transposed.as_mut_ptr(), length, length);

        // the tiles of W to the left, and those of the transposed Cholesky factor to the right
        let row: Vec<[Packed; 2]> = map(length * length * size, tiles.iter().collect(), |columns| unsafe {
            // SAFETY: each thread only uses its own tile, and `transposed`, which does not change
            let out = out.part(tile, columns);
            if columns != tile {
                let mut product = vec![0.0; length * columns.len()];
                let product = Part::all(product.as_mut_ptr(), length, columns.len());
                kernel.add_product(product, 1.0, transposed, out);
                out.copy(product);
            }
            kernel.pack(out)
        });

        // subtract what the variables in `tile` explain
        let below = (k + 1..tiles.len()).flat_map(|i| (0..=k).chain(i..tiles.len()).map(move |j| (i, j)));
        for_each(length * size * size / 2, below.collect(), |(i, j)| unsafe {
            // SAFETY: each thread only changes its own tile
            kernel.add_packed(out.part(&tiles[i], &tiles[j]), -1.0, &row[i][0], &row[j][1], i == j);
        });
    }
    Some(())
}

/// How many kernels for products this processor has. Number 0 is the fastest, and the others are only for tests.
#[pyfunction]
pub fn num_kernels() -> usize {
    kernels().len()
}

/// Subtract `means` from the columns of `rows`, and add `rows^T * rows` to the upper triangle of `sums`.
#[pyfunction]
#[pyo3(signature = (sums, rows, means, kernel = 0))]
pub fn add_products(
    py: Python,
    mut sums: PyReadwriteArray2<f64>,
    rows: PyReadonlyArray2<f64>,
    means: PyReadonlyArray1<f64>,
    kernel: usize,
) -> PyResult<()> {
    let (num_rows, size) = rows.as_array().dim();
    let sums = Part::all(sums.as_slice_mut()?.as_mut_ptr(), size, size);
    let rows = rows.as_slice()?;
    let (means, kernel, tiles) = (means.as_slice()?, kernels()[kernel], tiles(size));
    py.detach(|| {
        let packed: Vec<Vec<[Packed; 2]>> = map(10 * num_rows * size, tiles.iter().collect(), |columns| {
            let means = &means[columns.clone()];
            let mut centered = vec![0.0; MAX_DEPTH * columns.len()];
            let pack = |block: Range<usize>| {
                for (i, out) in zip(block.clone(), centered.chunks_exact_mut(columns.len())) {
                    let row = &rows[i * size..][columns.clone()];
                    zip(out, zip(row, means)).for_each(|(out, (value, mean))| *out = value - mean);
                }
                // SAFETY: only this thread uses `centered`
                unsafe { kernel.pack(Part::all(centered.as_mut_ptr(), block.len(), columns.len())) }
            };
            blocks(num_rows).map(pack).collect()
        });
        let pairs = (0..tiles.len()).flat_map(|j| (0..=j).map(move |i| (i, j)));
        for_each(num_rows * size * size / 2, pairs.collect(), |(i, j)| {
            for ([left, _], [_, right]) in zip(&packed[i], &packed[j]) {
                // SAFETY: each thread only changes its own tile
                unsafe { kernel.add_packed(sums.part(&tiles[i], &tiles[j]), 1.0, left, right, i == j) };
            }
        })
    });
    Ok(())
}

/// Turn the upper triangle of a covariance matrix into the full correlation matrix.
#[pyfunction]
pub fn scale_to_correlations(py: Python, mut covariance: PyReadwriteArray2<f64>) -> PyResult<()> {
    let size = covariance.as_array().nrows();
    let matrix = Shared(covariance.as_slice_mut()?.as_mut_ptr());
    // SAFETY: no thread is running
    let deviations: Vec<f64> = (0..size).map(|i| unsafe { matrix.get(i * size + i) }.sqrt()).collect();
    py.detach(|| {
        for_each(size * size, upper_pairs(&tiles(size)), |(rows, columns)| {
            for i in rows.clone() {
                for j in columns.start.max(i)..columns.end {
                    // SAFETY: only this thread uses the entries (i, j) and (j, i)
                    unsafe {
                        let value = matrix.get(i * size + j) / (deviations[i] * deviations[j]);
                        matrix.set(i * size + j, value);
                        matrix.set(j * size + i, value);
                    }
                }
            }
        })
    });
    Ok(())
}

/// The inverse W of the Cholesky factor of a correlation matrix. W is lower triangular, and W^T W is the inverse of the
/// correlation matrix. Returns `None` if the variance inflation factor of a variable is not below `max_inflation`,
/// because the others explain almost all of its variance.
#[pyfunction]
pub fn inverse_cholesky_factor<'py>(
    py: Python<'py>,
    corr: PyReadonlyArray2<f64>,
    max_inflation: f64,
) -> PyResult<Option<Bound<'py, PyArray2<f64>>>> {
    let size = corr.as_array().nrows();
    let result = PyArray2::zeros(py, [size, size], false);
    let corr = Part::all(corr.as_slice()?.as_ptr().cast_mut(), size, size);
    // SAFETY: the array was just created, so nobody else has a reference to it
    let factor = unsafe { result.as_slice_mut()? };
    let is_accurate = py.detach(|| {
        invert_factor(kernels()[0], corr, Part::all(factor.as_mut_ptr(), size, size))?;
        (0..size).for_each(|k| factor[k * size + k + 1..(k + 1) * size].fill(0.0));
        inflation(factor, size).iter().all(|&value| value < max_inflation).then_some(())
    });
    Ok(is_accurate.map(|_| result))
}

/// The diagonal of W^T W.
fn inflation(factor: &[f64], size: usize) -> Vec<f64> {
    let mut sums = vec![0.0; size];
    for (i, row) in factor.chunks_exact(size).enumerate() {
        zip(&mut sums, &row[..=i]).for_each(|(sum, value)| *sum += value * value);
    }
    sums
}

/// Which pairs have an absolute partial correlation given all others above `critical`? `factor` is the result of
/// `inverse_cholesky_factor`.
#[pyfunction]
pub fn strong_partial_correlations<'py>(
    py: Python<'py>,
    factor: PyReadonlyArray2<f64>,
    critical: f64,
) -> PyResult<Bound<'py, PyArray2<bool>>> {
    let size = factor.as_array().nrows();
    let factor = factor.as_slice()?;
    let scale: Vec<f64> = inflation(factor, size).iter().map(|value| value.sqrt()).collect();
    let (kernel, factor) = (kernels()[0], Part::all(factor.as_ptr().cast_mut(), size, size));
    let result = PyArray2::<bool>::zeros(py, [size, size], false);
    // SAFETY: the array was just created, so nobody else has a reference to it
    let strong = Shared(unsafe { result.as_slice_mut()? }.as_mut_ptr());
    py.detach(|| {
        for_each(size * size * size / 6, upper_pairs(&tiles(size)), |(rows, columns)| {
            let mut precision = vec![0.0; rows.len() * columns.len()];
            // the entries of `factor` above this are zero
            let part = columns.start..size;
            // SAFETY: only this thread uses `precision`, and `factor` does not change
            unsafe {
                let out = Part::all(precision.as_mut_ptr(), rows.len(), columns.len());
                kernel.add_product(out, 1.0, factor.part(&part, rows), factor.part(&part, columns));
            }
            for (i, precision) in zip(rows.clone(), precision.chunks_exact(columns.len())) {
                for (j, value) in zip(columns.clone(), precision) {
                    if i != j && value.abs() > critical * scale[i] * scale[j] {
                        // SAFETY: only this thread uses the entries (i, j) and (j, i)
                        unsafe {
                            strong.set(i * size + j, true);
                            strong.set(j * size + i, true);
                        }
                    }
                }
            }
        })
    });
    Ok(result)
}

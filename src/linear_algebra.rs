//! Products and inverses of large matrices.
//!
//! The matrices are split into tiles, and each thread takes the next tile when it is done with one. BLAS libraries often
//! give every thread the same amount of work, and the others wait for the slowest without sleeping. If another program
//! uses one of the cores, that can take 100 times as long.

use std::iter::zip;
use std::ops::Range;
use std::ptr::copy_nonoverlapping;

use gemm::{Parallelism, gemm};
use multiversion::multiversion;
use numpy::{PyArray2, PyArrayMethods, PyReadonlyArray2, PyReadwriteArray2};
use pyo3::prelude::*;

use crate::threads;

/// One core does this many multiplications in the time that it takes to start the threads.
const MULTIPLICATIONS_PER_START: usize = 10_000_000;

/// A part of a matrix. Several threads can use different parts of the same matrix at the same time.
#[derive(Clone, Copy)]
struct Part {
    first: *mut f64,
    num_rows: usize,
    num_columns: usize,
    row_stride: isize,
    column_stride: isize,
}

// SAFETY: only unsafe functions read or write values. Their callers make sure that no other thread changes these.
unsafe impl Send for Part {}
unsafe impl Sync for Part {}

impl Part {
    /// All of a matrix that is stored row by row.
    fn all(values: *mut f64, num_rows: usize, num_columns: usize) -> Part {
        Part { first: values, num_rows, num_columns, row_stride: num_columns as isize, column_stride: 1 }
    }

    fn part(self, rows: &Range<usize>, columns: &Range<usize>) -> Part {
        assert!(rows.end <= self.num_rows && columns.end <= self.num_columns);
        let offset = rows.start as isize * self.row_stride + columns.start as isize * self.column_stride;
        // SAFETY: the new part is inside of this one
        Part { first: unsafe { self.first.offset(offset) }, num_rows: rows.len(), num_columns: columns.len(), ..self }
    }

    fn transposed(self) -> Part {
        let Part { first, num_rows, num_columns, row_stride, column_stride } = self;
        Part {
            first,
            num_rows: num_columns,
            num_columns: num_rows,
            row_stride: column_stride,
            column_stride: row_stride,
        }
    }

    /// Copies `from`, which has the same shape. Both must be stored row by row.
    unsafe fn copy(self, from: Part) {
        assert!((self.num_rows, self.num_columns) == (from.num_rows, from.num_columns));
        assert!(self.column_stride == 1 && from.column_stride == 1);
        for i in 0..self.num_rows as isize {
            let (from, to) =
                unsafe { (from.first.offset(i * from.row_stride), self.first.offset(i * self.row_stride)) };
            unsafe { copy_nonoverlapping(from, to, self.num_columns) };
        }
    }

    unsafe fn to_vec(self) -> Vec<f64> {
        let mut values = vec![0.0; self.num_rows * self.num_columns];
        unsafe { Part::all(values.as_mut_ptr(), self.num_rows, self.num_columns).copy(self) };
        values
    }

    /// `self = keep * self + scale * left * right`
    unsafe fn set_to_product(self, keep: f64, scale: f64, left: Part, right: Part) {
        assert!(left.num_rows == self.num_rows && right.num_columns == self.num_columns);
        assert!(left.num_columns == right.num_rows);
        #[rustfmt::skip]
        unsafe {
            gemm(
                self.num_rows, self.num_columns, left.num_columns,
                self.first, self.column_stride, self.row_stride, keep != 0.0,
                left.first, left.column_stride, left.row_stride,
                right.first, right.column_stride, right.row_stride,
                keep, scale, false, false, false, Parallelism::None,
            )
        };
    }
}

/// Values that several threads change at the same time.
struct Shared<T>(*mut T);

// SAFETY: as for `Part`
unsafe impl<T: Send> Sync for Shared<T> {}

impl<T: Copy> Shared<T> {
    unsafe fn get(&self, index: usize) -> T {
        unsafe { *self.0.add(index) }
    }

    unsafe fn set(&self, index: usize, value: T) {
        unsafe { *self.0.add(index) = value }
    }
}

/// Tiles that are large enough for fast products, and enough of them to keep all threads busy.
fn tiles(size: usize) -> Vec<Range<usize>> {
    let length = (size / 16).clamp(128, 384);
    (0..size).step_by(length).map(|start| start..size.min(start + length)).collect()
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
/// the result is only valid in the lower triangle of `out`.
fn invert_factor(covariance: Part, out: Part) -> Option<()> {
    let size = out.num_rows;
    let tiles = tiles(size);
    // SAFETY: each thread only changes its own tile
    for_each(size * size, upper_pairs(&tiles), |(i, j)| unsafe { out.part(i, j).copy(covariance.part(i, j)) });

    for (k, tile) in tiles.iter().enumerate() {
        let length = tile.len();
        // SAFETY: no thread is running
        let mut diagonal = unsafe { out.part(tile, tile).to_vec() };
        invert_small_factor(&mut diagonal, length)?;
        let diagonal = Part::all(diagonal.as_mut_ptr(), length, length);
        unsafe { out.part(tile, tile).copy(diagonal) };

        // the tiles of W to the left, and those of the transposed Cholesky factor to the right
        for_each(length * length * size, tiles.iter().filter(|&columns| columns != tile).collect(), |columns| unsafe {
            // SAFETY: each thread only uses its own tiles, and the diagonal, which does not change
            let mut old = out.part(tile, columns).to_vec();
            let old = Part::all(old.as_mut_ptr(), length, columns.len());
            out.part(tile, columns).set_to_product(0.0, 1.0, diagonal, old);
        });

        let below = (k + 1..tiles.len()).flat_map(|i| (0..=k).chain(i..tiles.len()).map(move |j| (i, j)));
        for_each(length * size * size / 2, below.collect(), |(i, j)| unsafe {
            // SAFETY: each thread only changes its own tiles, and only reads the rows of `tile`, which do not change
            let (rows, columns) = (&tiles[i], &tiles[j]);
            let (left, right) = (out.part(tile, rows).transposed(), out.part(tile, columns));
            out.part(rows, columns).set_to_product(if j == k { 0.0 } else { 1.0 }, -1.0, left, right);
        });
    }
    Some(())
}

/// Add `rows^T * rows` to the upper triangle of `sums`.
#[pyfunction]
pub fn add_products(py: Python, mut sums: PyReadwriteArray2<f64>, rows: PyReadonlyArray2<f64>) -> PyResult<()> {
    let (num_rows, size) = rows.as_array().dim();
    let sums = Part::all(sums.as_slice_mut()?.as_mut_ptr(), size, size);
    let rows = Part::all(rows.as_slice()?.as_ptr().cast_mut(), num_rows, size);
    let all = 0..num_rows;
    py.detach(|| {
        for_each(num_rows * size * size / 2, upper_pairs(&tiles(size)), |(i, j)| unsafe {
            // SAFETY: each thread only changes its own tile of `sums`, and `rows` does not change
            sums.part(i, j).set_to_product(1.0, 1.0, rows.part(&all, i).transposed(), rows.part(&all, j));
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
        invert_factor(corr, Part::all(factor.as_mut_ptr(), size, size))?;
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
    let factor = Part::all(factor.as_ptr().cast_mut(), size, size);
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
                let (left, right) = (factor.part(&part, rows).transposed(), factor.part(&part, columns));
                Part::all(precision.as_mut_ptr(), rows.len(), columns.len()).set_to_product(0.0, 1.0, left, right);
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

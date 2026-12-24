//! Products of large matrices.
//!
//! A kernel computes a few entries of a product at a time and keeps them in registers. It reads its input from copies in
//! which the values lie in the order of their use. This is the method of all fast BLAS libraries. We do not call one,
//! because their threads often wait for each other without sleeping. If another program uses one of the cores, that can
//! take 100 times as long.

use std::iter::zip;
use std::ops::Range;

/// Longest inner dimension of a product that a kernel computes at once. Its input then fits into the caches.
pub const MAX_DEPTH: usize = 384;

/// A part of a matrix. Several threads can use different parts of the same matrix at the same time.
#[derive(Clone, Copy)]
pub struct Part {
    first: *mut f64,
    pub num_rows: usize,
    pub num_columns: usize,
    /// Distance between two rows in memory.
    stride: usize,
}

// SAFETY: only unsafe functions read or write values. Their callers make sure that no other thread changes these.
unsafe impl Send for Part {}
unsafe impl Sync for Part {}

impl Part {
    /// All of a matrix that is stored row by row.
    pub fn all(values: *mut f64, num_rows: usize, num_columns: usize) -> Part {
        Part { first: values, num_rows, num_columns, stride: num_columns }
    }

    pub fn part(self, rows: &Range<usize>, columns: &Range<usize>) -> Part {
        assert!(rows.end <= self.num_rows && columns.end <= self.num_columns);
        // SAFETY: the new part is inside of this one
        let first = unsafe { self.first.add(rows.start * self.stride + columns.start) };
        Part { first, num_rows: rows.len(), num_columns: columns.len(), stride: self.stride }
    }

    pub unsafe fn row<'a>(self, i: usize) -> &'a [f64] {
        assert!(i < self.num_rows);
        unsafe { std::slice::from_raw_parts(self.first.add(i * self.stride), self.num_columns) }
    }

    pub unsafe fn row_mut<'a>(self, i: usize) -> &'a mut [f64] {
        assert!(i < self.num_rows);
        unsafe { std::slice::from_raw_parts_mut(self.first.add(i * self.stride), self.num_columns) }
    }

    pub unsafe fn copy(self, from: Part) {
        assert!(self.num_rows == from.num_rows);
        (0..self.num_rows).for_each(|i| unsafe { self.row_mut(i).copy_from_slice(from.row(i)) });
    }
}

/// Eight values at an address from which the processor can load them at once.
#[derive(Clone, Copy)]
#[repr(C, align(64))]
struct Line([f64; 8]);

/// A copy of a part of a matrix with at most `MAX_DEPTH` rows, for a kernel. The columns are split into groups. All rows
/// of the first group come first, and then those of the second. The last group is filled up with zeros.
pub struct Packed {
    lines: Vec<Line>,
    num_values: usize,
    depth: usize,
}

impl Packed {
    unsafe fn new(part: Part, columns_per_group: usize) -> Packed {
        let (depth, num_columns) = (part.num_rows, part.num_columns);
        assert!(0 < depth && depth <= MAX_DEPTH);
        let num_values = num_columns.next_multiple_of(columns_per_group) * depth;
        let mut lines = vec![Line([0.0; 8]); num_values.div_ceil(8)];
        // SAFETY: a `Line` is eight numbers
        let values = unsafe { std::slice::from_raw_parts_mut(lines.as_mut_ptr().cast::<f64>(), num_values) };
        for (group, first) in
            zip(values.chunks_exact_mut(columns_per_group * depth), (0..num_columns).step_by(columns_per_group))
        {
            let columns = first..num_columns.min(first + columns_per_group);
            for (i, out) in group.chunks_exact_mut(columns_per_group).enumerate() {
                out[..columns.len()].copy_from_slice(unsafe { &part.row(i)[columns.clone()] });
            }
        }
        Packed { lines, num_values, depth }
    }

    fn values(&self) -> &[f64] {
        // SAFETY: a `Line` is eight numbers
        unsafe { std::slice::from_raw_parts(self.lines.as_ptr().cast(), self.num_values) }
    }
}

/// Defines `add`, which computes `out += scale * left^T * right`. It computes `HEIGHT` rows and `WIDTH` columns at a
/// time, where a row consists of `$vectors` vectors with `$lanes` numbers each. If `is_symmetric`, it leaves out most
/// entries below the diagonal.
macro_rules! kernel {
    ($height:literal, $vectors:literal, $lanes:literal $(, $features:literal)?) => {
        pub const HEIGHT: usize = $height;
        pub const WIDTH: usize = $vectors * $lanes;

        // this is a function of its own because the compiler then finds registers for all sums
        #[inline(never)]
        $(#[target_feature(enable = $features)])?
        unsafe fn multiply(left: &[f64], right: &[f64]) -> [[f64; WIDTH]; HEIGHT] {
            let mut sums = [[broadcast(0.0); $vectors]; HEIGHT];
            for (left, right) in std::iter::zip(left.as_chunks::<HEIGHT>().0, right.as_chunks::<WIDTH>().0) {
                prefetch(left.as_ptr().wrapping_add(8 * HEIGHT), HEIGHT);
                prefetch(right.as_ptr().wrapping_add(8 * WIDTH), WIDTH);
                let right: [_; $vectors] = std::array::from_fn(|v| unsafe { load(right.as_ptr().add(v * $lanes)) });
                for k in 0..HEIGHT {
                    let left = broadcast(left[k]);
                    for v in 0..$vectors {
                        sums[k][v] = multiply_add(left, right[v], sums[k][v]);
                    }
                }
            }
            let mut values = [[0.0; WIDTH]; HEIGHT];
            for k in 0..HEIGHT {
                for v in 0..$vectors {
                    unsafe { store(values[k].as_mut_ptr().add(v * $lanes), sums[k][v]) };
                }
            }
            values
        }

        $(#[target_feature(enable = $features)])?
        pub unsafe fn add(left: &[f64], right: &[f64], depth: usize, scale: f64, out: super::Part, is_symmetric: bool) {
            for (i, left) in left.chunks_exact(depth * HEIGHT).enumerate() {
                let num_rows = HEIGHT.min(out.num_rows - i * HEIGHT);
                let first = if is_symmetric { i * HEIGHT / WIDTH } else { 0 };
                for (j, right) in right.chunks_exact(depth * WIDTH).enumerate().skip(first) {
                    for k in 0..num_rows {
                        prefetch(unsafe { &out.row(i * HEIGHT + k)[j * WIDTH..] }.as_ptr(), WIDTH);
                    }
                    let values = unsafe { multiply(left, right) };
                    for (k, values) in values[..num_rows].iter().enumerate() {
                        let out = unsafe { &mut out.row_mut(i * HEIGHT + k)[j * WIDTH..] };
                        std::iter::zip(out, values).for_each(|(out, value)| *out += scale * value);
                    }
                }
            }
        }
    };
}

/// Tell the processor to load values that are needed soon.
#[cfg(target_arch = "x86_64")]
#[inline(always)]
fn prefetch(values: *const f64, length: usize) {
    use std::arch::x86_64::{_MM_HINT_T0, _mm_prefetch};
    // SAFETY: this has no effect if an address is not valid
    (0..length).step_by(8).for_each(|i| unsafe { _mm_prefetch::<_MM_HINT_T0>(values.wrapping_add(i).cast()) });
}

#[cfg(target_arch = "x86_64")]
mod avx512 {
    use super::prefetch;
    use std::arch::x86_64::{
        _mm512_fmadd_pd as multiply_add, _mm512_loadu_pd as load, _mm512_set1_pd as broadcast,
        _mm512_storeu_pd as store,
    };
    kernel!(8, 3, 8, "avx512f");
}

#[cfg(target_arch = "x86_64")]
mod avx2 {
    use super::prefetch;
    use std::arch::x86_64::{
        _mm256_fmadd_pd as multiply_add, _mm256_loadu_pd as load, _mm256_set1_pd as broadcast,
        _mm256_storeu_pd as store,
    };
    kernel!(6, 2, 4, "avx2,fma");
}

#[cfg(target_arch = "aarch64")]
mod neon {
    use std::arch::aarch64::{float64x2_t, vdupq_n_f64 as broadcast, vfmaq_f64, vld1q_f64 as load, vst1q_f64 as store};

    #[target_feature(enable = "neon")]
    fn multiply_add(a: float64x2_t, b: float64x2_t, c: float64x2_t) -> float64x2_t {
        vfmaq_f64(c, a, b)
    }
    fn prefetch(_: *const f64, _: usize) {}
    kernel!(6, 4, 2, "neon");
}

/// For all other processors.
mod portable {
    fn broadcast(value: f64) -> [f64; 2] {
        [value; 2]
    }
    unsafe fn load(from: *const f64) -> [f64; 2] {
        unsafe { *from.cast() }
    }
    unsafe fn store(to: *mut f64, values: [f64; 2]) {
        unsafe { *to.cast() = values }
    }
    fn multiply_add(a: [f64; 2], b: [f64; 2], c: [f64; 2]) -> [f64; 2] {
        [a[0] * b[0] + c[0], a[1] * b[1] + c[1]]
    }
    fn prefetch(_: *const f64, _: usize) {}
    kernel!(4, 2, 2);
}

#[derive(Clone, Copy)]
pub struct Kernel {
    height: usize,
    width: usize,
    add: unsafe fn(&[f64], &[f64], usize, f64, Part, bool),
}

/// All kernels that this processor can use. The first one is the fastest.
pub fn kernels() -> Vec<Kernel> {
    let mut kernels = vec![];
    #[cfg(target_arch = "x86_64")]
    {
        if is_x86_feature_detected!("avx512f") {
            kernels.push(Kernel { height: avx512::HEIGHT, width: avx512::WIDTH, add: avx512::add });
        }
        if is_x86_feature_detected!("avx2") && is_x86_feature_detected!("fma") {
            kernels.push(Kernel { height: avx2::HEIGHT, width: avx2::WIDTH, add: avx2::add });
        }
    }
    #[cfg(target_arch = "aarch64")]
    kernels.push(Kernel { height: neon::HEIGHT, width: neon::WIDTH, add: neon::add });
    kernels.push(Kernel { height: portable::HEIGHT, width: portable::WIDTH, add: portable::add });
    kernels
}

impl Kernel {
    /// Copies of a part for the left and for the right side of products.
    pub unsafe fn pack(self, part: Part) -> [Packed; 2] {
        unsafe { [Packed::new(part, self.height), Packed::new(part, self.width)] }
    }

    /// `out += scale * left^T * right`. If `is_symmetric`, the result is only correct on and above the diagonal.
    pub unsafe fn add_packed(self, out: Part, scale: f64, left: &Packed, right: &Packed, is_symmetric: bool) {
        assert!(left.depth == right.depth);
        assert!(left.num_values == out.num_rows.next_multiple_of(self.height) * left.depth);
        assert!(right.num_values == out.num_columns.next_multiple_of(self.width) * right.depth);
        unsafe { (self.add)(left.values(), right.values(), left.depth, scale, out, is_symmetric) }
    }

    /// The same, if `left` and `right` are only used once.
    pub unsafe fn add_product(self, out: Part, scale: f64, left: Part, right: Part) {
        assert!(left.num_rows == right.num_rows);
        for rows in blocks(left.num_rows) {
            unsafe {
                let left = Packed::new(left.part(&rows, &(0..left.num_columns)), self.height);
                let right = Packed::new(right.part(&rows, &(0..right.num_columns)), self.width);
                self.add_packed(out, scale, &left, &right, false);
            }
        }
    }
}

/// Split the inner dimension of a product.
pub fn blocks(depth: usize) -> impl Iterator<Item = Range<usize>> {
    (0..depth).step_by(MAX_DEPTH).map(move |start| start..depth.min(start + MAX_DEPTH))
}

//! Markov boundaries of Gaussian data by local search, which also works with fewer samples than variables.
//!
//! For each variable, the target: add the variable with the largest partial correlation given those already chosen,
//! as long as it is significant. Then remove members that are not significant given the others, and start again.
//! All partial correlations are updated when a variable is added, so a step costs O(n * number chosen).
//!
//! The search can start with some variables already chosen. With enough samples, these are the ones that total
//! conditioning finds. The search alone would miss variables that only matter together with others.
//!
//! With many samples, it is limited to pairs with a variable of high variance inflation, see `markov_boundaries.py`.

use multiversion::multiversion;
use numpy::ndarray::ArrayView2;
use numpy::{PyReadonlyArray1, PyReadonlyArray2};
use pyo3::prelude::*;

use crate::gaussian::Block;
use crate::threads;

const MAX_ROUNDS: usize = 5;
/// Smallest part of a variable's variance that the other variables may leave unexplained. This is lower than for the CI
/// tests, because the search has no slower version to fall back to. `MAX_INFLATION` in `linear_algebra.py` is the same.
const MIN_VARIANCE: f64 = 1e-12;
/// Work is done in pieces of this many variables, which fit in the fastest cache.
const CHUNK: usize = 1024;
/// Enough searches to be worth starting a thread.
const TARGETS_PER_TASK: usize = 64;

/// Covariances and variances of all variables given those that were chosen so far.
struct Conditional {
    /// Covariance of each variable with the target.
    covariance: Vec<f64>,
    /// Variance of each variable. Zero for the target and the chosen ones, which cannot be chosen (again).
    variance: Vec<f64>,
    target_variance: f64,
    /// For each chosen variable, the covariances of all variables with the part of it that the variables chosen before
    /// do not explain, scaled to variance one.
    directions: Vec<Vec<f64>>,
    /// The variable with the largest squared partial correlation, and that value times the target's variance.
    strongest: (usize, f64),
}

impl Conditional {
    fn new(corr: ArrayView2<f64>, target: usize) -> Self {
        let n = corr.nrows();
        let mut variance = vec![1.0; n];
        variance[target] = 0.0;
        let covariance = corr.row(target).to_vec();
        let mut given_nothing = Conditional {
            covariance,
            variance,
            target_variance: 1.0,
            directions: Vec::new(),
            strongest: (target, 0.0),
        };
        given_nothing.update(&vec![0.0; n], 0.0);
        given_nothing
    }

    fn choose(&mut self, corr: ArrayView2<f64>, chosen: usize) {
        let scale = 1.0 / self.variance[chosen].sqrt();
        let mut direction = corr.row(chosen).to_vec();
        subtract_and_scale(&mut direction, &self.directions, chosen, scale);

        let weight = self.covariance[chosen] * scale;
        self.target_variance -= weight * weight;
        self.variance[chosen] = 0.0;
        self.update(&direction, weight);
        self.directions.push(direction);
    }

    /// Only these variables can still be chosen.
    fn limit_to(&mut self, can_choose: &[bool]) {
        for (variance, can_choose) in self.variance.iter_mut().zip(can_choose) {
            if !can_choose {
                *variance = 0.0;
            }
        }
        self.update(&vec![0.0; can_choose.len()], 0.0);
    }

    fn update(&mut self, direction: &[f64], weight: f64) {
        self.strongest = update_and_find_strongest(&mut self.covariance, &mut self.variance, direction, weight);
    }
}

#[multiversion(targets = "simd")]
fn subtract_and_scale(direction: &mut [f64], earlier: &[Vec<f64>], chosen: usize, scale: f64) {
    for (i, direction) in direction.chunks_mut(CHUNK).enumerate() {
        for earlier in earlier {
            let weight = earlier[chosen];
            for (d, e) in direction.iter_mut().zip(&earlier[i * CHUNK..]) {
                *d -= weight * e;
            }
        }
        direction.iter_mut().for_each(|d| *d *= scale);
    }
}

#[multiversion(targets = "simd")]
fn update_and_find_strongest(
    covariance: &mut [f64],
    variance: &mut [f64],
    direction: &[f64],
    weight: f64,
) -> (usize, f64) {
    let mut strongest = (0, 0.0);
    let mut strength = [0.0; CHUNK];
    let chunks = covariance.chunks_mut(CHUNK).zip(variance.chunks_mut(CHUNK)).zip(direction.chunks(CHUNK));
    for (i, ((covariance, variance), direction)) in chunks.enumerate() {
        let mut largest = 0.0;
        for (((c, v), d), s) in covariance.iter_mut().zip(variance.iter_mut()).zip(direction).zip(&mut strength) {
            *c -= weight * d;
            *v -= d * d;
            *s = if *v > MIN_VARIANCE { *c * *c / *v } else { 0.0 };
            largest = if *s > largest { *s } else { largest };
        }
        if largest > strongest.1 {
            let position = strength.iter().position(|&s| s == largest).expect("the largest is one of them");
            strongest = (i * CHUNK + position, largest);
        }
    }
    strongest
}

/// Remove the weakest member until all are dependent on the target given the others.
fn drop_weak(corr: ArrayView2<f64>, target: usize, chosen: &mut Vec<usize>, keep_critical: &[f64]) {
    let mut inverse = Block::new(corr, &[&[target], &chosen[..]].concat());
    if inverse.invert_above(MIN_VARIANCE).is_none() {
        return;
    }
    let mut members: Vec<usize> = (1..=chosen.len()).collect();
    let strength = |inverse: &Block, i: usize| inverse.get(0, i).powi(2) / (inverse.get(0, 0) * inverse.get(i, i));
    while let Some(position) =
        (0..members.len()).min_by(|&a, &b| strength(&inverse, members[a]).total_cmp(&strength(&inverse, members[b])))
    {
        if strength(&inverse, members[position]) > keep_critical[members.len() - 1].powi(2) {
            break;
        }
        inverse = inverse.without(members.remove(position));
    }
    *chosen = members.iter().map(|i| chosen[i - 1]).collect();
}

/// The variables that the search chooses for `target`, starting with those in `chosen`. It only adds a variable if that
/// or the target is in `is_inflated`.
pub fn search(
    corr: ArrayView2<f64>,
    target: usize,
    mut chosen: Vec<usize>,
    is_inflated: &[bool],
    add_critical: &[f64],
    keep_critical: &[f64],
) -> Vec<usize> {
    for round in 0..MAX_ROUNDS {
        let mut conditional = Conditional::new(corr, target);
        chosen.iter().for_each(|&v| conditional.choose(corr, v));
        if !is_inflated[target] {
            conditional.limit_to(is_inflated);
        }

        let num_before = chosen.len();
        while chosen.len() < add_critical.len() {
            let (variable, strength) = conditional.strongest;
            if conditional.target_variance <= MIN_VARIANCE {
                break; // only rounding errors are left of a target that depends linearly on the chosen variables
            }
            if strength <= add_critical[chosen.len()].powi(2) * conditional.target_variance {
                break;
            }
            conditional.choose(corr, variable);
            chosen.push(variable);
        }
        let num_after = chosen.len();
        if round > 0 && num_after == num_before {
            break;
        }
        drop_weak(corr, target, &mut chosen, keep_critical);
        if chosen.len() == num_after {
            break;
        }
    }
    chosen
}

/// The Markov boundary that the search finds for each variable, starting from the variables in `start`. Entry `k` of
/// the critical values is the smallest significant partial correlation given `k` variables, for adding a variable and
/// for keeping it. Their length is the largest number of variables that are chosen.
#[pyfunction]
pub fn local_markov_boundaries(
    py: Python,
    corr: PyReadonlyArray2<f64>,
    add_critical: PyReadonlyArray1<f64>,
    keep_critical: PyReadonlyArray1<f64>,
    start: Vec<Vec<usize>>,
    is_inflated: Vec<bool>,
) -> PyResult<Vec<Vec<usize>>> {
    let n = corr.as_array().nrows();
    let (add_critical, keep_critical) = (add_critical.as_slice()?, keep_critical.as_slice()?);
    let corr = corr.as_array();
    let mut boundaries = vec![Vec::new(); n];
    py.detach(|| {
        threads::for_each(boundaries.chunks_mut(TARGETS_PER_TASK).enumerate(), |(task, boundaries)| {
            for (i, boundary) in boundaries.iter_mut().enumerate() {
                let target = task * TARGETS_PER_TASK + i;
                *boundary = search(corr, target, start[target].clone(), &is_inflated, add_critical, keep_critical);
            }
        })
    });
    Ok(boundaries)
}

/// The same for one variable, when only `candidates` exist besides it. Starts from the result of total conditioning.
/// A variable is inflated if its variance inflation is larger than `min_inflation`.
#[pyfunction]
pub fn local_markov_boundary(
    corr: PyReadonlyArray2<f64>,
    add_critical: PyReadonlyArray1<f64>,
    keep_critical: PyReadonlyArray1<f64>,
    min_inflation: f64,
    target: usize,
    candidates: Vec<usize>,
) -> PyResult<Vec<usize>> {
    let (add_critical, keep_critical) = (add_critical.as_slice()?, keep_critical.as_slice()?);
    let variables = [&[target], &candidates[..]].concat();
    let block = Block::new(corr.as_array(), &variables);

    let (mut start, mut is_inflated) = (Vec::new(), vec![true; variables.len()]);
    if (1..=keep_critical.len()).contains(&candidates.len()) {
        let critical = keep_critical[candidates.len() - 1];
        let mut inverse = block.clone();
        if inverse.invert_above(MIN_VARIANCE).is_some() {
            start = (1..variables.len()).filter(|&i| !inverse.is_weak(0, i, critical)).collect();
            // `inverse` has minus the inverse
            is_inflated = (0..variables.len()).map(|i| -inverse.get(i, i) > min_inflation).collect();
        }
    }
    let chosen = search(block.view(), 0, start, &is_inflated, add_critical, keep_critical);
    Ok(chosen.into_iter().map(|i| variables[i]).collect())
}

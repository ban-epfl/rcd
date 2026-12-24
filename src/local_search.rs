//! Markov boundaries of Gaussian data by local search, which also works with fewer samples than variables.
//!
//! For each variable, the target: add the variable with the largest partial correlation given those already chosen,
//! as long as it is significant. Then remove members that are not significant given the others, and start again.
//! All partial correlations are updated when a variable is added, so a step costs O(n * number chosen).

use multiversion::multiversion;
use numpy::ndarray::ArrayView2;
use numpy::{PyReadonlyArray1, PyReadonlyArray2};
use pyo3::prelude::*;

use crate::gaussian::{Block, MIN_VARIANCE};
use crate::threads;

const MAX_ROUNDS: usize = 5;
/// Work is done in pieces of this many variables, which fit in the fastest cache.
const CHUNK: usize = 1024;
/// Enough searches to be worth starting a thread.
const TARGETS_PER_TASK: usize = 64;

/// Covariances and variances of all variables given those that were chosen so far.
pub struct Conditional {
    /// Covariance of each variable with the target.
    pub covariance: Vec<f64>,
    /// Variance of each variable. Zero for the target and the chosen ones, which cannot be chosen (again).
    pub variance: Vec<f64>,
    pub target_variance: f64,
    /// For each chosen variable, the covariances of all variables with the part of it that the variables chosen before
    /// do not explain, scaled to variance one.
    pub directions: Vec<Vec<f64>>,
    /// The variable with the largest squared partial correlation, and that value times the target's variance.
    pub strongest: (usize, f64),
}

impl Conditional {
    /// `variance` is one for the variables that can be chosen, and zero for the others.
    pub fn new(corr: &[f64], target: usize, mut variance: Vec<f64>) -> Self {
        let n = variance.len();
        variance[target] = 0.0;
        let covariance = corr[target * n..(target + 1) * n].to_vec();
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

    pub fn choose(&mut self, corr: &[f64], chosen: usize) {
        let n = self.variance.len();
        let scale = 1.0 / self.variance[chosen].sqrt();
        let mut direction = corr[chosen * n..(chosen + 1) * n].to_vec();
        subtract_and_scale(&mut direction, &self.directions, chosen, scale);

        let weight = self.covariance[chosen] * scale;
        self.target_variance -= weight * weight;
        self.variance[chosen] = 0.0;
        self.update(&direction, weight);
        self.directions.push(direction);
    }

    fn update(&mut self, direction: &[f64], weight: f64) {
        self.strongest = update_and_find_strongest(&mut self.covariance, &mut self.variance, direction, weight);
    }
}

/// Subtract the part of a direction that the earlier ones explain, and scale the rest.
#[multiversion(targets = "simd")]
pub fn subtract_and_scale(direction: &mut [f64], earlier: &[Vec<f64>], chosen: usize, scale: f64) {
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
pub fn drop_weak(corr: ArrayView2<f64>, target: usize, chosen: &mut Vec<usize>, keep_critical: &[f64]) {
    let mut inverse = Block::new(corr, &[&[target], &chosen[..]].concat());
    if inverse.invert().is_none() {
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

/// Returns the Markov boundary of the target, and all variables that were in it at some point.
fn search(
    corr: ArrayView2<f64>,
    target: usize,
    exists: &[bool],
    add_critical: &[f64],
    keep_critical: &[f64],
) -> (Vec<usize>, Vec<usize>) {
    let values = corr.to_slice().expect("the caller has checked that it is contiguous");
    let (mut chosen, mut ever_chosen) = (Vec::new(), Vec::new());
    for _ in 0..MAX_ROUNDS {
        let variance = exists.iter().map(|&exists| if exists { 1.0 } else { 0.0 }).collect();
        let mut conditional = Conditional::new(values, target, variance);
        chosen.iter().for_each(|&v| conditional.choose(values, v));

        let num_before = chosen.len();
        while chosen.len() < add_critical.len() {
            let (variable, strength) = conditional.strongest;
            if conditional.target_variance <= MIN_VARIANCE {
                break; // only rounding errors are left of a target that depends linearly on the chosen variables
            }
            if strength <= add_critical[chosen.len()].powi(2) * conditional.target_variance {
                break;
            }
            conditional.choose(values, variable);
            chosen.push(variable);
            ever_chosen.push(variable);
        }
        let num_after = chosen.len();
        if num_after == num_before {
            break;
        }
        drop_weak(corr, target, &mut chosen, keep_critical);
        if chosen.len() == num_after {
            break;
        }
    }
    (chosen, ever_chosen)
}

/// Search for the Markov boundary of each target when only `variables` exist. Returns the boundary, and all variables
/// that were in it at some point. Entry `k` of the critical values is the smallest significant partial correlation given
/// `k` variables, for adding a variable and for keeping it. Their length is the largest number of variables that are
/// chosen.
#[pyfunction]
pub fn search_markov_boundaries(
    py: Python,
    corr: PyReadonlyArray2<f64>,
    targets: Vec<usize>,
    variables: Vec<usize>,
    add_critical: PyReadonlyArray1<f64>,
    keep_critical: PyReadonlyArray1<f64>,
) -> PyResult<Vec<(Vec<usize>, Vec<usize>)>> {
    corr.as_slice()?;
    let (add_critical, keep_critical) = (add_critical.as_slice()?, keep_critical.as_slice()?);
    let corr = corr.as_array();
    let mut exists = vec![false; corr.nrows()];
    variables.iter().for_each(|&v| exists[v] = true);

    let mut results = vec![(Vec::new(), Vec::new()); targets.len()];
    let tasks = targets.chunks(TARGETS_PER_TASK).zip(results.chunks_mut(TARGETS_PER_TASK));
    py.detach(|| {
        threads::for_each_interruptible(tasks, |(targets, results)| {
            for (&target, result) in targets.iter().zip(results) {
                *result = search(corr, target, &exists, add_critical, keep_critical);
            }
        })
    })?;
    Ok(results)
}

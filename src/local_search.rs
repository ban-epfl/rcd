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
    /// Variables with less variance than this cannot be chosen.
    min_variance: f64,
}

impl Conditional {
    pub fn new(corr: ArrayView2<f64>, target: usize, min_variance: f64) -> Self {
        let n = corr.nrows();
        let mut variance = vec![1.0; n];
        variance[target] = 0.0;
        let covariance = corr.row(target).to_vec();
        let strongest = (target, 0.0);
        Conditional { covariance, variance, target_variance: 1.0, directions: Vec::new(), strongest, min_variance }
    }

    pub fn choose(&mut self, corr: ArrayView2<f64>, chosen: usize) {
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
    pub fn limit_to(&mut self, can_choose: impl Fn(usize) -> bool) {
        let n = self.variance.len();
        (0..n).filter(|&v| !can_choose(v)).for_each(|v| self.variance[v] = 0.0);
        self.update(&vec![0.0; n], 0.0);
    }

    fn update(&mut self, direction: &[f64], weight: f64) {
        let (covariance, variance) = (&mut self.covariance, &mut self.variance);
        self.strongest = update_and_find_strongest(covariance, variance, direction, weight, self.min_variance);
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
    min_variance: f64,
) -> (usize, f64) {
    let mut strongest = (0, 0.0);
    let mut strength = [0.0; CHUNK];
    let chunks = covariance.chunks_mut(CHUNK).zip(variance.chunks_mut(CHUNK)).zip(direction.chunks(CHUNK));
    for (i, ((covariance, variance), direction)) in chunks.enumerate() {
        let mut largest = 0.0;
        for (((c, v), d), s) in covariance.iter_mut().zip(variance.iter_mut()).zip(direction).zip(&mut strength) {
            *c -= weight * d;
            *v -= d * d;
            *s = if *v > min_variance { *c * *c / *v } else { 0.0 };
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
pub fn drop_weak(
    corr: ArrayView2<f64>,
    target: usize,
    chosen: &mut Vec<usize>,
    keep_critical: &[f64],
    min_variance: f64,
) {
    let mut inverse = Block::new(corr, &[&[target], &chosen[..]].concat());
    if inverse.invert_above(min_variance).is_none() {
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

/// Search for the Markov boundary of `target`, starting with the variables in `chosen`. Only adds variables for which
/// `can_choose` is true. Returns the boundary, and all variables that were added at some point.
pub fn search(
    corr: ArrayView2<f64>,
    target: usize,
    mut chosen: Vec<usize>,
    can_choose: impl Fn(usize) -> bool,
    add_critical: &[f64],
    keep_critical: &[f64],
) -> (Vec<usize>, Vec<usize>) {
    let mut ever_added = Vec::new();
    for round in 0..MAX_ROUNDS {
        let mut conditional = Conditional::new(corr, target, MIN_VARIANCE);
        chosen.iter().for_each(|&v| conditional.choose(corr, v));
        conditional.limit_to(&can_choose);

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
            ever_added.push(variable);
        }
        let num_after = chosen.len();
        if round > 0 && num_after == num_before {
            break;
        }
        drop_weak(corr, target, &mut chosen, keep_critical, MIN_VARIANCE);
        if chosen.len() == num_after {
            break;
        }
    }
    (chosen, ever_added)
}

/// Search for the Markov boundary of each target when only `variables` exist. Returns the boundary, and all variables
/// that were added to it at some point. Entry `k` of the critical values is the smallest significant partial
/// correlation given `k` variables, for adding a variable and for keeping it. Their length is the largest number of
/// variables that are chosen.
///
/// The search for `targets[i]` starts with the variables in `start[i]`, by default none. It only adds a variable if
/// `is_inflated` is true for that or for the target, by default for all.
#[pyfunction]
#[pyo3(signature = (corr, targets, variables, add_critical, keep_critical, start=None, is_inflated=None))]
#[allow(clippy::too_many_arguments)]
pub fn search_markov_boundaries(
    py: Python,
    corr: PyReadonlyArray2<f64>,
    targets: Vec<usize>,
    variables: Vec<usize>,
    add_critical: PyReadonlyArray1<f64>,
    keep_critical: PyReadonlyArray1<f64>,
    start: Option<Vec<Vec<usize>>>,
    is_inflated: Option<Vec<bool>>,
) -> PyResult<Vec<(Vec<usize>, Vec<usize>)>> {
    let (add_critical, keep_critical) = (add_critical.as_slice()?, keep_critical.as_slice()?);
    let corr = corr.as_array();
    let mut exists = vec![false; corr.nrows()];
    variables.iter().for_each(|&v| exists[v] = true);
    let start = start.unwrap_or_else(|| vec![Vec::new(); targets.len()]);
    let is_inflated = is_inflated.unwrap_or_else(|| vec![true; exists.len()]);

    let mut results = vec![(Vec::new(), Vec::new()); targets.len()];
    let tasks = targets.chunks(TARGETS_PER_TASK).zip(start.chunks(TARGETS_PER_TASK));
    let tasks = tasks.zip(results.chunks_mut(TARGETS_PER_TASK));
    py.detach(|| {
        threads::for_each_interruptible(tasks, |((targets, start), results)| {
            for ((&target, start), result) in targets.iter().zip(start).zip(results) {
                let can_choose = |v: usize| exists[v] && (is_inflated[target] || is_inflated[v]);
                *result = search(corr, target, start.clone(), can_choose, add_critical, keep_critical);
            }
        })
    })?;
    Ok(results)
}

/// Search for the Markov boundary of `target` when only `candidates` exist besides it, starting from the result of total
/// conditioning. A variable is inflated if its variance inflation is larger than `min_inflation`.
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
    let can_choose = |i: usize| is_inflated[0] || is_inflated[i];
    let (chosen, _) = search(block.view(), 0, start, can_choose, add_critical, keep_critical);
    Ok(chosen.into_iter().map(|i| variables[i]).collect())
}

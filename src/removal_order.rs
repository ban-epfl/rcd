//! The hill climbing of ROL-HC for tests of partial correlation.
//!
//! Positions count from the END of the removal order: `variables[0]` is removed last, and `variables[k]` when exactly
//! `variables[..=k]` are left. Let L be the Cholesky factor of the correlation matrix in this order. Row k of its
//! inverse W belongs to the moment when `variables[k]` is removed: with S[k][j] = W[0][j]^2 + ... + W[k][j]^2, the
//! squared partial correlation of variables k and j given all others that are left is W[k][j]^2 / S[k][j].
//!
//! Swapping two variables only changes the rows between them, and plane rotations turn the old rows into the new ones.
//! So a swap at distance d costs O(d n), and not d inversions of a matrix with up to n rows.

use std::collections::HashMap;

use numpy::ndarray::s;
use numpy::{PyReadonlyArray1, PyReadonlyArray2};
use pyo3::prelude::*;

use crate::gaussian::Block;
use crate::local_search::search;

struct HillClimb<'a> {
    corr: PyReadonlyArray2<'a, f64>,
    /// Squared partial correlation above which a variable is in the Markov boundary, by number of variables given.
    boundary_critical: Vec<f64>,
    /// Partial correlation below which the CI test finds independence, by number of variables given.
    test_critical: Vec<f64>,
    variables: Vec<usize>,
    w: Vec<f64>,
    s: Vec<f64>,
    /// Number of neighbors that the variable at each position has when it is removed.
    costs: Vec<usize>,
    /// Costs that were computed before, for a variable followed by its sorted Markov boundary.
    known_costs: HashMap<Vec<usize>, usize>,
}

/// `earlier` and `later` are the rows of two consecutive variables, and `earlier` is at `column`. Exchange the two:
/// afterwards `first` is the row of the later one without the earlier one, and `earlier` its row given the later one.
fn exchange(earlier: &mut [f64], later: &[f64], first: &mut [f64], column: usize) {
    let norm = earlier[column].hypot(later[column]);
    let (cos, sin) = (earlier[column] / norm, later[column] / norm);
    for ((e, l), f) in earlier.iter_mut().zip(later).zip(first.iter_mut()) {
        *f = cos * l - sin * *e;
        *e = cos * *e + sin * l;
    }
    first[column] = 0.0;
}

impl HillClimb<'_> {
    fn size(&self) -> usize {
        self.variables.len()
    }

    /// Cost of removing `var` when `num_left` variables are left. `row` is its row of W. Its squares are added to
    /// `sums`, which then is its row of S.
    fn cost(&mut self, var: usize, row: &[f64], sums: &mut [f64], num_left: usize) -> PyResult<usize> {
        let critical = if num_left > 1 { self.boundary_critical[num_left - 2] } else { f64::INFINITY };
        let mut num_strong = 0;
        for (sum, value) in sums.iter_mut().zip(row) {
            *sum += value * value;
            num_strong += (value * value > critical * *sum) as usize;
        }
        if num_strong <= 1 {
            // only the variable itself
            return Ok(0);
        }
        let strong = (0..row.len()).filter(|&j| row[j] * row[j] > critical * sums[j]);
        let mut mb: Vec<usize> = strong.map(|j| self.variables[j]).filter(|&v| v != var).collect();
        if mb.len() < 2 {
            return Ok(mb.len());
        }
        mb.sort_unstable();
        mb.insert(0, var);
        if let Some(&cost) = self.known_costs.get(&mb) {
            return Ok(cost);
        }
        // this can take long in total, and the user may have pressed Ctrl-C
        self.corr.py().check_signals()?;
        let cost = self.count_neighbors(&mb);
        self.known_costs.insert(mb, cost);
        Ok(cost)
    }

    /// Number of neighbors of the first variable. The others are its Markov boundary (Proposition 40).
    fn count_neighbors(&self, variables: &[usize]) -> usize {
        let mut inverse = Block::new(self.corr.as_array(), variables);
        inverse.invert().expect("the whole correlation matrix is well-conditioned");
        let mut left_out = vec![None; variables.len()];
        inverse.co_parents(self.test_critical[variables.len() - 3], 1, &mut Vec::new(), &mut left_out);
        left_out[1..].iter().filter(|left_out| left_out.is_none()).count()
    }

    fn compute_all_costs(&mut self) -> PyResult<()> {
        let n = self.size();
        let mut sums = vec![0.0; n];
        for k in 0..n {
            let row = self.w[k * n..k * n + k + 1].to_vec();
            let cost = self.cost(self.variables[k], &row, &mut sums[..=k], k + 1)?;
            self.costs[k] = cost;
            self.s[k * n..k * n + k + 1].copy_from_slice(&sums[..=k]);
        }
        Ok(())
    }

    /// Swap the variable at position `q` with the first of the `max_swaps` variables after it in the removal order
    /// that lowers the total cost. Returns whether there is one.
    fn improve(&mut self, q: usize, max_swaps: usize) -> PyResult<bool> {
        let n = self.size();
        let row_of = |k: usize| k * n..k * n + q + 1;
        let lowest = q.saturating_sub(max_swaps);

        // the variable of position q, moved further and further down
        let mut moved = self.w[row_of(q)].to_vec();
        // rows of the variables at positions p to q - 1, given also the moved variable
        let mut given_moved: Vec<Vec<f64>> = Vec::new();
        let mut old_cost = self.costs[q];

        for p in (lowest..q).rev() {
            let mut row = self.w[row_of(p)].to_vec();
            let mut next = vec![0.0; q + 1];
            exchange(&mut row, &moved, &mut next, p);
            moved = next;
            given_moved.push(row);
            old_cost += self.costs[p];

            // all rows between p and q after the swap, from the bottom up
            let mut sums = vec![0.0; q + 1];
            if p > 0 {
                sums[..p].copy_from_slice(&self.s[row_of(p - 1)][..p]);
            }
            let mut new_rows = vec![moved.clone()];
            let mut new_costs = vec![self.cost(self.variables[q], &moved, &mut sums, p + 1)?];
            let mut new_cost = new_costs[0];

            let mut last = given_moved[q - 1 - p].clone();
            for i in p + 1..=q {
                if new_cost >= old_cost {
                    break;
                }
                let (var, row) = if i < q {
                    let mut row = vec![0.0; q + 1];
                    exchange(&mut last, &given_moved[q - 1 - i], &mut row, p);
                    (self.variables[i], row)
                } else {
                    (self.variables[p], std::mem::take(&mut last))
                };
                let cost = self.cost(var, &row, &mut sums, i + 1)?;
                new_cost += cost;
                new_costs.push(cost);
                new_rows.push(row);
            }
            if new_cost < old_cost {
                self.swap(p, q, &new_rows);
                self.costs[p..=q].copy_from_slice(&new_costs);
                return Ok(true);
            }
        }
        Ok(false)
    }

    fn swap(&mut self, p: usize, q: usize, new_rows: &[Vec<f64>]) {
        let n = self.size();
        for (i, row) in (p..=q).zip(new_rows) {
            self.w[i * n..i * n + q + 1].copy_from_slice(row);
        }
        self.variables.swap(p, q);
        for i in p..n {
            self.w.swap(i * n + p, i * n + q);
            if i > q {
                self.s.swap(i * n + p, i * n + q);
            }
        }
        for i in p..=q {
            // entries after the diagonal are zero, up to rounding errors
            self.w[i * n + i + 1..i * n + q + 1].fill(0.0);
            for j in 0..=i {
                let before = if j < i { self.s[(i - 1) * n + j] } else { 0.0 };
                self.s[i * n + j] = before + self.w[i * n + j].powi(2);
            }
        }
    }
}

/// Make up to `max_iters` swaps, each time the first one that lowers the cost. Returns the new order and the number of
/// swaps. `inverse_factor` is the inverse Cholesky factor for the REVERSED `order`.
#[pyfunction]
#[allow(clippy::too_many_arguments)]
pub fn improve_removal_order(
    corr: PyReadonlyArray2<f64>,
    boundary_critical: PyReadonlyArray1<f64>,
    test_critical: PyReadonlyArray1<f64>,
    inverse_factor: PyReadonlyArray2<f64>,
    order: Vec<usize>,
    max_iters: usize,
    max_swaps: usize,
) -> PyResult<(Vec<usize>, usize)> {
    let n = order.len();
    let mut climb = HillClimb {
        corr,
        boundary_critical: boundary_critical.as_array().iter().map(|c| c * c).collect(),
        test_critical: test_critical.as_array().to_vec(),
        variables: order.into_iter().rev().collect(),
        w: inverse_factor.as_slice()?.to_vec(),
        s: vec![0.0; n * n],
        costs: vec![0; n],
        known_costs: HashMap::new(),
    };
    climb.compute_all_costs()?;

    let mut num_swaps = 0;
    let mut q = n.saturating_sub(1);
    while q > 0 && num_swaps < max_iters {
        if climb.improve(q, max_swaps)? {
            num_swaps += 1;
            // for variables that are removed even earlier, no swap helped before, and nothing changed since
            q = (q + max_swaps).min(n - 1);
        } else {
            q -= 1;
        }
    }
    climb.variables.reverse();
    Ok((climb.variables, num_swaps))
}

/// The Markov boundary of each variable among the variables that are removed after it. `corr` and `inverse_factor` are
/// the correlation matrix and its inverse Cholesky factor for the REVERSED `order`. The factor gives the result of total
/// conditioning, from which the search starts, and the variance inflations.
#[pyfunction]
pub fn markov_boundaries_along(
    corr: PyReadonlyArray2<f64>,
    inverse_factor: PyReadonlyArray2<f64>,
    add_critical: PyReadonlyArray1<f64>,
    keep_critical: PyReadonlyArray1<f64>,
    min_inflation: f64,
    order: Vec<usize>,
) -> PyResult<Vec<Vec<usize>>> {
    let n = order.len();
    let w = inverse_factor.as_slice()?;
    let (add_critical, keep_critical) = (add_critical.as_slice()?, keep_critical.as_slice()?);
    let mut sums = vec![0.0; n];
    let mut boundaries = Vec::new();
    for k in 0..n {
        corr.py().check_signals()?;
        let row = &w[k * n..k * n + k + 1];
        sums.iter_mut().zip(row).for_each(|(sum, value)| *sum += value * value);
        let critical = if k > 0 { *keep_critical.get(k - 1).unwrap_or(&f64::INFINITY) } else { 0.0 };
        let start = (0..k).filter(|&j| row[j].powi(2) > critical.powi(2) * sums[j]).collect();
        let left = corr.as_array().slice_move(s![..=k, ..=k]);
        let is_inflated: Vec<bool> = sums[..=k].iter().map(|&inflation| inflation > min_inflation).collect();
        let chosen = search(left, k, start, &is_inflated, add_critical, keep_critical);
        let mut mb: Vec<usize> = chosen.into_iter().map(|j| order[n - 1 - j]).collect();
        mb.sort_unstable();
        boundaries.push(mb);
    }
    boundaries.reverse();
    Ok(boundaries)
}

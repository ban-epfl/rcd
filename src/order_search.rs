//! Search over causal orders of Gaussian data, for a graph with a good BIC.
//!
//! An order determines a graph: the parents of a variable are chosen among the variables before it. We add the one that
//! explains most of the remaining variance as long as that improves the BIC, and then remove those that are not worth
//! their price given the others. The search moves one variable at a time to its best place in the order.
//!
//! If a variable becomes allowed, or is no longer allowed, then this only changes the choice of another variable's
//! parents if it is chosen at some step. We keep enough numbers of each choice to check this quickly. So most choices
//! are made only once, and the result is the same as if all of them were repeated for each place in the order.

use numpy::PyReadonlyArray2;
use numpy::ndarray::ArrayView2;
use pyo3::prelude::*;

use crate::gaussian::{Block, MIN_VARIANCE};
use crate::local_search::{Conditional, drop_weak};

/// Moves have to improve the score by more than this for each sample and variable, so that rounding errors cannot cause
/// endless moves.
const MIN_IMPROVEMENT: f64 = 1e-12;

/// A variable that explains less than another one by at most this share may explain the same, up to rounding errors.
const TIE: f64 = 1e-9;

/// How the parents of a variable were chosen.
struct Choice {
    target: usize,
    steps: Vec<Step>,
    /// What another variable would have to explain at the end to be added too.
    last_limit: f64,
    parents: Vec<usize>,
    score: f64,
}

/// A variable was added to the parents.
struct Step {
    variable: usize,
    /// How much of the target's variance it explains, beyond the variables that were added before.
    explained: f64,
    /// Standard deviation of the part of it that the variables before do not explain, and covariance of the target with
    /// that part, scaled to variance one.
    deviation: f64,
    weight: f64,
    /// Its covariances with these parts of the variables that were added before.
    covariances: Vec<f64>,
}

impl Choice {
    /// Could `other` be added at some step if it were allowed, too? The answer is also yes if it explains as much as
    /// the variable that was added, or if it depends exactly on those that were added. Then a choice may be repeated
    /// without need.
    fn would_add(&self, corr: ArrayView2<f64>, other: usize) -> bool {
        let (mut covariance, mut variance) = (corr[[self.target, other]], 1.0);
        let explains_enough =
            |covariance: f64, variance: f64, limit: f64| covariance * covariance >= limit * variance * (1.0 - TIE);
        let mut covariances = Vec::with_capacity(self.steps.len());
        for step in &self.steps {
            if explains_enough(covariance, variance, step.explained) {
                return true;
            }
            let explained: f64 = step.covariances.iter().zip(&covariances).map(|(a, b)| a * b).sum();
            let with_step = (corr[[step.variable, other]] - explained) / step.deviation;
            covariance -= step.weight * with_step;
            variance -= with_step * with_step;
            covariances.push(with_step);
        }
        explains_enough(covariance, variance, self.last_limit)
    }

    fn has_added(&self, other: usize) -> bool {
        self.steps.iter().any(|step| step.variable == other)
    }
}

struct Search<'a> {
    corr: ArrayView2<'a, f64>,
    num_samples: f64,
    /// What each parent costs.
    price: f64,
    order: Vec<usize>,
    choices: Vec<Choice>,
}

impl Search<'_> {
    /// Choose the parents of `target` among the `allowed` variables.
    fn choose(&self, target: usize, allowed: impl IntoIterator<Item = usize>) -> Choice {
        let values = self.corr.to_slice().expect("the caller has checked that it is contiguous");
        let mut variance = vec![0.0; self.corr.nrows()];
        allowed.into_iter().for_each(|v| variance[v] = 1.0);
        let mut conditional = Conditional::new(values, target, variance);

        // the BIC improves if the squared partial correlation is larger than this
        let critical = 1.0 - (-self.price / self.num_samples).exp();
        let mut steps = Vec::new();
        let last_limit = loop {
            let limit = critical * conditional.target_variance;
            let (variable, explained) = conditional.strongest;
            if explained <= limit || conditional.target_variance <= MIN_VARIANCE {
                break limit;
            }
            let deviation = conditional.variance[variable].sqrt();
            let weight = conditional.covariance[variable] / deviation;
            let covariances = conditional.directions.iter().map(|direction| direction[variable]).collect();
            steps.push(Step { variable, explained, deviation, weight, covariances });
            conditional.choose(values, variable);
        };

        let mut parents = steps.iter().map(|step| step.variable).collect();
        drop_weak(self.corr, target, &mut parents, &vec![critical.sqrt(); steps.len()]);
        let score = self.num_samples * self.unexplained(target, &parents).ln() + self.price * parents.len() as f64;
        Choice { target, steps, last_limit, parents, score }
    }

    fn unexplained(&self, target: usize, parents: &[usize]) -> f64 {
        let mut block = Block::new(self.corr, &[&[target], parents].concat());
        (1..=parents.len()).for_each(|k| _ = block.sweep(k)); // leaves out those that depend on the ones before
        block.get(0, 0).max(MIN_VARIANCE)
    }

    /// Move `v` to its best place in the order. Returns whether that is another place than now.
    fn move_to_best_place(&mut self, v: usize) -> bool {
        let place = self.order.iter().position(|&u| u == v).expect("the order has all variables");
        self.order.remove(place);

        // the choice of each other variable if v is on the other side of it, if that is different
        let other_choice = |(i, &u): (usize, &usize)| {
            let before = self.order[..i].iter().copied();
            if i < place {
                self.choices[u].would_add(self.corr, v).then(|| self.choose(u, before.chain([v])))
            } else {
                self.choices[u].has_added(v).then(|| self.choose(u, before))
            }
        };
        let other_choices: Vec<Option<Choice>> = self.order.iter().enumerate().map(other_choice).collect();
        let difference = |i: usize| {
            let choice: Option<&Choice> = other_choices[i].as_ref();
            choice.map_or(0.0, |choice| choice.score - self.choices[self.order[i]].score)
        };

        // how much the score changes if v moves to each place, from the first one on
        let mut own = self.choose(v, []);
        let mut change = own.score - self.choices[v].score + (0..place).map(difference).sum::<f64>();
        let min_improvement = MIN_IMPROVEMENT * self.num_samples * self.corr.nrows() as f64;
        let (mut best_change, mut best_place) = (0.0, place);
        for i in 0..=self.order.len() {
            if change < best_change - min_improvement {
                (best_change, best_place) = (change, i);
            }
            if i < self.order.len() {
                change += if i < place { -difference(i) } else { difference(i) };
                if own.would_add(self.corr, self.order[i]) {
                    let longer = self.choose(v, self.order[..=i].iter().copied());
                    change += longer.score - own.score;
                    own = longer;
                }
            }
        }

        if best_place != place {
            self.choices[v] = self.choose(v, self.order[..best_place].iter().copied());
            for (i, choice) in other_choices.into_iter().enumerate() {
                if let (true, Some(choice)) = ((i < place) != (i < best_place), choice) {
                    self.choices[self.order[i]] = choice;
                }
            }
        }
        self.order.insert(best_place, v);
        best_place != place
    }
}

/// Returns the score after the search (lower is better), the order, and the parents of each variable. The search starts
/// with `order`. `price` is what each parent costs, in units of twice the log-likelihood.
#[pyfunction]
pub fn search_orders(
    py: Python,
    corr: PyReadonlyArray2<f64>,
    num_samples: usize,
    price: f64,
    order: Vec<usize>,
) -> PyResult<(f64, Vec<usize>, Vec<Vec<usize>>)> {
    corr.as_slice()?;
    let mut search =
        Search { corr: corr.as_array(), num_samples: num_samples as f64, price, order, choices: Vec::new() };
    let mut choices: Vec<Choice> =
        (0..search.order.len()).map(|i| search.choose(search.order[i], search.order[..i].iter().copied())).collect();
    choices.sort_unstable_by_key(|choice| choice.target);
    search.choices = choices;

    let variables = search.order.clone();
    let mut num_in_place = 0; // how many variables in a row did not move
    for &v in variables.iter().cycle() {
        if num_in_place == variables.len() {
            break;
        }
        num_in_place = if search.move_to_best_place(v) { 0 } else { num_in_place + 1 };
        py.check_signals()?; // the user may have pressed Ctrl-C
    }
    let score = search.choices.iter().map(|choice| choice.score).sum();
    Ok((score, search.order, search.choices.into_iter().map(|choice| choice.parents).collect()))
}

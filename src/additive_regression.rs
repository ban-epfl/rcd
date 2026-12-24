//! The CI test `additive_regression`. `rcd/additive_regression.py` explains what it computes, and prepares the data.
//!
//! Every variable is a block of columns. The columns that are tested come first, followed by the ones that are only
//! conditioned on. A test of X and Y given Z needs the covariances of their tested columns given all columns of Z.

use std::ops::Range;

use multiversion::multiversion;
use numpy::ndarray::{Array2, ArrayRef2, ArrayView2, Axis, s};
use numpy::{PyArray2, PyArrayMethods, PyReadonlyArray1, PyReadonlyArray3};
use pyo3::prelude::*;

use crate::discrete::number;
use crate::local_search::subtract_and_scale;
use crate::products::{Part, kernels};
use crate::{f_test, threads};

/// Compare within groups of samples only if the groups have at least this many samples on average.
const MIN_GROUP_SIZE: usize = 5;
/// Maximum number of times that the search for a Markov boundary adds and then removes variables.
const MAX_ROUNDS: usize = 5;
/// The small constant on the diagonal of the correlation matrix is much larger than this, so only rounding errors can
/// make a pivot smaller.
const MIN_PIVOT: f64 = 1e-6;
/// Given columns with smaller pivots are combinations of others, and do not cost a degree of freedom.
const MIN_NEW: f64 = 1e-4;

/// Smaller matrices are not split, and products with fewer multiplications use simple loops.
const MAX_SMALL: usize = 32;
const MIN_LARGE_PRODUCT: usize = MAX_SMALL.pow(3);

/// The sums within groups are computed for this many columns at once.
const COLUMNS_AT_ONCE: usize = 8;

struct Variable {
    columns: Range<usize>,
    /// What has to be predicted, on each of the two scales. Every row is a combination of the tested columns. There is
    /// only one matrix if both scales are the same.
    responses: Vec<Array2<f64>>,
    /// How many of these also have to be predicted by the curves of other variables.
    num_curve_responses: usize,
    /// The number of categories and the category of every sample, for variables that can form groups.
    categories: Option<(usize, Vec<usize>)>,
}

impl Variable {
    fn num_tested(&self) -> usize {
        self.responses[0].ncols()
    }
}

/// All data of the test.
#[derive(Clone, Copy)]
struct Data<'a> {
    variables: &'a [Variable],
    /// One ROW per column.
    columns: ArrayView2<'a, f64>,
    corr: ArrayView2<'a, f64>,
}

impl Data<'_> {
    fn values(&self, column: usize) -> &[f64] {
        self.columns.row(column).to_slice().expect("the rows are contiguous")
    }

    /// Divide the samples by their combination of categories, if the combinations occur often enough. For fewer than two
    /// variables this is not needed, because their blocks already tell the groups apart.
    fn groups(&self, variables: &[usize]) -> Option<(Vec<u32>, usize)> {
        let mut categories = variables.iter().filter_map(|&v| self.variables[v].categories.as_ref()).peekable();
        let (num_categories, first) = categories.next()?;
        categories.peek()?;
        let (mut groups, mut num_groups) = number(first.iter().copied(), *num_categories);
        for (num_categories, categories) in categories {
            let codes =
                groups.iter().zip(categories).map(|(&group, category)| group as usize * num_categories + category);
            (groups, num_groups) = number(codes, num_groups * num_categories);
        }
        (num_groups * MIN_GROUP_SIZE <= groups.len()).then_some((groups, num_groups))
    }
}

/// The covariances that are needed to test one variable, the target, with others, given the variables chosen so far.
///
/// The parts of the given columns that are not explained by the ones before are called directions. They are
/// uncorrelated and have variance one, so each of them reduces a covariance by a product.
struct Conditional<'a> {
    data: Data<'a>,
    given: Vec<usize>,
    /// Residual degrees of freedom of a regression on the given variables.
    dof: f64,
    /// All variables that this is about, the target first, and where each of them starts in the vectors below.
    variables: Vec<usize>,
    starts: Vec<usize>,
    /// The columns of these variables.
    columns: Vec<usize>,
    /// The covariances of each direction with all columns.
    directions: Vec<Vec<f64>>,
    /// The covariances of each tested column of the target with all columns.
    with_target: Vec<Vec<f64>>,
    /// The covariances of the tested columns of each variable with each other.
    within: Vec<Array2<f64>>,
}

impl<'a> Conditional<'a> {
    /// `given` has to be a part of `variables`.
    fn new(data: Data<'a>, variables: Vec<usize>, given: &[usize]) -> Self {
        let blocks = variables.iter().map(|&v| &data.variables[v]);
        let starts = blocks.clone().scan(0, |end, block| Some(std::mem::replace(end, *end + block.columns.len())));
        let within = blocks.clone().map(|block| {
            let tested = block.columns.start..block.columns.start + block.num_tested();
            data.corr.slice(s![tested.clone(), tested]).to_owned()
        });
        let mut conditional = Conditional {
            data,
            given: Vec::new(),
            dof: data.columns.ncols() as f64 - 1.0,
            starts: starts.collect(),
            within: within.collect(),
            columns: blocks.flat_map(|block| block.columns.clone()).collect(),
            variables,
            directions: Vec::new(),
            with_target: Vec::new(),
        };
        let target = &data.variables[conditional.variables[0]];
        conditional.with_target =
            target.columns.clone().take(target.num_tested()).map(|a| conditional.covariances(a)).collect();

        let groups = data.groups(given);
        if let Some((groups, num_groups)) = &groups {
            conditional.choose_groups(groups, *num_groups);
        }
        for &v in given {
            conditional.given.push(v);
            if groups.is_none() || data.variables[v].categories.is_none() {
                conditional.choose_block(v);
            }
        }
        conditional
    }

    fn choose(&mut self, v: usize) {
        let forms_groups = |v: &usize| self.data.variables[*v].categories.is_some();
        if forms_groups(&v) && self.given.iter().any(forms_groups) {
            *self = Self::new(self.data, std::mem::take(&mut self.variables), &[&self.given[..], &[v]].concat());
        } else {
            self.given.push(v);
            self.choose_block(v);
        }
    }

    /// The covariances of a column with all columns, given nothing.
    fn covariances(&self, column: usize) -> Vec<f64> {
        let row = self.data.corr.row(column);
        self.columns.iter().map(|&other| row[other]).collect()
    }

    /// Condition on one indicator per group.
    fn choose_groups(&mut self, groups: &[u32], num_groups: usize) {
        let mut counts = vec![0.0; num_groups];
        groups.iter().for_each(|&group| counts[group as usize] += 1.0);
        let mut directions = vec![vec![0.0; self.columns.len()]; num_groups];
        let mut sums = vec![[0.0; COLUMNS_AT_ONCE]; num_groups];
        for (i, columns) in self.columns.chunks(COLUMNS_AT_ONCE).enumerate() {
            let values: Vec<&[f64]> = columns.iter().map(|&column| self.data.values(column)).collect();
            sums.fill([0.0; COLUMNS_AT_ONCE]);
            for (sample, &group) in groups.iter().enumerate() {
                sums[group as usize].iter_mut().zip(&values).for_each(|(sum, values)| *sum += values[sample]);
            }
            for ((direction, sums), count) in directions.iter_mut().zip(&sums).zip(&counts) {
                let direction = &mut direction[i * COLUMNS_AT_ONCE..];
                let scale = 1.0 / (count * groups.len() as f64).sqrt();
                direction.iter_mut().zip(sums).for_each(|(d, sum)| *d = sum * scale);
            }
        }
        self.dof -= num_groups as f64 - 1.0;
        self.directions = directions;
        self.update(0);
    }

    /// Condition on all columns of a variable.
    fn choose_block(&mut self, v: usize) {
        let start = self.starts[self.variables.iter().position(|&w| w == v).expect("it is one of the variables")];
        let num_before = self.directions.len();
        for position in start..start + self.data.variables[v].columns.len() {
            let mut direction = self.covariances(self.columns[position]);
            let explained: f64 = self.directions.iter().map(|direction| direction[position].powi(2)).sum();
            let pivot = (direction[position] - explained).max(0.0).sqrt().max(MIN_PIVOT);
            subtract_and_scale(&mut direction, &self.directions, position, 1.0 / pivot);
            if pivot > MIN_NEW {
                self.dof -= 1.0;
            }
            self.directions.push(direction);
        }
        self.update(num_before);
    }

    /// Condition the covariances of the tested columns on the directions from number `first` on.
    fn update(&mut self, first: usize) {
        let directions = &self.directions[first..];
        for (position, covariances) in self.with_target.iter_mut().enumerate() {
            subtract_and_scale(covariances, directions, position, 1.0);
        }
        for (covariances, &start) in self.within.iter_mut().zip(&self.starts) {
            let size = covariances.nrows();
            if directions.len() * size * size >= MIN_LARGE_PRODUCT {
                let directions = Array2::from_shape_fn((directions.len(), size), |(i, a)| directions[i][start + a]);
                *covariances -= &product(&directions.t(), &directions);
            } else {
                subtract_products(covariances, directions, start);
            }
        }
    }

    /// The logarithms of the p-values of the target and some variables, given by their positions in `self.variables`.
    fn log_p_values(&self, others: impl Iterator<Item = usize>) -> Vec<f64> {
        let x = Side::new(&self.data.variables[self.variables[0]], &self.within[0]);
        let log_p_value = |i: usize| {
            let y = Side::new(&self.data.variables[self.variables[i]], &self.within[i]);
            let shape = (x.variable.num_tested(), y.variable.num_tested());
            let cross = Array2::from_shape_fn(shape, |(a, b)| self.with_target[a][self.starts[i] + b]);
            log_p_value(&x, &y, &cross, self.dof)
        };
        others.map(log_p_value).collect()
    }
}

/// Subtract the products of the part of each direction from `start` on with itself.
#[multiversion(targets = "simd")]
fn subtract_products(covariances: &mut Array2<f64>, directions: &[Vec<f64>], start: usize) {
    let size = covariances.nrows();
    for direction in directions {
        let direction = &direction[start..start + size];
        for (mut row, weight) in covariances.rows_mut().into_iter().zip(direction) {
            row.iter_mut().zip(direction).for_each(|(covariance, d)| *covariance -= weight * d);
        }
    }
}

/// X or Y, given Z.
struct Side<'a> {
    variable: &'a Variable,
    /// Cholesky factor of the covariance matrix of the tested columns.
    factor: Array2<f64>,
    scales: Vec<Responses<'a>>,
}

/// The responses of a variable on one scale, given Z.
struct Responses<'a> {
    /// The combinations of the tested columns.
    weights: &'a Array2<f64>,
    covariance: Array2<f64>,
    factor: Array2<f64>,
}

impl<'a> Side<'a> {
    fn new(variable: &'a Variable, covariance: &Array2<f64>) -> Self {
        let on_scale = |weights: &'a Array2<f64>| {
            let covariance = product(weights, &product(weights, covariance).t());
            Responses { weights, factor: cholesky_factor(&covariance), covariance }
        };
        let scales = variable.responses.iter().map(on_scale).collect();
        Side { variable, factor: cholesky_factor(covariance), scales }
    }

    fn on_scale(&self, scale: usize) -> &Responses<'a> {
        self.scales.get(scale).unwrap_or(&self.scales[0])
    }
}

/// The logarithm of the p-value of X and Y. `cross` has the covariances of their tested columns. There are three
/// questions: are their responses related, does the rest of the block of X help to predict the responses of Y, and does
/// the rest of the block of Y help to predict the responses of X?
fn log_p_value(x: &Side, y: &Side, cross: &Array2<f64>, dof: f64) -> f64 {
    let on_scale = |scale: usize| {
        let (x_responses, y_responses) = (x.on_scale(scale), y.on_scale(scale));
        // covariances of the responses of one side with the columns of the other one, and with its responses
        let (from_y, from_x) = (product(x_responses.weights, cross), product(y_responses.weights, &cross.t()));
        let between = product(y_responses.weights, &from_y.t());
        let (num_x, num_y) = (x_responses.weights.nrows(), y_responses.weights.nrows());

        let y_given_x = unexplained(&y_responses.covariance, &x_responses.factor, between.clone());
        let log_unexplained = log_determinant(&cholesky_factor(&y_given_x)) - log_determinant(&y_responses.factor);
        let mut log_p_values = vec![f_test::log_p_value(log_unexplained, num_x, num_y, dof)];

        let mut test_curves = |x: &Side, y: &Side, from_x: Array2<f64>, between: Array2<f64>| {
            let (x_responses, y_responses) = (x.on_scale(scale), y.on_scale(scale));
            let num_responses = x_responses.weights.nrows();
            let num_more = x.variable.num_tested() - num_responses;
            let num_curves = y.variable.num_curve_responses;
            if num_more > 0 && num_curves > 0 {
                let given_responses = unexplained(&y_responses.covariance, &x_responses.factor, between);
                let given_all = unexplained(&y_responses.covariance, &x.factor, from_x);
                let first = |covariance: Array2<f64>| covariance.slice(s![..num_curves, ..num_curves]).to_owned();
                let [before, after] =
                    [given_responses, given_all].map(|c| log_determinant(&cholesky_factor(&first(c))));
                let dof = dof - num_responses as f64;
                log_p_values.push(f_test::log_p_value(after - before, num_more, num_curves, dof));
            }
        };
        let between_transposed = between.t().to_owned();
        test_curves(x, y, from_x, between);
        test_curves(y, x, from_y, between_transposed);
        f_test::combine(&log_p_values)
    };
    (0..x.scales.len().max(y.scales.len())).map(on_scale).fold(f64::NEG_INFINITY, f64::max)
}

/// The matrix product.
fn product(a: &ArrayRef2<f64>, b: &ArrayRef2<f64>) -> Array2<f64> {
    let mut product = Array2::zeros((a.nrows(), b.ncols()));
    if a.len() * b.ncols() >= MIN_LARGE_PRODUCT {
        let part = |matrix: &mut Array2<f64>| Part::all(matrix.as_mut_ptr(), matrix.nrows(), matrix.ncols());
        let (mut left, mut right) = (a.t().as_standard_layout().into_owned(), b.as_standard_layout().into_owned());
        // SAFETY: only this thread uses these matrices
        unsafe { kernels()[0].add_product(part(&mut product), 1.0, part(&mut left), part(&mut right)) };
        return product;
    }
    for (mut row, weights) in product.rows_mut().into_iter().zip(a.rows()) {
        for (weight, b) in weights.iter().zip(b.rows()) {
            row.scaled_add(*weight, &b);
        }
    }
    product
}

/// Turns the lower triangle of a covariance matrix into its Cholesky factor. The upper triangle has no meaning.
fn cholesky(matrix: &mut ArrayRef2<f64>) {
    let size = matrix.nrows();
    if size > MAX_SMALL {
        let half = size / 2;
        let (mut above, mut below) = matrix.view_mut().split_at(Axis(0), half);
        let mut first = above.slice_mut(s![.., ..half]);
        cholesky(&mut first);
        let (mut left, mut rest) = below.view_mut().split_at(Axis(1), half);
        solve(&first, &mut left);
        rest -= &product(&left, &left.t());
        return cholesky(&mut rest);
    }
    for i in 0..size {
        for j in 0..=i {
            let explained: f64 = (0..j).map(|k| matrix[[i, k]] * matrix[[j, k]]).sum();
            let rest = matrix[[i, j]] - explained;
            matrix[[i, j]] = if i == j { rest.max(0.0).sqrt().max(MIN_PIVOT) } else { rest / matrix[[j, j]] };
        }
    }
}

/// Multiply `rows` with the inverse of the transposed Cholesky factor from the right.
fn solve(factor: &ArrayRef2<f64>, rows: &mut ArrayRef2<f64>) {
    let size = factor.nrows();
    if size > MAX_SMALL {
        let half = size / 2;
        let (mut left, mut right) = rows.view_mut().split_at(Axis(1), half);
        solve(&factor.slice(s![..half, ..half]), &mut left);
        right -= &product(&left, &factor.slice(s![half.., ..half]).t());
        return solve(&factor.slice(s![half.., half..]), &mut right);
    }
    for mut row in rows.rows_mut() {
        for j in 0..size {
            let explained: f64 = (0..j).map(|k| factor[[j, k]] * row[k]).sum();
            row[j] = (row[j] - explained) / factor[[j, j]];
        }
    }
}

fn cholesky_factor(covariance: &Array2<f64>) -> Array2<f64> {
    let mut factor = covariance.clone();
    cholesky(&mut factor);
    factor
}

/// The covariance matrix of the responses given the predictors. `factor` is the Cholesky factor of the covariance matrix
/// of the predictors, and `cross` has one row per response and one column per predictor.
fn unexplained(covariance: &Array2<f64>, factor: &Array2<f64>, mut cross: Array2<f64>) -> Array2<f64> {
    solve(factor, &mut cross);
    covariance - product(&cross, &cross.t())
}

/// The logarithm of the determinant of a covariance matrix, given its Cholesky factor.
fn log_determinant(factor: &Array2<f64>) -> f64 {
    2.0 * factor.diag().iter().map(|pivot| pivot.ln()).sum::<f64>()
}

/// Search for the Markov boundary of `target` among `variables`, by the rules of `compute_mb_gaussian_local`. Returns
/// the boundary, and all variables that were in it at some point.
fn search(
    data: Data,
    target: usize,
    variables: &[usize],
    log_add_level: f64,
    log_keep_level: f64,
) -> (Vec<usize>, Vec<usize>) {
    let (mut boundary, mut ever_chosen): (Vec<usize>, Vec<usize>) = (Vec::new(), Vec::new());
    let mut candidates = vec![target];
    candidates.extend(variables.iter().filter(|&&v| v != target));
    for _ in 0..MAX_ROUNDS {
        let before = boundary.clone();
        let mut conditional = Conditional::new(data, candidates.clone(), &boundary);
        loop {
            let others: Vec<usize> = (1..candidates.len()).filter(|&i| !boundary.contains(&candidates[i])).collect();
            let log_p_values = conditional.log_p_values(others.iter().copied());
            match (0..others.len()).min_by(|&i, &j| log_p_values[i].total_cmp(&log_p_values[j])) {
                Some(best) if log_p_values[best] < log_add_level => {
                    conditional.choose(candidates[others[best]]);
                    boundary.push(candidates[others[best]]);
                    ever_chosen.push(candidates[others[best]]);
                }
                _ => break,
            }
        }
        let num_added = boundary.len();
        while !boundary.is_empty() {
            let log_p_value = |&v: &usize| {
                let others: Vec<usize> = boundary.iter().copied().filter(|&w| w != v).collect();
                Conditional::new(data, [&[target, v], &others[..]].concat(), &others).log_p_values(1..2)[0]
            };
            let log_p_values: Vec<f64> = boundary.iter().map(log_p_value).collect();
            let by_p_value = |&i: &usize, &j: &usize| log_p_values[i].total_cmp(&log_p_values[j]);
            // the first one of equally weak variables
            let weakest = (0..boundary.len()).rev().max_by(by_p_value).expect("the boundary is not empty");
            if log_p_values[weakest] < log_keep_level {
                break;
            }
            boundary.remove(weakest);
        }
        // if nothing was removed, the next round would do the last tests again
        if boundary.len() == num_added || boundary.len() == before.len() && before.iter().all(|v| boundary.contains(v))
        {
            break;
        }
    }
    (boundary, ever_chosen)
}

type PreparedVariable<'a> = (usize, PyReadonlyArray3<'a, f64>, usize, Option<PyReadonlyArray1<'a, i64>>);

#[pyclass(frozen)]
pub struct AdditiveRegression {
    variables: Vec<Variable>,
    columns: Py<PyArray2<f64>>,
    corr: Py<PyArray2<f64>>,
}

impl AdditiveRegression {
    fn with_data<T>(&self, py: Python, work: impl FnOnce(Data) -> T) -> T {
        let (columns, corr) = (self.columns.bind(py).readonly(), self.corr.bind(py).readonly());
        work(Data { variables: &self.variables, columns: columns.as_array(), corr: corr.as_array() })
    }
}

#[pymethods]
impl AdditiveRegression {
    /// `columns` has one ROW for each column of the blocks, with mean 0 and variance 1. `corr` is the correlation matrix.
    /// Each of `variables` has the number of columns in its block, the responses on each scale with one row per
    /// response, the number of responses for the curves of other variables, and its categories.
    #[new]
    fn new(columns: Py<PyArray2<f64>>, corr: Py<PyArray2<f64>>, variables: Vec<PreparedVariable>) -> Self {
        let mut end = 0;
        let variable = |(num_columns, responses, num_curve_responses, categories): PreparedVariable| {
            let start = end;
            end += num_columns;
            let codes = categories.map(|codes| codes.as_array().iter().map(|&code| code as usize).collect::<Vec<_>>());
            Variable {
                columns: start..end,
                responses: responses.as_array().outer_iter().map(|weights| weights.to_owned()).collect(),
                num_curve_responses,
                categories: codes.map(|codes| (codes.iter().max().map_or(0, |largest| largest + 1), codes)),
            }
        };
        AdditiveRegression { variables: variables.into_iter().map(variable).collect(), columns, corr }
    }

    /// The logarithms of the p-values of `x` and each of the other variables.
    fn log_p_values(&self, py: Python, x: usize, others: Vec<usize>, given: Vec<usize>) -> Vec<f64> {
        self.with_data(py, |data| {
            let variables = [&[x], &others[..], &given[..]].concat();
            Conditional::new(data, variables, &given).log_p_values(1..=others.len())
        })
    }

    /// Search for the Markov boundary of each target when only `variables` exist. Returns the boundary, and all
    /// variables that were in it at some point.
    fn search_markov_boundaries(
        &self,
        py: Python,
        targets: Vec<usize>,
        variables: Vec<usize>,
        log_add_level: f64,
        log_keep_level: f64,
    ) -> PyResult<Vec<(Vec<usize>, Vec<usize>)>> {
        let mut results = vec![(Vec::new(), Vec::new()); targets.len()];
        self.with_data(py, |data| {
            py.detach(|| {
                threads::for_each_interruptible(targets.iter().zip(&mut results), |(&target, result)| {
                    *result = search(data, target, &variables, log_add_level, log_keep_level);
                })
            })
        })?;
        Ok(results)
    }
}

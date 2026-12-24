//! Power divergence tests of conditional independence for discrete data.

use std::collections::{HashMap, HashSet};
use std::sync::Mutex;

use itertools::Itertools;
use numpy::{PyArray1, PyReadonlyArray2};
use pyo3::prelude::*;

/// A variable, with its values numbered from 0 on.
pub struct Column {
    pub values: Vec<u8>,
    pub num_values: usize,
}

/// Data with one column per variable. Each row stands for `weights[row]` equal samples.
pub struct Table {
    pub columns: Vec<Column>,
    pub weights: Vec<u32>,
}

/// The rows of a table, divided by their values of some variables.
pub struct Strata {
    /// Stratum of each row.
    pub of_row: Vec<u32>,
    /// All strata have smaller numbers than this. Some may be empty.
    pub num: usize,
}

impl Strata {
    fn divide(&mut self, column: &Column) {
        let codes = self.of_row.iter().zip(&column.values);
        let codes = codes.map(|(&stratum, &value)| stratum as usize * column.num_values + value as usize);
        self.num *= column.num_values;
        if self.num <= self.of_row.len() {
            self.of_row = codes.map(|code| code as u32).collect();
        } else {
            (self.of_row, self.num) = number(codes, self.num);
        }
    }

    /// Give new numbers from 0 on to the strata that are not empty, in the order of their first rows.
    fn drop_empty(&mut self) {
        (self.of_row, self.num) = number(self.of_row.iter().map(|&stratum| stratum as usize), self.num);
    }
}

/// Number the different `codes` in the order in which they occur. Returns the numbers and how many there are.
pub fn number(codes: impl ExactSizeIterator<Item = usize>, num_codes: usize) -> (Vec<u32>, usize) {
    let mut num = 0;
    let mut next = || {
        num += 1;
        num - 1
    };
    let numbers = if num_codes <= 16 * codes.len() {
        let mut known = vec![u32::MAX; num_codes];
        let mut look_up = |code: usize| {
            if known[code] == u32::MAX {
                known[code] = next();
            }
            known[code]
        };
        codes.map(&mut look_up).collect()
    } else {
        let mut known = HashMap::new();
        codes.map(|code| *known.entry(code).or_insert_with(&mut next)).collect()
    };
    (numbers, num as usize)
}

impl Table {
    pub fn strata(&self, given: &[usize]) -> Strata {
        let mut strata = Strata { of_row: vec![0; self.weights.len()], num: 1 };
        given.iter().for_each(|&v| strata.divide(&self.columns[v]));
        strata
    }

    /// A table with only `variables`, in which all rows are different. It is often much smaller, and gives the same
    /// results.
    pub fn distinct_rows(&self, variables: &[usize]) -> Table {
        let mut strata = self.strata(variables);
        strata.drop_empty();
        let mut first_rows = Vec::with_capacity(strata.num);
        let mut weights = vec![0; strata.num];
        for (row, &stratum) in strata.of_row.iter().enumerate() {
            if stratum as usize == first_rows.len() {
                first_rows.push(row);
            }
            weights[stratum as usize] += self.weights[row];
        }
        let columns = variables.iter().map(|&v| &self.columns[v]).map(|column| Column {
            values: first_rows.iter().map(|&row| column.values[row]).collect(),
            num_values: column.num_values,
        });
        Table { columns: columns.collect(), weights }
    }

    /// Sum of the statistics and of the degrees of freedom of the contingency tables of x and y in all strata.
    pub fn score(&self, x: usize, y: usize, strata: &Strata, lambda: f64) -> Score {
        let mut tables = ContingencyTables::new(lambda);
        let (x, y) = (&self.columns[x], &self.columns[y]);
        let num_cells = x.num_values * y.num_values;
        let cell = |row: usize| x.values[row] as usize * y.num_values + y.values[row] as usize;
        tables.start(x.num_values, y.num_values);

        if strata.num * num_cells <= 8 * self.weights.len().max(512) {
            let mut counts = vec![0; strata.num * num_cells];
            for (row, (&stratum, weight)) in strata.of_row.iter().zip(&self.weights).enumerate() {
                counts[stratum as usize * num_cells + cell(row)] += weight;
            }
            counts.chunks_exact(num_cells).for_each(|counts| tables.add(counts));
            return tables.score;
        }

        // that table would be huge and almost empty, so go through the strata one by one
        let mut ends = vec![0; strata.num + 1];
        strata.of_row.iter().for_each(|&stratum| ends[stratum as usize + 1] += 1);
        (0..strata.num).for_each(|stratum| ends[stratum + 1] += ends[stratum]);
        let mut rows = vec![0; self.weights.len()];
        for (row, &stratum) in strata.of_row.iter().enumerate() {
            rows[ends[stratum as usize]] = row;
            ends[stratum as usize] += 1;
        }
        let mut start = 0;
        let mut counts = vec![0; num_cells];
        for &end in &ends[..strata.num] {
            // a single row has no degrees of freedom
            if end - start > 1 {
                rows[start..end].iter().for_each(|&row| counts[cell(row)] += self.weights[row]);
                tables.add(&counts);
                counts.fill(0);
            }
            start = end;
        }
        tables.score
    }
}

/// Result of a test.
#[derive(Clone, Copy, Default)]
pub struct Score {
    pub statistic: f64,
    pub dof: usize,
}

/// Computes the score of one test after the other.
pub struct ContingencyTables {
    pub score: Score,
    /// Selects the statistic, see `scipy.stats.power_divergence`.
    lambda: f64,
    x_counts: Vec<u32>,
    y_counts: Vec<u32>,
}

impl ContingencyTables {
    pub fn new(lambda: f64) -> ContingencyTables {
        ContingencyTables { score: Score::default(), lambda, x_counts: Vec::new(), y_counts: Vec::new() }
    }

    /// Start a test of two variables with these numbers of values.
    pub fn start(&mut self, num_x: usize, num_y: usize) {
        self.score = Score::default();
        self.x_counts.resize(num_x, 0);
        self.y_counts.resize(num_y, 0);
    }

    /// Add the table of one stratum, with one row per value of x.
    pub fn add(&mut self, counts: &[u32]) {
        self.y_counts.fill(0);
        for (x_count, row) in self.x_counts.iter_mut().zip(counts.chunks_exact(self.y_counts.len())) {
            *x_count = row.iter().sum();
            self.y_counts.iter_mut().zip(row).for_each(|(y_count, count)| *y_count += count);
        }
        // values that do not occur do not count for the degrees of freedom
        let num_occurring = |counts: &[u32]| counts.iter().filter(|&&count| count > 0).count();
        let (num_x, num_y) = (num_occurring(&self.x_counts), num_occurring(&self.y_counts));
        if num_x < 2 || num_y < 2 {
            return;
        }
        self.score.dof += (num_x - 1) * (num_y - 1);

        let total: u32 = self.x_counts.iter().sum();
        for (&x_count, row) in self.x_counts.iter().zip(counts.chunks_exact(self.y_counts.len())) {
            let share = x_count as f64 / total as f64;
            for (&y_count, &count) in self.y_counts.iter().zip(row) {
                if x_count > 0 && y_count > 0 {
                    self.score.statistic += divergence(count as f64, share * y_count as f64, self.lambda);
                }
            }
        }
    }
}

/// What one cell of a contingency table adds to the statistic.
#[inline(always)]
fn divergence(observed: f64, expected: f64, lambda: f64) -> f64 {
    if lambda == 1.0 {
        (observed - expected).powi(2) / expected
    } else if observed == 0.0 {
        if lambda > -1.0 { 0.0 } else { f64::INFINITY }
    } else if lambda == 0.0 {
        2.0 * observed * (observed / expected).ln()
    } else if lambda == -1.0 {
        2.0 * expected * (expected / observed).ln()
    } else {
        2.0 * observed * ((observed / expected).powf(lambda) - 1.0) / (lambda * (lambda + 1.0))
    }
}

/// A power divergence test, together with the data. See `rcd.prepared_ci_test.PreparedCiTest` for the questions.
#[pyclass]
pub struct PowerDivergenceTest {
    table: Table,
    lambda: f64,
    /// Python function that maps degrees of freedom to the largest statistic that counts as independent.
    critical_value: Py<PyAny>,
    known_critical_values: Mutex<HashMap<usize, f64>>,
}

impl PowerDivergenceTest {
    fn test(&self, py: Python, table: &Table, x: usize, y: usize, given: &[usize]) -> PyResult<bool> {
        // many tests can take long in total, and the user may have pressed Ctrl-C
        py.check_signals()?;
        let Score { statistic, dof } = table.score(x, y, &table.strata(given), self.lambda);
        Ok(dof == 0 || statistic <= self.critical_value(py, dof)?)
    }

    fn critical_value(&self, py: Python, dof: usize) -> PyResult<f64> {
        if let Some(&value) = self.known_critical_values.lock().unwrap().get(&dof) {
            return Ok(value);
        }
        let value = self.critical_value.call1(py, (dof,))?.extract(py)?;
        self.known_critical_values.lock().unwrap().insert(dof, value);
        Ok(value)
    }
}

/// The numbers `0..end` without those in `left_out`.
fn without(end: usize, left_out: &[usize]) -> Vec<usize> {
    (0..end).filter(|i| !left_out.contains(i)).collect()
}

#[pymethods]
impl PowerDivergenceTest {
    /// `values` has one ROW per variable, with its values numbered from 0 on.
    #[new]
    fn new(values: PyReadonlyArray2<u8>, lambda: f64, critical_value: Py<PyAny>) -> Self {
        let table = Table::new(values);
        PowerDivergenceTest { table, lambda, critical_value, known_critical_values: Mutex::default() }
    }

    fn is_independent(&self, py: Python, x: usize, y: usize, cond_set: Vec<usize>) -> PyResult<bool> {
        self.test(py, &self.table, x, y, &cond_set)
    }

    fn any_independent(&self, py: Python, variables: Vec<usize>, given: Vec<usize>) -> PyResult<bool> {
        let all = [&variables[..], &given[..]].concat();
        let table = self.table.distinct_rows(&all);
        for [y, z] in (0..variables.len()).array_combinations() {
            if self.test(py, &table, y, z, &without(all.len(), &[y, z]))? {
                return Ok(true);
            }
        }
        Ok(false)
    }

    fn find_co_parents(
        &self,
        py: Python,
        x: usize,
        mb: Vec<usize>,
        num_left_out: usize,
    ) -> PyResult<HashMap<usize, HashSet<usize>>> {
        // in this table, x comes after its Markov boundary
        let table = self.table.distinct_rows(&[&mb[..], &[x]].concat());
        let mut sep_sets = HashMap::new();
        for left_out in (0..mb.len()).combinations(num_left_out) {
            for y in without(mb.len(), &left_out) {
                let cond_set = without(mb.len(), &[&left_out[..], &[y]].concat());
                if !sep_sets.contains_key(&mb[y]) && self.test(py, &table, mb.len(), y, &cond_set)? {
                    sep_sets.insert(mb[y], cond_set.into_iter().map(|v| mb[v]).collect());
                }
            }
        }
        Ok(sep_sets)
    }

    fn find_sep_set(
        &self,
        py: Python,
        x: usize,
        y: usize,
        candidates: Vec<usize>,
        given: Vec<usize>,
    ) -> PyResult<Option<HashSet<usize>>> {
        if self.test(py, &self.table, x, y, &given)? {
            return Ok(Some(HashSet::new()));
        }
        let table = self.table.distinct_rows(&[&candidates[..], &given[..], &[x, y]].concat());
        let end = candidates.len() + given.len();
        for size in 1..=candidates.len() {
            for subset in (0..candidates.len()).combinations(size) {
                let cond_set: Vec<usize> = subset.iter().copied().chain(candidates.len()..end).collect();
                if self.test(py, &table, end, end + 1, &cond_set)? {
                    return Ok(Some(subset.into_iter().map(|i| candidates[i]).collect()));
                }
            }
        }
        Ok(None)
    }

    /// For each of `candidates`, the statistic of the G-test of independence from `x` given the variables `given`.
    fn g_statistics<'py>(
        &self,
        py: Python<'py>,
        x: usize,
        given: Vec<usize>,
        candidates: Vec<usize>,
    ) -> Bound<'py, PyArray1<f64>> {
        let strata = self.table.strata(&given);
        let statistic = |y| self.table.score(x, y, &strata, 0.0).statistic;
        PyArray1::from_iter(py, candidates.into_iter().map(statistic))
    }
}

impl Table {
    /// `values` has one ROW per variable, with its values numbered from 0 on.
    pub fn new(values: PyReadonlyArray2<u8>) -> Table {
        let values = values.as_array();
        let columns = values.rows().into_iter().map(|row| Column {
            values: row.to_vec(),
            num_values: row.iter().max().map_or(0, |&largest| largest as usize + 1),
        });
        Table { columns: columns.collect(), weights: vec![1; values.ncols()] }
    }
}

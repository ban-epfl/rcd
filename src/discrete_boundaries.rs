//! Markov boundaries of discrete data by local search.
//!
//! For each variable, the target, this is forward-backward selection with early dropping (Borboudakis and Tsamardinos,
//! JMLR 2019). Add the variable with the strongest dependence given those already chosen, and drop for good all
//! variables that are independent. This finds the neighbors, and a second run finds the co-parents. It only has to look
//! at neighbors of neighbors.

use numpy::PyReadonlyArray2;
use pyo3::prelude::*;

use crate::discrete::{ContingencyTables, Score, Table};
use crate::threads;

/// Lambda of the G-test.
const G_TEST: f64 = 0.0;
/// In the second run, tests with fewer samples than this per degree of freedom do not count.
const MIN_SAMPLES_PER_DOF: usize = 20;
/// Contingency tables with at most this many cells are counted with bitsets.
const MAX_CELLS_FOR_BITSETS: usize = 128;

/// A set of rows. Counting the common rows of two sets takes one instruction for 64 to 512 rows.
type Bitset = Vec<u64>;

fn bitset(num_rows: usize, rows: impl Iterator<Item = usize>) -> Bitset {
    let mut bits = vec![0; num_rows.div_ceil(64)];
    rows.for_each(|row| bits[row / 64] |= 1 << (row % 64));
    bits
}

#[multiversion::multiversion(targets("x86_64+avx512f+avx512vpopcntdq", "x86_64+avx2+popcnt", "x86_64+popcnt"))]
fn count_common(a: &[u64], b: &[u64]) -> u32 {
    a.iter().zip(b).map(|(a, b)| (a & b).count_ones()).sum()
}

/// A data set, prepared for these searches.
#[pyclass]
pub struct DiscreteBoundarySearch {
    table: Table,
    /// For each variable, the rows with each of its values. Empty for variables with many values.
    rows_with_value: Vec<Vec<Bitset>>,
    /// Smallest strength of a significant dependence.
    critical: f64,
}

/// The normal quantile with the same p-value as this chi-squared statistic, by the approximation of
/// Barndorff-Nielsen. For all p-values below 0.01, the relative error of the p-value is at most 16%.
fn strength(score: Score) -> f64 {
    let (statistic, dof) = (score.statistic, score.dof as f64);
    // close to the degrees of freedom the p-value is large, and the formula is inaccurate
    if statistic <= 1.001 * dof {
        return 0.0;
    }
    let root = (statistic - dof - dof * (statistic / dof).ln()).sqrt();
    root + ((statistic - dof) / (2.0 * dof).sqrt() / root).ln() / root
}

impl DiscreteBoundarySearch {
    fn from_table(table: Table, critical: f64) -> Self {
        let num_rows = table.weights.len();
        let rows_with_value = table.columns.iter().map(|column| {
            let num_values = if column.num_values <= MAX_CELLS_FOR_BITSETS { column.num_values } else { 0 };
            let has_value = |value: usize| (0..num_rows).filter(move |&row| column.values[row] as usize == value);
            (0..num_values).map(|value| bitset(num_rows, has_value(value))).collect()
        });
        DiscreteBoundarySearch { rows_with_value: rows_with_value.collect(), table, critical }
    }

    /// Test the target against each candidate given the chosen variables.
    fn scores(&self, target: usize, chosen: &[usize], candidates: &[usize]) -> Vec<Score> {
        let strata = self.table.strata(chosen);
        let num_values = |v: usize| self.table.columns[v].num_values;
        let num_groups = strata.num * num_values(target);

        // the rows of each stratum and value of the target
        let num_rows = self.table.weights.len();
        let mut groups = Vec::new();
        if num_groups <= MAX_CELLS_FOR_BITSETS {
            groups = vec![(vec![0_u64; num_rows.div_ceil(64)], 0); num_groups];
            for (row, (&stratum, &value)) in strata.of_row.iter().zip(&self.table.columns[target].values).enumerate() {
                let (rows, num) = &mut groups[stratum as usize * num_values(target) + value as usize];
                rows[row / 64] |= 1 << (row % 64);
                *num += 1;
            }
        }

        let mut tables = ContingencyTables::new(G_TEST);
        let mut counts = Vec::new();
        let score = |&candidate: &usize| {
            if num_groups * num_values(candidate) > MAX_CELLS_FOR_BITSETS {
                return self.table.score(target, candidate, &strata, G_TEST);
            }
            counts.clear();
            for (group, num_rows) in &groups {
                let mut num_left = *num_rows;
                let (_, all_but_first) = self.rows_with_value[candidate].split_first().expect("there are data");
                for rows in all_but_first {
                    let num_common = count_common(group, rows);
                    num_left -= num_common;
                    counts.push(num_common);
                }
                counts.push(num_left);
            }
            tables.start(num_values(target), num_values(candidate));
            let num_cells = num_values(target) * num_values(candidate);
            counts.chunks_exact(num_cells).for_each(|counts| tables.add(counts));
            tables.score
        };
        candidates.iter().map(score).collect()
    }

    /// Add the candidate with the strongest dependence, until no candidate is dependent.
    fn grow(&self, target: usize, chosen: &mut Vec<usize>, mut candidates: Vec<usize>, min_samples_per_dof: usize) {
        while !candidates.is_empty() {
            let scores = self.scores(target, chosen, &candidates);
            let mut strongest = (self.critical, None);
            let mut dependent = Vec::new();
            for (candidate, score) in candidates.into_iter().zip(scores) {
                let strength = strength(score);
                if strength > self.critical && self.table.weights.len() >= min_samples_per_dof * score.dof {
                    dependent.push(candidate);
                    if strength > strongest.0 {
                        strongest = (strength, Some(candidate));
                    }
                }
            }
            chosen.extend(strongest.1);
            dependent.retain(|&candidate| Some(candidate) != strongest.1);
            candidates = dependent;
        }
    }

    /// Remove the variable with the weakest dependence, until all are dependent on the target given the others.
    fn shrink(&self, target: usize, chosen: &mut Vec<usize>) {
        let table = self.table.distinct_rows(&[&chosen[..], &[target]].concat());
        let mut left: Vec<usize> = (0..chosen.len()).collect();
        while !left.is_empty() {
            let strength_given_others = |&i: &usize| {
                let others: Vec<usize> = left.iter().copied().filter(|&j| j != i).collect();
                strength(table.score(chosen.len(), i, &table.strata(&others), G_TEST))
            };
            let strengths: Vec<f64> = left.iter().map(strength_given_others).collect();
            let weakest = (0..left.len()).min_by(|&a, &b| strengths[a].total_cmp(&strengths[b])).unwrap();
            if strengths[weakest] > self.critical {
                break;
            }
            left.remove(weakest);
        }
        *chosen = left.into_iter().map(|i| chosen[i]).collect();
    }

    fn for_each_target(
        &self,
        boundaries: &mut [Vec<usize>],
        work: impl Fn(usize, &mut Vec<usize>) + Sync,
    ) -> PyResult<()> {
        threads::for_each_interruptible(boundaries.iter_mut().enumerate(), |(target, boundary)| work(target, boundary))
    }

    fn first_run(&self, target: usize, candidates: Vec<usize>) -> Vec<usize> {
        let mut chosen = Vec::new();
        self.grow(target, &mut chosen, candidates, 0);
        self.shrink(target, &mut chosen);
        chosen
    }

    fn second_run(&self, target: usize, chosen: &mut Vec<usize>, mut candidates: Vec<usize>) {
        candidates.retain(|v| *v != target && !chosen.contains(v));
        self.grow(target, chosen, candidates, MIN_SAMPLES_PER_DOF);
        self.shrink(target, chosen);
    }

    fn run(&self) -> PyResult<Vec<Vec<usize>>> {
        let num_vars = self.table.columns.len();
        let mut boundaries = vec![Vec::new(); num_vars];
        self.for_each_target(&mut boundaries, |target, chosen| {
            *chosen = self.first_run(target, (0..num_vars).filter(|&v| v != target).collect());
        })?;

        let mut near = boundaries.clone();
        for (target, boundary) in boundaries.iter().enumerate() {
            boundary.iter().for_each(|&v| near[v].push(target));
        }
        self.for_each_target(&mut boundaries, |target, chosen| {
            let mut candidates: Vec<usize> = near[target].iter().flat_map(|&v| &near[v]).copied().collect();
            candidates.extend(&near[target]);
            candidates.sort_unstable();
            candidates.dedup();
            self.second_run(target, chosen, candidates);
        })?;
        Ok(boundaries)
    }
}

#[pymethods]
impl DiscreteBoundarySearch {
    /// `values` has one ROW per variable, with its values numbered from 0 on. `critical` is the normal quantile of the
    /// significance level.
    #[new]
    fn new(py: Python, values: PyReadonlyArray2<u8>, critical: f64) -> Self {
        let table = Table::new(values);
        py.detach(|| Self::from_table(table, critical))
    }

    /// The Markov boundary that the search finds for each variable.
    fn find_all(&self, py: Python) -> PyResult<Vec<Vec<usize>>> {
        py.detach(|| self.run())
    }

    /// The same for one variable, when only `candidates` exist besides it.
    fn find(&self, py: Python, target: usize, candidates: Vec<usize>) -> PyResult<Vec<usize>> {
        // this is called many times, and the user may have pressed Ctrl-C
        py.check_signals()?;
        let mut chosen = self.first_run(target, candidates.clone());
        self.second_run(target, &mut chosen, candidates);
        Ok(chosen)
    }
}

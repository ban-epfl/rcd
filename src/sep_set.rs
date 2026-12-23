//! Search for a set that separates two variables, without going through all subsets of the candidates.
//!
//! A node of the search is a set S of candidates that were chosen and a set R of candidates that are still open. Let
//! C(T) be the 2 x 2 covariance matrix of x and y given S and a subset T of R. It lies between C(R) and C({}) in the
//! order of positive semidefinite matrices. If no matrix between these two has a correlation that is small enough,
//! there is no separating set below the node (see `gap`). Most nodes are discarded like this.

use std::collections::{HashSet, VecDeque};
use std::sync::atomic::{AtomicUsize, Ordering::Relaxed};

use multiversion::multiversion;
use numpy::{PyReadonlyArray1, PyReadonlyArray2};
use pyo3::prelude::*;

use crate::gaussian::{Block, MIN_VARIANCE};
use crate::threads;

/// A search that needs more steps than this takes tens of milliseconds, and is worth starting threads.
const STEPS_BEFORE_THREADS: usize = 10_000;
/// The work below two nodes can differ a lot, so there should be many more nodes than threads.
const NODES_FOR_THREADS: usize = 1000;

/// Covariance matrix of x and y.
#[derive(Clone, Copy)]
struct Pair {
    xx: f64,
    xy: f64,
    yy: f64,
}

impl Pair {
    #[inline(always)]
    fn is_weak(self, critical: f64) -> bool {
        self.xy * self.xy < critical * critical.abs() * self.xx * self.yy
    }

    #[inline(always)]
    fn is_degenerate(self) -> bool {
        !(self.xx > MIN_VARIANCE && self.yy > MIN_VARIANCE)
    }

    /// The matrix after a candidate with these entries has been eliminated.
    #[inline(always)]
    fn eliminate(self, ((x, y), variance): ((&f64, &f64), &f64)) -> Pair {
        Pair { xx: self.xx - x * x / variance, xy: self.xy - x * y / variance, yy: self.yy - y * y / variance }
    }

    #[inline(always)]
    fn inverse(self) -> Pair {
        let det = self.xx * self.yy - self.xy * self.xy;
        Pair { xx: self.yy / det, xy: -self.xy / det, yy: self.xx / det }
    }
}

/// A symmetric matrix. The first two rows belong to x and y, and the others to the open candidates.
#[derive(Clone)]
struct Matrix {
    size: usize,
    values: Vec<f64>,
}

impl Matrix {
    fn from_block(block: &Block, size: usize, sign: f64) -> Matrix {
        let values = (0..size).flat_map(|i| (0..size).map(move |j| sign * block.get(i, j))).collect();
        Matrix { size, values }
    }

    #[inline(always)]
    fn row(&self, i: usize) -> &[f64] {
        &self.values[i * self.size..(i + 1) * self.size]
    }

    fn pair(&self) -> Pair {
        Pair { xx: self.row(0)[0], xy: self.row(0)[1], yy: self.row(1)[1] }
    }

    /// For each open candidate: the entries in the rows of x and y, and the one on the diagonal.
    #[inline(always)]
    fn candidates(&self) -> impl Iterator<Item = ((&f64, &f64), &f64)> {
        let (x, y) = (&self.row(0)[2..], &self.row(1)[2..]);
        let diagonal = self.values.iter().step_by(self.size + 1).skip(2);
        x.iter().zip(y).zip(diagonal)
    }

    /// Delete row and column `k`, and move the last one there. If `eliminate`, subtract first what they explain of the
    /// others.
    fn swap_remove(&self, k: usize, eliminate: bool) -> Matrix {
        let mut values = vec![0.0; (self.size - 1).pow(2)];
        swap_remove(&self.values, self.size, k, eliminate, &mut values);
        Matrix { size: self.size - 1, values }
    }
}

#[multiversion(targets = "simd")]
fn swap_remove(values: &[f64], size: usize, k: usize, eliminate: bool, out: &mut [f64]) {
    let row = |i: usize| &values[i * size..(i + 1) * size];
    let last = size - 1;
    for (i, out) in out.chunks_exact_mut(last).enumerate() {
        let row_i = row(if i == k { last } else { i });
        let factor = if eliminate { row_i[k] / row(k)[k] } else { 0.0 };
        for ((out, value), p) in out.iter_mut().zip(row_i).zip(row(k)) {
            *out = value - factor * p;
        }
        if k < last {
            out[k] = row_i[last] - factor * row(k)[last];
        }
    }
}

#[derive(Clone)]
struct Node {
    num_chosen: usize,
    /// Positions of the open candidates in the list of candidates, in the order of the rows of the matrices.
    open: Vec<usize>,
    /// Covariance matrix given the chosen candidates.
    covariance: Matrix,
    /// Inverse of `covariance`. Eliminating a candidate here means that it does not exist.
    precision: Matrix,
}

impl Node {
    /// Decide about open candidate `i`. The last open candidate takes its place.
    fn decide(&self, i: usize, choose: bool) -> Node {
        let mut open = self.open.clone();
        open.swap_remove(i);
        Node {
            num_chosen: self.num_chosen + choose as usize,
            open,
            covariance: self.covariance.swap_remove(i + 2, choose),
            precision: self.precision.swap_remove(i + 2, !choose),
        }
    }
}

/// Is positive only if all covariance matrices C with `least` <= C <= `most` have a correlation above `critical`.
///
/// For any scale > 0, |C.xy| <= critical * sqrt(C.xx * C.yy) implies f(C) <= 0 with
/// f(C) = sign * C.xy - critical / 2 * (C.xx / scale + scale * C.yy). This function is linear in C, so its smallest
/// value is f(least) plus the negative eigenvalue that f has on `most - least`. Returns twice this smallest value.
#[inline(always)]
fn gap(most: Pair, least: Pair, critical: f64, sign: f64, scale: f64) -> f64 {
    let f = |c: Pair| sign * c.xy - 0.5 * critical * (c.xx / scale + scale * c.yy);
    let determinant = (most.xx - least.xx) * (most.yy - least.yy) - (most.xy - least.xy).powi(2);
    let (f_most, f_least) = (f(most), f(least));
    let trace = f_most - f_least;
    f_most + f_least - (trace * trace + (1.0 - critical * critical) * determinant.max(0.0)).sqrt()
}

/// What can be said about the open candidates of a node.
struct Children {
    /// Does choosing one candidate more give a separating set?
    is_separated: bool,
    /// If entry i is positive, no separating set contains candidate i.
    with: Vec<f64>,
    /// If entry i is positive, all separating sets contain candidate i.
    without: Vec<f64>,
}

#[multiversion(targets = "simd")]
fn look_ahead(node: &Node, critical_next: f64, critical: f64) -> Children {
    let (most, precision) = (node.covariance.pair(), node.precision.pair());
    let least = precision.inverse();
    let scale = ((most.xx + least.xx) / (most.yy + least.yy)).sqrt();
    let sign = most.xy.signum();

    let num_open = node.open.len();
    let (mut num_separated, mut with, mut without) = (0, vec![0.0; num_open], vec![0.0; num_open]);
    for (with, entries) in with.iter_mut().zip(node.covariance.candidates()) {
        let most = most.eliminate(entries);
        num_separated += most.is_weak(critical_next) as u64;
        *with = gap(most, least, critical, sign, scale);
    }
    for (without, entries) in without.iter_mut().zip(node.precision.candidates()) {
        *without = gap(most, precision.eliminate(entries).inverse(), critical, sign, scale);
    }
    Children { is_separated: num_separated > 0, with, without }
}

struct Search<'a> {
    /// Entry k is the critical value given k candidates.
    critical: &'a [f64],
    /// Largest critical value given at most k candidates.
    largest_critical: Vec<f64>,
}

impl Search<'_> {
    /// Lower `best` to the size of the smallest separating set below the node, if that is smaller. Stop looking for
    /// smaller sets once `best` is at most `good_enough`.
    fn improve(&self, node: Node, best: &AtomicUsize, good_enough: usize) {
        let mut open_nodes = VecDeque::from([node]);
        let mut num_steps = 0;
        while let Some(node) = open_nodes.pop_back() {
            open_nodes.extend(self.branch(node, best, good_enough).into_iter().flatten());
            num_steps += 1;
            if num_steps == STEPS_BEFORE_THREADS {
                return self.improve_with_threads(open_nodes, best, good_enough);
            }
        }
    }

    /// The same for several nodes. They are first split into more nodes, so that all threads have enough to do.
    fn improve_with_threads(&self, mut open_nodes: VecDeque<Node>, best: &AtomicUsize, good_enough: usize) {
        while open_nodes.len() < NODES_FOR_THREADS {
            let Some(node) = open_nodes.pop_front() else { return };
            open_nodes.extend(self.branch(node, best, good_enough).into_iter().flatten());
        }
        threads::for_each(open_nodes.into_iter(), |node| {
            let mut open_nodes = vec![node];
            while let Some(node) = open_nodes.pop() {
                open_nodes.extend(self.branch(node, best, good_enough).into_iter().flatten());
            }
        });
    }

    /// Go down from a node as long as it is clear what to do with some candidate. If a separating set is found that is
    /// smaller than `best`, lower `best`. Returns two nodes if a decision has to be tried both ways.
    fn branch(&self, mut node: Node, best: &AtomicUsize, good_enough: usize) -> Option<[Node; 2]> {
        loop {
            let size_to_beat = best.load(Relaxed);
            if size_to_beat <= good_enough || node.num_chosen >= size_to_beat {
                return None;
            }
            if node.covariance.pair().is_weak(self.critical[node.num_chosen]) {
                best.fetch_min(node.num_chosen, Relaxed);
                return None;
            }
            let largest_size = (node.num_chosen + node.open.len()).min(size_to_beat - 1);
            if node.num_chosen == largest_size {
                return None;
            }
            let children = look_ahead(&node, self.critical[node.num_chosen + 1], self.largest_critical[largest_size]);
            if children.is_separated {
                best.fetch_min(node.num_chosen + 1, Relaxed);
                return None;
            }

            let candidates = 0..node.open.len();
            let is_hopeless = candidates.clone().any(|i| children.with[i] > 0.0 && children.without[i] > 0.0);
            if is_hopeless || node.num_chosen + 1 == largest_size {
                return None;
            }
            let mut is_smaller = false;
            for i in candidates.clone().rev() {
                if children.with[i] > 0.0 {
                    node = node.decide(i, false);
                    is_smaller = true;
                } else if children.without[i] > 0.0 {
                    node = node.decide(i, true);
                    is_smaller = true;
                }
            }
            if !is_smaller {
                let by_gap = |&i: &usize, &j: &usize| children.without[i].total_cmp(&children.without[j]);
                let i = candidates.max_by(by_gap).expect("there is an open candidate");
                return Some([node.decide(i, true), node.decide(i, false)]);
            }
        }
    }

    /// Add the candidate that lowers the correlation most, again and again, until the chosen ones separate x and y.
    fn find_greedily(&self, mut node: Node) -> Option<Vec<usize>> {
        let mut chosen = Vec::new();
        while !node.open.is_empty() {
            let most = node.covariance.pair();
            let correlation = |entries: ((&f64, &f64), &f64)| {
                let pair = most.eliminate(entries);
                pair.xy * pair.xy / (pair.xx * pair.yy)
            };
            let correlations: Vec<f64> = node.covariance.candidates().map(correlation).collect();
            let best = (0..correlations.len()).min_by(|&i, &j| correlations[i].total_cmp(&correlations[j])).unwrap();
            chosen.push(node.open[best]);
            node = node.decide(best, true);
            if node.covariance.pair().is_weak(self.critical[node.num_chosen]) {
                return Some(chosen);
            }
        }
        None
    }

    /// Any separating set, or if `smallest` is true, the smallest one that comes first in the order of
    /// `itertools.combinations`. The outer `None` means that rounding errors decide if a set separates x and y.
    fn run(&self, root: Node, smallest: bool) -> Option<Option<Vec<usize>>> {
        let num_candidates = root.open.len();
        let greedy = self.find_greedily(root.clone());
        if !smallest && greedy.is_some() {
            return Some(greedy);
        }
        let size = AtomicUsize::new(greedy.map_or(num_candidates + 1, |chosen| chosen.len()));
        self.improve(root.clone(), &size, 0);
        let size = size.into_inner();
        if size > num_candidates {
            return Some(None);
        }

        let mut node = root;
        let mut chosen = Vec::new();
        for candidate in 0..num_candidates {
            if chosen.len() == size {
                break;
            }
            let i = node.open.iter().position(|&c| c == candidate).expect("it is still open");
            let with_candidate = node.decide(i, true);
            let best = AtomicUsize::new(size + 1);
            self.improve(with_candidate.clone(), &best, size);
            if best.into_inner() <= size {
                node = with_candidate;
                chosen.push(candidate);
            } else {
                node = node.decide(i, false);
            }
        }
        (chosen.len() == size).then_some(Some(chosen))
    }
}

/// A subset of `candidates` that separates `x` and `y` together with `given`, or `None`. If `smallest` is true, it is the
/// first one of the smallest, which takes longer to find. Also returns whether this answer can be trusted, which is not
/// so if the variables are almost linearly dependent.
#[pyfunction]
pub fn find_sep_set(
    corr: PyReadonlyArray2<f64>,
    critical: PyReadonlyArray1<f64>,
    x: usize,
    y: usize,
    candidates: Vec<usize>,
    given: Vec<usize>,
    smallest: bool,
) -> PyResult<(bool, Option<HashSet<usize>>)> {
    let block = Block::new(corr.as_array(), &[&[x, y], &candidates[..], &given[..]].concat());
    let answer = search(block, &critical.as_slice()?[given.len()..], candidates.len(), smallest);
    let sep_set = answer.clone().flatten().map(|sep_set| sep_set.into_iter().map(|i| candidates[i]).collect());
    Ok((answer.is_some(), sep_set))
}

/// `find_sep_set`, with the positions of the candidates instead of their numbers. `block` is the covariance matrix of
/// x, y, the candidates and the given variables, in this order.
fn search(mut block: Block, critical: &[f64], num_candidates: usize, smallest: bool) -> Option<Option<Vec<usize>>> {
    let size = num_candidates + 2;
    (size..block.size()).try_for_each(|k| block.sweep(k))?;
    let covariance = Matrix::from_block(&block, size, 1.0);

    // most searches end with no or one candidate, and do not need the inverse
    let pair = covariance.pair();
    if pair.is_degenerate() {
        return None;
    }
    if pair.is_weak(critical[0]) {
        return Some(Some(vec![]));
    }
    for (i, entries) in covariance.candidates().enumerate() {
        let pair = pair.eliminate(entries);
        if *entries.1 < MIN_VARIANCE || pair.is_degenerate() {
            return None;
        }
        if pair.is_weak(critical[1]) {
            return Some(Some(vec![i]));
        }
    }

    (0..size).try_for_each(|k| block.sweep(k))?;
    block.is_accurate_inverse().then_some(())?;
    let precision = Matrix::from_block(&block, size, -1.0);
    let root = Node { num_chosen: 0, open: (0..num_candidates).collect(), covariance, precision };

    let mut largest = 0.0_f64;
    let largest_critical = critical[..=num_candidates].iter().map(|&c| {
        largest = largest.max(c);
        largest
    });
    Search { critical, largest_critical: largest_critical.collect() }.run(root, smallest)
}

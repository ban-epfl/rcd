//! Splits work over threads that only live as long as the work.
//!
//! A thread pool that stays would be a little faster, but its threads do not exist in a forked process
//! (`multiprocessing` on Linux), which would then wait for them forever.

use std::sync::{Mutex, OnceLock};
use std::{env, thread};

use pyo3::prelude::*;

/// The environment variable `OMP_NUM_THREADS`, which also limits NumPy, or all cores that this process may use.
fn num_threads() -> usize {
    let limit = env::var("OMP_NUM_THREADS").ok().and_then(|value| value.parse().ok());
    limit.unwrap_or_else(|| thread::available_parallelism().map_or(1, |cores| cores.get()))
}

/// Calls `work` once for each item. Threads take the next item as soon as they are done with one.
pub fn for_each<T>(items: impl ExactSizeIterator<Item = T> + Send, work: impl Fn(T) + Sync) {
    let num_threads = num_threads().min(items.len());
    if num_threads <= 1 {
        return items.for_each(work);
    }
    let items = Mutex::new(items);
    let next = || items.lock().unwrap().next();
    let work_on_all = || {
        while let Some(item) = next() {
            work(item)
        }
    };
    thread::scope(|scope| {
        (1..num_threads).for_each(|_| drop(scope.spawn(work_on_all)));
        work_on_all();
    });
}

/// The same, but Ctrl-C ends the work after the current items.
pub fn for_each_interruptible<T>(
    items: impl ExactSizeIterator<Item = T> + Send,
    work: impl Fn(T) + Sync,
) -> PyResult<()> {
    let interrupt = OnceLock::new();
    let caller = thread::current().id();
    for_each(items, |item| {
        if interrupt.get().is_some() {
            return;
        }
        work(item);
        // other threads do not get to know about it
        if thread::current().id() == caller
            && let Err(error) = Python::attach(|py| py.check_signals())
        {
            let _ = interrupt.set(error);
        }
    });
    interrupt.into_inner().map_or(Ok(()), Err)
}

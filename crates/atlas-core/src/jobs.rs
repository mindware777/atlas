//! A small thread pool for background work (world generation, mesh
//! building, decoding). Jobs are plain closures; results travel back over
//! whatever channel the caller captures.
//!
//! The GPU is never touched from worker threads: workers produce CPU data
//! and the main thread uploads it.

use std::collections::VecDeque;
use std::sync::atomic::{AtomicUsize, Ordering};
use std::sync::{Arc, Condvar, Mutex};
use std::thread::JoinHandle;

type Job = Box<dyn FnOnce() + Send + 'static>;

/// Higher runs first. Within a priority, jobs run in submission order.
#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord)]
pub enum Priority {
    Low = 0,
    Normal = 1,
    High = 2,
}

struct Queue {
    jobs: [VecDeque<Job>; 3],
    shutdown: bool,
}

struct Shared {
    queue: Mutex<Queue>,
    ready: Condvar,
    /// Queued + running.
    pending: AtomicUsize,
}

struct Workers {
    shared: Arc<Shared>,
    threads: Vec<JoinHandle<()>>,
}

impl Drop for Workers {
    fn drop(&mut self) {
        self.shared.queue.lock().unwrap().shutdown = true;
        self.shared.ready.notify_all();
        for t in self.threads.drain(..) {
            let _ = t.join();
        }
    }
}

/// Cheap to clone; every clone submits to the same workers. Workers stop
/// when the last clone is dropped (queued jobs are discarded).
#[derive(Clone)]
pub struct JobPool {
    inner: Arc<Workers>,
}

impl JobPool {
    /// `threads == 0` picks one less than the number of CPUs (at least 1).
    pub fn new(threads: usize) -> Self {
        let n = if threads == 0 {
            std::thread::available_parallelism().map_or(2, |n| n.get()).saturating_sub(1).max(1)
        } else {
            threads
        };
        let shared = Arc::new(Shared {
            queue: Mutex::new(Queue { jobs: [VecDeque::new(), VecDeque::new(), VecDeque::new()], shutdown: false }),
            ready: Condvar::new(),
            pending: AtomicUsize::new(0),
        });
        let threads = (0..n)
            .map(|i| {
                let shared = shared.clone();
                std::thread::Builder::new().name(format!("atlas-worker-{i}")).spawn(move || worker(&shared)).expect("spawn worker thread")
            })
            .collect();
        Self { inner: Arc::new(Workers { shared, threads }) }
    }

    pub fn threads(&self) -> usize {
        self.inner.threads.len()
    }

    /// Jobs queued or running.
    pub fn pending(&self) -> usize {
        self.inner.shared.pending.load(Ordering::Relaxed)
    }

    pub fn spawn(&self, priority: Priority, job: impl FnOnce() + Send + 'static) {
        let s = &self.inner.shared;
        s.pending.fetch_add(1, Ordering::Relaxed);
        s.queue.lock().unwrap().jobs[priority as usize].push_back(Box::new(job));
        s.ready.notify_one();
    }

    /// Runs `f(i)` for `i in 0..n` across the pool and the calling thread,
    /// returning results in order. For startup work like world generation.
    pub fn map<T: Send + 'static>(&self, n: usize, f: impl Fn(usize) -> T + Send + Sync + 'static) -> Vec<T> {
        let f = Arc::new(f);
        let (tx, rx) = std::sync::mpsc::channel();
        for i in 0..n {
            let (f, tx) = (f.clone(), tx.clone());
            self.spawn(Priority::High, move || {
                let _ = tx.send((i, f(i)));
            });
        }
        drop(tx);
        let mut out: Vec<Option<T>> = (0..n).map(|_| None).collect();
        for (i, v) in rx {
            out[i] = Some(v);
        }
        out.into_iter().map(|v| v.expect("job panicked")).collect()
    }
}

fn worker(s: &Shared) {
    loop {
        let job = {
            let mut q = s.queue.lock().unwrap();
            loop {
                if q.shutdown {
                    return;
                }
                if let Some(j) = q.jobs.iter_mut().rev().find_map(|d| d.pop_front()) {
                    break j;
                }
                q = s.ready.wait(q).unwrap();
            }
        };
        // A panicking job must not take the worker down with it.
        if std::panic::catch_unwind(std::panic::AssertUnwindSafe(job)).is_err() {
            crate::error!("a background job panicked");
        }
        s.pending.fetch_sub(1, Ordering::Relaxed);
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn map_returns_in_order() {
        let pool = JobPool::new(3);
        let v = pool.map(100, |i| i * i);
        assert_eq!(v.len(), 100);
        assert!(v.iter().enumerate().all(|(i, &x)| x == i * i));
    }

    #[test]
    fn spawn_delivers_results() {
        let pool = JobPool::new(2);
        let (tx, rx) = std::sync::mpsc::channel();
        for i in 0..10 {
            let tx = tx.clone();
            pool.spawn(if i % 2 == 0 { Priority::Low } else { Priority::High }, move || tx.send(i).unwrap());
        }
        drop(tx);
        let mut got: Vec<i32> = rx.iter().collect();
        got.sort();
        assert_eq!(got, (0..10).collect::<Vec<_>>());
    }
}

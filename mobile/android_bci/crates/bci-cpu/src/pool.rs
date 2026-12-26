//! Scoped work on one shared pool. Each submitting thread keeps a lease.
//! The last lease joins all workers, including on thread teardown. Dispatch
//! waits for every disjoint borrow to end before propagating a worker panic.
use crate::{invalid, Result};
use std::cell::Cell;
use std::panic::{catch_unwind, resume_unwind, AssertUnwindSafe};
use std::sync::atomic::{AtomicUsize, Ordering};
use std::sync::mpsc::{self, Receiver, Sender};
use std::sync::{Arc, Mutex, OnceLock, RwLock, Weak};
use std::thread::{self, JoinHandle};

const MAX: usize = 4;
static REQUESTED: AtomicUsize = AtomicUsize::new(MAX);
static AFFINITY: OnceLock<RwLock<Affinity>> = OnceLock::new();

#[derive(Clone, Copy, Default)]
struct Affinity {
    generation: usize,
    cpus: [usize; MAX],
    len: usize,
}

#[cfg(all(
    target_arch = "aarch64",
    any(target_os = "linux", target_os = "android")
))]
mod platform {
    use super::{Affinity, MAX};
    use libc::{cpu_set_t, CPU_ISSET, CPU_SET, CPU_SETSIZE, CPU_ZERO};
    use std::mem::size_of;

    pub(super) fn fastest() -> Affinity {
        let mut cores = Vec::new();
        // SAFETY: A zero bitset is a valid cpu_set_t. All indices are bounded
        // by CPU_SETSIZE and libc receives the actual size of the set.
        unsafe {
            let mut allowed: cpu_set_t = std::mem::zeroed();
            if libc::sched_getaffinity(0, size_of::<cpu_set_t>(), &mut allowed) == 0 {
                for i in 0..CPU_SETSIZE {
                    // bionic exposes size_t, Linux libc exposes c_int.
                    #[cfg(target_os = "linux")]
                    let i = i as usize;
                    if CPU_ISSET(i, &allowed) {
                        let read = |name: &str| {
                            std::fs::read_to_string(format!(
                                "/sys/devices/system/cpu/cpu{i}/{name}"
                            ))
                            .ok()
                            .and_then(|s| s.trim().parse::<u32>().ok())
                            .unwrap_or(0)
                        };
                        cores.push((read("cpu_capacity"), read("cpufreq/cpuinfo_max_freq"), i));
                    }
                }
            }
        }
        cores.sort_unstable_by(|a, b| b.cmp(a));
        let mut result = Affinity {
            len: cores.len().min(MAX),
            ..Default::default()
        };
        for (out, (_, _, i)) in result.cpus.iter_mut().zip(cores) {
            *out = i;
        }
        result
    }

    pub(super) fn bind(affinity: Affinity) {
        if affinity.len == 0 {
            return;
        }
        // SAFETY: The foreground probe supplied checked CPU indices. Every
        // worker gets the SAME mask, leaving migration up to Android. A
        // rejected mask is harmless if a cpuset changes during submission.
        unsafe {
            let mut set: cpu_set_t = std::mem::zeroed();
            CPU_ZERO(&mut set);
            for &cpu in &affinity.cpus[..affinity.len] {
                CPU_SET(cpu, &mut set);
            }
            libc::sched_setaffinity(0, size_of::<cpu_set_t>(), &set);
        }
    }
}

#[cfg(not(all(
    target_arch = "aarch64",
    any(target_os = "linux", target_os = "android")
)))]
mod platform {
    use super::Affinity;
    pub(super) fn fastest() -> Affinity {
        Affinity {
            len: std::thread::available_parallelism().map_or(1, usize::from),
            ..Default::default()
        }
    }
    pub(super) fn bind(affinity: Affinity) {
        let _ = affinity.cpus;
    }
}

fn affinity() -> &'static RwLock<Affinity> {
    AFFINITY.get_or_init(|| RwLock::new(platform::fastest()))
}

/// Re-read the foreground caller's allowed CPUs after an app resume. Workers
/// adopt the new shared mask before their next batch.
pub fn refresh_affinity() {
    let mut next = platform::fastest();
    let mut old = affinity().write().unwrap();
    next.generation = old.generation.wrapping_add(1);
    *old = next;
}

/// Set the process-wide upper bound for CPU worker count (one to four).
pub fn configure_threads(count: usize) -> Result<()> {
    if !(1..=MAX).contains(&count) {
        return Err(invalid("CPU thread count must be 1 to 4"));
    }
    REQUESTED.store(count, Ordering::Relaxed);
    Ok(())
}

type Task<'a> = Box<dyn FnOnce() + Send + 'a>;
struct Worker {
    sender: Sender<(Affinity, Task<'static>)>,
    done: Receiver<thread::Result<()>>,
    handle: JoinHandle<()>,
}
struct Pool(Vec<Worker>);

// The global reference is weak to allow the worker threads (and their
// per-kernel scratch buffers) to exit when no inference thread remains.
type Shared = Arc<Mutex<Pool>>;
static POOL: Mutex<Weak<Mutex<Pool>>> = Mutex::new(Weak::new());
thread_local! {
    static IN_WORKER: Cell<bool> = const { Cell::new(false) };
    static LEASE: Shared = Pool::acquire();
}

impl Pool {
    fn acquire() -> Shared {
        let mut shared = POOL.lock().unwrap_or_else(|p| p.into_inner());
        if let Some(pool) = shared.upgrade() {
            return pool;
        }
        let pool = Arc::new(Mutex::new(Self::new()));
        *shared = Arc::downgrade(&pool);
        pool
    }

    fn new() -> Self {
        let mut pool = Self(Vec::with_capacity(MAX));
        for i in 0..MAX {
            let (sender, receiver) = mpsc::channel::<(Affinity, Task<'static>)>();
            let (ack, done) = mpsc::channel();
            let thread = thread::Builder::new()
                .name(format!("bci-cpu-{i}"))
                .spawn(move || {
                    IN_WORKER.set(true);
                    let mut generation = None;
                    while let Ok((mask, task)) = receiver.recv() {
                        let result = catch_unwind(AssertUnwindSafe(move || {
                            if generation != Some(mask.generation) {
                                platform::bind(mask);
                            }
                            task();
                        }));
                        generation = Some(mask.generation);
                        if ack.send(result).is_err() {
                            break;
                        }
                    }
                });
            let Ok(handle) = thread else {
                break;
            };
            pool.0.push(Worker {
                sender,
                done,
                handle,
            });
        }
        pool
    }
}

impl Drop for Pool {
    fn drop(&mut self) {
        for worker in self.0.drain(..) {
            drop(worker.sender);
            let _ = worker.handle.join();
        }
    }
}

struct Scope<'a> {
    workers: &'a [Worker],
    sent: usize,
}

impl Scope<'_> {
    fn wait(&mut self) -> thread::Result<()> {
        // Defer dropping *any* user panic payload until all borrowed jobs
        // are complete. Even a payload with a panicking destructor is safe.
        let mut results = [const { Ok(()) }; MAX];
        while self.sent != 0 {
            let i = self.sent - 1;
            // A disconnected worker cannot prove to us that it released
            // the borrow. All callback panics are already caught in Pool.
            results[i] = self.workers[i]
                .done
                .recv()
                .unwrap_or_else(|_| std::process::abort());
            self.sent = i;
        }
        results.into_iter().collect()
    }
}
impl Drop for Scope<'_> {
    fn drop(&mut self) {
        let _ = self.wait();
    }
}

/// Split a contiguous allocation at multiples of grain. The callback receives
/// the absolute first element of its slice. No parallel reduction crosses a
/// chunk boundary.
pub(crate) fn chunks<T: Send>(values: &mut [T], grain: usize, f: impl Fn(usize, &mut [T]) + Sync) {
    if values.is_empty() {
        return;
    }
    if values.len() <= grain || IN_WORKER.get() || REQUESTED.load(Ordering::Relaxed) == 1 {
        f(0, values);
        return;
    }
    let mask = *affinity().read().unwrap();
    let limit = REQUESTED
        .load(Ordering::Relaxed)
        .min(if mask.len == 0 { MAX } else { mask.len });
    let result = LEASE.with(|lease| {
        let pool = lease.lock().unwrap_or_else(|p| p.into_inner());
        let n = pool.0.len().min(limit).min(values.len().div_ceil(grain));
        if n == 0 {
            drop(pool);
            f(0, values);
            return Ok(());
        }
        let mut scope = Scope {
            workers: &pool.0,
            sent: 0,
        };
        let stride = values.len().div_ceil(grain).div_ceil(n) * grain;
        let callback = &f;
        for (i, slice) in values.chunks_mut(stride).enumerate() {
            let task: Task<'_> = Box::new(move || callback(i * stride, slice));
            // SAFETY: The scope cannot leave this function or be forgotten by
            // the callback. Each successful send increments sent exactly once.
            // Drop drains every completion (also on unwind). A worker consumes
            // and drops its unique task before acknowledging, so neither the
            // slice nor callback can outlive this call. Nested forks run inline.
            let task = unsafe { std::mem::transmute::<Task<'_>, Task<'static>>(task) };
            if pool.0[i].sender.send((mask, task)).is_err() {
                panic!("CPU worker disconnected");
            }
            scope.sent += 1;
        }
        scope.wait()
    });
    if let Err(panic) = result {
        resume_unwind(panic);
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn scoped_parallel_chunks_recover_after_unwind() {
        let mut data = vec![0usize; 113];
        refresh_affinity();
        assert!(configure_threads(0).is_err());
        assert!(configure_threads(5).is_err());
        let unwind = catch_unwind(AssertUnwindSafe(|| {
            chunks(&mut data, 7, |at, slice| {
                if at == 0 {
                    panic!("test worker error");
                }
                slice.fill(usize::MAX);
            });
        }));
        assert!(unwind.is_err());
        chunks(&mut data, 7, |at, slice| {
            chunks(slice, 2, |local, chunk| {
                for (i, v) in chunk.iter_mut().enumerate() {
                    *v = at + local + i;
                }
            });
        });
        assert_eq!(data, (0..113).collect::<Vec<_>>());
    }

    #[test]
    fn callers_reuse_the_same_worker_set() {
        let barrier = std::sync::Barrier::new(6);
        let threads = Mutex::new(std::collections::HashSet::new());
        thread::scope(|scope| {
            for _ in 0..6 {
                scope.spawn(|| {
                    let mut body = [0usize; 193];
                    for _ in 0..4 {
                        chunks(&mut body, 17, |_, part| {
                            threads.lock().unwrap().insert(thread::current().id());
                            for value in part {
                                *value += 1;
                            }
                        });
                        barrier.wait();
                    }
                    assert_eq!(body, [4; 193]);
                });
            }
        });
        assert!((1..=MAX).contains(&threads.lock().unwrap().len()));
    }
}

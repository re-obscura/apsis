use std::cell::UnsafeCell;
use std::sync::atomic::{AtomicBool, AtomicU64, AtomicUsize, Ordering};
use std::sync::{Arc, Condvar, Mutex, OnceLock};
use std::thread::JoinHandle;
use std::time::{Duration, Instant};

type Job = &'static (dyn Fn(usize) + Sync);

const DEFAULT_COLD_SPIN_US: u64 = 150;
const DEFAULT_HOT_SPIN_US: u64 = 1500;

fn hot_spin_duration() -> Duration {
    static SPIN: OnceLock<Duration> = OnceLock::new();
    *SPIN.get_or_init(|| {
        let us = std::env::var("LMX_SPIN_US")
            .ok()
            .and_then(|v| v.trim().parse::<u64>().ok())
            .unwrap_or(DEFAULT_HOT_SPIN_US);
        Duration::from_micros(us)
    })
}

fn noop_job(_: usize) {}

#[derive(Clone, Copy)]
struct JobDesc {
    n1: usize,
    f1: Job,
    n2: usize,
    f2: Job,
    n3: usize,
    f3: Job,
}

impl JobDesc {
    fn empty() -> Self {
        Self {
            n1: 0,
            f1: &noop_job,
            n2: 0,
            f2: &noop_job,
            n3: 0,
            f3: &noop_job,
        }
    }
}

struct Shared {
    /// Generation counter: even = idle / descriptor retired, odd = active job.
    /// Transitions are serialized by `Pool::gate` (single producer at a time).
    gen: AtomicU64,
    /// Number of workers currently holding a reference to the active `desc`.
    /// Producer waits for this to reach 0 after flipping `gen` back to even.
    active: AtomicUsize,
    /// Number of workers currently parked (or about to wait) on `wake`.
    /// When 0, producer skips `park_mu` and `Condvar::notify_all` completely.
    parked: AtomicUsize,
    /// Hot-mode hint: `hot_flag` is set by `set_hot`, `hot_count` by `hot_guard`.
    hot_flag: AtomicBool,
    hot_count: AtomicUsize,
    /// Per-phase work-stealing cursors and completion counters.
    /// Reset by producer while `active == 0` (before publishing odd `gen`).
    cursor: [AtomicUsize; 3],
    done: [AtomicUsize; 3],
    /// Current job descriptor. Immutable while `gen` is odd and `active > 0`.
    desc: UnsafeCell<JobDesc>,
    park_mu: Mutex<()>,
    wake: Condvar,
    cold_spin: Duration,
    hot_spin: Duration,
    quit: AtomicBool,
}

// Safety: `desc` is written exclusively by the single producer holding `Pool::gate`
// while `gen` is even and `active == 0`, and read by workers only while `gen` is
// odd and their `active` refcount is held (synchronized with SeqCst + Acquire/Release).
unsafe impl Send for Shared {}
unsafe impl Sync for Shared {}

pub struct Pool {
    shared: Arc<Shared>,
    size: usize,
    workers: Vec<JoinHandle<()>>,
    gate: Mutex<()>,
}

/// RAII guard keeping pool workers in the extended active spin window for the
/// duration of a latency-sensitive burst (e.g., `serve_zs` across all layers),
/// then automatically returning to cold spin (0% idle CPU).
pub struct HotGuard<'a> {
    pool: &'a Pool,
}

impl Drop for HotGuard<'_> {
    fn drop(&mut self) {
        self.pool.shared.hot_count.fetch_sub(1, Ordering::Release);
    }
}

#[inline(always)]
fn spin_wait_done(done: &AtomicUsize, target: usize) {
    let mut spins = 0u32;
    while done.load(Ordering::Acquire) < target {
        spins = spins.wrapping_add(1);
        if spins > 4096 {
            std::thread::yield_now();
        } else {
            std::hint::spin_loop();
        }
    }
}

#[inline(always)]
fn run_phase(cursor: &AtomicUsize, done: &AtomicUsize, n: usize, f: Job) {
    loop {
        let i = cursor.fetch_add(1, Ordering::Relaxed);
        if i >= n {
            break;
        }
        f(i);
        done.fetch_add(1, Ordering::Release);
    }
}

#[inline(always)]
fn run_desc(sh: &Shared, d: &JobDesc) {
    if d.n1 > 0 {
        run_phase(&sh.cursor[0], &sh.done[0], d.n1, d.f1);
        if d.n2 == 0 && d.n3 == 0 {
            return;
        }
        spin_wait_done(&sh.done[0], d.n1);
    }
    if d.n2 > 0 {
        run_phase(&sh.cursor[1], &sh.done[1], d.n2, d.f2);
        if d.n3 == 0 {
            return;
        }
        spin_wait_done(&sh.done[1], d.n2);
    }
    if d.n3 > 0 {
        run_phase(&sh.cursor[2], &sh.done[2], d.n3, d.f3);
    }
}

#[inline(always)]
fn spin_limit(sh: &Shared) -> Duration {
    if sh.hot_count.load(Ordering::Relaxed) > 0 || sh.hot_flag.load(Ordering::Relaxed) {
        sh.hot_spin
    } else {
        sh.cold_spin
    }
}

impl Pool {
    fn new(size: usize) -> Pool {
        Pool::with_spins(size, Duration::from_micros(DEFAULT_COLD_SPIN_US), hot_spin_duration())
    }

    #[cfg(test)]
    pub fn keen(size: usize, spin: Duration) -> Pool {
        let hot = hot_spin_duration().max(spin);
        Pool::with_spins(size, spin, hot)
    }

    fn with_spins(size: usize, cold_spin: Duration, hot_spin: Duration) -> Pool {
        let shared = Arc::new(Shared {
            gen: AtomicU64::new(0),
            active: AtomicUsize::new(0),
            parked: AtomicUsize::new(0),
            hot_flag: AtomicBool::new(false),
            hot_count: AtomicUsize::new(0),
            cursor: [AtomicUsize::new(0), AtomicUsize::new(0), AtomicUsize::new(0)],
            done: [AtomicUsize::new(0), AtomicUsize::new(0), AtomicUsize::new(0)],
            desc: UnsafeCell::new(JobDesc::empty()),
            park_mu: Mutex::new(()),
            wake: Condvar::new(),
            cold_spin,
            hot_spin,
            quit: AtomicBool::new(false),
        });
        let workers = (1..size)
            .map(|_| {
                let sh = Arc::clone(&shared);
                std::thread::spawn(move || {
                    let mut seen = 0u64;
                    let mut idle_start = Instant::now();
                    let mut spins = 0u32;
                    loop {
                        let g = sh.gen.load(Ordering::Acquire);
                        if g != seen {
                            seen = g;
                            if (g & 1) == 1 {
                                sh.active.fetch_add(1, Ordering::SeqCst);
                                if sh.gen.load(Ordering::SeqCst) == g {
                                    let d = unsafe { *sh.desc.get() };
                                    run_desc(&sh, &d);
                                    sh.active.fetch_sub(1, Ordering::Release);
                                    idle_start = Instant::now();
                                    spins = 0;
                                    continue;
                                }
                                sh.active.fetch_sub(1, Ordering::Release);
                            }
                            idle_start = Instant::now();
                            spins = 0;
                        }
                        if sh.quit.load(Ordering::Acquire) {
                            return;
                        }
                        spins = spins.wrapping_add(1);
                        if spins & 0xFF == 0 && idle_start.elapsed() >= spin_limit(&sh) {
                            let mut guard = sh.park_mu.lock().unwrap_or_else(|e| e.into_inner());
                            sh.parked.fetch_add(1, Ordering::SeqCst);
                            while sh.gen.load(Ordering::SeqCst) == seen && !sh.quit.load(Ordering::Acquire) {
                                guard = sh.wake.wait(guard).unwrap_or_else(|e| e.into_inner());
                            }
                            sh.parked.fetch_sub(1, Ordering::SeqCst);
                            drop(guard);
                            idle_start = Instant::now();
                            spins = 0;
                            continue;
                        }
                        std::hint::spin_loop();
                    }
                })
            })
            .collect();
        Pool {
            shared,
            size,
            workers,
            gate: Mutex::new(()),
        }
    }

    pub fn size(&self) -> usize {
        self.size
    }

    /// Hint whether workers should use the extended spin window (`LMX_SPIN_US`).
    #[allow(dead_code)]
    pub fn set_hot(&self, hot: bool) {
        self.shared.hot_flag.store(hot, Ordering::Release);
    }

    /// Hold workers in the extended spin window until the returned guard drops.
    /// Nested guards are reference-counted.
    pub fn hot_guard(&self) -> HotGuard<'_> {
        self.shared.hot_count.fetch_add(1, Ordering::Release);
        HotGuard { pool: self }
    }

    #[allow(dead_code)]
    pub fn run<F: Fn(usize) + Sync>(&self, tasks: usize, f: F) {
        if tasks == 0 {
            return;
        }
        if tasks == 1 || self.size <= 1 {
            for i in 0..tasks {
                f(i);
            }
            return;
        }
        let j1: &(dyn Fn(usize) + Sync) = &f;
        let j1: Job = unsafe { std::mem::transmute::<&(dyn Fn(usize) + Sync), Job>(j1) };
        self.dispatch(JobDesc {
            n1: tasks,
            f1: j1,
            n2: 0,
            f2: &noop_job,
            n3: 0,
            f3: &noop_job,
        });
    }

    /// Single-wakeup 2-phase barrier: executes `0..n1` across all workers,
    /// spin-waits for phase 1 completion, then immediately executes `0..n2`.
    #[allow(dead_code)]
    pub fn run_two_phase<F1, F2>(&self, n1: usize, f1: F1, n2: usize, f2: F2)
    where
        F1: Fn(usize) + Sync,
        F2: Fn(usize) + Sync,
    {
        if n1 + n2 == 0 {
            return;
        }
        if (n1 <= 1 && n2 <= 1) || self.size <= 1 {
            for i in 0..n1 {
                f1(i);
            }
            for i in 0..n2 {
                f2(i);
            }
            return;
        }
        let j1: &(dyn Fn(usize) + Sync) = &f1;
        let j2: &(dyn Fn(usize) + Sync) = &f2;
        let j1: Job = unsafe { std::mem::transmute::<&(dyn Fn(usize) + Sync), Job>(j1) };
        let j2: Job = unsafe { std::mem::transmute::<&(dyn Fn(usize) + Sync), Job>(j2) };
        self.dispatch(JobDesc {
            n1,
            f1: j1,
            n2,
            f2: j2,
            n3: 0,
            f3: &noop_job,
        });
    }

    /// Single-wakeup 3-phase barrier: executes `0..n1`, barrier, `0..n2`,
    /// barrier, `0..n3` with one wake cycle and zero mutex locks on the hot path.
    pub fn run_three_phase<F1, F2, F3>(&self, n1: usize, f1: F1, n2: usize, f2: F2, n3: usize, f3: F3)
    where
        F1: Fn(usize) + Sync,
        F2: Fn(usize) + Sync,
        F3: Fn(usize) + Sync,
    {
        if n1 + n2 + n3 == 0 {
            return;
        }
        if (n1 <= 1 && n2 <= 1 && n3 <= 1) || self.size <= 1 {
            for i in 0..n1 {
                f1(i);
            }
            for i in 0..n2 {
                f2(i);
            }
            for i in 0..n3 {
                f3(i);
            }
            return;
        }
        let j1: &(dyn Fn(usize) + Sync) = &f1;
        let j2: &(dyn Fn(usize) + Sync) = &f2;
        let j3: &(dyn Fn(usize) + Sync) = &f3;
        let j1: Job = unsafe { std::mem::transmute::<&(dyn Fn(usize) + Sync), Job>(j1) };
        let j2: Job = unsafe { std::mem::transmute::<&(dyn Fn(usize) + Sync), Job>(j2) };
        let j3: Job = unsafe { std::mem::transmute::<&(dyn Fn(usize) + Sync), Job>(j3) };
        self.dispatch(JobDesc { n1, f1: j1, n2, f2: j2, n3, f3: j3 });
    }

    fn dispatch(&self, desc: JobDesc) {
        let _g = self.gate.lock().unwrap_or_else(|e| e.into_inner());
        let sh = &self.shared;
        debug_assert_eq!(sh.active.load(Ordering::Acquire), 0);
        // Reset per-phase counters while no worker can access them (`active == 0`).
        for c in &sh.cursor {
            c.store(0, Ordering::Relaxed);
        }
        for d in &sh.done {
            d.store(0, Ordering::Relaxed);
        }
        unsafe { *sh.desc.get() = desc };
        let g = sh.gen.load(Ordering::Relaxed) + 1;
        debug_assert_eq!(g & 1, 1);
        sh.gen.store(g, Ordering::SeqCst);
        // Fast path: when workers are spinning (`parked == 0`), skip the mutex and condvar entirely.
        if sh.parked.load(Ordering::SeqCst) > 0 {
            let _guard = sh.park_mu.lock().unwrap_or_else(|e| e.into_inner());
            sh.wake.notify_all();
        }
        // Main thread participates in all phases.
        run_desc(sh, &desc);
        if desc.n1 > 0 {
            spin_wait_done(&sh.done[0], desc.n1);
        }
        if desc.n2 > 0 {
            spin_wait_done(&sh.done[1], desc.n2);
        }
        if desc.n3 > 0 {
            spin_wait_done(&sh.done[2], desc.n3);
        }
        // Retire job descriptor (even generation) and wait for any late worker
        // that incremented `active` before observing the even generation.
        sh.gen.store(g + 1, Ordering::SeqCst);
        let mut spins = 0u32;
        while sh.active.load(Ordering::SeqCst) > 0 {
            spins = spins.wrapping_add(1);
            if spins > 4096 {
                std::thread::yield_now();
            } else {
                std::hint::spin_loop();
            }
        }
    }
}

impl Drop for Pool {
    fn drop(&mut self) {
        self.shared.quit.store(true, Ordering::Release);
        {
            let _guard = self.shared.park_mu.lock().unwrap_or_else(|e| e.into_inner());
            self.shared.gen.fetch_add(2, Ordering::SeqCst);
            self.shared.wake.notify_all();
        }
        for w in self.workers.drain(..) {
            let _ = w.join();
        }
    }
}

static POOL: OnceLock<Pool> = OnceLock::new();

pub fn init(size: usize) {
    let _ = POOL.set(Pool::new(size.max(1)));
}

pub fn get() -> &'static Pool {
    POOL.get_or_init(|| Pool::new(std::thread::available_parallelism().map(|n| n.get()).unwrap_or(4)))
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::sync::atomic::AtomicUsize;

    #[test]
    fn run_covers_all_tasks_exactly_once() {
        let pool = Pool::keen(4, Duration::from_micros(50));
        let n = 64;
        let counts: Vec<AtomicUsize> = (0..n).map(|_| AtomicUsize::new(0)).collect();
        pool.run(n, |i| {
            counts[i].fetch_add(1, Ordering::Relaxed);
        });
        for (i, c) in counts.iter().enumerate() {
            assert_eq!(c.load(Ordering::Relaxed), 1, "task {i}");
        }
        // Edge cases: 0 and 1 tasks.
        pool.run(0, |_| panic!("must not run"));
        let one = AtomicUsize::new(0);
        pool.run(1, |i| {
            assert_eq!(i, 0);
            one.fetch_add(1, Ordering::Relaxed);
        });
        assert_eq!(one.load(Ordering::Relaxed), 1);
    }

    #[test]
    fn run_two_phase_enforces_barrier_and_completeness() {
        let pool = Pool::keen(4, Duration::from_micros(50));
        let n = 48;
        let p1: Vec<AtomicUsize> = (0..n).map(|_| AtomicUsize::new(0)).collect();
        let p2: Vec<AtomicUsize> = (0..n).map(|_| AtomicUsize::new(0)).collect();
        pool.run_two_phase(
            n,
            |i| {
                p1[i].store(i * 3 + 7, Ordering::Relaxed);
            },
            n,
            |i| {
                // Every phase-1 slot must be visible before any phase-2 task runs.
                let sum: usize = p1.iter().map(|v| v.load(Ordering::Relaxed)).sum();
                p2[i].store(sum + i, Ordering::Relaxed);
            },
        );
        let expected_sum: usize = (0..n).map(|i| i * 3 + 7).sum();
        for (i, v) in p2.iter().enumerate() {
            assert_eq!(v.load(Ordering::Relaxed), expected_sum + i, "phase2 task {i}");
        }
    }

    #[test]
    fn run_three_phase_skips_empty_middle_and_orders_all() {
        let pool = Pool::keen(4, Duration::from_micros(50));
        let n = 32;
        let buf: Vec<AtomicUsize> = (0..n).map(|_| AtomicUsize::new(0)).collect();
        let out: Vec<AtomicUsize> = (0..n).map(|_| AtomicUsize::new(0)).collect();
        pool.run_three_phase(
            n,
            |i| { buf[i].store(i + 1, Ordering::Relaxed); },
            0,
            |_| panic!("empty phase 2 must not run"),
            n,
            |i| {
                let prev = buf[n - 1 - i].load(Ordering::Relaxed);
                assert_eq!(prev, n - i);
                out[i].store(prev + 100, Ordering::Relaxed);
            },
        );
        for (i, v) in out.iter().enumerate() {
            assert_eq!(v.load(Ordering::Relaxed), (n - i) + 100);
        }

        let mid: Vec<AtomicUsize> = (0..n).map(|_| AtomicUsize::new(0)).collect();
        pool.run_three_phase(
            n,
            |i| { buf[i].store(i + 2, Ordering::Relaxed); },
            n,
            |i| { mid[i].store(buf[i].load(Ordering::Relaxed) * 10, Ordering::Relaxed); },
            n,
            |i| { out[i].store(mid[n - 1 - i].load(Ordering::Relaxed) + 1, Ordering::Relaxed); },
        );
        for (i, v) in out.iter().enumerate() {
            assert_eq!(v.load(Ordering::Relaxed), (n - 1 - i + 2) * 10 + 1);
        }
    }

    #[test]
    fn hot_guard_and_multi_iteration_reuse_after_parking() {
        let pool = Pool::keen(4, Duration::from_micros(10));
        let total = AtomicUsize::new(0);
        // Cold -> park -> wake cycle
        for iter in 0..4 {
            pool.run(24, |i| {
                total.fetch_add(i + iter, Ordering::Relaxed);
            });
            std::thread::sleep(Duration::from_millis(2));
        }
        // Nested hot guards
        {
            let _g1 = pool.hot_guard();
            assert_eq!(pool.shared.hot_count.load(Ordering::Acquire), 1);
            {
                let _g2 = pool.hot_guard();
                assert_eq!(pool.shared.hot_count.load(Ordering::Acquire), 2);
                for iter in 0..20 {
                    pool.run_two_phase(
                        16,
                        |i| { total.fetch_add(i, Ordering::Relaxed); },
                        16,
                        |i| { total.fetch_add(iter + i, Ordering::Relaxed); },
                    );
                }
            }
            assert_eq!(pool.shared.hot_count.load(Ordering::Acquire), 1);
        }
        assert_eq!(pool.shared.hot_count.load(Ordering::Acquire), 0);
        // set_hot toggle
        pool.set_hot(true);
        pool.run(12, |i| { total.fetch_add(i, Ordering::Relaxed); });
        pool.set_hot(false);
        let expected_cold: usize = (0..4).flat_map(|it| (0..24).map(move |i| i + it)).sum();
        let expected_hot: usize = (0..20).flat_map(|it| (0..16).map(move |i| i + it + i)).sum();
        let expected_last: usize = (0..12).sum();
        assert_eq!(total.load(Ordering::Relaxed), expected_cold + expected_hot + expected_last);
    }

    #[test]
    fn single_thread_pool_runs_inline() {
        let pool = Pool::keen(1, Duration::from_micros(10));
        let acc = AtomicUsize::new(0);
        pool.run_three_phase(
            5,
            |i| { acc.fetch_add(i, Ordering::Relaxed); },
            3,
            |i| { acc.fetch_add(i * 10, Ordering::Relaxed); },
            4,
            |i| { acc.fetch_add(i * 100, Ordering::Relaxed); },
        );
        assert_eq!(acc.load(Ordering::Relaxed), (0 + 1 + 2 + 3 + 4) + (0 + 10 + 20) + (0 + 100 + 200 + 300));
    }
}

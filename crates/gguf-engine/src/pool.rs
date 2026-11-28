//! Dedicated zero-allocation 2-core `SCHED_IDLE` fork-join worker pool.
//!
//! Confines all parallel matrix/attention/lm_head execution strictly to the caller's
//! `pinned_cpus` (`<= 2` cores) under `SCHED_IDLE`, avoiding global `rayon` thread pools
//! while keeping inter-layer barrier wakeup latency under ~100 ns via hybrid spin-park.

use std::sync::atomic::{AtomicBool, AtomicUsize, Ordering};
use std::sync::{Arc, Condvar, Mutex};
use std::thread::{self, JoinHandle};

const SPIN_ITERS_BEFORE_PARK: u32 = 4096;

#[repr(C)]
struct JobSlot {
    /// Raw pointer to a stack-bound `dyn Fn(usize, usize, usize) + Sync` fat pointer.
    fn_ptr: [usize; 2],
    mid: usize,
    total: usize,
}

struct SharedState {
    /// Incremented by 1 when a new job is published; odd = active job, even = idle.
    epoch: AtomicUsize,
    helper_done: AtomicBool,
    shutdown: AtomicBool,
    slot: std::cell::UnsafeCell<JobSlot>,
    park_mu: Mutex<usize>,
    park_cv: Condvar,
}

// SAFETY: `slot` is written strictly by the main worker thread while `epoch` is even (helper idle),
// published with `Ordering::Release` on `epoch`, read by the helper while `epoch` is odd, and
// synchronized back via `helper_done` (`Release`/`Acquire`) before the main thread's stack frame exits.
unsafe impl Send for SharedState {}
// SAFETY: Same strict single-writer / single-helper epoch protocol protects `UnsafeCell<JobSlot>`.
unsafe impl Sync for SharedState {}

pub struct TwoCorePool {
    shared: Option<Arc<SharedState>>,
    helper: Option<JoinHandle<()>>,
    num_threads: usize,
}

impl std::fmt::Debug for TwoCorePool {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("TwoCorePool")
            .field("num_threads", &self.num_threads)
            .finish()
    }
}

impl TwoCorePool {
    /// Create a 1-thread (inline) or 2-thread (`SCHED_IDLE` + `pinned_cpus` confined) pool.
    pub fn new(pinned_cpus: &[usize]) -> Self {
        if pinned_cpus.len() < 2 {
            return Self {
                shared: None,
                helper: None,
                num_threads: 1,
            };
        }

        let cpus = pinned_cpus.to_vec();
        let shared = Arc::new(SharedState {
            epoch: AtomicUsize::new(0),
            helper_done: AtomicBool::new(true),
            shutdown: AtomicBool::new(false),
            slot: std::cell::UnsafeCell::new(JobSlot {
                fn_ptr: [0, 0],
                mid: 0,
                total: 0,
            }),
            park_mu: Mutex::new(0),
            park_cv: Condvar::new(),
        });

        let shared_bg = shared.clone();
        let ready = Arc::new(AtomicBool::new(false));
        let ready_bg = ready.clone();

        let handle = thread::Builder::new()
            .name("gguf-idle-1".to_string())
            .spawn(move || {
                apply_affinity_and_sched_idle(&cpus);
                ready_bg.store(true, Ordering::Release);
                helper_loop(&shared_bg);
            })
            .ok();

        if let Some(h) = handle {
            while !ready.load(Ordering::Acquire) {
                std::hint::spin_loop();
            }
            Self {
                shared: Some(shared),
                helper: Some(h),
                num_threads: 2,
            }
        } else {
            Self {
                shared: None,
                helper: None,
                num_threads: 1,
            }
        }
    }

    #[inline]
    pub fn num_threads(&self) -> usize {
        self.num_threads
    }

    /// Split `[0..total)` across up to 2 threads aligned to `grain` (e.g. `4` rows for SIMD blocking).
    /// Runs inline on thread 0 if `total < min_parallel` or `num_threads == 1`.
    #[inline]
    pub fn par_range<F>(&self, total: usize, grain: usize, min_parallel: usize, body: F)
    where
        F: Fn(usize, usize, usize) + Sync,
    {
        if total == 0 {
            return;
        }
        let Some(shared) = &self.shared else {
            body(0, 0, total);
            return;
        };
        if total < min_parallel {
            body(0, 0, total);
            return;
        }
        let g = grain.max(1);
        let half_units = (total / g) / 2;
        let mid = (half_units * g).clamp(g.min(total), total);
        if mid == 0 || mid >= total {
            body(0, 0, total);
            return;
        }

        let dyn_ref: &(dyn Fn(usize, usize, usize) + Sync) = &body;
        // SAFETY: `dyn_ref` is a two-word fat pointer valid for the duration of `par_range`, and
        // we block on `helper_done` with `Ordering::Acquire` before `par_range` returns.
        let raw_words: [usize; 2] = unsafe { std::mem::transmute(dyn_ref) };

        // SAFETY: `epoch` is currently even (previous job finished and `helper_done` observed true),
        // so the main thread has exclusive write access to `shared.slot`.
        unsafe {
            *shared.slot.get() = JobSlot {
                fn_ptr: raw_words,
                mid,
                total,
            };
        }
        shared.helper_done.store(false, Ordering::Relaxed);
        let prev = shared.epoch.fetch_add(1, Ordering::Release);
        let new_epoch = prev + 1;
        {
            // Wake helper if it parked after `SPIN_ITERS_BEFORE_PARK`.
            if let Ok(mut guard) = shared.park_mu.try_lock() {
                *guard = new_epoch;
                shared.park_cv.notify_one();
            } else {
                let mut guard = shared.park_mu.lock().unwrap();
                *guard = new_epoch;
                shared.park_cv.notify_one();
            }
        }

        // Execute first half `[0..mid)` on thread 0 concurrently with helper `[mid..total)`.
        body(0, 0, mid);

        // Wait for helper to finish `[mid..total)` before advancing `epoch` back to even.
        while !shared.helper_done.load(Ordering::Acquire) {
            std::hint::spin_loop();
        }
        shared.epoch.fetch_add(1, Ordering::Release);
    }
}

impl Drop for TwoCorePool {
    fn drop(&mut self) {
        if let Some(shared) = &self.shared {
            shared.shutdown.store(true, Ordering::Release);
            if let Ok(mut guard) = shared.park_mu.lock() {
                *guard = usize::MAX;
                shared.park_cv.notify_all();
            }
        }
        if let Some(h) = self.helper.take() {
            let _ = h.join();
        }
    }
}

fn helper_loop(shared: &SharedState) {
    let mut last_handled_odd = 0usize;
    loop {
        let mut spins = 0u32;
        let active_epoch = loop {
            if shared.shutdown.load(Ordering::Acquire) {
                return;
            }
            let ep = shared.epoch.load(Ordering::Acquire);
            if (ep & 1) == 1 && ep != last_handled_odd {
                break ep;
            }
            if spins < SPIN_ITERS_BEFORE_PARK {
                spins += 1;
                std::hint::spin_loop();
            } else {
                let mut guard = shared.park_mu.lock().unwrap();
                loop {
                    if shared.shutdown.load(Ordering::Acquire) {
                        return;
                    }
                    let ep2 = shared.epoch.load(Ordering::Acquire);
                    if (ep2 & 1) == 1 && ep2 != last_handled_odd {
                        break;
                    }
                    guard = shared.park_cv.wait(guard).unwrap();
                }
            }
        };

        last_handled_odd = active_epoch;
        // SAFETY: Observing odd `active_epoch` with `Acquire` synchronizes with the main thread's
        // `Release` write to `shared.slot`; `fn_ptr` remains live until `helper_done` is set true.
        unsafe {
            let job = &*shared.slot.get();
            let f: &(dyn Fn(usize, usize, usize) + Sync) = std::mem::transmute(job.fn_ptr);
            f(1, job.mid, job.total);
        }
        shared.helper_done.store(true, Ordering::Release);
    }
}

fn apply_affinity_and_sched_idle(cpus: &[usize]) {
    if !cpus.is_empty() {
        // SAFETY: `target_set` is zeroed and populated with valid online CPU indices; `pid=0` targets current thread.
        unsafe {
            let mut target_set: libc::cpu_set_t = std::mem::zeroed();
            libc::CPU_ZERO(&mut target_set);
            for &cpu in cpus {
                if cpu < libc::CPU_SETSIZE as usize {
                    libc::CPU_SET(cpu, &mut target_set);
                }
            }
            let _ = libc::sched_setaffinity(0, std::mem::size_of::<libc::cpu_set_t>(), &target_set);
        }
    }
    // SAFETY: Direct `SYS_sched_setscheduler` syscall bypasses musl's `-ENOSYS` libc wrapper;
    // `sched_param` is zeroed (`sched_priority: 0` required for `SCHED_IDLE`), `pid=0` targets current TID.
    unsafe {
        let mut param: libc::sched_param = std::mem::zeroed();
        param.sched_priority = 0;
        let _ = libc::syscall(
            libc::SYS_sched_setscheduler,
            0 as libc::pid_t,
            libc::SCHED_IDLE,
            &param as *const libc::sched_param,
        );
    }
}

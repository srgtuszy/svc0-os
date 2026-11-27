//! Background epoll monitor start/stop must not hang or leak file descriptors.
//! Kept as the only test in this binary so `/proc/self/fd` counts are exact.

use kernel_reflex::EpollReflexController;
use std::time::{Duration, Instant};

fn open_fds() -> usize {
    std::fs::read_dir("/proc/self/fd").map(|d| d.count()).unwrap_or(0)
}

#[test]
fn repeated_start_stop_joins_promptly_and_leaks_no_fds() {
    // Warm up once so lazily-initialised runtime fds (e.g. std internals) are excluded.
    drop({
        let c = EpollReflexController::with_software_watchdog(10);
        c.start_background_monitors();
        c
    });
    let baseline = open_fds();
    let t = Instant::now();
    for _ in 0..25 {
        let c = EpollReflexController::with_software_watchdog(10);
        c.start_background_monitors();
        c.start_background_monitors();
        std::thread::sleep(Duration::from_millis(5));
        drop(c);
    }
    let elapsed = t.elapsed();
    assert!(elapsed < Duration::from_secs(10), "stop/join too slow: {elapsed:?}");
    assert_eq!(open_fds(), baseline, "fd leak across monitor lifecycles");
}

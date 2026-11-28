//! In-binary fork-only `!chaos` fault injectors, `!prove-noshell`, and clean `reboot(2)`
//! lifecycle control implementing `abi_contract::SystemControl`.

use crate::llm_lazy::LazyGemmaEngine;
use crate::signals;
use abi_contract::{
    BenchOptions, BenchScope, BenchmarkSuiteReport, ChaosKind, LlmConstrainedEngine, NoShellProof,
    ProcessMemoryDetail, RebootMode, ReflexController, SysAdminTool, SyscallExecutor,
    SystemControl, ToolOutput,
};
use kernel_reflex::EpollReflexController;
use rustix::system::{reboot, RebootCommand};
use std::path::Path;
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::{Arc, Mutex};
use std::time::{Duration, Instant};
use svc_supervisor::ServiceSupervisor;
use syscall_tools::bench::{
    collect_memory_footprint, compute_cpu_usage_delta, find_gemma_worker_pid,
    inspect_process_memory, measure_tier0_syscall_latency, read_block_device_stats,
    read_proc_stat_snapshot, read_thermals_celsius, run_cpu_benchmark, run_disk_benchmark,
    total_whole_disk_read_kib,
};
use syscall_tools::system_stats::get_psi_pressure;

const MEMHOG_CHUNK_BYTES: usize = 1024 * 1024;
const PAGE_BYTES: usize = 4096;
const MAX_MEMHOG_MIB: usize = 65536;

static MEMHOG_STOP: AtomicBool = AtomicBool::new(false);

extern "C" fn handle_memhog_sigterm(_sig: libc::c_int) {
    MEMHOG_STOP.store(true, Ordering::Release);
}

/// Child entry point after `fork()` for `ChaosKind::MemHog`.
///
/// Uses strictly async-signal-safe POSIX/Linux syscalls (`sigaction`, `prctl`, `mmap`,
/// `nanosleep`, `_exit`) so it is safe to run after `fork()` even in a multi-threaded PID 1.
fn run_memhog_child(megabytes: usize) -> ! {
    MEMHOG_STOP.store(false, Ordering::Release);

    // SAFETY: Resetting inherited parent signal dispositions inside the forked child and
    // installing an async-signal-safe `SIGTERM` handler with `flags = 0` so `nanosleep`
    // wakes immediately on `SIGTERM`.
    unsafe {
        signals::reset_child_signals(handle_memhog_sigterm as *const () as usize, 0);
        libc::prctl(libc::PR_SET_NAME, c"chaos-memhog".as_ptr(), 0, 0, 0);
    }

    let table_bytes = megabytes.saturating_mul(core::mem::size_of::<*mut u8>());
    // SAFETY: Anonymous private mapping holding chunk pointers; never invokes allocator locks.
    let table_raw = unsafe {
        libc::mmap(
            core::ptr::null_mut(),
            table_bytes.max(PAGE_BYTES),
            libc::PROT_READ | libc::PROT_WRITE,
            libc::MAP_PRIVATE | libc::MAP_ANONYMOUS,
            -1,
            0,
        )
    };
    if table_raw == libc::MAP_FAILED {
        // SAFETY: Immediate async-signal-safe exit on mmap failure.
        unsafe { libc::_exit(1) };
    }
    let chunk_ptrs = table_raw.cast::<*mut u8>();

    let mut allocated = 0usize;
    for i in 0..megabytes {
        if MEMHOG_STOP.load(Ordering::Acquire) {
            // SAFETY: Clean exit requested via SIGTERM.
            unsafe { libc::_exit(0) };
        }
        // SAFETY: Mapping a 1 MiB anonymous private chunk for controlled RSS/PSI load.
        let chunk = unsafe {
            libc::mmap(
                core::ptr::null_mut(),
                MEMHOG_CHUNK_BYTES,
                libc::PROT_READ | libc::PROT_WRITE,
                libc::MAP_PRIVATE | libc::MAP_ANONYMOUS,
                -1,
                0,
            )
        };
        if chunk == libc::MAP_FAILED {
            break;
        }
        let ptr = chunk.cast::<u8>();
        // SAFETY: `ptr` points to `MEMHOG_CHUNK_BYTES` valid writable bytes, and `i < megabytes`
        // is within `chunk_ptrs`.
        unsafe {
            *chunk_ptrs.add(i) = ptr;
            let mut off = 0usize;
            while off < MEMHOG_CHUNK_BYTES {
                core::ptr::write_volatile(ptr.add(off), (i as u8).wrapping_add(1));
                off += PAGE_BYTES;
            }
        }
        allocated += 1;
    }

    if allocated == 0 {
        // SAFETY: Nothing could be allocated; exit immediately.
        unsafe { libc::_exit(1) };
    }

    let mut tick: u8 = 1;
    let sleep_spec = libc::timespec {
        tv_sec: 0,
        tv_nsec: 25_000_000, // 25 ms between passes so CPUs stay responsive
    };
    while !MEMHOG_STOP.load(Ordering::Acquire) {
        for i in 0..allocated {
            if MEMHOG_STOP.load(Ordering::Acquire) {
                break;
            }
            // SAFETY: Each `chunk_ptrs[i]` was successfully mapped for `MEMHOG_CHUNK_BYTES`.
            unsafe {
                let ptr = *chunk_ptrs.add(i);
                let mut off = 0usize;
                while off < MEMHOG_CHUNK_BYTES {
                    core::ptr::write_volatile(ptr.add(off), tick);
                    off += PAGE_BYTES;
                }
            }
        }
        tick = tick.wrapping_add(1);
        // SAFETY: `nanosleep` with a valid stack `timespec` and null remainder pointer.
        unsafe {
            let _ = libc::nanosleep(&sleep_spec, core::ptr::null_mut());
        }
    }

    // SAFETY: Terminating cleanly with status 0 on SIGTERM.
    unsafe { libc::_exit(0) }
}

/// PID 1 implementation of [`abi_contract::SystemControl`].
pub struct Pid1SystemControl {
    executor: Arc<dyn SyscallExecutor>,
    reflex: Option<Arc<EpollReflexController>>,
    supervisor: Option<Arc<ServiceSupervisor>>,
    llm: Option<Arc<LazyGemmaEngine>>,
    chaos_pids: Mutex<Vec<i32>>,
}

impl Pid1SystemControl {
    #[allow(dead_code)]
    pub fn new(executor: Arc<dyn SyscallExecutor>) -> Self {
        Self {
            executor,
            reflex: None,
            supervisor: None,
            llm: None,
            chaos_pids: Mutex::new(Vec::new()),
        }
    }

    #[allow(dead_code)]
    pub fn with_subsystems(
        executor: Arc<dyn SyscallExecutor>,
        reflex: Arc<EpollReflexController>,
        supervisor: Arc<ServiceSupervisor>,
    ) -> Self {
        Self {
            executor,
            reflex: Some(reflex),
            supervisor: Some(supervisor),
            llm: None,
            chaos_pids: Mutex::new(Vec::new()),
        }
    }

    pub fn with_all_subsystems(
        executor: Arc<dyn SyscallExecutor>,
        reflex: Arc<EpollReflexController>,
        supervisor: Arc<ServiceSupervisor>,
        llm: Arc<LazyGemmaEngine>,
    ) -> Self {
        Self {
            executor,
            reflex: Some(reflex),
            supervisor: Some(supervisor),
            llm: Some(llm),
            chaos_pids: Mutex::new(Vec::new()),
        }
    }

    fn pet_watchdog_best_effort(&self) {
        if let Some(r) = &self.reflex {
            let _ = r.pet_watchdog();
        }
    }

    fn current_service_pids(&self) -> Vec<u32> {
        let res = self.executor.execute(&SysAdminTool::ListServices);
        match res.output {
            Some(ToolOutput::Services(svcs)) => svcs.into_iter().filter_map(|s| s.pid).collect(),
            _ => Vec::new(),
        }
    }

    fn resolve_worker_pid(&self) -> Option<u32> {
        self.llm
            .as_ref()
            .and_then(|l| l.worker_pid())
            .or_else(find_gemma_worker_pid)
    }

    /// Return currently live tracked chaos child PIDs (pruning any already reaped).
    #[allow(dead_code)]
    pub fn active_chaos_pids(&self) -> Vec<i32> {
        let mut guard = self.chaos_pids.lock().unwrap_or_else(|e| e.into_inner());
        guard.retain(|&pid| is_pid_alive(pid));
        guard.clone()
    }
}

fn is_pid_alive(pid: i32) -> bool {
    if pid <= 0 {
        return false;
    }
    // SAFETY: `kill(pid, 0)` checks process existence without sending a signal.
    unsafe { libc::kill(pid, 0) == 0 }
}

impl SystemControl for Pid1SystemControl {
    fn trigger_chaos(&self, kind: ChaosKind) -> Result<String, String> {
        match kind {
            ChaosKind::MemHog { megabytes } => {
                if megabytes == 0 || megabytes > MAX_MEMHOG_MIB {
                    return Err(format!(
                        "memhog megabytes={megabytes} out of valid bounds (1..={MAX_MEMHOG_MIB})"
                    ));
                }

                // SAFETY: `fork()` creates an in-binary child without `execve` (which is blocked by seccomp).
                // The child immediately calls `run_memhog_child`, using only async-signal-safe syscalls.
                let pid = unsafe { libc::fork() };
                if pid < 0 {
                    // SAFETY: Reading thread-local errno after failed `fork`.
                    let err = unsafe { *libc::__errno_location() };
                    return Err(format!("fork() for chaos-memhog failed: errno={err}"));
                }
                if pid == 0 {
                    run_memhog_child(megabytes);
                }

                let mut guard = self.chaos_pids.lock().unwrap_or_else(|e| e.into_inner());
                guard.retain(|&p| is_pid_alive(p));
                guard.push(pid);
                Ok(format!(
                    "spawned chaos-memhog child pid={pid} ({megabytes} MiB)"
                ))
            }
            ChaosKind::NetDrop => {
                let tool = SysAdminTool::SetLinkState {
                    iface: "eth0".to_string(),
                    up: false,
                    mtu: None,
                };
                let res = self.executor.execute(&tool);
                if res.ok {
                    let detail = match res.output {
                        Some(ToolOutput::Mutated { summary }) => summary,
                        _ => "eth0 brought down".to_string(),
                    };
                    Ok(format!("chaos netdrop: {detail}"))
                } else {
                    Err(res
                        .error
                        .unwrap_or_else(|| "chaos netdrop failed executing SetLinkState".into()))
                }
            }
            ChaosKind::StopAll => {
                let pids: Vec<i32> = {
                    let mut guard = self.chaos_pids.lock().unwrap_or_else(|e| e.into_inner());
                    core::mem::take(&mut *guard)
                };
                if pids.is_empty() {
                    return Ok("no active chaos children".to_string());
                }

                let mut signaled = 0usize;
                let mut reaped = 0usize;
                let mut pending = Vec::new();
                for pid in pids {
                    // SAFETY: Sending `SIGKILL` to tracked child PID spawned by `MemHog`.
                    if unsafe { libc::kill(pid, libc::SIGKILL) } == 0 {
                        signaled += 1;
                        pending.push(pid);
                    }
                }

                // Wait briefly using non-blocking `waitpid(WNOHANG)` so synchronous callers
                // observe the process gone, while handling `ECHILD` if the background reaper
                // collected it first.
                for _ in 0..25 {
                    if pending.is_empty() {
                        break;
                    }
                    pending.retain(|&pid| {
                        let mut status: libc::c_int = 0;
                        // SAFETY: Non-blocking `waitpid(pid, &mut status, WNOHANG)` on stack `status`.
                        let rc = unsafe { libc::waitpid(pid, &mut status, libc::WNOHANG) };
                        if rc == pid {
                            reaped += 1;
                            false
                        } else if rc == -1 {
                            // SAFETY: Reading thread-local errno after `waitpid`.
                            let err = unsafe { *libc::__errno_location() };
                            if err == libc::ECHILD {
                                reaped += 1;
                                false
                            } else {
                                err == libc::EINTR
                            }
                        } else {
                            true
                        }
                    });
                    if !pending.is_empty() {
                        std::thread::sleep(Duration::from_millis(2));
                    }
                }

                Ok(format!(
                    "stopped {signaled} chaos child(ren), reaped {reaped}"
                ))
            }
        }
    }

    fn prove_no_shell(&self) -> NoShellProof {
        let sh_exists = Path::new("/bin/sh").exists();
        let mut pipe_fds = [-1i32; 2];

        // SAFETY: Valid 2-element fd array for `pipe2`.
        let pipe_ok = unsafe { libc::pipe2(pipe_fds.as_mut_ptr(), libc::O_CLOEXEC) } == 0;
        let errno = if pipe_ok {
            // SAFETY: Forking a short-lived probe child to invoke `execve("/bin/sh")` safely
            // without risking the caller's process image if seccomp were absent.
            let pid = unsafe { libc::fork() };
            if pid == 0 {
                // SAFETY: Child installs the exact `gemma-worker` kernel BPF `seccomp` filter,
                // attempts `execve("/bin/sh")`, reports the resulting errno, and exits via `_exit`.
                unsafe {
                    let _ = libc::close(pipe_fds[0]);
                    let _ = crate::seccomp::install_execve_seccomp_lock();
                    let argv: [*const libc::c_char; 2] =
                        [c"/bin/sh".as_ptr(), core::ptr::null()];
                    let envp: [*const libc::c_char; 1] = [core::ptr::null()];
                    let rc = libc::execve(c"/bin/sh".as_ptr(), argv.as_ptr(), envp.as_ptr());
                    let err = if rc == 0 {
                        0
                    } else {
                        *libc::__errno_location()
                    };
                    let bytes = err.to_ne_bytes();
                    let _ = libc::write(
                        pipe_fds[1],
                        bytes.as_ptr().cast::<libc::c_void>(),
                        bytes.len(),
                    );
                    let _ = libc::close(pipe_fds[1]);
                    libc::_exit(0);
                }
            } else if pid > 0 {
                let mut buf = [0u8; 4];
                // SAFETY: Parent reads 4-byte errno over pipe and collects child status.
                let n = unsafe {
                    let _ = libc::close(pipe_fds[1]);
                    let read_bytes = libc::read(
                        pipe_fds[0],
                        buf.as_mut_ptr().cast::<libc::c_void>(),
                        buf.len(),
                    );
                    let _ = libc::close(pipe_fds[0]);
                    let mut status: libc::c_int = 0;
                    let _ = libc::waitpid(pid, &mut status, 0);
                    read_bytes
                };
                if n == 4 {
                    i32::from_ne_bytes(buf)
                } else {
                    libc::EPERM
                }
            } else {
                // SAFETY: Closing pipe descriptors after failed `fork`.
                unsafe {
                    let _ = libc::close(pipe_fds[0]);
                    let _ = libc::close(pipe_fds[1]);
                }
                direct_execve_probe()
            }
        } else {
            direct_execve_probe()
        };

        let name = match errno {
            libc::EPERM => "EPERM (blocked by kernel BPF seccomp)".to_string(),
            libc::ENOENT => "ENOENT (/bin/sh absent)".to_string(),
            other => format!("errno={other}"),
        };

        NoShellProof {
            sh_exists_in_vfs: sh_exists,
            execve_errno: errno,
            execve_error_name: name.clone(),
            summary: format!("sh_exists={sh_exists}, execve(\"/bin/sh\") -> {name}"),
        }
    }

    fn request_shutdown(&self, mode: RebootMode) -> Result<(), String> {
        let _ = self.trigger_chaos(ChaosKind::StopAll);
        if let Some(sup) = &self.supervisor {
            sup.stop_all();
        }
        if let Some(reflex) = &self.reflex {
            let _ = reflex.disarm_magic_close();
        }
        rustix::fs::sync();
        if std::process::id() == 1 {
            let cmd = match mode {
                RebootMode::PowerOff => RebootCommand::PowerOff,
                RebootMode::Restart => RebootCommand::Restart,
            };
            reboot(cmd).map_err(|e| format!("reboot(2) failed: {e}"))?;
        }
        Ok(())
    }

    fn inspect_worker_memory(&self) -> Option<ProcessMemoryDetail> {
        self.resolve_worker_pid().and_then(inspect_process_memory)
    }

    fn run_benchmark(&self, opts: BenchOptions) -> Result<BenchmarkSuiteReport, String> {
        let suite_start = Instant::now();
        self.pet_watchdog_best_effort();

        let want_cpu = matches!(opts.scope, BenchScope::All | BenchScope::Cpu);
        let want_mem = matches!(opts.scope, BenchScope::All | BenchScope::Memory);
        let want_disk = matches!(opts.scope, BenchScope::All | BenchScope::Disk);
        let want_llm = matches!(opts.scope, BenchScope::All | BenchScope::Llm);

        let svc_pids = self.current_service_pids();

        // 1. Optional Unload -> Reload cycle to isolate exact OS-only vs LLM-loaded footprint & load I/O
        let mut unloaded_sys_anon_kib: Option<u64> = None;
        let mut unloaded_worker_anon_kib: Option<u64> = None;
        let mut reload_metrics = None;
        let mut reload_disk_read_kib: Option<u64> = None;

        if opts.measure_unload_delta {
            if let Some(llm) = &self.llm {
                if llm.unload_model().is_ok() {
                    std::thread::sleep(Duration::from_millis(20));
                    if let Ok(unloaded_snap) =
                        collect_memory_footprint(self.resolve_worker_pid(), &svc_pids)
                    {
                        unloaded_sys_anon_kib = Some(unloaded_snap.system.anon_pages_kib);
                        unloaded_worker_anon_kib = unloaded_snap
                            .gemma_worker
                            .as_ref()
                            .map(|w| w.rss_anon_kib);
                    }
                    self.pet_watchdog_best_effort();
                    let d_before = read_block_device_stats();
                    if let Ok(m) = llm.reload_model() {
                        let d_after = read_block_device_stats();
                        reload_disk_read_kib = Some(
                            total_whole_disk_read_kib(&d_after)
                                .saturating_sub(total_whole_disk_read_kib(&d_before)),
                        );
                        reload_metrics = Some(m);
                    }
                    self.pet_watchdog_best_effort();
                }
            }
        }

        // 2. CPU Baseline
        let mut cpu_report = if want_cpu {
            let syscall_samples = if opts.iterations <= 1 { 200 } else { 500 };
            let r = run_cpu_benchmark(Duration::from_millis(120), syscall_samples)?;
            self.pet_watchdog_best_effort();
            Some(r)
        } else {
            None
        };

        // 3. Memory Footprint (before active inference pass)
        let mut mem_report = if want_mem {
            let mut m = collect_memory_footprint(self.resolve_worker_pid(), &svc_pids)?;
            m.unloaded_system_anon_kib = unloaded_sys_anon_kib;
            m.unloaded_worker_rss_anon_kib = unloaded_worker_anon_kib;
            if let Some(gw) = &m.gemma_worker {
                m.llm_heap_delta_kib = Some(
                    gw.rss_anon_kib
                        .saturating_sub(unloaded_worker_anon_kib.unwrap_or(0)),
                );
                m.llm_page_cache_kib = Some(gw.rss_file_kib);
            }
            Some(m)
        } else {
            None
        };

        // 4. Storage Capacity & I/O Microbenchmark
        let disk_report = if want_disk {
            let d = run_disk_benchmark(opts.disk_mib)?;
            self.pet_watchdog_best_effort();
            Some(d)
        } else {
            None
        };

        // 5. Phase-Split LLM Inference + Concurrent SCHED_IDLE Contention Probe
        let mut llm_report = None;
        if want_llm {
            if let Some(llm) = &self.llm {
                let info_now = llm.model_info();
                if info_now.loaded || info_now.arch == "standby" || info_now.arch == "warming-up" {
                    self.pet_watchdog_best_effort();
                    match llm.benchmark_inference(opts.iterations) {
                        Ok(mut rep) => {
                            if let Some(rm) = &reload_metrics {
                                rep.load_ms = Some(rm.load_ms);
                                rep.system_kv_prefill_ms = Some(rm.system_kv_prefill_ms);
                                rep.load_disk_read_kib = reload_disk_read_kib;
                            } else if let Some((l_ms, kv_ms)) = llm.load_timings_ms() {
                                rep.load_ms = Some(l_ms);
                                rep.system_kv_prefill_ms = Some(kv_ms);
                            }
                            llm_report = Some(rep);
                        }
                        Err(err) if matches!(opts.scope, BenchScope::Llm) => {
                            return Err(err);
                        }
                        Err(_) => {}
                    }
                    self.pet_watchdog_best_effort();

                    // Concurrent SCHED_IDLE contention check: measure Tier-0 syscall latency and
                    // non-LLM core busy % while `gemma-worker` actively runs a tool decode.
                    if let Some(cpu) = cpu_report.as_mut() {
                        if llm.model_info().loaded {
                            let pinned = llm.model_info().pinned_idle_cpus;
                            let stat_before = read_proc_stat_snapshot().ok();
                            let llm_ref = Arc::clone(llm);
                            let bg = std::thread::spawn(move || {
                                let _ = llm_ref.infer_tool("how much memory is free?", &[]);
                            });
                            std::thread::sleep(Duration::from_millis(5));
                            let load_lat = measure_tier0_syscall_latency(200);
                            let _ = bg.join();
                            if let (Some(sb), Ok(sa)) = (stat_before, read_proc_stat_snapshot()) {
                                let (_, _, cores_delta) = compute_cpu_usage_delta(&sb, &sa);
                                let non_llm: Vec<f32> = cores_delta
                                    .iter()
                                    .filter(|c| !pinned.contains(&(c.cpu_id as usize)))
                                    .map(|c| c.busy_pct)
                                    .collect();
                                if !non_llm.is_empty() {
                                    let avg = non_llm.iter().sum::<f32>() / (non_llm.len() as f32);
                                    cpu.non_llm_cores_busy_under_load_pct = Some(avg);
                                }
                            }
                            cpu.tier0_under_llm_load_latency = Some(load_lat);
                            cpu.thermal_celsius_after = read_thermals_celsius();
                            self.pet_watchdog_best_effort();
                        }
                    }

                    // Update post-inference `gemma-worker` peak RSS/page-cache fields.
                    if let Some(mem) = mem_report.as_mut() {
                        if let Some(post_gw) =
                            self.resolve_worker_pid().and_then(inspect_process_memory)
                        {
                            mem.post_infer_worker_rss_anon_kib = Some(post_gw.rss_anon_kib);
                            mem.post_infer_worker_rss_file_kib = Some(post_gw.rss_file_kib);
                            mem.llm_page_cache_kib = Some(post_gw.rss_file_kib);
                            mem.gemma_worker = Some(post_gw);
                        }
                    }
                } else if matches!(opts.scope, BenchScope::Llm) {
                    return Err(format!(
                        "LLM model is not loaded at `{}` ({})",
                        info_now.model_path, info_now.quantized_format
                    ));
                }
            }
        }

        let psi = get_psi_pressure().ok();
        let uptime_ms = console_io::read_uptime_ms();
        let total_bench_ms = suite_start.elapsed().as_millis() as u64;

        Ok(BenchmarkSuiteReport {
            schema_version: 1,
            uptime_ms,
            psi,
            cpu: cpu_report,
            memory: mem_report,
            disk: disk_report,
            llm: llm_report,
            total_bench_ms,
        })
    }
}

fn direct_execve_probe() -> i32 {
    let argv: [*const libc::c_char; 2] = [c"/bin/sh".as_ptr(), core::ptr::null()];
    let envp: [*const libc::c_char; 1] = [core::ptr::null()];
    // SAFETY: Fallback direct `execve("/bin/sh")` probe when `pipe2`/`fork` is unavailable;
    // under PID 1's `seccomp` filter `execve` immediately returns `EPERM`.
    unsafe {
        let rc = libc::execve(c"/bin/sh".as_ptr(), argv.as_ptr(), envp.as_ptr());
        if rc == 0 {
            0
        } else {
            *libc::__errno_location()
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use abi_contract::{ProcessSummary, StateSnapshot, ToolResult};
    use std::sync::Mutex as StdMutex;
    use std::time::Instant;

    struct MockExecutor {
        recorded: StdMutex<Vec<SysAdminTool>>,
        fail_next: bool,
    }

    impl MockExecutor {
        fn new(fail_next: bool) -> Self {
            Self {
                recorded: StdMutex::new(Vec::new()),
                fail_next,
            }
        }
    }

    impl SyscallExecutor for MockExecutor {
        fn execute(&self, tool: &SysAdminTool) -> ToolResult {
            self.recorded.lock().unwrap().push(tool.clone());
            if self.fail_next {
                ToolResult::failure(tool, 1, "mock failure")
            } else {
                ToolResult::success(
                    tool,
                    1,
                    ToolOutput::Mutated {
                        summary: "eth0 down".into(),
                    },
                )
            }
        }

        fn snapshot_before(&self, _tool: &SysAdminTool) -> Result<Option<StateSnapshot>, String> {
            Ok(None)
        }

        fn restore_snapshot(&self, _snapshot: &StateSnapshot) -> Result<String, String> {
            Ok("ok".into())
        }

        fn health_probe(&self, _snapshot: &StateSnapshot) -> Result<(), String> {
            Ok(())
        }

        fn describe_pid(&self, _pid: u32) -> Option<ProcessSummary> {
            None
        }
    }

    #[test]
    fn netdrop_invokes_set_link_state_down_on_eth0() {
        let mock = Arc::new(MockExecutor::new(false));
        let ctrl = Pid1SystemControl::new(mock.clone());
        let msg = ctrl.trigger_chaos(ChaosKind::NetDrop).expect("netdrop ok");
        assert!(msg.contains("eth0"));
        let calls = mock.recorded.lock().unwrap();
        assert_eq!(
            calls.as_slice(),
            &[SysAdminTool::SetLinkState {
                iface: "eth0".to_string(),
                up: false,
                mtu: None,
            }]
        );
    }

    #[test]
    fn netdrop_propagates_executor_error() {
        let mock = Arc::new(MockExecutor::new(true));
        let ctrl = Pid1SystemControl::new(mock);
        assert!(ctrl.trigger_chaos(ChaosKind::NetDrop).is_err());
    }

    #[test]
    fn memhog_rejects_zero_and_spawns_then_stops_cleanly() {
        let mock = Arc::new(MockExecutor::new(false));
        let ctrl = Pid1SystemControl::new(mock);
        assert!(ctrl.trigger_chaos(ChaosKind::MemHog { megabytes: 0 }).is_err());

        let msg = ctrl
            .trigger_chaos(ChaosKind::MemHog { megabytes: 2 })
            .expect("memhog spawn");
        assert!(msg.contains("chaos-memhog"));

        let pids = ctrl.active_chaos_pids();
        assert_eq!(pids.len(), 1);
        let child_pid = pids[0];
        assert!(is_pid_alive(child_pid));

        // Wait briefly for child to set its PR_SET_NAME comm string.
        let comm_path = format!("/proc/{child_pid}/comm");
        let start = Instant::now();
        let mut saw_name = false;
        while start.elapsed() < Duration::from_millis(250) {
            if let Ok(comm) = std::fs::read_to_string(&comm_path) {
                if comm.trim() == "chaos-memhog" {
                    saw_name = true;
                    break;
                }
            }
            std::thread::sleep(Duration::from_millis(5));
        }
        assert!(saw_name, "expected /proc/{child_pid}/comm to be chaos-memhog");

        let stop_msg = ctrl.trigger_chaos(ChaosKind::StopAll).expect("stop all");
        assert!(stop_msg.contains("stopped 1"));
        assert!(ctrl.active_chaos_pids().is_empty());
    }

    #[test]
    fn request_shutdown_non_pid1_stops_chaos_and_succeeds() {
        let mock = Arc::new(MockExecutor::new(false));
        let ctrl = Pid1SystemControl::new(mock);
        let _ = ctrl.trigger_chaos(ChaosKind::MemHog { megabytes: 1 }).unwrap();
        assert_eq!(ctrl.active_chaos_pids().len(), 1);
        ctrl.request_shutdown(RebootMode::PowerOff)
            .expect("non-pid1 shutdown ok");
        assert!(ctrl.active_chaos_pids().is_empty());
    }
}

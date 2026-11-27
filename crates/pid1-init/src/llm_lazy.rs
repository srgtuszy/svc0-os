//! Non-blocking forked `SCHED_IDLE` Gemma model worker (`LazyGemmaEngine`).
//!
//! Forks a dedicated `gemma-worker` child process (without `execve`) while `PID 1` is still
//! single-threaded so:
//! 1. `SVC0_READY` and Tier-0 `!` commands start in `< 400 ms` without waiting on GGUF loading.
//! 2. Any GGUF memory overcommit hits the OOM-killable `gemma-worker` child rather than triggering
//!    a `PID 1` kernel panic, and transitions `LazyGemmaEngine` cleanly to `Failed(...)`.

use abi_contract::{KernelEvent, LlmConstrainedEngine, LlmInferenceOutcome, ModelRuntimeInfo};
use llm_harness::{GemmaLlmHarness, DEFAULT_MODEL_PATH};
use serde::{de::DeserializeOwned, Deserialize, Serialize};
use std::fs::File;
use std::io::{self, Read, Write};
use std::os::fd::FromRawFd;
use std::sync::{Arc, Condvar, Mutex};

const MAX_IPC_FRAME_BYTES: usize = 16 * 1024 * 1024;

#[derive(Debug, Serialize, Deserialize)]
enum WorkerRequest {
    Infer {
        user_prompt: String,
        recent_events: Vec<KernelEvent>,
    },
}

#[derive(Debug, Serialize, Deserialize)]
enum WorkerResponse {
    InitReady(ModelRuntimeInfo),
    InitFailed(String),
    InferResult(Result<LlmInferenceOutcome, String>),
}

struct PipeClient {
    child_pid: i32,
    req_tx: File,
    resp_rx: File,
}

impl PipeClient {
    fn terminate_and_reap(&self) {
        if self.child_pid <= 0 {
            return;
        }
        // SAFETY: Sending `SIGKILL` to the owned `gemma-worker` child PID.
        unsafe {
            let _ = libc::kill(self.child_pid, libc::SIGKILL);
        }
        reap_child_pid(self.child_pid);
    }
}

enum EngineState {
    WarmingUp { child_pid: i32 },
    Unloaded(ModelRuntimeInfo),
    Ready {
        info: ModelRuntimeInfo,
        client: Arc<Mutex<PipeClient>>,
    },
    Failed(String),
}

struct LazyGemmaState {
    inner: Mutex<EngineState>,
    ready_cv: Condvar,
    model_path: String,
}

struct NotifyOnDrop<'a>(&'a LazyGemmaState);

impl Drop for NotifyOnDrop<'_> {
    fn drop(&mut self) {
        self.0.ready_cv.notify_all();
    }
}

/// Asynchronous background-loading wrapper around a forked `gemma-worker` running
/// [`GemmaLlmHarness`] and implementing [`abi_contract::LlmConstrainedEngine`].
pub struct LazyGemmaEngine {
    state: Arc<LazyGemmaState>,
}

impl LazyGemmaEngine {
    /// Fork `gemma-worker` to load [`DEFAULT_MODEL_PATH`] (`/models/model.gguf`) asynchronously.
    ///
    /// Must be called while the caller (`PID 1`) is still single-threaded so `fork()` is free of
    /// multi-threaded allocator/lock hazards.
    pub fn spawn_default() -> Self {
        Self::spawn_forked_with_loader(DEFAULT_MODEL_PATH, GemmaLlmHarness::new)
    }

    fn spawn_forked_with_loader<F>(model_path: impl Into<String>, loader: F) -> Self
    where
        F: FnOnce() -> GemmaLlmHarness,
    {
        let model_path = model_path.into();
        let mut req_fds = [-1i32; 2];
        let mut resp_fds = [-1i32; 2];

        // SAFETY: `req_fds` and `resp_fds` are valid 2-element arrays for `pipe2`.
        let pipes_ok = unsafe {
            libc::pipe2(req_fds.as_mut_ptr(), libc::O_CLOEXEC) == 0
                && libc::pipe2(resp_fds.as_mut_ptr(), libc::O_CLOEXEC) == 0
        };
        if !pipes_ok {
            close_fd_if_valid(req_fds[0]);
            close_fd_if_valid(req_fds[1]);
            close_fd_if_valid(resp_fds[0]);
            close_fd_if_valid(resp_fds[1]);
            return Self::failed(model_path, "failed to create IPC pipes for gemma-worker");
        }

        // SAFETY: Called during single-threaded PID 1 startup (or test setup) to isolate
        // Gemma memory allocations inside an OOM-killable child process without `execve`.
        let pid = unsafe { libc::fork() };
        if pid < 0 {
            // SAFETY: Reading thread-local errno after failed `fork`.
            let err = unsafe { *libc::__errno_location() };
            close_fd_if_valid(req_fds[0]);
            close_fd_if_valid(req_fds[1]);
            close_fd_if_valid(resp_fds[0]);
            close_fd_if_valid(resp_fds[1]);
            return Self::failed(model_path, format!("fork() for gemma-worker failed: errno={err}"));
        }

        if pid == 0 {
            close_fd_if_valid(req_fds[1]);
            close_fd_if_valid(resp_fds[0]);
            run_gemma_worker_child(req_fds[0], resp_fds[1], loader);
        }

        // Parent closes child's pipe ends.
        close_fd_if_valid(req_fds[0]);
        close_fd_if_valid(resp_fds[1]);

        // SAFETY: `req_fds[1]` and `resp_fds[0]` are valid, uniquely owned pipe FDs in the parent.
        let req_tx = unsafe { File::from_raw_fd(req_fds[1]) };
        // SAFETY: `resp_fds[0]` is a valid, uniquely owned read-end pipe FD in the parent.
        let mut resp_rx = unsafe { File::from_raw_fd(resp_fds[0]) };

        let state = Arc::new(LazyGemmaState {
            inner: Mutex::new(EngineState::WarmingUp { child_pid: pid }),
            ready_cv: Condvar::new(),
            model_path: model_path.clone(),
        });

        let bg_state = Arc::clone(&state);
        let spawn_res = std::thread::Builder::new()
            .name("gemma-waiter".to_string())
            .spawn(move || {
                let _notify_guard = NotifyOnDrop(&bg_state);
                let init_outcome = read_frame::<WorkerResponse>(&mut resp_rx);
                match init_outcome {
                    Ok(Some(WorkerResponse::InitReady(info))) if info.loaded => {
                        let client = Arc::new(Mutex::new(PipeClient {
                            child_pid: pid,
                            req_tx,
                            resp_rx,
                        }));
                        if let Ok(mut guard) = bg_state.inner.lock() {
                            if matches!(*guard, EngineState::WarmingUp { .. }) {
                                *guard = EngineState::Ready { info, client };
                            } else {
                                // Shutdown raced with startup; terminate worker cleanly.
                                if let Ok(c) = client.lock() {
                                    c.terminate_and_reap();
                                }
                            }
                        }
                    }
                    Ok(Some(WorkerResponse::InitReady(info))) => {
                        drop(req_tx);
                        drop(resp_rx);
                        reap_child_pid(pid);
                        if let Ok(mut guard) = bg_state.inner.lock() {
                            if matches!(*guard, EngineState::WarmingUp { .. }) {
                                *guard = EngineState::Unloaded(info);
                            }
                        }
                    }
                    Ok(Some(WorkerResponse::InitFailed(reason))) => {
                        drop(req_tx);
                        drop(resp_rx);
                        reap_child_pid(pid);
                        if let Ok(mut guard) = bg_state.inner.lock() {
                            *guard = EngineState::Failed(reason);
                        }
                    }
                    Ok(Some(WorkerResponse::InferResult(_))) => {
                        drop(req_tx);
                        drop(resp_rx);
                        terminate_pid(pid);
                        if let Ok(mut guard) = bg_state.inner.lock() {
                            *guard = EngineState::Failed(
                                "unexpected response from gemma-worker during init".to_string(),
                            );
                        }
                    }
                    Ok(None) => {
                        drop(req_tx);
                        drop(resp_rx);
                        let status_desc = wait_and_describe_exit(pid);
                        if let Ok(mut guard) = bg_state.inner.lock() {
                            if matches!(*guard, EngineState::WarmingUp { .. }) {
                                *guard = EngineState::Failed(format!(
                                    "gemma-worker terminated during model load ({status_desc})"
                                ));
                            }
                        }
                    }
                    Err(err) => {
                        drop(req_tx);
                        drop(resp_rx);
                        terminate_pid(pid);
                        if let Ok(mut guard) = bg_state.inner.lock() {
                            *guard = EngineState::Failed(format!(
                                "gemma-worker IPC read error during init: {err}"
                            ));
                        }
                    }
                }
            });

        if spawn_res.is_err() {
            terminate_pid(pid);
            return Self::failed(model_path, "failed to spawn gemma-waiter thread");
        }

        Self { state }
    }

    fn failed(model_path: String, reason: impl Into<String>) -> Self {
        Self {
            state: Arc::new(LazyGemmaState {
                inner: Mutex::new(EngineState::Failed(reason.into())),
                ready_cv: Condvar::new(),
                model_path,
            }),
        }
    }

    /// Terminate any active `gemma-worker` child cleanly on shutdown.
    pub fn shutdown(&self) {
        let mut child_to_kill: Option<i32> = None;
        let mut client_to_kill: Option<Arc<Mutex<PipeClient>>> = None;

        if let Ok(mut guard) = self.state.inner.lock() {
            match &*guard {
                EngineState::WarmingUp { child_pid } => {
                    child_to_kill = Some(*child_pid);
                    *guard = EngineState::Failed("shutdown requested".to_string());
                }
                EngineState::Ready { client, .. } => {
                    client_to_kill = Some(Arc::clone(client));
                    *guard = EngineState::Failed("shutdown requested".to_string());
                }
                EngineState::Unloaded(_) | EngineState::Failed(_) => {}
            }
        }
        self.state.ready_cv.notify_all();

        if let Some(pid) = child_to_kill {
            terminate_pid(pid);
        }
        if let Some(client) = client_to_kill {
            if let Ok(c) = client.lock() {
                c.terminate_and_reap();
            }
        }
    }

    fn acquire_ready(&self) -> Result<Arc<Mutex<PipeClient>>, String> {
        let mut guard = self
            .state
            .inner
            .lock()
            .map_err(|_| "lazy gemma state mutex poisoned".to_string())?;
        while matches!(*guard, EngineState::WarmingUp { .. }) {
            guard = self
                .state
                .ready_cv
                .wait(guard)
                .map_err(|_| "lazy gemma condvar wait poisoned".to_string())?;
        }
        match &*guard {
            EngineState::Ready { client, .. } => Ok(Arc::clone(client)),
            EngineState::Unloaded(info) => Err(format!(
                "LLM model not loaded at `{}` ({})",
                info.model_path, info.quantized_format
            )),
            EngineState::Failed(reason) => Err(format!("LLM engine failed: {reason}")),
            EngineState::WarmingUp { .. } => unreachable!(),
        }
    }
}

impl Drop for LazyGemmaEngine {
    fn drop(&mut self) {
        self.shutdown();
    }
}

impl LlmConstrainedEngine for LazyGemmaEngine {
    fn infer_tool(
        &self,
        user_prompt: &str,
        recent_events: &[KernelEvent],
    ) -> Result<LlmInferenceOutcome, String> {
        let client = self.acquire_ready()?;
        let mut guard = client
            .lock()
            .map_err(|_| "gemma-worker IPC mutex poisoned".to_string())?;

        let req = WorkerRequest::Infer {
            user_prompt: user_prompt.to_string(),
            recent_events: recent_events.to_vec(),
        };
        if let Err(err) = write_frame(&mut guard.req_tx, &req) {
            guard.terminate_and_reap();
            let reason = format!("gemma-worker IPC write failed: {err}");
            drop(guard);
            if let Ok(mut st) = self.state.inner.lock() {
                *st = EngineState::Failed(reason.clone());
            }
            return Err(reason);
        }

        match read_frame::<WorkerResponse>(&mut guard.resp_rx) {
            Ok(Some(WorkerResponse::InferResult(res))) => res,
            Ok(Some(_)) => Err("unexpected response variant from gemma-worker".to_string()),
            Ok(None) => {
                let status_desc = wait_and_describe_exit(guard.child_pid);
                let reason = format!("gemma-worker terminated during inference ({status_desc})");
                drop(guard);
                if let Ok(mut st) = self.state.inner.lock() {
                    *st = EngineState::Failed(reason.clone());
                }
                Err(reason)
            }
            Err(err) => {
                guard.terminate_and_reap();
                let reason = format!("gemma-worker IPC read failed: {err}");
                drop(guard);
                if let Ok(mut st) = self.state.inner.lock() {
                    *st = EngineState::Failed(reason.clone());
                }
                Err(reason)
            }
        }
    }

    fn model_info(&self) -> ModelRuntimeInfo {
        let Ok(guard) = self.state.inner.lock() else {
            return ModelRuntimeInfo {
                loaded: false,
                arch: "error".to_string(),
                model_path: self.state.model_path.clone(),
                quantized_format: "state lock poisoned".to_string(),
                pinned_idle_cpus: Vec::new(),
                system_kv_tokens: 0,
            };
        };
        match &*guard {
            EngineState::WarmingUp { .. } => ModelRuntimeInfo {
                loaded: false,
                arch: "warming-up".to_string(),
                model_path: self.state.model_path.clone(),
                quantized_format: "loading in background (SCHED_IDLE)".to_string(),
                pinned_idle_cpus: Vec::new(),
                system_kv_tokens: 0,
            },
            EngineState::Unloaded(info) | EngineState::Ready { info, .. } => info.clone(),
            EngineState::Failed(reason) => ModelRuntimeInfo {
                loaded: false,
                arch: "failed".to_string(),
                model_path: self.state.model_path.clone(),
                quantized_format: reason.clone(),
                pinned_idle_cpus: Vec::new(),
                system_kv_tokens: 0,
            },
        }
    }
}

fn run_gemma_worker_child<F>(req_read_fd: i32, resp_write_fd: i32, loader: F) -> !
where
    F: FnOnce() -> GemmaLlmHarness,
{
    // SAFETY: Resetting inherited parent signal handlers and binding child death to parent exit
    // inside the forked `gemma-worker` process.
    unsafe {
        crate::signals::reset_child_signals(libc::SIG_DFL, 0);
        libc::prctl(libc::PR_SET_NAME, c"gemma-worker".as_ptr(), 0, 0, 0);
        libc::prctl(libc::PR_SET_PDEATHSIG, libc::SIGKILL, 0, 0, 0);
    }
    // Prefer OOM-killing `gemma-worker` before any other userland state if memory is exhausted.
    let _ = std::fs::write("/proc/self/oom_score_adj", "500");

    // SAFETY: `req_read_fd` and `resp_write_fd` are uniquely owned pipe FDs in the child.
    let mut req_rx = unsafe { File::from_raw_fd(req_read_fd) };
    // SAFETY: `resp_write_fd` is a uniquely owned write-end pipe FD in the child.
    let mut resp_tx = unsafe { File::from_raw_fd(resp_write_fd) };

    let loaded = std::panic::catch_unwind(std::panic::AssertUnwindSafe(loader));
    let harness = match loaded {
        Ok(h) => h,
        Err(_) => {
            let _ = write_frame(
                &mut resp_tx,
                &WorkerResponse::InitFailed("gemma-worker panicked during initialization".into()),
            );
            std::process::exit(1);
        }
    };

    let info = harness.model_info();
    let is_loaded = info.loaded;
    if write_frame(&mut resp_tx, &WorkerResponse::InitReady(info)).is_err() {
        std::process::exit(1);
    }
    if !is_loaded {
        std::process::exit(0);
    }

    while let Ok(Some(req)) = read_frame::<WorkerRequest>(&mut req_rx) {
        match req {
            WorkerRequest::Infer {
                user_prompt,
                recent_events,
            } => {
                let res = match std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
                    harness.infer_tool(&user_prompt, &recent_events)
                })) {
                    Ok(r) => r,
                    Err(_) => Err("gemma-worker panicked during inference".to_string()),
                };
                if write_frame(&mut resp_tx, &WorkerResponse::InferResult(res)).is_err() {
                    break;
                }
            }
        }
    }

    std::process::exit(0);
}

fn write_frame<T: Serialize>(writer: &mut impl Write, msg: &T) -> io::Result<()> {
    let payload = serde_json::to_vec(msg)
        .map_err(|e| io::Error::new(io::ErrorKind::InvalidData, e))?;
    if payload.len() > MAX_IPC_FRAME_BYTES {
        return Err(io::Error::new(
            io::ErrorKind::InvalidInput,
            "IPC frame exceeds max size",
        ));
    }
    let len_bytes = (payload.len() as u32).to_le_bytes();
    writer.write_all(&len_bytes)?;
    writer.write_all(&payload)?;
    writer.flush()
}

fn read_frame<T: DeserializeOwned>(reader: &mut impl Read) -> io::Result<Option<T>> {
    let mut len_buf = [0u8; 4];
    match read_exact_or_eof(reader, &mut len_buf)? {
        false => return Ok(None),
        true => {}
    }
    let len = u32::from_le_bytes(len_buf) as usize;
    if len == 0 || len > MAX_IPC_FRAME_BYTES {
        return Err(io::Error::new(
            io::ErrorKind::InvalidData,
            format!("invalid IPC frame length {len}"),
        ));
    }
    let mut payload = vec![0u8; len];
    reader.read_exact(&mut payload)?;
    let msg = serde_json::from_slice(&payload)
        .map_err(|e| io::Error::new(io::ErrorKind::InvalidData, e))?;
    Ok(Some(msg))
}

fn read_exact_or_eof(reader: &mut impl Read, mut buf: &mut [u8]) -> io::Result<bool> {
    let total = buf.len();
    while !buf.is_empty() {
        match reader.read(buf) {
            Ok(0) => {
                return if buf.len() == total {
                    Ok(false)
                } else {
                    Err(io::Error::new(
                        io::ErrorKind::UnexpectedEof,
                        "truncated IPC frame header",
                    ))
                };
            }
            Ok(n) => {
                let (_, rest) = buf.split_at_mut(n);
                buf = rest;
            }
            Err(e) if e.kind() == io::ErrorKind::Interrupted => continue,
            Err(e) => return Err(e),
        }
    }
    Ok(true)
}

fn close_fd_if_valid(fd: i32) {
    if fd >= 0 {
        // SAFETY: Closing a valid owned file descriptor.
        unsafe {
            let _ = libc::close(fd);
        }
    }
}

fn terminate_pid(pid: i32) {
    if pid <= 0 {
        return;
    }
    // SAFETY: Sending `SIGKILL` to the owned `gemma-worker` child PID.
    unsafe {
        let _ = libc::kill(pid, libc::SIGKILL);
    }
    reap_child_pid(pid);
}

fn reap_child_pid(pid: i32) {
    if pid <= 0 {
        return;
    }
    for _ in 0..25 {
        let mut status: libc::c_int = 0;
        // SAFETY: Non-blocking `waitpid` on owned child PID; `status` is valid stack storage.
        let rc = unsafe { libc::waitpid(pid, &mut status, libc::WNOHANG) };
        if rc == pid {
            return;
        }
        if rc == -1 {
            // SAFETY: Reading thread-local errno after `waitpid`.
            let err = unsafe { *libc::__errno_location() };
            if err == libc::ECHILD {
                return;
            }
        }
        std::thread::sleep(std::time::Duration::from_millis(2));
    }
}

fn wait_and_describe_exit(pid: i32) -> String {
    if pid <= 0 {
        return "invalid pid".to_string();
    }
    let mut status: libc::c_int = 0;
    loop {
        // SAFETY: Waiting on owned child PID; `status` is valid stack storage.
        let rc = unsafe { libc::waitpid(pid, &mut status, 0) };
        if rc == pid {
            if libc::WIFSIGNALED(status) {
                let sig = libc::WTERMSIG(status);
                return if sig == libc::SIGKILL {
                    "killed by SIGKILL / OOM killer".to_string()
                } else {
                    format!("killed by signal {sig}")
                };
            }
            if libc::WIFEXITED(status) {
                return format!("exit status {}", libc::WEXITSTATUS(status));
            }
            return format!("raw status {status}");
        }
        // SAFETY: Reading thread-local errno after `waitpid`.
        let err = unsafe { *libc::__errno_location() };
        if err == libc::EINTR {
            continue;
        }
        return "already reaped (likely OOM/SIGKILL)".to_string();
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use abi_contract::{PsiResource, SysAdminTool};
    use std::time::{Duration, Instant};

    #[test]
    fn ipc_frame_roundtrip_and_eof() {
        let mut buf = Vec::new();
        let req = WorkerRequest::Infer {
            user_prompt: "check memory".into(),
            recent_events: vec![KernelEvent::PsiSpike {
                resource: PsiResource::Memory,
                some_avg10: 10.5,
                full_avg10: 1.0,
            }],
        };
        write_frame(&mut buf, &req).unwrap();
        let mut cursor = io::Cursor::new(buf);
        let decoded: WorkerRequest = read_frame(&mut cursor).unwrap().unwrap();
        assert_eq!(decoded.user_prompt_for_test(), "check memory");
        assert!(read_frame::<WorkerRequest>(&mut cursor).unwrap().is_none());
    }

    impl WorkerRequest {
        fn user_prompt_for_test(&self) -> &str {
            match self {
                Self::Infer { user_prompt, .. } => user_prompt,
            }
        }
    }

    #[test]
    fn forked_worker_transitions_to_unloaded_when_model_absent() {
        let engine = LazyGemmaEngine::spawn_forked_with_loader("/nonexistent/model.gguf", || {
            std::thread::sleep(Duration::from_millis(30));
            GemmaLlmHarness::new()
        });

        let early = engine.model_info();
        assert!(!early.loaded);
        assert!(early.arch == "warming-up" || early.arch == "unloaded");

        let err = engine
            .infer_tool("show memory", &[])
            .expect_err("no model file in test env");
        assert!(err.contains("not loaded"), "unexpected err: {err}");
        assert_eq!(engine.model_info().arch, "unloaded");
    }

    #[test]
    fn forked_worker_panic_or_crash_transitions_to_failed_without_hanging() {
        let engine = LazyGemmaEngine::spawn_forked_with_loader("/models/crash.gguf", || {
            panic!("simulated loader panic / crash");
        });

        let start = Instant::now();
        let err = engine
            .infer_tool("show memory", &[])
            .expect_err("panic must return error, not hang");
        assert!(start.elapsed() < Duration::from_secs(2));
        assert!(err.contains("failed"), "unexpected err: {err}");
        assert_eq!(engine.model_info().arch, "failed");

        // Also test abrupt `_exit(9)` (simulating OOM kill before InitReady).
        let oom_engine = LazyGemmaEngine::spawn_forked_with_loader("/models/oom.gguf", || {
            // SAFETY: Simulating sudden OOM termination inside child process only.
            unsafe { libc::_exit(137) };
        });
        let err2 = oom_engine
            .infer_tool("show memory", &[])
            .expect_err("abrupt exit must fail cleanly");
        assert!(err2.contains("terminated") || err2.contains("failed"), "unexpected err2: {err2}");
        assert_eq!(oom_engine.model_info().arch, "failed");
        let _ = SysAdminTool::GetMemoryStats;
    }
}

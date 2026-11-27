//! Unified stateful REPL engine shared by raw UART and embedded SSH2 consoles.

use std::fmt::Write as _;
use std::sync::Arc;
use std::time::Instant;

use abi_contract::{
    GuardedExecutionOutcome, LlmConstrainedEngine, ReflexController, SysAdminTool,
    SyscallExecutor, SystemControl,
};

use crate::tier0::{help_text, parse_tier0_command, AutoModeAction, Tier0Command};

/// Shared subsystem handles backing all active UART and SSH console sessions.
pub struct ConsoleContext {
    pub syscall_executor: Arc<dyn SyscallExecutor>,
    pub llm_engine: Arc<dyn LlmConstrainedEngine>,
    pub reflex: Arc<dyn ReflexController>,
    pub system_control: Arc<dyn SystemControl>,
}

impl ConsoleContext {
    /// Construct a new [`ConsoleContext`] shared across UART and SSH sessions.
    pub fn new(
        syscall_executor: Arc<dyn SyscallExecutor>,
        llm_engine: Arc<dyn LlmConstrainedEngine>,
        reflex: Arc<dyn ReflexController>,
        system_control: Arc<dyn SystemControl>,
    ) -> Self {
        Self {
            syscall_executor,
            llm_engine,
            reflex,
            system_control,
        }
    }
}

/// Result of handling a single line of console input.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct ReplOutcome {
    pub output: String,
    pub should_exit: bool,
}

impl ReplOutcome {
    fn text(output: impl Into<String>) -> Self {
        Self {
            output: output.into(),
            should_exit: false,
        }
    }

    fn exit(output: impl Into<String>) -> Self {
        Self {
            output: output.into(),
            should_exit: true,
        }
    }

    /// Exit code (`0` on success, `1` if the command/tool was rejected, malformed, or errored).
    pub fn exit_code(&self) -> u32 {
        let failed = self.output.lines().any(|line| {
            line.starts_with("[err]")
                || line.starts_with("[rejected]")
                || line.starts_with("[gemma] error:")
                || line.starts_with("[chaos] error:")
                || line.starts_with("[svc0] shutdown error:")
                || line.starts_with("[tier0] unknown ")
                || line.starts_with("[tier0] usage:")
                || line.starts_with("[tier0] invalid ")
                || line.starts_with("[tier0] unsupported ")
        });
        u32::from(failed)
    }
}

/// Stateful per-connection REPL session tracking pending `[y/N]` destructive confirmations
/// and per-session `!auto` approval mode (`false` by default).
pub struct ReplSession {
    ctx: Arc<ConsoleContext>,
    pending_confirmation: Option<SysAdminTool>,
    auto_approve: bool,
}

impl ReplSession {
    pub fn new(ctx: Arc<ConsoleContext>) -> Self {
        Self {
            ctx,
            pending_confirmation: None,
            auto_approve: false,
        }
    }

    pub fn context(&self) -> &Arc<ConsoleContext> {
        &self.ctx
    }

    pub fn is_auto_approve(&self) -> bool {
        self.auto_approve
    }

    pub fn set_auto_approve(&mut self, enabled: bool) -> bool {
        self.auto_approve = enabled;
        self.auto_approve
    }

    pub fn toggle_auto_approve(&mut self) -> bool {
        self.auto_approve = !self.auto_approve;
        self.auto_approve
    }

    pub fn has_pending_confirmation(&self) -> bool {
        self.pending_confirmation.is_some()
    }

    pub fn prompt(&self) -> &'static str {
        if self.pending_confirmation.is_some() {
            "svc0 [y/N]# "
        } else {
            "svc0# "
        }
    }

    /// Process a single line of input through pending confirmation, Tier-0 `!` fast path,
    /// or Tier-1 constrained Gemma inference.
    pub fn handle_line(&mut self, line: &str) -> ReplOutcome {
        let trimmed = line.trim();

        if let Some(pending_tool) = self.pending_confirmation.take() {
            if trimmed.eq_ignore_ascii_case("y") || trimmed.eq_ignore_ascii_case("yes") {
                let outcome = self.ctx.reflex.execute_guarded(
                    &pending_tool,
                    self.ctx.syscall_executor.as_ref(),
                    true,
                );
                return ReplOutcome::text(self.format_guarded_outcome(outcome));
            }
            return ReplOutcome::text(format!(
                "[safety] cancelled pending {}\n",
                pending_tool.name()
            ));
        }

        if trimmed.is_empty() {
            return ReplOutcome::text("");
        }

        if let Some(parsed) = parse_tier0_command(trimmed) {
            return self.handle_tier0(parsed);
        }

        self.handle_tier1(trimmed)
    }

    fn handle_tier0(&mut self, parsed: Result<Tier0Command, String>) -> ReplOutcome {
        let started = Instant::now();
        let cmd = match parsed {
            Ok(c) => c,
            Err(err) => return ReplOutcome::text(format!("[tier0] {err}\n")),
        };

        match cmd {
            Tier0Command::Help => ReplOutcome::text(help_text()),
            Tier0Command::Ping => {
                let pid = std::process::id();
                let uptime_ms = read_uptime_ms();
                ReplOutcome::text(format!("PONG pid={pid} uptime={uptime_ms}ms\n"))
            }
            Tier0Command::ProveNoShell => {
                let proof = self.ctx.system_control.prove_no_shell();
                ReplOutcome::text(format!("[noshell] {}\n", proof.summary))
            }
            Tier0Command::Chaos(kind) => match self.ctx.system_control.trigger_chaos(kind) {
                Ok(msg) => ReplOutcome::text(format!("[chaos] {msg}\n")),
                Err(err) => ReplOutcome::text(format!("[chaos] error: {err}\n")),
            },
            Tier0Command::Auto(action) => {
                let enabled = match action {
                    AutoModeAction::Toggle => self.toggle_auto_approve(),
                    AutoModeAction::Set(val) => self.set_auto_approve(val),
                };
                let state = if enabled { "ON" } else { "OFF" };
                ReplOutcome::text(format!(
                    "[auto] session autonomous destructive confirmation: {state}\n"
                ))
            }
            Tier0Command::Events { limit } => {
                let events = self.ctx.reflex.recent_events(limit);
                if events.is_empty() {
                    return ReplOutcome::text("[reflex] no recent kernel events\n");
                }
                let mut out = String::new();
                for ev in events {
                    let _ = writeln!(out, "{ev}");
                }
                ReplOutcome::text(out)
            }
            Tier0Command::Model => {
                let info = self.ctx.llm_engine.model_info();
                let state = if info.loaded { "loaded" } else { "unloaded" };
                ReplOutcome::text(format!(
                    "[model] state={state} arch={} fmt={} path={} cpus={:?} sys_kv_tokens={}\n",
                    info.arch,
                    info.quantized_format,
                    info.model_path,
                    info.pinned_idle_cpus,
                    info.system_kv_tokens
                ))
            }
            Tier0Command::Shutdown(mode) => {
                match self.ctx.system_control.request_shutdown(mode) {
                    Ok(()) => ReplOutcome::exit(format!(
                        "[svc0] syncing filesystems and initiating {mode:?}...\n"
                    )),
                    Err(err) => ReplOutcome::text(format!("[svc0] shutdown error: {err}\n")),
                }
            }
            Tier0Command::Tool(tool) => {
                let auto = self.auto_approve;
                let outcome = self.ctx.reflex.execute_guarded(
                    &tool,
                    self.ctx.syscall_executor.as_ref(),
                    auto,
                );
                let elapsed_us = started.elapsed().as_micros();
                let body = self.format_guarded_outcome(outcome);
                ReplOutcome::text(format!("[tier0] {elapsed_us} us\n{body}"))
            }
        }
    }

    fn handle_tier1(&mut self, input: &str) -> ReplOutcome {
        let events = self.ctx.reflex.recent_events(5);
        let inf = match self.ctx.llm_engine.infer_tool(input, &events) {
            Ok(outcome) => outcome,
            Err(err) => return ReplOutcome::text(format!("[gemma] error: {err}\n")),
        };

        let mut out = format!(
            "[gemma] {} ({} tok, {} ms, {:.1} tok/s)\n",
            inf.raw_json, inf.generated_tokens, inf.elapsed_ms, inf.tokens_per_sec
        );

        let auto = self.auto_approve;
        let guarded = self.ctx.reflex.execute_guarded(
            &inf.tool,
            self.ctx.syscall_executor.as_ref(),
            auto,
        );
        out.push_str(&self.format_guarded_outcome(guarded));
        ReplOutcome::text(out)
    }

    fn format_guarded_outcome(&mut self, outcome: GuardedExecutionOutcome) -> String {
        match outcome {
            GuardedExecutionOutcome::Executed(res) => res.to_string(),
            GuardedExecutionOutcome::RolledBack {
                attempted,
                probe_error,
                restored_summary,
            } => {
                format!(
                    "[rollback] {} health probe failed ({probe_error}) -> reverted: {restored_summary}\n{attempted}",
                    attempted.tool_name
                )
            }
            GuardedExecutionOutcome::ConfirmationRequired { tool, prompt } => {
                self.pending_confirmation = Some(tool);
                format!("[safety] {prompt}\n")
            }
            GuardedExecutionOutcome::Rejected(reason) => {
                format!("[rejected] {reason}\n")
            }
        }
    }
}

/// Read kernel uptime in milliseconds from `/proc/uptime` (returns `0` if unavailable).
pub fn read_uptime_ms() -> u64 {
    std::fs::read_to_string("/proc/uptime")
        .ok()
        .and_then(|s| s.split_whitespace().next()?.parse::<f64>().ok())
        .map(|secs| (secs * 1000.0) as u64)
        .unwrap_or(0)
}

#[cfg(test)]
pub(crate) mod test_support {
    use super::*;
    use abi_contract::{
        ChaosKind, KernelEvent, MemoryStats, ModelRuntimeInfo, NoShellProof, PsiResource,
        RebootMode, StateSnapshot, ToolOutput, ToolResult, ToolSafetyClass,
    };
    use std::sync::atomic::{AtomicBool, Ordering};
    use std::sync::Mutex;

    pub struct MockSyscallExecutor {
        pub executed: Mutex<Vec<SysAdminTool>>,
    }

    impl MockSyscallExecutor {
        pub fn new() -> Self {
            Self {
                executed: Mutex::new(Vec::new()),
            }
        }
    }

    impl SyscallExecutor for MockSyscallExecutor {
        fn execute(&self, tool: &SysAdminTool) -> ToolResult {
            self.executed.lock().unwrap().push(tool.clone());
            match tool {
                SysAdminTool::GetMemoryStats => ToolResult::success(
                    tool,
                    12,
                    ToolOutput::Memory(MemoryStats {
                        total_kib: 524288,
                        available_kib: 400000,
                        free_kib: 300000,
                        cached_kib: 90000,
                        anon_pages_kib: 24000,
                        slab_kib: 12000,
                    }),
                ),
                other => ToolResult::success(
                    other,
                    25,
                    ToolOutput::Mutated {
                        summary: format!("executed {}", other.name()),
                    },
                ),
            }
        }

        fn snapshot_before(&self, _tool: &SysAdminTool) -> Result<Option<StateSnapshot>, String> {
            Ok(None)
        }

        fn restore_snapshot(&self, _snapshot: &StateSnapshot) -> Result<String, String> {
            Ok("restored".into())
        }

        fn health_probe(&self, _snapshot: &StateSnapshot) -> Result<(), String> {
            Ok(())
        }

        fn describe_pid(&self, pid: u32) -> Option<abi_contract::ProcessSummary> {
            Some(abi_contract::ProcessSummary {
                pid,
                ppid: 1,
                state: 'S',
                rss_kib: 65536,
                threads: 1,
                name: "chaos-memhog".into(),
            })
        }
    }

    pub struct MockLlmEngine {
        pub next_tool: Mutex<SysAdminTool>,
    }

    impl MockLlmEngine {
        pub fn new(tool: SysAdminTool) -> Self {
            Self {
                next_tool: Mutex::new(tool),
            }
        }
    }

    impl LlmConstrainedEngine for MockLlmEngine {
        fn infer_tool(
            &self,
            _user_prompt: &str,
            _recent_events: &[KernelEvent],
        ) -> Result<abi_contract::LlmInferenceOutcome, String> {
            let tool = self.next_tool.lock().unwrap().clone();
            let raw_json = serde_json::to_string(&tool).unwrap();
            Ok(abi_contract::LlmInferenceOutcome {
                raw_json,
                tool,
                generated_tokens: 9,
                elapsed_ms: 45,
                tokens_per_sec: 200.0,
            })
        }

        fn model_info(&self) -> ModelRuntimeInfo {
            ModelRuntimeInfo {
                loaded: true,
                arch: "gemma3".into(),
                model_path: "/models/model.gguf".into(),
                quantized_format: "Q8_0".into(),
                pinned_idle_cpus: vec![0, 1],
                system_kv_tokens: 120,
            }
        }
    }

    pub struct MockReflexController {
        pub force_rollback_on_reversible: AtomicBool,
        pub events: Mutex<Vec<KernelEvent>>,
        pub calls: Mutex<Vec<(SysAdminTool, bool)>>,
    }

    impl MockReflexController {
        pub fn new() -> Self {
            Self {
                force_rollback_on_reversible: AtomicBool::new(false),
                events: Mutex::new(vec![KernelEvent::PsiSpike {
                    resource: PsiResource::Memory,
                    some_avg10: 12.5,
                    full_avg10: 3.2,
                }]),
                calls: Mutex::new(Vec::new()),
            }
        }
    }

    impl ReflexController for MockReflexController {
        fn execute_guarded(
            &self,
            tool: &SysAdminTool,
            executor: &dyn SyscallExecutor,
            confirmed_destructive: bool,
        ) -> GuardedExecutionOutcome {
            self.calls
                .lock()
                .unwrap()
                .push((tool.clone(), confirmed_destructive));

            if let Err(e) = tool.validate() {
                return GuardedExecutionOutcome::Rejected(e.to_string());
            }

            match tool.safety_class() {
                ToolSafetyClass::Destructive if !confirmed_destructive => {
                    let desc = if let SysAdminTool::KillProcess { pid, signal } = tool {
                        format!(
                            "Confirm destructive kill_process pid={pid} ({signal:?})? [y/N]"
                        )
                    } else {
                        format!("Confirm destructive {}? [y/N]", tool.name())
                    };
                    GuardedExecutionOutcome::ConfirmationRequired {
                        tool: tool.clone(),
                        prompt: desc,
                    }
                }
                ToolSafetyClass::Reversible
                    if self.force_rollback_on_reversible.load(Ordering::Acquire) =>
                {
                    let attempted = executor.execute(tool);
                    GuardedExecutionOutcome::RolledBack {
                        attempted,
                        probe_error: "gateway unreachable".into(),
                        restored_summary: "eth0 restored UP mtu 1500".into(),
                    }
                }
                _ => GuardedExecutionOutcome::Executed(executor.execute(tool)),
            }
        }

        fn recent_events(&self, limit: usize) -> Vec<KernelEvent> {
            self.events
                .lock()
                .unwrap()
                .iter()
                .take(limit)
                .cloned()
                .collect()
        }

        fn pet_watchdog(&self) -> Result<(), String> {
            Ok(())
        }
    }

    pub struct MockSystemControl {
        pub chaos_calls: Mutex<Vec<ChaosKind>>,
        pub shutdowns: Mutex<Vec<RebootMode>>,
    }

    impl MockSystemControl {
        pub fn new() -> Self {
            Self {
                chaos_calls: Mutex::new(Vec::new()),
                shutdowns: Mutex::new(Vec::new()),
            }
        }
    }

    impl SystemControl for MockSystemControl {
        fn trigger_chaos(&self, kind: ChaosKind) -> Result<String, String> {
            self.chaos_calls.lock().unwrap().push(kind);
            Ok(format!("triggered {kind:?}"))
        }

        fn prove_no_shell(&self) -> NoShellProof {
            NoShellProof {
                sh_exists_in_vfs: false,
                execve_errno: libc::EPERM,
                execve_error_name: "EPERM (blocked by kernel BPF seccomp)".into(),
                summary: "sh_exists=false, execve(\"/bin/sh\") -> EPERM (blocked by kernel BPF seccomp)".into(),
            }
        }

        fn request_shutdown(&self, mode: RebootMode) -> Result<(), String> {
            self.shutdowns.lock().unwrap().push(mode);
            Ok(())
        }
    }

    pub fn make_test_context(
        llm_tool: SysAdminTool,
    ) -> (
        Arc<ConsoleContext>,
        Arc<MockSyscallExecutor>,
        Arc<MockReflexController>,
        Arc<MockSystemControl>,
    ) {
        let exec = Arc::new(MockSyscallExecutor::new());
        let llm = Arc::new(MockLlmEngine::new(llm_tool));
        let reflex = Arc::new(MockReflexController::new());
        let sys = Arc::new(MockSystemControl::new());
        let ctx = Arc::new(ConsoleContext::new(
            exec.clone(),
            llm,
            reflex.clone(),
            sys.clone(),
        ));
        (ctx, exec, reflex, sys)
    }
}

#[cfg(test)]
mod tests {
    use super::test_support::*;
    use super::*;
    use abi_contract::{ChaosKind, RebootMode, SignalKind};
    use std::sync::atomic::Ordering;

    #[test]
    fn ping_noshell_model_events_chaos_and_shutdown() {
        let (ctx, _exec, _reflex, sys) = make_test_context(SysAdminTool::GetMemoryStats);
        let mut repl = ReplSession::new(ctx);

        let ping = repl.handle_line("!ping");
        assert!(ping.output.contains("PONG pid="));
        assert!(!ping.should_exit);

        let noshell = repl.handle_line("!prove-noshell");
        assert!(noshell.output.contains("[noshell] "));
        assert!(noshell
            .output
            .contains("EPERM (blocked by kernel BPF seccomp)"));

        let model = repl.handle_line("!model");
        assert!(model.output.contains("gemma3"));
        assert!(model.output.contains("Q8_0"));

        let events = repl.handle_line("!events");
        assert!(events.output.contains("[reflex] PSI Memory"));

        let chaos = repl.handle_line("!chaos memhog 32");
        assert!(chaos.output.contains("[chaos] triggered"));
        assert_eq!(
            *sys.chaos_calls.lock().unwrap(),
            vec![ChaosKind::MemHog { megabytes: 32 }]
        );

        let off = repl.handle_line("!poweroff");
        assert!(off.should_exit);
        assert_eq!(*sys.shutdowns.lock().unwrap(), vec![RebootMode::PowerOff]);
    }

    #[test]
    fn destructive_confirmation_accept_and_cancel_state_transitions() {
        let (ctx, exec, reflex, _sys) = make_test_context(SysAdminTool::GetMemoryStats);
        let mut repl = ReplSession::new(ctx);

        // Tier-0 !kill requires confirmation when !auto is off
        let step1 = repl.handle_line("!kill 42 SIGKILL");
        assert!(repl.has_pending_confirmation());
        assert_eq!(repl.prompt(), "svc0 [y/N]# ");
        assert!(step1.output.contains("[safety]"));
        assert!(step1.output.contains("[y/N]"));
        assert!(exec.executed.lock().unwrap().is_empty());

        // Declining with 'n' cancels without calling executor
        let cancel = repl.handle_line("n");
        assert!(!repl.has_pending_confirmation());
        assert_eq!(repl.prompt(), "svc0# ");
        assert!(cancel.output.contains("cancelled"));
        assert!(exec.executed.lock().unwrap().is_empty());

        // Confirming with 'y' executes with confirmed_destructive=true
        let _step2 = repl.handle_line("!kill 42 SIGTERM");
        assert!(repl.has_pending_confirmation());
        let confirm = repl.handle_line("y");
        assert!(!repl.has_pending_confirmation());
        assert!(confirm.output.contains("[ok] kill_process"));
        assert_eq!(
            *exec.executed.lock().unwrap(),
            vec![SysAdminTool::KillProcess {
                pid: 42,
                signal: SignalKind::SIGTERM
            }]
        );
        let calls = reflex.calls.lock().unwrap();
        assert_eq!(calls.last().unwrap().1, true);
    }

    #[test]
    fn auto_toggle_bypasses_confirmation_and_pid1_remains_rejected() {
        let (ctx, exec, _reflex, _sys) = make_test_context(SysAdminTool::GetMemoryStats);
        let mut repl = ReplSession::new(ctx);

        let auto_on = repl.handle_line("!auto on");
        assert!(auto_on.output.contains("ON"));

        // Destructive kill executes directly with !auto on
        let res = repl.handle_line("!kill 99 SIGKILL");
        assert!(!repl.has_pending_confirmation());
        assert!(res.output.contains("[ok] kill_process"));
        assert_eq!(exec.executed.lock().unwrap().len(), 1);

        // PID 1 is ALWAYS rejected even with !auto on
        let pid1 = repl.handle_line("!kill 1 SIGKILL");
        assert!(pid1.output.contains("[rejected]"));
        assert_eq!(exec.executed.lock().unwrap().len(), 1);

        let auto_off = repl.handle_line("!auto off");
        assert!(auto_off.output.contains("OFF"));
    }

    #[test]
    fn auto_mode_is_isolated_per_session() {
        let (ctx, _exec, _reflex, _sys) = make_test_context(SysAdminTool::GetMemoryStats);
        let mut ssh_session = ReplSession::new(ctx.clone());
        let mut uart_session = ReplSession::new(ctx);

        assert!(!ssh_session.is_auto_approve());
        assert!(!uart_session.is_auto_approve());

        let on = ssh_session.handle_line("!auto on");
        assert!(on.output.contains("ON"));
        assert!(ssh_session.is_auto_approve());
        assert!(!uart_session.is_auto_approve());

        let uart_kill = uart_session.handle_line("!kill 42 SIGKILL");
        assert!(uart_kill.output.contains("[safety]"));
        assert!(uart_session.has_pending_confirmation());
    }

    #[test]
    fn reversible_rollback_and_tier1_llm_flow() {
        let (ctx, _exec, reflex, _sys) = make_test_context(SysAdminTool::GetMemoryStats);
        reflex
            .force_rollback_on_reversible
            .store(true, Ordering::Release);
        let mut repl = ReplSession::new(ctx);

        // Tier-0 reversible command triggers rollback formatting
        let rb = repl.handle_line("!link eth0 down");
        assert!(rb.output.contains("[rollback] set_link_state"));
        assert!(rb.output.contains("gateway unreachable"));
        assert!(rb.output.contains("eth0 restored UP mtu 1500"));

        // Tier-1 plain-English query invokes LLM engine and executes ReadOnly tool
        let t1 = repl.handle_line("what is eating RAM?");
        assert!(t1.output.contains("[gemma] "));
        assert!(t1.output.contains("9 tok, 45 ms, 200.0 tok/s"));
        assert!(t1.output.contains("[ok] get_memory_stats"));
    }

    #[test]
    fn tier1_destructive_tool_uses_confirmation_gate() {
        let (ctx, exec, _reflex, _sys) = make_test_context(SysAdminTool::KillProcess {
            pid: 77,
            signal: SignalKind::SIGKILL,
        });
        let mut repl = ReplSession::new(ctx);

        let step1 = repl.handle_line("kill the runaway hog");
        assert!(step1.output.contains("[gemma]"));
        assert!(step1.output.contains("[safety]"));
        assert!(repl.has_pending_confirmation());
        assert!(exec.executed.lock().unwrap().is_empty());

        let step2 = repl.handle_line("yes");
        assert!(!repl.has_pending_confirmation());
        assert!(step2.output.contains("[ok] kill_process"));
        assert_eq!(exec.executed.lock().unwrap().len(), 1);
    }
}

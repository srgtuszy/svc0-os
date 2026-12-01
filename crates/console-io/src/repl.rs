//! Unified stateful REPL engine shared by raw UART and embedded SSH2 consoles.

use std::collections::VecDeque;
use std::fmt::Write as _;
use std::sync::Arc;
use std::time::Instant;

use abi_contract::{
    AgentDecision, ConversationTurn, GuardedExecutionOutcome, KernelEvent, LlmConstrainedEngine,
    PluginExecSpec, PluginHost, PluginSource, PluginSpec, PluginSummary, ReflexController,
    SysAdminTool, SyscallExecutor, SystemControl, ToolOutput, ToolResult, ToolSafetyClass,
    TurnRole, DEFAULT_TOP_K_PLUGINS,
};
use plugin_registry::PluginRegistry;
use script_engine::{
    parse_plugin_alias_args, RunOptions, ScriptEngine, ScriptEngineConfig, ScriptRunOutcome,
};

use crate::tier0::{
    help_text, parse_tier0_command, AutoModeAction, ModelControlAction, PluginCliCommand,
    ScriptCliCommand, Tier0Command,
};

/// Maximum number of [`ConversationTurn`] entries retained per REPL session.
pub const MAX_HISTORY_TURNS: usize = 24;

/// Maximum number of tool-selection steps in a single Tier-1 ReAct turn before forcing
/// an English summary reply.
pub const MAX_REACT_STEPS: usize = 6;

/// Shared subsystem handles backing all active UART and SSH console sessions.
pub struct ConsoleContext {
    pub syscall_executor: Arc<dyn SyscallExecutor>,
    pub llm_engine: Arc<dyn LlmConstrainedEngine>,
    pub reflex: Arc<dyn ReflexController>,
    pub system_control: Arc<dyn SystemControl>,
    pub script_engine: Arc<ScriptEngine>,
    pub plugin_host: Arc<dyn PluginHost>,
}

impl ConsoleContext {
    /// Construct a new [`ConsoleContext`] shared across UART and SSH sessions.
    pub fn new(
        syscall_executor: Arc<dyn SyscallExecutor>,
        llm_engine: Arc<dyn LlmConstrainedEngine>,
        reflex: Arc<dyn ReflexController>,
        system_control: Arc<dyn SystemControl>,
    ) -> Self {
        Self::with_script_engine(
            syscall_executor,
            llm_engine,
            reflex,
            system_control,
            Arc::new(ScriptEngine::new(ScriptEngineConfig::default())),
        )
    }

    /// Construct a [`ConsoleContext`] with an explicit shared [`ScriptEngine`].
    pub fn with_script_engine(
        syscall_executor: Arc<dyn SyscallExecutor>,
        llm_engine: Arc<dyn LlmConstrainedEngine>,
        reflex: Arc<dyn ReflexController>,
        system_control: Arc<dyn SystemControl>,
        script_engine: Arc<ScriptEngine>,
    ) -> Self {
        Self::with_plugins(
            syscall_executor,
            llm_engine,
            reflex,
            system_control,
            script_engine,
            Arc::new(PluginRegistry::with_core_plugins()),
        )
    }

    /// Construct a [`ConsoleContext`] with explicit shared [`ScriptEngine`] and [`PluginHost`].
    pub fn with_plugins(
        syscall_executor: Arc<dyn SyscallExecutor>,
        llm_engine: Arc<dyn LlmConstrainedEngine>,
        reflex: Arc<dyn ReflexController>,
        system_control: Arc<dyn SystemControl>,
        script_engine: Arc<ScriptEngine>,
        plugin_host: Arc<dyn PluginHost>,
    ) -> Self {
        Self {
            syscall_executor,
            llm_engine,
            reflex,
            system_control,
            script_engine,
            plugin_host,
        }
    }
}

/// Result of handling a single line of console input.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct ReplOutcome {
    pub output: String,
    pub should_exit: bool,
}

fn is_tier0_timing_header(line: &str) -> bool {
    let Some(rest) = line.strip_prefix("[tier0] ") else {
        return false;
    };
    let Some(num) = rest.strip_suffix(" us") else {
        return false;
    };
    !num.is_empty() && num.bytes().all(|b| b.is_ascii_digit())
}

fn is_anaphoric_followup_input(prompt: &str) -> bool {
    prompt
        .split(|c: char| !c.is_ascii_alphanumeric())
        .filter(|w| !w.is_empty())
        .any(|w| {
            matches!(
                w.to_ascii_lowercase().as_str(),
                "it" | "its" | "that" | "those" | "them" | "again" | "same"
            )
        })
}

fn scoped_retriever_history<'a>(
    history: &'a [ConversationTurn],
    input: &str,
) -> &'a [ConversationTurn] {
    let Some(last_user_idx) = history.iter().rposition(|t| t.role == TurnRole::User) else {
        return history;
    };
    if last_user_idx == 0 || !is_anaphoric_followup_input(input) {
        return &history[last_user_idx..];
    }
    if let Some(prev_user_idx) = history[..last_user_idx]
        .iter()
        .rposition(|t| t.role == TurnRole::User)
    {
        return &history[prev_user_idx..];
    }
    &history[last_user_idx..]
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
                || line.starts_with("[script-rollback]")
                || (line.starts_with("[tier0] ") && !is_tier0_timing_header(line))
        });
        u32::from(failed)
    }
}

#[derive(Debug, Clone)]
struct Tier1Continuation {
    input: String,
    next_step: usize,
    executed_calls: Vec<String>,
}

#[derive(Debug, Clone)]
struct PendingConfirmation {
    tool: SysAdminTool,
    /// Present when the pending confirmation originated from a Tier-1 conversational turn.
    tier1_tool_call: Option<String>,
    /// Remaining ReAct state to resume after `[y/N]` confirmation on multi-step turns.
    tier1_continuation: Option<Tier1Continuation>,
}

/// Stateful per-connection REPL session tracking pending `[y/N]` destructive confirmations,
/// per-session `!auto` approval mode (`false` by default), and rolling conversation history.
pub struct ReplSession {
    ctx: Arc<ConsoleContext>,
    pending_confirmation: Option<PendingConfirmation>,
    auto_approve: bool,
    history: VecDeque<ConversationTurn>,
}

impl ReplSession {
    pub fn new(ctx: Arc<ConsoleContext>) -> Self {
        Self {
            ctx,
            pending_confirmation: None,
            auto_approve: false,
            history: VecDeque::with_capacity(MAX_HISTORY_TURNS),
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

    /// Return a snapshot of the session's bounded rolling [`ConversationTurn`] history.
    pub fn history(&self) -> Vec<ConversationTurn> {
        self.history.iter().cloned().collect()
    }

    /// Clear all stored [`ConversationTurn`] entries in this session.
    pub fn clear_history(&mut self) {
        self.history.clear();
    }

    pub fn prompt(&self) -> &'static str {
        if self.pending_confirmation.is_some() {
            "svc0 [y/N]# "
        } else {
            "svc0# "
        }
    }

    /// Process a single line of input without incremental streaming callbacks.
    pub fn handle_line(&mut self, line: &str) -> ReplOutcome {
        self.handle_line_streaming(line, |_| {})
    }

    /// Process a single line of input through pending confirmation, Tier-0 `!` fast path,
    /// or the multi-step Tier-1 ReAct loop, invoking `on_stream` live for each output chunk.
    pub fn handle_line_streaming<F: FnMut(&str)>(
        &mut self,
        line: &str,
        mut on_stream: F,
    ) -> ReplOutcome {
        let trimmed = line.trim();

        if let Some(pending) = self.pending_confirmation.take() {
            if trimmed.eq_ignore_ascii_case("y") || trimmed.eq_ignore_ascii_case("yes") {
                return self.confirm_pending_tool(pending, &mut on_stream);
            }
            if let Some(tool_call) = pending.tier1_tool_call {
                self.push_turn(ConversationTurn {
                    role: TurnRole::ToolCall,
                    content: tool_call,
                });
                self.push_turn(ConversationTurn {
                    role: TurnRole::ToolResult,
                    content: format!("cancelled by operator: {}", pending.tool.display_name()),
                });
                self.push_turn(ConversationTurn {
                    role: TurnRole::Assistant,
                    content: format!("Cancelled pending {}.", pending.tool.display_name()),
                });
            }
            let msg = format!("[safety] cancelled pending {}\n", pending.tool.display_name());
            on_stream(&msg);
            return ReplOutcome::text(msg);
        }

        if trimmed.is_empty() {
            return ReplOutcome::text("");
        }

        if let Some(parsed) = parse_tier0_command(trimmed) {
            return self.handle_tier0_streaming(parsed, &mut on_stream);
        }

        self.handle_tier1_streaming(trimmed, &mut on_stream)
    }

    fn confirm_pending_tool<F: FnMut(&str)>(
        &mut self,
        pending: PendingConfirmation,
        on_stream: &mut F,
    ) -> ReplOutcome {
        let outcome = self.ctx.reflex.execute_guarded(
            &pending.tool,
            self.ctx.syscall_executor.as_ref(),
            true,
        );
        self.maybe_sync_plugins_after_pkg(&pending.tool, &outcome);

        let Some(tool_call) = pending.tier1_tool_call else {
            let text = self.format_guarded_outcome(outcome, None);
            if !text.is_empty() {
                on_stream(&text);
            }
            return ReplOutcome::text(text);
        };

        let mut out = String::new();
        match outcome {
            GuardedExecutionOutcome::Executed(res) => {
                let rendered = res.to_string();
                emit(&mut out, on_stream, &rendered);
                let ok = res.ok;
                self.push_turn(ConversationTurn {
                    role: TurnRole::ToolCall,
                    content: tool_call.clone(),
                });
                self.push_turn(ConversationTurn {
                    role: TurnRole::ToolResult,
                    content: res.concise_summary(),
                });
                if ok && !matches!(pending.tool, SysAdminTool::SystemReboot { .. }) {
                    if let Some(mut cont) = pending.tier1_continuation {
                        if cont.next_step < MAX_REACT_STEPS {
                            cont.executed_calls.push(tool_call);
                            let events = self.ctx.reflex.recent_events(5);
                            if self.run_tier1_react_steps(
                                &cont.input,
                                &events,
                                cont.next_step,
                                cont.executed_calls,
                                &mut out,
                                on_stream,
                            ) {
                                return ReplOutcome::text(out);
                            }
                            self.append_streamed_reply(&events, &mut out, on_stream);
                            return ReplOutcome::text(out);
                        }
                    }
                }
                let events = self.ctx.reflex.recent_events(5);
                self.append_streamed_reply(&events, &mut out, on_stream);
            }
            GuardedExecutionOutcome::RolledBack {
                attempted,
                probe_error,
                restored_summary,
            } => {
                let rendered = format!(
                    "{attempted}[rollback] {} health probe failed ({probe_error}) -> reverted: {restored_summary}\n",
                    attempted.tool_name
                );
                emit(&mut out, on_stream, &rendered);
                self.push_turn(ConversationTurn {
                    role: TurnRole::ToolCall,
                    content: tool_call,
                });
                self.push_turn(ConversationTurn {
                    role: TurnRole::ToolResult,
                    content: format!("rolled back ({probe_error}) -> {restored_summary}"),
                });
                let events = self.ctx.reflex.recent_events(5);
                self.append_streamed_reply(&events, &mut out, on_stream);
            }
            GuardedExecutionOutcome::Rejected(reason) => {
                let rendered = format!("[rejected] {}: {reason}\n", pending.tool.display_name());
                emit(&mut out, on_stream, &rendered);
                self.push_turn(ConversationTurn {
                    role: TurnRole::ToolCall,
                    content: tool_call,
                });
                self.push_turn(ConversationTurn {
                    role: TurnRole::ToolResult,
                    content: format!("rejected: {reason}"),
                });
            }
            GuardedExecutionOutcome::ConfirmationRequired { tool, prompt } => {
                self.pending_confirmation = Some(PendingConfirmation {
                    tool,
                    tier1_tool_call: Some(tool_call),
                    tier1_continuation: pending.tier1_continuation,
                });
                let rendered = format!("[safety] {prompt}\n");
                emit(&mut out, on_stream, &rendered);
            }
        }
        ReplOutcome::text(out)
    }

    fn handle_tier0_streaming<F: FnMut(&str)>(
        &mut self,
        parsed: Result<Tier0Command, String>,
        on_stream: &mut F,
    ) -> ReplOutcome {
        if let Ok(Tier0Command::Script(ScriptCliCommand::Run {
            target,
            args,
            dry_run,
            atomic,
            yes,
            verbose,
        })) = parsed
        {
            let opts = RunOptions {
                args,
                dry_run,
                force_rollback_policy: atomic,
                caller_auto_approve: yes || self.auto_approve,
                interactive_session: true,
                verbose,
                auto_cache_lockfile: false,
            };
            return match self.ctx.script_engine.run_script_streaming_with_plugins(
                &target,
                &opts,
                self.ctx.syscall_executor.as_ref(),
                self.ctx.llm_engine.as_ref(),
                self.ctx.reflex.as_ref(),
                Some(self.ctx.system_control.as_ref()),
                Some(self.ctx.plugin_host.as_ref()),
                &mut *on_stream,
            ) {
                ScriptRunOutcome::Completed(rep) => ReplOutcome::text(rep.transcript),
                ScriptRunOutcome::Failed { report, .. } => ReplOutcome::text(report.transcript),
            };
        }

        let outcome = self.handle_tier0(parsed);
        if !outcome.output.is_empty() {
            on_stream(&outcome.output);
        }
        outcome
    }

    fn handle_tier0(&mut self, parsed: Result<Tier0Command, String>) -> ReplOutcome {
        let started = Instant::now();
        let cmd = match parsed {
            Ok(c) => c,
            Err(err) => return ReplOutcome::text(format!("[tier0] {err}\n")),
        };

        match cmd {
            Tier0Command::Help => ReplOutcome::text(help_text()),
            Tier0Command::Script(sub) => self.handle_script_subcommand(sub, started),
            Tier0Command::Plugin(sub) => self.handle_plugin_subcommand(sub, started),
            Tier0Command::DynamicAlias { alias, rest } => {
                let Some(spec) = self.ctx.plugin_host.resolve_tier0_alias(&alias) else {
                    return ReplOutcome::text(format!(
                        "[tier0] unknown Tier-0 command '{alias}' (try !help)\n"
                    ));
                };
                let call = match parse_plugin_alias_args(&spec, &rest) {
                    Ok(c) => c,
                    Err(err) => return ReplOutcome::text(format!("[tier0] {err}\n")),
                };
                match self.ctx.plugin_host.resolve_call(&call) {
                    Ok(tool) => self.execute_tier0_tool(tool, started),
                    Err(err) => ReplOutcome::text(format!("[err] {alias}: {err}\n")),
                }
            }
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
            Tier0Command::ModelControl(action) => match action {
                ModelControlAction::Status => {
                    let info = self.ctx.llm_engine.model_info();
                    let state = if info.loaded { "loaded" } else { "unloaded" };
                    let mut out = format!(
                        "[model] state={state} arch={} fmt={} path={} cpus={:?} sys_kv_tokens={}\n",
                        info.arch,
                        info.quantized_format,
                        info.model_path,
                        info.pinned_idle_cpus,
                        info.system_kv_tokens
                    );
                    if let Some(mem) = self.ctx.system_control.inspect_worker_memory() {
                        let _ = writeln!(
                            out,
                            "[model-mem] pid={} RssAnon={} KiB ({:.2} MiB) RssFile={} KiB ({:.2} MiB) Pss={} KiB VmHWM={} KiB oom_score_adj={} seccomp={} sched={} cpus={}",
                            mem.pid,
                            mem.rss_anon_kib,
                            mem.rss_anon_kib as f64 / 1024.0,
                            mem.rss_file_kib,
                            mem.rss_file_kib as f64 / 1024.0,
                            mem.pss_kib,
                            mem.vm_hwm_kib,
                            mem.oom_score_adj,
                            mem.seccomp_mode,
                            mem.sched_policy,
                            mem.cpus_allowed,
                        );
                    }
                    ReplOutcome::text(out)
                }
                ModelControlAction::Unload => match self.ctx.llm_engine.unload_model() {
                    Ok(msg) => ReplOutcome::text(format!("[model] {msg}\n")),
                    Err(err) => ReplOutcome::text(format!("[err] model unload: {err}\n")),
                },
                ModelControlAction::Load => match self.ctx.llm_engine.reload_model() {
                    Ok(m) => ReplOutcome::text(format!(
                        "[model] state=loaded arch={} fmt={} path={} cpus={:?} sys_kv_tokens={} load_ms={} sys_kv_prefill_ms={}\n",
                        m.info.arch,
                        m.info.quantized_format,
                        m.info.model_path,
                        m.info.pinned_idle_cpus,
                        m.info.system_kv_tokens,
                        m.load_ms,
                        m.system_kv_prefill_ms,
                    )),
                    Err(err) => ReplOutcome::text(format!("[err] model load: {err}\n")),
                },
            },
            Tier0Command::Bench { opts, json } => match self.ctx.system_control.run_benchmark(opts) {
                Ok(report) => {
                    if json {
                        match serde_json::to_string(&report) {
                            Ok(serialized) => {
                                ReplOutcome::text(format!("[bench-json] {serialized}\n"))
                            }
                            Err(err) => {
                                ReplOutcome::text(format!("[err] bench serialize: {err}\n"))
                            }
                        }
                    } else {
                        ReplOutcome::text(format!("{report}"))
                    }
                }
                Err(err) => ReplOutcome::text(format!("[err] bench: {err}\n")),
            },
            Tier0Command::History => {
                if self.history.is_empty() {
                    return ReplOutcome::text("[history] (empty)\n");
                }
                let mut out = format!("[history] {} turn(s):\n", self.history.len());
                for (idx, turn) in self.history.iter().enumerate() {
                    let role = match turn.role {
                        TurnRole::User => "user",
                        TurnRole::ToolCall => "tool_call",
                        TurnRole::ToolResult => "tool_result",
                        TurnRole::Assistant => "assistant",
                    };
                    let _ = writeln!(out, "  {}. [{}] {}", idx + 1, role, turn.content);
                }
                ReplOutcome::text(out)
            }
            Tier0Command::Clear => {
                let count = self.history.len();
                self.clear_history();
                ReplOutcome::text(format!("[history] cleared ({count} turn(s) removed)\n"))
            }
            Tier0Command::Shutdown(mode) => {
                match self.ctx.system_control.request_shutdown(mode) {
                    Ok(()) => ReplOutcome::exit(format!(
                        "[svc0] syncing filesystems and initiating {mode:?}...\n"
                    )),
                    Err(err) => ReplOutcome::text(format!("[svc0] shutdown error: {err}\n")),
                }
            }
            Tier0Command::Tool(tool) => self.execute_tier0_tool(tool, started),
        }
    }

    fn execute_tier0_tool(&mut self, raw_tool: SysAdminTool, started: Instant) -> ReplOutcome {
        let tool = match self.revalidate_tier0_foreach(raw_tool) {
            Ok(t) => t,
            Err(err) => return ReplOutcome::text(format!("[err] {err}\n")),
        };
        let auto = self.auto_approve;
        let outcome = self.ctx.reflex.execute_guarded(
            &tool,
            self.ctx.syscall_executor.as_ref(),
            auto,
        );
        self.maybe_sync_plugins_after_pkg(&tool, &outcome);
        let elapsed_us = started.elapsed().as_micros();
        let body = self.format_guarded_outcome(outcome, None);
        ReplOutcome::text(format!("[tier0] {elapsed_us} us\n{body}"))
    }

    fn revalidate_tier0_foreach(&self, raw_tool: SysAdminTool) -> Result<SysAdminTool, String> {
        if let SysAdminTool::ForEach(ref spec) = raw_tool {
            if let abi_contract::ForEachAction::Call { ref plugin, ref args } = spec.action {
                if abi_contract::builtin_core_bind(plugin).is_none() {
                    let ext_spec = self
                        .ctx
                        .plugin_host
                        .get_plugin(plugin)
                        .ok_or_else(|| format!("unknown plugin '{plugin}' in !each"))?;
                    if !ext_spec.enabled {
                        return Err(format!("plugin '{plugin}' is disabled"));
                    }
                    let bind = ext_spec.iterable_bind.as_ref().ok_or_else(|| {
                        format!("plugin '{plugin}' does not declare @iterable_bind")
                    })?;
                    if bind.source != spec.source {
                        return Err(format!(
                            "plugin '{plugin}' binds source '{}', not '{}'",
                            bind.source, spec.source
                        ));
                    }
                    ext_spec.validate_unbound_call(args, &bind.param)?;
                    let mut updated = spec.clone();
                    updated.safety = ext_spec.safety;
                    return Ok(SysAdminTool::ForEach(updated));
                }
            }
        }
        Ok(raw_tool)
    }

    fn maybe_sync_plugins_after_pkg(
        &self,
        tool: &SysAdminTool,
        outcome: &GuardedExecutionOutcome,
    ) {
        if matches!(outcome, GuardedExecutionOutcome::Executed(res) if res.ok)
            && (matches!(
                tool,
                SysAdminTool::InstallPackage { .. } | SysAdminTool::RemovePackage { .. }
            ) || matches!(
                tool,
                SysAdminTool::ForEach(spec) if spec.action_name() == "remove_package"
            ))
        {
            let _ = self.ctx.plugin_host.reload_external_plugins();
        }
    }

    fn handle_plugin_subcommand(
        &mut self,
        sub: PluginCliCommand,
        started: Instant,
    ) -> ReplOutcome {
        match sub {
            PluginCliCommand::List { filter } => {
                let specs = self.ctx.plugin_host.list_plugins(filter);
                let summaries: Vec<PluginSummary> =
                    specs.iter().map(PluginSpec::to_summary).collect();
                let elapsed = started.elapsed().as_micros() as u64;
                let list_tool = SysAdminTool::InvokePlugin {
                    plugin: "plugin_list".to_string(),
                    args: Default::default(),
                    safety: ToolSafetyClass::ReadOnly,
                };
                let res = ToolResult::success(
                    &list_tool,
                    elapsed,
                    ToolOutput::PluginList(summaries),
                );
                ReplOutcome::text(format!("[tier0] {elapsed} us\n{res}"))
            }
            PluginCliCommand::Info { name } => {
                let Some(spec) = self.ctx.plugin_host.get_plugin(&name) else {
                    return ReplOutcome::text(format!(
                        "[err] plugin info: plugin '{name}' not found\n"
                    ));
                };
                ReplOutcome::text(format_plugin_info(&spec))
            }
            PluginCliCommand::Enable { name } => {
                match self.ctx.plugin_host.set_plugin_enabled(&name, true) {
                    Ok(spec) => ReplOutcome::text(format!(
                        "[plugin] plugin '{}' enabled\n",
                        spec.name
                    )),
                    Err(err) => ReplOutcome::text(format!("[err] plugin enable: {err}\n")),
                }
            }
            PluginCliCommand::Disable { name } => {
                match self.ctx.plugin_host.set_plugin_enabled(&name, false) {
                    Ok(spec) => ReplOutcome::text(format!(
                        "[plugin] plugin '{}' disabled\n",
                        spec.name
                    )),
                    Err(err) => ReplOutcome::text(format!("[err] plugin disable: {err}\n")),
                }
            }
            PluginCliCommand::Reload => {
                match self.ctx.plugin_host.reload_external_plugins() {
                    Ok(n) => ReplOutcome::text(format!(
                        "[plugin] reloaded {n} verified external package plugin(s)\n"
                    )),
                    Err(err) => ReplOutcome::text(format!("[err] plugin reload: {err}\n")),
                }
            }
            PluginCliCommand::Call { call } => match self.ctx.plugin_host.resolve_call(&call) {
                Ok(tool) => self.execute_tier0_tool(tool, started),
                Err(err) => ReplOutcome::text(format!(
                    "[err] plugin call '{}': {err}\n",
                    call.name
                )),
            },
        }
    }

    fn handle_script_subcommand(
        &mut self,
        sub: ScriptCliCommand,
        started: Instant,
    ) -> ReplOutcome {
        match sub {
            ScriptCliCommand::List => match self.ctx.script_engine.list_scripts() {
                Ok(list) => {
                    let elapsed = started.elapsed().as_micros() as u64;
                    let res = ToolResult::success(
                        &SysAdminTool::ListScripts,
                        elapsed,
                        ToolOutput::Scripts(list),
                    );
                    ReplOutcome::text(format!("[tier0] {elapsed} us\n{res}"))
                }
                Err(err) => ReplOutcome::text(format!("[err] list_scripts: {err}\n")),
            },
            ScriptCliCommand::Show { target } => {
                match self.ctx.script_engine.read_script_source(&target) {
                    Ok((vpath, src)) => {
                        let mut out = format!("[script] {vpath} ({} bytes):\n", src.len());
                        for (idx, l) in src.lines().enumerate() {
                            let _ = writeln!(out, "  {:>3} | {l}", idx + 1);
                        }
                        ReplOutcome::text(out)
                    }
                    Err(err) => ReplOutcome::text(format!("[err] script show: {err}\n")),
                }
            }
            ScriptCliCommand::Check { target } => {
                match self.ctx.script_engine.check_script(&target) {
                    Ok((vpath, parsed)) => {
                        let trig = parsed
                            .trigger
                            .as_ref()
                            .map(|t| t.display_label())
                            .unwrap_or_else(|| "manual".to_string());
                        let params: Vec<String> = parsed
                            .params
                            .iter()
                            .map(|p| match &p.default {
                                Some(d) => format!("{}={d}", p.name),
                                None => p.name.clone(),
                            })
                            .collect();
                        ReplOutcome::text(format!(
                            "[ok] script check '{vpath}': valid ({} step(s), trigger={trig}, on_error={:?}, params={params:?})\n",
                            parsed.count_executable_steps(),
                            parsed.on_error
                        ))
                    }
                    Err(err) => ReplOutcome::text(format!("[err] script check: {err}\n")),
                }
            }
            ScriptCliCommand::Compile { target, args } => {
                match self.ctx.script_engine.compile_script_with_plugins(
                    &target,
                    &args,
                    self.ctx.llm_engine.as_ref(),
                    self.ctx.reflex.as_ref(),
                    Some(self.ctx.plugin_host.as_ref()),
                ) {
                    Ok(msg) => ReplOutcome::text(format!("{msg}\n")),
                    Err(err) => ReplOutcome::text(format!("[err] script compile: {err}\n")),
                }
            }
            ScriptCliCommand::SaveHistory { name, count } => {
                let hist: Vec<ConversationTurn> = self.history.iter().cloned().collect();
                match self
                    .ctx
                    .script_engine
                    .save_history_as_script(&name, &hist, count)
                {
                    Ok(msg) => ReplOutcome::text(format!("[script] {msg}\n")),
                    Err(err) => ReplOutcome::text(format!("[err] script save-history: {err}\n")),
                }
            }
            ScriptCliCommand::Enable { target } => {
                match self.ctx.script_engine.set_trigger_enabled(&target, true) {
                    Ok(msg) => ReplOutcome::text(format!("[script] {msg}\n")),
                    Err(err) => ReplOutcome::text(format!("[err] script enable: {err}\n")),
                }
            }
            ScriptCliCommand::Disable { target } => {
                match self.ctx.script_engine.set_trigger_enabled(&target, false) {
                    Ok(msg) => ReplOutcome::text(format!("[script] {msg}\n")),
                    Err(err) => ReplOutcome::text(format!("[err] script disable: {err}\n")),
                }
            }
            ScriptCliCommand::Logs { target, lines } => {
                let entries = self.ctx.script_engine.read_logs(&target, lines);
                if entries.is_empty() {
                    return ReplOutcome::text(format!(
                        "[script] no execution logs recorded for '{target}'\n"
                    ));
                }
                let mut out = format!("[script] logs for '{target}' ({} line(s)):\n", entries.len());
                for e in entries {
                    let _ = writeln!(out, "  {e}");
                }
                ReplOutcome::text(out)
            }
            ScriptCliCommand::Run {
                target,
                args,
                dry_run,
                atomic,
                yes,
                verbose,
            } => {
                let opts = RunOptions {
                    args,
                    dry_run,
                    force_rollback_policy: atomic,
                    caller_auto_approve: yes || self.auto_approve,
                    interactive_session: true,
                    verbose,
                    auto_cache_lockfile: false,
                };
                match self.ctx.script_engine.run_script_streaming_with_plugins(
                    &target,
                    &opts,
                    self.ctx.syscall_executor.as_ref(),
                    self.ctx.llm_engine.as_ref(),
                    self.ctx.reflex.as_ref(),
                    Some(self.ctx.system_control.as_ref()),
                    Some(self.ctx.plugin_host.as_ref()),
                    |_| {},
                ) {
                    ScriptRunOutcome::Completed(rep) => ReplOutcome::text(rep.transcript),
                    ScriptRunOutcome::Failed { report, .. } => ReplOutcome::text(report.transcript),
                }
            }
        }
    }

    fn handle_tier1_streaming<F: FnMut(&str)>(
        &mut self,
        input: &str,
        on_stream: &mut F,
    ) -> ReplOutcome {
        let events = self.ctx.reflex.recent_events(5);
        self.push_turn(ConversationTurn {
            role: TurnRole::User,
            content: input.to_string(),
        });

        let mut out = String::new();
        if self.run_tier1_react_steps(input, &events, 0, Vec::new(), &mut out, on_stream) {
            return ReplOutcome::text(out);
        }

        self.append_streamed_reply(&events, &mut out, on_stream);
        ReplOutcome::text(out)
    }

    /// Run ReAct steps `start_step..MAX_REACT_STEPS`. Returns `true` if execution paused on
    /// `ConfirmationRequired` (`[y/N]`) or aborted with a hard `[rejected]`/`[gemma] error` output.
    fn run_tier1_react_steps<F: FnMut(&str)>(
        &mut self,
        input: &str,
        events: &[KernelEvent],
        start_step: usize,
        mut executed_calls: Vec<String>,
        out: &mut String,
        on_stream: &mut F,
    ) -> bool {
        for step in start_step..MAX_REACT_STEPS {
            let history_vec: Vec<ConversationTurn> = self.history.iter().cloned().collect();
            let retrieve_hist = scoped_retriever_history(&history_vec, input);
            let candidates = self.ctx.plugin_host.retrieve_top_k(
                input,
                retrieve_hist,
                events,
                DEFAULT_TOP_K_PLUGINS,
            );
            let step_out = match self.ctx.llm_engine.infer_agent_step_with_plugins(
                &history_vec,
                events,
                step,
                &candidates,
            ) {
                Ok(s) => s,
                Err(err) => {
                    if step == 0
                        && self
                            .history
                            .back()
                            .is_some_and(|t| t.role == TurnRole::User)
                    {
                        self.history.pop_back();
                    }
                    let msg = format!("[gemma] error: {err}\n");
                    emit(out, on_stream, &msg);
                    return true;
                }
            };

            match step_out.decision {
                AgentDecision::Reply => break,
                AgentDecision::Tool { tool } => {
                    let tool_call = tool.format_pythonic();
                    if step > 0 && executed_calls.contains(&tool_call) {
                        break;
                    }
                    let header = format!(
                        "[gemma] {tool_call} ({} tok, {} ms, {:.1} tok/s)\n",
                        step_out.generated_tokens,
                        step_out.elapsed_ms,
                        step_out.tokens_per_sec
                    );
                    emit(out, on_stream, &header);

                    let auto = self.auto_approve;
                    let guarded = self.ctx.reflex.execute_guarded(
                        &tool,
                        self.ctx.syscall_executor.as_ref(),
                        auto,
                    );
                    self.maybe_sync_plugins_after_pkg(&tool, &guarded);

                    match guarded {
                        GuardedExecutionOutcome::ConfirmationRequired {
                            tool: pending_tool,
                            prompt,
                        } => {
                            self.pending_confirmation = Some(PendingConfirmation {
                                tool: pending_tool,
                                tier1_tool_call: Some(tool_call),
                                tier1_continuation: Some(Tier1Continuation {
                                    input: input.to_string(),
                                    next_step: step + 1,
                                    executed_calls,
                                }),
                            });
                            let safety = format!("[safety] {prompt}\n");
                            emit(out, on_stream, &safety);
                            return true;
                        }
                        GuardedExecutionOutcome::Rejected(reason) => {
                            let rej = format!("[rejected] {}: {reason}\n", tool.display_name());
                            emit(out, on_stream, &rej);
                            self.push_turn(ConversationTurn {
                                role: TurnRole::ToolCall,
                                content: tool_call,
                            });
                            self.push_turn(ConversationTurn {
                                role: TurnRole::ToolResult,
                                content: format!("rejected: {reason}"),
                            });
                            return true;
                        }
                        GuardedExecutionOutcome::Executed(res) => {
                            let rendered = res.to_string();
                            emit(out, on_stream, &rendered);
                            let ok = res.ok;
                            executed_calls.push(tool_call.clone());
                            self.push_turn(ConversationTurn {
                                role: TurnRole::ToolCall,
                                content: tool_call,
                            });
                            self.push_turn(ConversationTurn {
                                role: TurnRole::ToolResult,
                                content: res.concise_summary(),
                            });
                            if !ok {
                                break;
                            }
                        }
                        GuardedExecutionOutcome::RolledBack {
                            attempted,
                            probe_error,
                            restored_summary,
                        } => {
                            let rendered = format!(
                                "{attempted}[rollback] {} health probe failed ({probe_error}) -> reverted: {restored_summary}\n",
                                attempted.tool_name
                            );
                            emit(out, on_stream, &rendered);
                            self.push_turn(ConversationTurn {
                                role: TurnRole::ToolCall,
                                content: tool_call,
                            });
                            self.push_turn(ConversationTurn {
                                role: TurnRole::ToolResult,
                                content: format!(
                                    "rolled back ({probe_error}) -> {restored_summary}"
                                ),
                            });
                            break;
                        }
                    }
                }
            }
        }
        false
    }

    fn append_streamed_reply<F: FnMut(&str)>(
        &mut self,
        events: &[KernelEvent],
        out: &mut String,
        on_stream: &mut F,
    ) {
        let history_vec: Vec<ConversationTurn> = self.history.iter().cloned().collect();
        emit(out, on_stream, "[reply] ");
        let mut streamed_text = String::new();

        match self.ctx.llm_engine.stream_english_reply(
            &history_vec,
            events,
            &mut |chunk| {
                if !chunk.is_empty() {
                    out.push_str(chunk);
                    on_stream(chunk);
                    streamed_text.push_str(chunk);
                }
            },
        ) {
            Ok(returned) => {
                let reply_text = if streamed_text.is_empty() && !returned.is_empty() {
                    emit(out, on_stream, &returned);
                    returned
                } else {
                    streamed_text
                };
                if !reply_text.ends_with('\n') {
                    emit(out, on_stream, "\n");
                }
                self.push_turn(ConversationTurn {
                    role: TurnRole::Assistant,
                    content: reply_text.trim_end_matches('\n').to_string(),
                });
            }
            Err(err) => {
                if streamed_text.is_empty() {
                    let fallback = self.fallback_summary_or_error(&err);
                    emit(out, on_stream, &fallback);
                    emit(out, on_stream, "\n");
                    self.push_turn(ConversationTurn {
                        role: TurnRole::Assistant,
                        content: fallback,
                    });
                } else {
                    if !streamed_text.ends_with('\n') {
                        emit(out, on_stream, "\n");
                    }
                    self.push_turn(ConversationTurn {
                        role: TurnRole::Assistant,
                        content: streamed_text.trim_end_matches('\n').to_string(),
                    });
                }
            }
        }
    }

    fn fallback_summary_or_error(&self, err: &str) -> String {
        let mut summaries = Vec::new();
        for turn in self.history.iter().rev() {
            match turn.role {
                TurnRole::ToolResult => summaries.push(turn.content.as_str()),
                TurnRole::User => break,
                _ => {}
            }
        }
        summaries.reverse();
        if summaries.is_empty() {
            format!("(reply synthesis unavailable: {err})")
        } else {
            format!("Done — {}.", summaries.join("; "))
        }
    }

    fn push_turn(&mut self, turn: ConversationTurn) {
        self.history.push_back(turn);
        self.trim_history();
    }

    fn trim_history(&mut self) {
        while self.history.len() > MAX_HISTORY_TURNS {
            self.history.pop_front();
            while self
                .history
                .front()
                .is_some_and(|front| front.role != TurnRole::User)
            {
                if !self.history.iter().any(|t| t.role == TurnRole::User) {
                    break;
                }
                self.history.pop_front();
            }
        }
    }

    fn format_guarded_outcome(
        &mut self,
        outcome: GuardedExecutionOutcome,
        tier1_tool_call: Option<String>,
    ) -> String {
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
                self.pending_confirmation = Some(PendingConfirmation {
                    tool,
                    tier1_tool_call,
                    tier1_continuation: None,
                });
                format!("[safety] {prompt}\n")
            }
            GuardedExecutionOutcome::Rejected(reason) => {
                format!("[rejected] {reason}\n")
            }
        }
    }
}

fn format_plugin_info(spec: &PluginSpec) -> String {
    let mut out = String::new();
    let _ = writeln!(out, "[plugin] {}", spec.format_compact_signature());
    let src_detail = match &spec.source {
        PluginSource::Core { category } => format!("core/{category}"),
        PluginSource::Package {
            package,
            manifest_path,
            sha256_verified,
        } => format!(
            "apk/{package} (manifest={manifest_path}, sha256_verified={sha256_verified})"
        ),
    };
    let alias = spec.tier0_alias.as_deref().unwrap_or("-");
    let _ = writeln!(
        out,
        "  source={src_detail} safety={:?} enabled={} alias={alias} timeout={}ms",
        spec.safety, spec.enabled, spec.timeout_ms
    );
    if !spec.keywords.is_empty() {
        let _ = writeln!(out, "  keywords={}", spec.keywords.join(", "));
    }
    if spec.params.is_empty() {
        let _ = writeln!(out, "  params=(none)");
    } else {
        let _ = writeln!(out, "  params:");
        for p in &spec.params {
            let req = if p.required { "required" } else { "optional" };
            let desc = if p.description.is_empty() {
                String::new()
            } else {
                format!(" — {}", p.description)
            };
            let _ = writeln!(
                out,
                "    - {}: {} ({req}){desc}",
                p.name,
                p.ty.compact_label()
            );
        }
    }
    let exec_desc = match &spec.exec {
        PluginExecSpec::CoreInProcess => "core_in_process".to_string(),
        PluginExecSpec::Argv {
            binary,
            args_template,
            snapshot_files,
            probe_service,
        } => format!(
            "argv binary={binary} args={args_template:?} snapshot_files={snapshot_files:?} probe={probe_service:?}"
        ),
        PluginExecSpec::Stdio {
            binary,
            snapshot_files,
            probe_service,
        } => format!(
            "stdio binary={binary} snapshot_files={snapshot_files:?} probe={probe_service:?}"
        ),
        PluginExecSpec::Script { script_path } => format!("script path={script_path}"),
    };
    let _ = writeln!(out, "  @exec={exec_desc}");
    out
}

fn emit<F: FnMut(&str)>(out: &mut String, on_stream: &mut F, chunk: &str) {
    out.push_str(chunk);
    on_stream(chunk);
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
        BleAdapterStatus, BleAddrType, BleBondSummary, BleDeviceSummary, BleGattCharSummary,
        BleGattInspectReport, BleGattReadData, BleGattServiceSummary, BleIoCapability, BleScMode,
        BleSecurityLevel, BleSensorTelemetry, ChaosKind, KernelEvent, MemoryStats, ModelRuntimeInfo,
        NoShellProof, PsiResource, RebootMode, StateSnapshot, ToolOutput, ToolResult,
        ToolSafetyClass,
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
                SysAdminTool::BleStatus => ToolResult::success(
                    tool,
                    15,
                    ToolOutput::BleAdapter(BleAdapterStatus {
                        controller_index: 0,
                        present: true,
                        bdaddr: "11:22:33:44:55:66".into(),
                        name: "svc0-ble".into(),
                        powered: true,
                        le_enabled: true,
                        connectable: true,
                        bondable: true,
                        sc_mode: BleScMode::On,
                        io_cap: BleIoCapability::DisplayYesNo,
                        privacy: true,
                        passkey_armed: false,
                        active_adv_instances: vec![1],
                        connected_peers: vec![],
                        bonds: vec![BleBondSummary {
                            bdaddr: "AA:BB:CC:DD:EE:FF".into(),
                            addr_type: BleAddrType::Public,
                            security: BleSecurityLevel::High,
                            authenticated: true,
                            has_irk: true,
                        }],
                        gatt_server_active: true,
                        backend: "sim".into(),
                    }),
                ),
                SysAdminTool::BleScan { .. } => ToolResult::success(
                    tool,
                    40,
                    ToolOutput::BleDevices(vec![BleDeviceSummary {
                        bdaddr: "AA:BB:CC:DD:EE:FF".into(),
                        addr_type: BleAddrType::Public,
                        rssi_dbm: -54,
                        name: Some("bthome-th".into()),
                        connectable: true,
                        service_uuids: vec!["fcd2".into()],
                        manufacturer_id: None,
                        adv_hex: "020106".into(),
                        sensor: Some(BleSensorTelemetry {
                            format: "BTHome v2".into(),
                            temperature_c: Some(22.5),
                            humidity_pct: Some(48.0),
                            pressure_hpa: None,
                            battery_pct: Some(95),
                            voltage_mv: None,
                            illuminance_lux: None,
                            motion: None,
                            contact_open: None,
                            button_event: None,
                            extra: None,
                        }),
                    }]),
                ),
                SysAdminTool::BleGattInspect { bdaddr, security, .. } => ToolResult::success(
                    tool,
                    30,
                    ToolOutput::BleGattProfile(BleGattInspectReport {
                        bdaddr: bdaddr.clone(),
                        mtu: 247,
                        security: security.unwrap_or(BleSecurityLevel::Medium),
                        services: vec![BleGattServiceSummary {
                            start_handle: 0x0010,
                            end_handle: 0x0014,
                            uuid: "181a".into(),
                            alias: Some("env_sensing".into()),
                            characteristics: vec![BleGattCharSummary {
                                handle: 0x0011,
                                value_handle: 0x0012,
                                uuid: "2a6e".into(),
                                alias: Some("temperature".into()),
                                properties: vec!["read".into(), "notify".into()],
                                cccd_handle: Some(0x0013),
                                sample_value_hex: Some("ca08".into()),
                                decoded_summary: Some("22.50 C".into()),
                            }],
                        }],
                    }),
                ),
                SysAdminTool::BleGattRead { bdaddr, target, .. } => ToolResult::success(
                    tool,
                    20,
                    ToolOutput::BleGattValue(BleGattReadData {
                        bdaddr: bdaddr.clone(),
                        target: target.clone(),
                        handle: 0x0012,
                        uuid: "2a6e".into(),
                        bytes: vec![0xca, 0x08],
                        value_hex: "ca08".into(),
                        utf8_lossy: None,
                        decoded_summary: Some("22.50 C".into()),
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
                age_sec: 0,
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
                    let desc = match tool {
                        SysAdminTool::KillProcess { pid, signal } => format!(
                            "Confirm destructive kill_process pid={pid} ({signal:?})? [y/N]"
                        ),
                        SysAdminTool::BleUnpairDevice { bdaddr } => format!(
                            "Confirm unpairing BLE device '{bdaddr}' and purging stored LTK/IRK bond keys? [y/N]"
                        ),
                        _ => format!("Confirm destructive {}? [y/N]", tool.name()),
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
    use abi_contract::{AgentStepOutcome, ChaosKind, ModelRuntimeInfo, RebootMode, SignalKind};
    use std::sync::atomic::Ordering;
    use std::sync::Mutex;

    struct ScriptedReActEngine {
        steps: Mutex<VecDeque<AgentDecision>>,
        reply_chunks: Vec<String>,
        observed_histories: Mutex<Vec<Vec<ConversationTurn>>>,
    }

    impl ScriptedReActEngine {
        fn new(steps: Vec<AgentDecision>, reply_chunks: Vec<&str>) -> Self {
            Self {
                steps: Mutex::new(steps.into_iter().collect()),
                reply_chunks: reply_chunks.into_iter().map(str::to_string).collect(),
                observed_histories: Mutex::new(Vec::new()),
            }
        }
    }

    impl LlmConstrainedEngine for ScriptedReActEngine {
        fn infer_tool(
            &self,
            _user_prompt: &str,
            _recent_events: &[KernelEvent],
        ) -> Result<abi_contract::LlmInferenceOutcome, String> {
            unreachable!("ReAct loop calls infer_agent_step")
        }

        fn infer_agent_step(
            &self,
            history: &[ConversationTurn],
            _recent_events: &[KernelEvent],
            _step_index: usize,
        ) -> Result<AgentStepOutcome, String> {
            self.observed_histories
                .lock()
                .unwrap()
                .push(history.to_vec());
            let decision = self
                .steps
                .lock()
                .unwrap()
                .pop_front()
                .unwrap_or(AgentDecision::Reply);
            let raw_json = serde_json::to_string(&decision).unwrap();
            Ok(AgentStepOutcome {
                raw_json,
                decision,
                generated_tokens: 12,
                elapsed_ms: 30,
                tokens_per_sec: 400.0,
            })
        }

        fn stream_english_reply(
            &self,
            history: &[ConversationTurn],
            _recent_events: &[KernelEvent],
            on_token: &mut dyn FnMut(&str),
        ) -> Result<String, String> {
            self.observed_histories
                .lock()
                .unwrap()
                .push(history.to_vec());
            let mut full = String::new();
            for chunk in &self.reply_chunks {
                on_token(chunk);
                full.push_str(chunk);
            }
            Ok(full)
        }

        fn model_info(&self) -> ModelRuntimeInfo {
            ModelRuntimeInfo {
                loaded: true,
                arch: "gemma4".into(),
                model_path: "/models/gemma4-e2b.gguf".into(),
                quantized_format: "Q4_0".into(),
                pinned_idle_cpus: vec![0, 1],
                system_kv_tokens: 120,
            }
        }
    }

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

        // Tier-1 plain-English query invokes LLM engine, executes ReadOnly tool, and appends [reply]
        let t1 = repl.handle_line("what is eating RAM?");
        assert!(t1.output.contains("[gemma] "));
        assert!(t1.output.contains("9 tok, 45 ms, 200.0 tok/s"));
        assert!(t1.output.contains("[ok] get_memory_stats"));
        assert!(t1.output.contains("[reply] "));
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
        assert!(!step1.output.contains("[reply]"));
        assert!(repl.has_pending_confirmation());
        assert!(exec.executed.lock().unwrap().is_empty());

        let step2 = repl.handle_line("yes");
        assert!(!repl.has_pending_confirmation());
        assert!(step2.output.contains("[ok] kill_process"));
        assert!(step2.output.contains("[reply] "));
        assert_eq!(exec.executed.lock().unwrap().len(), 1);
        assert!(repl
            .history()
            .iter()
            .any(|t| t.role == TurnRole::ToolResult && t.content.contains("kill_process")));
    }

    #[test]
    fn multistep_react_tool1_tool2_reply_streams_tokens_live() {
        let exec = Arc::new(MockSyscallExecutor::new());
        let llm = Arc::new(ScriptedReActEngine::new(
            vec![
                AgentDecision::Tool {
                    tool: SysAdminTool::InstallPackage {
                        name: "darkhttpd".into(),
                    },
                },
                AgentDecision::Tool {
                    tool: SysAdminTool::UpsertService {
                        service: "web".into(),
                        binary: "darkhttpd".into(),
                        args: vec!["/var/www".into(), "--port".into(), "8080".into()],
                        port: Some(8080),
                    },
                },
                AgentDecision::Reply,
            ],
            vec!["Installed ", "darkhttpd ", "and started ", "web on :8080."],
        ));
        let reflex = Arc::new(MockReflexController::new());
        let sys = Arc::new(MockSystemControl::new());
        let ctx = Arc::new(ConsoleContext::new(exec.clone(), llm.clone(), reflex, sys));
        let mut repl = ReplSession::new(ctx);

        let mut streamed_chunks = Vec::new();
        let outcome = repl.handle_line_streaming(
            "install darkhttpd and serve /var/www on port 8080",
            |chunk| streamed_chunks.push(chunk.to_string()),
        );

        assert_eq!(outcome.exit_code(), 0);
        assert_eq!(streamed_chunks.concat(), outcome.output);
        assert!(streamed_chunks.iter().any(|c| c == "[reply] "));
        assert!(streamed_chunks.iter().any(|c| c == "Installed "));
        assert!(streamed_chunks.iter().any(|c| c == "web on :8080."));
        assert!(outcome
            .output
            .contains("[reply] Installed darkhttpd and started web on :8080.\n"));

        let executed = exec.executed.lock().unwrap();
        assert_eq!(executed.len(), 2);
        assert_eq!(
            executed[0],
            SysAdminTool::InstallPackage {
                name: "darkhttpd".into()
            }
        );
        assert!(matches!(executed[1], SysAdminTool::UpsertService { .. }));

        let hist = repl.history();
        assert_eq!(hist.len(), 6);
        assert_eq!(hist[0].role, TurnRole::User);
        assert_eq!(hist[1].role, TurnRole::ToolCall);
        assert_eq!(hist[2].role, TurnRole::ToolResult);
        assert_eq!(hist[3].role, TurnRole::ToolCall);
        assert_eq!(hist[4].role, TurnRole::ToolResult);
        assert_eq!(hist[5].role, TurnRole::Assistant);
        assert_eq!(
            hist[5].content,
            "Installed darkhttpd and started web on :8080."
        );
    }

    #[test]
    fn conversation_history_retention_across_followup_turns_pruning_and_clear() {
        // Build 8 user follow-up prompts; verify retention across turns, bounded pruning at
        // MAX_HISTORY_TURNS (24) aligned cleanly on TurnRole::User, and !history / !clear.
        let exec = Arc::new(MockSyscallExecutor::new());
        let mut decisions = Vec::new();
        for i in 0..8 {
            if i % 2 == 0 {
                // 2-entry turn: User + Assistant
                decisions.push(AgentDecision::Reply);
            } else {
                // 4-entry turn: User + ToolCall + ToolResult + Assistant
                decisions.push(AgentDecision::Tool {
                    tool: SysAdminTool::GetMemoryStats,
                });
                decisions.push(AgentDecision::Reply);
            }
        }
        let llm = Arc::new(ScriptedReActEngine::new(decisions, vec!["ok"]));
        let reflex = Arc::new(MockReflexController::new());
        let sys = Arc::new(MockSystemControl::new());
        let ctx = Arc::new(ConsoleContext::new(exec, llm.clone(), reflex, sys));
        let mut repl = ReplSession::new(ctx);

        // 4 even turns * 2 + 4 odd turns * 4 = 8 + 16 = 24 ConversationTurn entries!
        for turn_idx in 1..=8 {
            let out = repl.handle_line(&format!("follow-up prompt #{turn_idx}"));
            assert_eq!(out.exit_code(), 0);
        }

        let hist_after_8 = repl.history();
        assert_eq!(hist_after_8.len(), 24);
        assert_eq!(hist_after_8[0].role, TurnRole::User);
        assert_eq!(hist_after_8[0].content, "follow-up prompt #1");
        assert_eq!(
            hist_after_8.iter().filter(|t| t.role == TurnRole::User).count(),
            8
        );

        // Verify the LLM engine observed prior turns in its history slice on prompt #8
        let observed = llm.observed_histories.lock().unwrap();
        let last_seen = observed.last().unwrap();
        assert!(last_seen.iter().any(|t| t.content == "follow-up prompt #1"));
        assert!(last_seen.iter().any(|t| t.content == "follow-up prompt #8"));
        drop(observed);

        // Push one more turn (#9): oldest turn (#1) must be pruned cleanly at TurnRole::User!
        let _ = repl.handle_line("follow-up prompt #9");
        let pruned = repl.history();
        assert!(pruned.len() <= MAX_HISTORY_TURNS);
        assert_eq!(pruned[0].role, TurnRole::User);
        assert_eq!(pruned[0].content, "follow-up prompt #2");

        let hist_cmd = repl.handle_line("!history");
        assert!(hist_cmd.output.contains("[history]"));
        assert!(hist_cmd.output.contains("follow-up prompt #9"));

        let clear_cmd = repl.handle_line("!clear");
        assert!(clear_cmd.output.contains("[history] cleared"));
        assert!(repl.history().is_empty());
        assert_eq!(repl.handle_line("!history").output, "[history] (empty)\n");
    }

    #[test]
    fn tier0_pkg_svc_logs_run_cat_write_dispatch_through_safety_gate() {
        let (ctx, exec, _reflex, _sys) = make_test_context(SysAdminTool::GetMemoryStats);
        let mut repl = ReplSession::new(ctx);

        for cmd in [
            "!pkg search darkhttpd",
            "!pkg list",
            "!pkg install darkhttpd",
            "!svc",
            "!svc list",
            "!svc add web darkhttpd --port 8080 -- /var/www",
            "!svc start web",
            "!svc restart web",
            "!logs web 10",
            "!run git --version",
            "!cat /var/www/index.html",
            "!write /var/www/index.html <h1>ok</h1>",
        ] {
            let res = repl.handle_line(cmd);
            assert_eq!(res.exit_code(), 0, "failed on {cmd}: {}", res.output);
            assert!(res.output.contains("[ok]"), "missing [ok] on {cmd}: {}", res.output);
        }
        assert_eq!(exec.executed.lock().unwrap().len(), 12);

        // Destructive Tier-0 shortcuts (!pkg remove, !svc stop) require [y/N] when !auto off
        let rm = repl.handle_line("!pkg remove darkhttpd");
        assert!(rm.output.contains("[safety]"));
        assert!(repl.has_pending_confirmation());
        let _ = repl.handle_line("n");

        let stop = repl.handle_line("!svc stop web");
        assert!(stop.output.contains("[safety]"));
        assert!(repl.has_pending_confirmation());
        let confirmed = repl.handle_line("y");
        assert!(confirmed.output.contains("[ok] control_service"));
    }

    #[test]
    fn react_loop_caps_at_max_steps_and_breaks_on_rollback() {
        let exec = Arc::new(MockSyscallExecutor::new());
        let llm = Arc::new(ScriptedReActEngine::new(
            vec![
                AgentDecision::Tool {
                    tool: SysAdminTool::GetMemoryStats,
                },
                AgentDecision::Tool {
                    tool: SysAdminTool::ListNetInterfaces,
                },
                AgentDecision::Tool {
                    tool: SysAdminTool::GetPsiPressure,
                },
                AgentDecision::Tool {
                    tool: SysAdminTool::ListServices,
                },
                AgentDecision::Tool {
                    tool: SysAdminTool::GetHardwareTelemetry,
                },
                AgentDecision::Tool {
                    tool: SysAdminTool::ListProcesses { limit: None },
                },
                // 7th tool must never run because MAX_REACT_STEPS == 6
                AgentDecision::Tool {
                    tool: SysAdminTool::GetWifiStatus,
                },
            ],
            vec!["Reached step cap cleanly."],
        ));
        let reflex = Arc::new(MockReflexController::new());
        let sys = Arc::new(MockSystemControl::new());
        let ctx = Arc::new(ConsoleContext::new(exec.clone(), llm, reflex.clone(), sys));
        let mut repl = ReplSession::new(ctx);

        let out = repl.handle_line("run full diagnostics");
        assert_eq!(exec.executed.lock().unwrap().len(), MAX_REACT_STEPS);
        assert!(out.output.contains("[reply] Reached step cap cleanly.\n"));

        // Reversible rollback breaks out of ReAct loop early and explains in English
        exec.executed.lock().unwrap().clear();
        reflex
            .force_rollback_on_reversible
            .store(true, Ordering::Release);
        let llm_rb = Arc::new(ScriptedReActEngine::new(
            vec![
                AgentDecision::Tool {
                    tool: SysAdminTool::SetLinkState {
                        iface: "eth0".into(),
                        up: false,
                        mtu: None,
                    },
                },
                AgentDecision::Tool {
                    tool: SysAdminTool::GetMemoryStats,
                },
            ],
            vec!["Reverted eth0 link change after failed probe."],
        ));
        let ctx_rb = Arc::new(ConsoleContext::new(
            exec.clone(),
            llm_rb,
            reflex,
            Arc::new(MockSystemControl::new()),
        ));
        let mut repl_rb = ReplSession::new(ctx_rb);
        let rb_out = repl_rb.handle_line("take eth0 down");
        assert_eq!(exec.executed.lock().unwrap().len(), 1);
        assert!(rb_out.output.contains("[rollback] set_link_state"));
        assert!(rb_out
            .output
            .contains("[reply] Reverted eth0 link change after failed probe.\n"));
    }

    #[test]
    fn repl_script_save_history_check_compile_and_run_e2e() {
        let tmp = std::env::temp_dir().join(format!(
            "svc0-repl-scripts-{}",
            std::process::id()
        ));
        let _ = std::fs::remove_dir_all(&tmp);
        std::fs::create_dir_all(&tmp).unwrap();

        let exec = Arc::new(MockSyscallExecutor::new());
        let llm = Arc::new(MockLlmEngine::new(SysAdminTool::GetMemoryStats));
        let reflex = Arc::new(MockReflexController::new());
        let sys = Arc::new(MockSystemControl::new());
        let script_engine = Arc::new(ScriptEngine::new(ScriptEngineConfig {
            root_dir: tmp.clone(),
        }));
        let ctx = Arc::new(ConsoleContext::with_script_engine(
            exec.clone(),
            llm,
            reflex,
            sys,
            script_engine,
        ));
        let mut repl = ReplSession::new(ctx);

        // Run a plain-English turn, then export session history into a `.svc0` script!
        let _ = repl.handle_line("check free memory");
        let saved = repl.handle_line("!script save-history mem-audit 1");
        assert_eq!(saved.exit_code(), 0, "{}", saved.output);
        assert!(saved.output.contains("saved /data/scripts/mem-audit.svc0"));

        let chk = repl.handle_line("!script check mem-audit");
        assert_eq!(chk.exit_code(), 0, "{}", chk.output);
        assert!(chk.output.contains("[ok] script check"));

        let comp = repl.handle_line("!script compile mem-audit");
        assert_eq!(comp.exit_code(), 0, "{}", comp.output);
        assert!(comp.output.contains("compiled 'mem-audit'"));

        let run_out = repl.handle_line("!script run mem-audit");
        assert_eq!(run_out.exit_code(), 0, "{}", run_out.output);
        assert!(run_out.output.contains("locked Tier-0 fast path"));
        assert!(run_out.output.contains("[ok] get_memory_stats"));

        // Verify Tier-0 !gpio and !i2c dispatch cleanly
        for cmd in [
            "!gpio info",
            "!gpio set 4 high",
            "!gpio read 4",
            "!i2c scan 1",
            "!i2c write 1 0x76 0xF4 0x27",
            "!i2c read 1 0x76 0xD0 1",
        ] {
            let r = repl.handle_line(cmd);
            assert_eq!(r.exit_code(), 0, "failed on {cmd}: {}", r.output);
        }

        let _ = std::fs::remove_dir_all(&tmp);
    }

    struct MockPluginHost {
        specs: Mutex<Vec<PluginSpec>>,
        reload_count: std::sync::atomic::AtomicUsize,
        retrieved_queries: Mutex<Vec<String>>,
    }

    impl MockPluginHost {
        fn new(specs: Vec<PluginSpec>) -> Self {
            Self {
                specs: Mutex::new(specs),
                reload_count: std::sync::atomic::AtomicUsize::new(0),
                retrieved_queries: Mutex::new(Vec::new()),
            }
        }
    }

    impl PluginHost for MockPluginHost {
        fn list_plugins(&self, filter: abi_contract::PluginFilter) -> Vec<PluginSpec> {
            self.specs
                .lock()
                .unwrap()
                .iter()
                .filter(|s| match filter {
                    abi_contract::PluginFilter::All => true,
                    abi_contract::PluginFilter::Core => {
                        matches!(s.source, PluginSource::Core { .. })
                    }
                    abi_contract::PluginFilter::Package => {
                        matches!(s.source, PluginSource::Package { .. })
                    }
                })
                .cloned()
                .collect()
        }

        fn get_plugin(&self, name: &str) -> Option<PluginSpec> {
            self.specs
                .lock()
                .unwrap()
                .iter()
                .find(|s| s.name == name)
                .cloned()
        }

        fn resolve_tier0_alias(&self, bang_cmd: &str) -> Option<PluginSpec> {
            self.specs
                .lock()
                .unwrap()
                .iter()
                .find(|s| s.enabled && s.tier0_alias.as_deref() == Some(bang_cmd))
                .cloned()
        }

        fn set_plugin_enabled(&self, name: &str, enabled: bool) -> Result<PluginSpec, String> {
            let mut guard = self.specs.lock().unwrap();
            let spec = guard
                .iter_mut()
                .find(|s| s.name == name)
                .ok_or_else(|| format!("plugin '{name}' not found"))?;
            spec.enabled = enabled;
            Ok(spec.clone())
        }

        fn reload_external_plugins(&self) -> Result<usize, String> {
            self.reload_count.fetch_add(1, Ordering::SeqCst);
            Ok(self
                .specs
                .lock()
                .unwrap()
                .iter()
                .filter(|s| matches!(s.source, PluginSource::Package { .. }))
                .count())
        }

        fn retrieve_top_k(
            &self,
            query: &str,
            history: &[ConversationTurn],
            recent_events: &[KernelEvent],
            k: usize,
        ) -> Vec<PluginSpec> {
            self.retrieved_queries
                .lock()
                .unwrap()
                .push(query.to_string());
            let guard = self.specs.lock().unwrap();
            plugin_registry::TopKPluginRetriever::retrieve(&guard, query, history, recent_events, k)
        }

        fn resolve_call(&self, call: &abi_contract::PluginCall) -> Result<SysAdminTool, String> {
            let guard = self.specs.lock().unwrap();
            let spec = guard
                .iter()
                .find(|s| s.name == call.name)
                .ok_or_else(|| format!("unknown plugin '{}'", call.name))?;
            if !spec.enabled {
                return Err(format!("plugin '{}' is currently disabled", call.name));
            }
            spec.validate_call(call)?;
            let ext_safety =
                matches!(spec.source, PluginSource::Package { .. }).then_some(spec.safety);
            SysAdminTool::from_plugin_call(call, ext_safety)
        }
    }

    struct TopKCapturingLlm {
        steps: Mutex<VecDeque<AgentDecision>>,
        seen_candidates: Mutex<Vec<Vec<String>>>,
    }

    impl TopKCapturingLlm {
        fn new(steps: Vec<AgentDecision>) -> Self {
            Self {
                steps: Mutex::new(steps.into_iter().collect()),
                seen_candidates: Mutex::new(Vec::new()),
            }
        }
    }

    impl LlmConstrainedEngine for TopKCapturingLlm {
        fn infer_tool(
            &self,
            _user_prompt: &str,
            _recent_events: &[KernelEvent],
        ) -> Result<abi_contract::LlmInferenceOutcome, String> {
            unreachable!("ReAct loop calls infer_agent_step_with_plugins")
        }

        fn infer_agent_step_with_plugins(
            &self,
            _history: &[ConversationTurn],
            _recent_events: &[KernelEvent],
            _step_index: usize,
            candidate_plugins: &[PluginSpec],
        ) -> Result<AgentStepOutcome, String> {
            self.seen_candidates
                .lock()
                .unwrap()
                .push(candidate_plugins.iter().map(|p| p.name.clone()).collect());
            let decision = self
                .steps
                .lock()
                .unwrap()
                .pop_front()
                .unwrap_or(AgentDecision::Reply);
            Ok(AgentStepOutcome {
                raw_json: decision.format_pythonic(),
                decision,
                generated_tokens: 9,
                elapsed_ms: 120,
                tokens_per_sec: 75.0,
            })
        }

        fn model_info(&self) -> ModelRuntimeInfo {
            ModelRuntimeInfo {
                loaded: true,
                arch: "gemma4".into(),
                model_path: "/models/gemma4.gguf".into(),
                quantized_format: "Q4_0".into(),
                pinned_idle_cpus: vec![0, 1],
                system_kv_tokens: 120,
            }
        }
    }

    fn make_pkg_plugin(
        name: &str,
        alias: Option<&str>,
        safety: ToolSafetyClass,
        params: Vec<abi_contract::PluginParamSpec>,
    ) -> PluginSpec {
        PluginSpec {
            name: name.to_string(),
            summary: format!("Plugin {name}"),
            keywords: vec![name.to_string()],
            safety,
            params,
            tier0_alias: alias.map(str::to_string),
            timeout_ms: 2_000,
            enabled: true,
            source: PluginSource::Package {
                package: "edge-tools".into(),
                manifest_path: format!("/usr/lib/svc0/plugins/{name}.plugin"),
                sha256_verified: true,
            },
            exec: PluginExecSpec::Argv {
                binary: "edge-ctl".into(),
                args_template: Vec::new(),
                snapshot_files: Vec::new(),
                probe_service: None,
            },
            iterable_source: None,
            iterable_bind: None,
        }
    }

    #[test]
    fn plugin_cli_dynamic_alias_disabled_rejection_unknown_cmd_and_autosync() {
        let mut specs = plugin_registry::core_plugin_specs();
        specs.push(make_pkg_plugin(
            "ntp_probe",
            Some("!ntp"),
            ToolSafetyClass::ReadOnly,
            vec![abi_contract::PluginParamSpec {
                name: "server".into(),
                ty: abi_contract::ParamType::Str {
                    constraint: abi_contract::StringConstraint::PrintableAscii {
                        min_len: 1,
                        max_len: 64,
                    },
                },
                required: true,
                description: "NTP host".into(),
            }],
        ));
        specs.push(make_pkg_plugin(
            "fw_flush",
            None,
            ToolSafetyClass::Destructive,
            vec![abi_contract::PluginParamSpec {
                name: "table".into(),
                ty: abi_contract::ParamType::Str {
                    constraint: abi_contract::StringConstraint::Identifier {
                        max_len: 16,
                        allow_dot_plus: false,
                        exclude_shells: true,
                        require_alpha_start: false,
                    },
                },
                required: true,
                description: "nft table".into(),
            }],
        ));

        let host = Arc::new(MockPluginHost::new(specs));
        let exec = Arc::new(MockSyscallExecutor::new());
        let llm = Arc::new(MockLlmEngine::new(SysAdminTool::GetMemoryStats));
        let reflex = Arc::new(MockReflexController::new());
        let sys = Arc::new(MockSystemControl::new());
        let script_engine = Arc::new(ScriptEngine::new(ScriptEngineConfig::default()));

        let ctx = Arc::new(ConsoleContext::with_plugins(
            exec.clone(),
            llm,
            reflex,
            sys,
            script_engine,
            host.clone(),
        ));
        let mut repl = ReplSession::new(ctx);

        // !plugin list / --core / --pkg
        let list_all = repl.handle_line("!plugin list");
        assert_eq!(list_all.exit_code(), 0);
        assert!(list_all.output.contains("[ok] plugin_list"));
        assert!(list_all.output.contains("ntp_probe"));
        assert!(list_all.output.contains("get_memory_stats"));

        let list_pkg = repl.handle_line("!plugin list --pkg");
        assert!(list_pkg.output.contains("ntp_probe"));
        assert!(!list_pkg.output.contains("get_memory_stats"));

        let list_core = repl.handle_line("!plugin list --core");
        assert!(list_core.output.contains("get_memory_stats"));
        assert!(!list_core.output.contains("ntp_probe"));

        // !plugin info (found & missing)
        let info_ok = repl.handle_line("!plugin info ntp_probe");
        assert_eq!(info_ok.exit_code(), 0);
        assert!(info_ok.output.contains("[plugin] ntp_probe(server: str[..64])"));
        assert!(info_ok.output.contains("alias=!ntp"));
        assert!(info_ok.output.contains("@exec=argv"));

        let info_miss = repl.handle_line("!plugin info nonexistent");
        assert_eq!(info_miss.exit_code(), 1);
        assert_eq!(
            info_miss.output,
            "[err] plugin info: plugin 'nonexistent' not found\n"
        );

        // !plugin reload
        let reload = repl.handle_line("!plugin reload");
        assert_eq!(reload.exit_code(), 0);
        assert_eq!(
            reload.output,
            "[plugin] reloaded 2 verified external package plugin(s)\n"
        );

        // !plugin call & dynamic @tier0 alias (single positional + key=val)
        let call_res = repl.handle_line(r#"!plugin call ntp_probe server="time.google.com""#);
        assert_eq!(call_res.exit_code(), 0, "{}", call_res.output);
        assert!(call_res.output.contains("[ok] ntp_probe"));

        let alias_pos = repl.handle_line("!ntp pool.ntp.org");
        assert_eq!(alias_pos.exit_code(), 0, "{}", alias_pos.output);
        assert!(alias_pos.output.contains("[ok] ntp_probe"));

        let alias_kv = repl.handle_line("!ntp server=1.1.1.1");
        assert_eq!(alias_kv.exit_code(), 0, "{}", alias_kv.output);

        // Disable plugin -> rejected via both !plugin call and dynamic !alias
        let dis = repl.handle_line("!plugin disable ntp_probe");
        assert_eq!(dis.exit_code(), 0);
        assert_eq!(dis.output, "[plugin] plugin 'ntp_probe' disabled\n");

        let call_dis = repl.handle_line("!plugin call ntp_probe server=pool.ntp.org");
        assert_eq!(call_dis.exit_code(), 1);
        assert!(call_dis.output.contains("currently disabled"));

        let alias_dis = repl.handle_line("!ntp pool.ntp.org");
        assert_eq!(alias_dis.exit_code(), 1);
        assert_eq!(
            alias_dis.output,
            "[tier0] unknown Tier-0 command '!ntp' (try !help)\n"
        );

        // Re-enable works
        let en = repl.handle_line("!plugin enable ntp_probe");
        assert_eq!(en.exit_code(), 0);
        assert_eq!(en.output, "[plugin] plugin 'ntp_probe' enabled\n");
        assert_eq!(repl.handle_line("!ntp pool.ntp.org").exit_code(), 0);

        // Unknown !cmd preserves exact legacy message and exit_code() == 1
        let unk = repl.handle_line("!does-not-exist");
        assert_eq!(unk.exit_code(), 1);
        assert_eq!(
            unk.output,
            "[tier0] unknown Tier-0 command '!does-not-exist' (try !help)\n"
        );

        // Auto-sync hook fires on InstallPackage and confirmed RemovePackage
        let before_sync = host.reload_count.load(Ordering::SeqCst);
        let inst = repl.handle_line("!pkg install chrony");
        assert_eq!(inst.exit_code(), 0);
        assert_eq!(host.reload_count.load(Ordering::SeqCst), before_sync + 1);

        let rm_prompt = repl.handle_line("!pkg remove chrony");
        assert!(rm_prompt.output.contains("[safety]"));
        assert_eq!(host.reload_count.load(Ordering::SeqCst), before_sync + 1);
        let rm_ok = repl.handle_line("y");
        assert_eq!(rm_ok.exit_code(), 0);
        assert_eq!(host.reload_count.load(Ordering::SeqCst), before_sync + 2);
    }

    #[test]
    fn tier1_topk_pythonic_trace_and_destructive_invoke_plugin_confirmation() {
        let mut specs = plugin_registry::core_plugin_specs();
        specs.push(make_pkg_plugin(
            "fw_flush",
            None,
            ToolSafetyClass::Destructive,
            vec![],
        ));
        let host = Arc::new(MockPluginHost::new(specs));
        let exec = Arc::new(MockSyscallExecutor::new());
        let reflex = Arc::new(MockReflexController::new());
        let sys = Arc::new(MockSystemControl::new());
        let script_engine = Arc::new(ScriptEngine::new(ScriptEngineConfig::default()));

        let mut args = std::collections::BTreeMap::new();
        args.insert("table".into(), abi_contract::PluginValue::Str("filter".into()));
        let llm = Arc::new(TopKCapturingLlm::new(vec![
            AgentDecision::Tool {
                tool: SysAdminTool::KillProcess {
                    pid: 4242,
                    signal: SignalKind::SIGTERM,
                },
            },
            AgentDecision::Reply,
            AgentDecision::Tool {
                tool: SysAdminTool::InvokePlugin {
                    plugin: "fw_flush".into(),
                    args,
                    safety: ToolSafetyClass::Destructive,
                },
            },
        ]));

        let ctx = Arc::new(ConsoleContext::with_plugins(
            exec.clone(),
            llm.clone(),
            reflex,
            sys,
            script_engine,
            host.clone(),
        ));
        let mut repl = ReplSession::new(ctx);
        repl.set_auto_approve(true);

        // Turn 1 (auto-approved): verifies Top-K retrieval, Pythonic [gemma] trace, and history!
        let t1 = repl.handle_line("kill pid 4242 cleanly");
        assert!(
            t1.output
                .contains("[gemma] kill_process(pid=4242, signal=\"SIGTERM\") (9 tok, 120 ms, 75.0 tok/s)\n"),
            "{}",
            t1.output
        );
        assert!(!t1.output.contains("{\"tool\":"), "{}", t1.output);
        assert!(
            llm.seen_candidates
                .lock()
                .unwrap()
                .iter()
                .any(|c| c.contains(&"kill_process".to_string())),
            "Top-K candidates for Turn 1 must include kill_process"
        );
        assert!(
            repl.history().iter().any(|t| {
                t.role == TurnRole::ToolCall
                    && t.content == "kill_process(pid=4242, signal=\"SIGTERM\")"
            }),
            "ToolCall history must be Pythonic"
        );

        // Turn 2 (interactive): Destructive InvokePlugin asks [y/N] and displays plugin name!
        repl.set_auto_approve(false);
        let t2 = repl.handle_line("flush the firewall table");
        assert!(
            llm.seen_candidates
                .lock()
                .unwrap()
                .iter()
                .any(|c| c.contains(&"fw_flush".to_string())),
            "Top-K candidates for Turn 2 must include fw_flush"
        );
        assert!(
            t2.output
                .contains("[gemma] fw_flush(table=\"filter\") (9 tok, 120 ms, 75.0 tok/s)\n"),
            "{}",
            t2.output
        );
        assert!(t2.output.contains("[safety]"), "{}", t2.output);
        assert!(repl.has_pending_confirmation());

        // Cancel first to verify display_name() in cancel message
        let cancel = repl.handle_line("n");
        assert_eq!(cancel.output, "[safety] cancelled pending fw_flush\n");
        assert!(!repl.has_pending_confirmation());

        // Re-propose and confirm with 'y'
        *llm.steps.lock().unwrap() = VecDeque::from(vec![AgentDecision::Tool {
            tool: SysAdminTool::InvokePlugin {
                plugin: "fw_flush".into(),
                args: std::collections::BTreeMap::new(),
                safety: ToolSafetyClass::Destructive,
            },
        }]);
        let _t3 = repl.handle_line("flush the firewall table again");
        assert!(repl.has_pending_confirmation());
        let ok = repl.handle_line("y");
        assert!(!repl.has_pending_confirmation());
        assert!(ok.output.contains("[ok] fw_flush"), "{}", ok.output);
        assert!(ok.output.contains("[reply] "), "{}", ok.output);
        assert!(repl
            .history()
            .iter()
            .any(|t| t.role == TurnRole::ToolCall && t.content == "fw_flush()"));
    }

    #[test]
    fn ble_readonly_tools_format_structured_output() {
        let exec = Arc::new(MockSyscallExecutor::new());
        let llm = Arc::new(ScriptedReActEngine::new(
            vec![
                AgentDecision::Tool {
                    tool: SysAdminTool::BleScan {
                        duration_ms: Some(1500),
                        filter: None,
                        decode_iot: Some(true),
                    },
                },
                AgentDecision::Tool {
                    tool: SysAdminTool::BleGattInspect {
                        bdaddr: "AA:BB:CC:DD:EE:FF".into(),
                        addr_type: None,
                        security: None,
                    },
                },
                AgentDecision::Tool {
                    tool: SysAdminTool::BleGattRead {
                        bdaddr: "AA:BB:CC:DD:EE:FF".into(),
                        target: "temperature".into(),
                        addr_type: None,
                        security: None,
                    },
                },
                AgentDecision::Reply,
            ],
            vec!["BTHome sensor reports 22.5 C."],
        ));
        let reflex = Arc::new(MockReflexController::new());
        let sys = Arc::new(MockSystemControl::new());
        let ctx = Arc::new(ConsoleContext::new(exec.clone(), llm, reflex, sys));
        let mut repl = ReplSession::new(ctx);

        let status = repl.handle_line("!ble");
        assert_eq!(status.exit_code(), 0, "{}", status.output);
        assert!(status.output.contains("[ok] ble_status"));
        assert!(status.output.contains("hci0: present=true bdaddr=11:22:33:44:55:66"));
        assert!(status.output.contains("bond: AA:BB:CC:DD:EE:FF"));

        let status_explicit = repl.handle_line("!ble status");
        assert_eq!(status_explicit.exit_code(), 0, "{}", status_explicit.output);
        assert!(status_explicit.output.contains("[ok] ble_status"));

        let tier1 = repl.handle_line("scan BLE sensors and read temperature");
        assert_eq!(tier1.exit_code(), 0, "{}", tier1.output);
        assert!(tier1.output.contains("[ok] ble_scan"));
        assert!(tier1.output.contains("BTHome v2 temp=22.50C hum=48.0% bat=95%"));
        assert!(tier1.output.contains("[ok] ble_gatt_inspect"));
        assert!(tier1.output.contains("service 0x0010..0x0014 181a (env_sensing)"));
        assert!(tier1.output.contains("[ok] ble_gatt_read"));
        assert!(tier1.output.contains("hex=0xca08"));
        assert!(tier1.output.contains("decoded: 22.50 C"));
        assert!(tier1.output.contains("[reply] BTHome sensor reports 22.5 C."));
    }

    #[test]
    fn ble_unpair_requires_per_session_confirmation_unless_auto_on() {
        let (ctx, exec, reflex, _sys) = make_test_context(SysAdminTool::BleUnpairDevice {
            bdaddr: "AA:BB:CC:DD:EE:FF".into(),
        });
        let mut repl = ReplSession::new(ctx.clone());
        let mut other_session = ReplSession::new(ctx);

        // Declining [y/N] cancels without executing
        let step1 = repl.handle_line("unpair AA:BB:CC:DD:EE:FF");
        assert!(step1.output.contains("[safety]"));
        assert!(step1.output.contains("AA:BB:CC:DD:EE:FF"));
        assert!(step1.output.contains("[y/N]"));
        assert!(repl.has_pending_confirmation());
        assert_eq!(repl.prompt(), "svc0 [y/N]# ");
        assert!(exec.executed.lock().unwrap().is_empty());

        let cancel = repl.handle_line("n");
        assert!(!repl.has_pending_confirmation());
        assert_eq!(repl.prompt(), "svc0# ");
        assert!(cancel.output.contains("cancelled pending ble_unpair_device"));
        assert!(exec.executed.lock().unwrap().is_empty());

        // Confirming with 'y' executes with confirmed_destructive=true
        let _step2 = repl.handle_line("unpair AA:BB:CC:DD:EE:FF");
        assert!(repl.has_pending_confirmation());
        let confirm = repl.handle_line("y");
        assert!(!repl.has_pending_confirmation());
        assert!(confirm.output.contains("[ok] ble_unpair_device"));
        assert!(confirm.output.contains("[reply] "));
        assert_eq!(
            *exec.executed.lock().unwrap(),
            vec![SysAdminTool::BleUnpairDevice {
                bdaddr: "AA:BB:CC:DD:EE:FF".into()
            }]
        );
        assert!(reflex.calls.lock().unwrap().last().unwrap().1);

        // Enabling !auto on in one session bypasses [y/N] only in that session
        let auto_on = repl.handle_line("!auto on");
        assert!(auto_on.output.contains("ON"));
        let direct = repl.handle_line("unpair AA:BB:CC:DD:EE:FF");
        assert!(!repl.has_pending_confirmation());
        assert!(direct.output.contains("[ok] ble_unpair_device"));
        assert_eq!(exec.executed.lock().unwrap().len(), 2);

        let isolated = other_session.handle_line("unpair AA:BB:CC:DD:EE:FF");
        assert!(isolated.output.contains("[safety]"));
        assert!(other_session.has_pending_confirmation());
    }

    #[test]
    fn ble_configure_advertising_rollback_surfaces_cleanly() {
        let (ctx, exec, reflex, _sys) = make_test_context(SysAdminTool::BleConfigureAdvertising {
            enabled: true,
            instance: Some(1),
            preset: Some(abi_contract::BleAdvPreset::BthomeTelemetry),
            raw_adv_hex: None,
            raw_scan_rsp_hex: None,
            beacon_target: None,
            interval_ms: Some(250),
            tx_power_dbm: None,
            connectable: Some(false),
            raw_unchecked: None,
        });
        reflex
            .force_rollback_on_reversible
            .store(true, Ordering::Release);
        let mut repl = ReplSession::new(ctx);

        let out = repl.handle_line("start BTHome telemetry advertising");
        assert_eq!(exec.executed.lock().unwrap().len(), 1);
        assert!(out.output.contains("[rollback] ble_configure_advertising health probe failed"));
        assert!(out.output.contains("reverted:"));
        assert!(out.output.contains("[reply] "));
    }

    #[test]
    fn duplicate_call_guard_and_post_confirmation_react_resumption_work() {
        // 1. Exact duplicate call on step > 0 breaks out cleanly without re-executing
        let exec = Arc::new(MockSyscallExecutor::new());
        let llm_dup = Arc::new(ScriptedReActEngine::new(
            vec![
                AgentDecision::Tool {
                    tool: SysAdminTool::GetMemoryStats,
                },
                AgentDecision::Tool {
                    tool: SysAdminTool::GetMemoryStats,
                },
            ],
            vec!["Memory stats reported once."],
        ));
        let ctx_dup = Arc::new(ConsoleContext::new(
            exec.clone(),
            llm_dup,
            Arc::new(MockReflexController::new()),
            Arc::new(MockSystemControl::new()),
        ));
        let mut repl_dup = ReplSession::new(ctx_dup);
        let dup_out = repl_dup.handle_line("show memory stats");
        assert_eq!(exec.executed.lock().unwrap().len(), 1);
        assert!(dup_out.output.contains("[reply] Memory stats reported once.\n"));

        // 2. Multi-step ReAct loop pauses on destructive [y/N] and resumes step 1 after 'y'
        exec.executed.lock().unwrap().clear();
        let llm_resume = Arc::new(ScriptedReActEngine::new(
            vec![
                AgentDecision::Tool {
                    tool: SysAdminTool::KillProcess {
                        pid: 4242,
                        signal: SignalKind::SIGTERM,
                    },
                },
                AgentDecision::Tool {
                    tool: SysAdminTool::ListProcesses { limit: None },
                },
                AgentDecision::Reply,
            ],
            vec!["Terminated PID 4242 and verified active processes."],
        ));
        let ctx_resume = Arc::new(ConsoleContext::new(
            exec.clone(),
            llm_resume,
            Arc::new(MockReflexController::new()),
            Arc::new(MockSystemControl::new()),
        ));
        let mut repl_resume = ReplSession::new(ctx_resume);
        let step1_out = repl_resume.handle_line("kill pid 4242 and then list processes");
        assert!(repl_resume.has_pending_confirmation());
        assert!(step1_out.output.contains("[safety]"));
        assert_eq!(exec.executed.lock().unwrap().len(), 0);

        let step2_out = repl_resume.handle_line("y");
        assert!(!repl_resume.has_pending_confirmation());
        assert_eq!(
            *exec.executed.lock().unwrap(),
            vec![
                SysAdminTool::KillProcess {
                    pid: 4242,
                    signal: SignalKind::SIGTERM,
                },
                SysAdminTool::ListProcesses { limit: None },
            ]
        );
        assert!(step2_out.output.contains("[gemma] list_processes()"));
        assert!(
            step2_out
                .output
                .contains("[reply] Terminated PID 4242 and verified active processes.\n")
        );
    }
}

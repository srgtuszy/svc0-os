//! `.svc0` script discovery, interpretation, `.svc0.lock.json` compilation, LIFO
//! `StateSnapshot` transactional rollback, and REPL history export.

use std::collections::{BTreeMap, BTreeSet, VecDeque};
use std::fmt::Write as _;
use std::fs::{self, OpenOptions};
use std::io::Write as _;
use std::os::unix::fs::{OpenOptionsExt, PermissionsExt};
use std::path::{Path, PathBuf};
use std::sync::{Arc, Mutex};
use std::time::Duration;

use abi_contract::{
    AgentDecision, ConversationTurn, GuardedExecutionOutcome, LlmConstrainedEngine, PluginHost,
    ReflexController, ScriptRunReport, ScriptSummary, StateSnapshot, SysAdminTool,
    SyscallExecutor, SystemControl, ToolOutput, TurnRole, DEFAULT_TOP_K_PLUGINS,
};
use plugin_registry::PluginRegistry;

use crate::ast::{
    ConfirmPolicy, OnErrorPolicy, ParsedScript, ReplyPolicy, ScriptLockfile, ScriptStmt,
    WhenPredicate, MAX_INCLUDE_DEPTH, MAX_SCRIPT_BYTES,
};
use crate::parser::{expand_multiline_vars, expand_vars, is_valid_var_name, parse_script};
use crate::tier0_exec::{parse_script_tier0_line, ScriptModelAction, ScriptTier0Action};

const MAX_SCRIPT_REACT_STEPS: usize = 4;
const MAX_SCRIPT_LOG_LINES: usize = 128;

#[derive(Debug, Clone)]
pub struct ScriptEngineConfig {
    pub root_dir: PathBuf,
}

impl Default for ScriptEngineConfig {
    fn default() -> Self {
        Self {
            root_dir: PathBuf::from("/"),
        }
    }
}

#[derive(Debug, Clone, Default)]
pub struct RunOptions {
    pub args: Vec<String>,
    pub dry_run: bool,
    pub force_rollback_policy: bool,
    pub caller_auto_approve: bool,
    pub interactive_session: bool,
    pub verbose: bool,
    pub auto_cache_lockfile: bool,
}

#[derive(Debug)]
pub enum ScriptRunOutcome {
    Completed(ScriptRunReport),
    Failed {
        report: ScriptRunReport,
        error: String,
    },
}

/// Thread-safe `.svc0` script manager, interpreter, and lockfile compiler.
pub struct ScriptEngine {
    config: ScriptEngineConfig,
    plugin_host: Arc<dyn PluginHost>,
    disabled_triggers: Mutex<BTreeSet<String>>,
    logs: Mutex<BTreeMap<String, VecDeque<String>>>,
}

impl ScriptEngine {
    pub fn new(config: ScriptEngineConfig) -> Self {
        Self::with_plugin_host(config, Arc::new(PluginRegistry::with_core_plugins()))
    }

    pub fn with_plugin_host(
        config: ScriptEngineConfig,
        plugin_host: Arc<dyn PluginHost>,
    ) -> Self {
        let disabled = load_disabled_set(&config.root_dir);
        Self {
            config,
            plugin_host,
            disabled_triggers: Mutex::new(disabled),
            logs: Mutex::new(BTreeMap::new()),
        }
    }

    pub fn plugin_host(&self) -> &Arc<dyn PluginHost> {
        &self.plugin_host
    }

    pub fn root_dir(&self) -> &Path {
        &self.config.root_dir
    }

    fn vpath_to_host(&self, vpath: &str) -> PathBuf {
        let rel = vpath.trim_start_matches('/');
        if self.config.root_dir == Path::new("/") {
            PathBuf::from(vpath)
        } else {
            self.config.root_dir.join(rel)
        }
    }

    fn lockfile_host_path(&self, script_name: &str) -> PathBuf {
        self.vpath_to_host(&format!("/data/scripts/{script_name}.svc0.lock.json"))
    }

    /// Resolve a script name (`setup-web` or `setup-web.svc0`) or virtual path
    /// (`/data/scripts/setup-web.svc0`) into `(canonical_script_name, virtual_path, host_path)`.
    pub fn resolve_script_target(
        &self,
        target: &str,
    ) -> Result<(String, String, PathBuf), String> {
        let trimmed = target.trim();
        if trimmed.is_empty() || trimmed.contains("..") || trimmed.contains('\0') {
            return Err(format!("invalid script target '{trimmed}'"));
        }

        if trimmed.starts_with('/') {
            abi_contract::validate_script_invocation(trimmed, &[])
                .map_err(|e| e.to_string())?;
            let host = self.vpath_to_host(trimmed);
            verify_safe_script_file(&self.config.root_dir, &host, trimmed)?;
            let stem = Path::new(trimmed)
                .file_stem()
                .and_then(|s| s.to_str())
                .unwrap_or("script")
                .to_string();
            return Ok((stem, trimmed.to_string(), host));
        }

        let base = trimmed.strip_suffix(".svc0").unwrap_or(trimmed);
        abi_contract::validate_script_invocation(base, &[]).map_err(|e| e.to_string())?;

        for dir in ["/data/scripts", "/etc/svc0/scripts", "/boot"] {
            let vpath = format!("{dir}/{base}.svc0");
            let host = self.vpath_to_host(&vpath);
            if host.exists() {
                verify_safe_script_file(&self.config.root_dir, &host, &vpath)?;
                return Ok((base.to_string(), vpath, host));
            }
        }

        Err(format!(
            "script '{trimmed}' not found in /data/scripts, /etc/svc0/scripts, or /boot"
        ))
    }

    /// List all `.svc0` scripts across `/data/scripts`, `/etc/svc0/scripts`, and `/boot`.
    pub fn list_scripts(&self) -> Result<Vec<ScriptSummary>, String> {
        let disabled = self
            .disabled_triggers
            .lock()
            .map(|g| g.clone())
            .unwrap_or_default();

        let mut seen_names = BTreeSet::new();
        let mut out = Vec::new();

        for dir in ["/data/scripts", "/etc/svc0/scripts", "/boot"] {
            let host_dir = self.vpath_to_host(dir);
            let Ok(entries) = fs::read_dir(&host_dir) else {
                continue;
            };
            let mut files: Vec<_> = entries.flatten().collect();
            files.sort_by_key(|e| e.file_name());

            for entry in files {
                let path = entry.path();
                let Some(fname) = path.file_name().and_then(|s| s.to_str()) else {
                    continue;
                };
                let Some(stem) = fname.strip_suffix(".svc0") else {
                    continue;
                };
                if !seen_names.insert(stem.to_string()) {
                    continue;
                }
                let Ok(meta) = fs::symlink_metadata(&path) else {
                    continue;
                };
                if !meta.is_file() || meta.len() > MAX_SCRIPT_BYTES as u64 {
                    continue;
                }
                let Ok(src) = fs::read_to_string(&path) else {
                    continue;
                };
                let vpath = format!("{dir}/{fname}");
                let parsed = parse_script(&src).ok();
                let description = parsed
                    .as_ref()
                    .map(|p| p.description.clone())
                    .unwrap_or_else(|| "(syntax error)".to_string());
                let params = parsed
                    .as_ref()
                    .map(|p| p.params.iter().map(| prm| prm.name.clone()).collect())
                    .unwrap_or_default();
                let trigger = parsed
                    .as_ref()
                    .and_then(|p| p.trigger.as_ref().map(|t| t.display_label()));
                let locked = parsed
                    .as_ref()
                    .is_some_and(|p| self.has_matching_source_lock(stem, &p.source_sha256));

                out.push(ScriptSummary {
                    name: stem.to_string(),
                    path: vpath,
                    description,
                    params,
                    trigger,
                    enabled: !disabled.contains(stem),
                    locked,
                    bytes: src.len(),
                });
            }
        }

        Ok(out)
    }

    pub fn read_script_source(&self, target: &str) -> Result<(String, String), String> {
        let (_name, vpath, host) = self.resolve_script_target(target)?;
        let src = fs::read_to_string(&host)
            .map_err(|e| format!("failed to read '{vpath}': {e}"))?;
        if src.len() > MAX_SCRIPT_BYTES {
            return Err(format!("script '{vpath}' exceeds 16 KiB limit"));
        }
        Ok((vpath, src))
    }

    pub fn check_script(&self, target: &str) -> Result<(String, ParsedScript), String> {
        let (_name, vpath, host) = self.resolve_script_target(target)?;
        let src = fs::read_to_string(&host)
            .map_err(|e| format!("failed to read '{vpath}': {e}"))?;
        let parsed = parse_script(&src).map_err(|e| format!("{vpath}: {e}"))?;
        Ok((vpath, parsed))
    }

    /// Save a `.svc0` script atomically (`0o644`) into `/data/scripts/<name>.svc0` after syntax validation.
    pub fn save_script(&self, name: &str, content: &str) -> Result<String, String> {
        let clean = name.trim().strip_suffix(".svc0").unwrap_or(name.trim());
        abi_contract::validate_script_invocation(clean, &[]).map_err(|e| e.to_string())?;
        let parsed = parse_script(content)?;

        let dir = self.vpath_to_host("/data/scripts");
        fs::create_dir_all(&dir)
            .map_err(|e| format!("failed creating '/data/scripts': {e}"))?;
        let dst = dir.join(format!("{clean}.svc0"));
        write_atomic_0644(&dst, content.as_bytes())?;

        Ok(format!(
            "saved /data/scripts/{clean}.svc0 ({} bytes, {} step(s), sha256={}..)",
            content.len(),
            parsed.count_executable_steps(),
            &parsed.source_sha256.get(..12).unwrap_or(&parsed.source_sha256)
        ))
    }

    /// Export the last `limit` `TurnRole::User` inputs from a REPL session into `/data/scripts/<name>.svc0`.
    pub fn save_history_as_script(
        &self,
        name: &str,
        history: &[ConversationTurn],
        limit: Option<usize>,
    ) -> Result<String, String> {
        let user_lines: Vec<&str> = history
            .iter()
            .filter(|t| t.role == TurnRole::User)
            .map(|t| t.content.trim())
            .filter(|s| !s.is_empty() && !s.starts_with("!script"))
            .collect();
        if user_lines.is_empty() {
            return Err("session history has no user turns to export".to_string());
        }
        let take_n = limit.unwrap_or(user_lines.len()).min(user_lines.len());
        let slice = &user_lines[user_lines.len() - take_n..];

        let mut buf = String::from("# Exported from interactive svc0 REPL session\n@on-error abort\n\n");
        for line in slice {
            buf.push_str(line);
            buf.push('\n');
        }
        self.save_script(name, &buf)
    }

    pub fn set_trigger_enabled(&self, name: &str, enabled: bool) -> Result<String, String> {
        let (canonical, vpath, _host) = self.resolve_script_target(name)?;
        let mut guard = self
            .disabled_triggers
            .lock()
            .map_err(|_| "trigger state mutex poisoned".to_string())?;
        if enabled {
            guard.remove(&canonical);
        } else {
            guard.insert(canonical.clone());
        }
        persist_disabled_set(&self.config.root_dir, &guard)?;
        Ok(format!(
            "script '{canonical}' ({vpath}) background trigger {}",
            if enabled { "ENABLED" } else { "DISABLED" }
        ))
    }

    pub fn is_trigger_enabled(&self, canonical_name: &str) -> bool {
        self.disabled_triggers
            .lock()
            .map(|g| !g.contains(canonical_name))
            .unwrap_or(true)
    }

    pub fn append_log(&self, script_name: &str, line: impl Into<String>) {
        if let Ok(mut guard) = self.logs.lock() {
            let ring = guard.entry(script_name.to_string()).or_default();
            if ring.len() >= MAX_SCRIPT_LOG_LINES {
                ring.pop_front();
            }
            ring.push_back(line.into());
        }
    }

    pub fn read_logs(&self, script_name: &str, limit: usize) -> Vec<String> {
        let clean = script_name
            .trim()
            .strip_suffix(".svc0")
            .unwrap_or(script_name.trim());
        let Ok(guard) = self.logs.lock() else {
            return Vec::new();
        };
        let Some(ring) = guard.get(clean) else {
            return Vec::new();
        };
        let take_n = limit.max(1).min(ring.len());
        ring.iter().skip(ring.len() - take_n).cloned().collect()
    }

    fn has_matching_source_lock(&self, script_name: &str, sha256: &str) -> bool {
        let p = self.lockfile_host_path(script_name);
        let Ok(raw) = fs::read_to_string(&p) else {
            return false;
        };
        serde_json::from_str::<ScriptLockfile>(&raw)
            .ok()
            .is_some_and(|l| l.source_sha256 == sha256)
    }

    fn load_matching_lockfile(
        &self,
        script_name: &str,
        sha256: &str,
        params: &BTreeMap<String, String>,
    ) -> Option<ScriptLockfile> {
        let p = self.lockfile_host_path(script_name);
        let raw = fs::read_to_string(&p).ok()?;
        let lock: ScriptLockfile = serde_json::from_str(&raw).ok()?;
        if lock.version == 1
            && lock.source_sha256 == sha256
            && &lock.resolved_params == params
        {
            Some(lock)
        } else {
            None
        }
    }

    fn save_lockfile(&self, lock: &ScriptLockfile) -> Result<PathBuf, String> {
        let p = self.lockfile_host_path(&lock.script_name);
        if let Some(parent) = p.parent() {
            fs::create_dir_all(parent)
                .map_err(|e| format!("failed creating lockfile dir: {e}"))?;
        }
        let json = serde_json::to_vec_pretty(lock)
            .map_err(|e| format!("failed serializing lockfile: {e}"))?;
        write_atomic_0644(&p, &json)?;
        Ok(p)
    }

    /// Compile natural-language lines in `target` into a SHA-256-pinned `.svc0.lock.json`
    /// without executing mutations on the host (`dry_run` resolution via `llm_engine`).
    pub fn compile_script(
        &self,
        target: &str,
        args: &[String],
        llm_engine: &dyn LlmConstrainedEngine,
        reflex: &dyn ReflexController,
    ) -> Result<String, String> {
        self.compile_script_with_plugins(
            target,
            args,
            llm_engine,
            reflex,
            Some(self.plugin_host.as_ref()),
        )
    }

    /// Compile natural-language lines in `target` with explicit Top-K [`PluginHost`] retrieval.
    pub fn compile_script_with_plugins(
        &self,
        target: &str,
        args: &[String],
        llm_engine: &dyn LlmConstrainedEngine,
        reflex: &dyn ReflexController,
        plugin_host: Option<&dyn PluginHost>,
    ) -> Result<String, String> {
        let (script_name, vpath, host) = self.resolve_script_target(target)?;
        let src = fs::read_to_string(&host)
            .map_err(|e| format!("failed reading '{vpath}': {e}"))?;
        let parsed = parse_script(&src).map_err(|e| format!("{vpath}: {e}"))?;
        let resolved_params = bind_params(&parsed, args)?;

        let mut vars = resolved_params.clone();
        let mut line_tools: BTreeMap<usize, Vec<SysAdminTool>> = BTreeMap::new();
        let events = reflex.recent_events(5);
        let fallback_registry;
        let effective_host: &dyn PluginHost = match plugin_host {
            Some(h) => h,
            None => {
                fallback_registry = PluginRegistry::with_core_plugins();
                &fallback_registry
            }
        };

        compile_stmts_recursive(
            &parsed.statements,
            &mut vars,
            &events,
            llm_engine,
            effective_host,
            &mut line_tools,
        )?;

        let lock = ScriptLockfile {
            version: 1,
            script_name: script_name.clone(),
            source_sha256: parsed.source_sha256.clone(),
            resolved_params,
            line_tools: line_tools.clone(),
        };
        let saved = self.save_lockfile(&lock)?;
        Ok(format!(
            "[script] compiled '{script_name}' ({vpath}) -> {} ({} natural-language line(s) locked to sha256={}..)",
            saved.display(),
            line_tools.len(),
            &parsed.source_sha256.get(..12).unwrap_or(&parsed.source_sha256)
        ))
    }

    /// Execute a `.svc0` script end-to-end, streaming incremental progress via `on_stream`.
    #[allow(clippy::too_many_arguments)]
    pub fn run_script_streaming<F: FnMut(&str)>(
        &self,
        target: &str,
        opts: &RunOptions,
        executor: &dyn SyscallExecutor,
        llm_engine: &dyn LlmConstrainedEngine,
        reflex: &dyn ReflexController,
        system_control: Option<&dyn SystemControl>,
        on_stream: F,
    ) -> ScriptRunOutcome {
        self.run_script_streaming_with_plugins(
            target,
            opts,
            executor,
            llm_engine,
            reflex,
            system_control,
            Some(self.plugin_host.as_ref()),
            on_stream,
        )
    }

    /// Execute a `.svc0` script end-to-end with an explicit [`PluginHost`] for `!plugin call`
    /// resolution and Top-K plugin candidate retrieval.
    #[allow(clippy::too_many_arguments)]
    pub fn run_script_streaming_with_plugins<F: FnMut(&str)>(
        &self,
        target: &str,
        opts: &RunOptions,
        executor: &dyn SyscallExecutor,
        llm_engine: &dyn LlmConstrainedEngine,
        reflex: &dyn ReflexController,
        system_control: Option<&dyn SystemControl>,
        plugin_host: Option<&dyn PluginHost>,
        mut on_stream: F,
    ) -> ScriptRunOutcome {
        let fallback_registry;
        let effective_host: &dyn PluginHost = match plugin_host {
            Some(h) => h,
            None => {
                fallback_registry = PluginRegistry::with_core_plugins();
                &fallback_registry
            }
        };
        let mut visited = BTreeSet::new();
        self.run_script_inner(
            target,
            opts,
            executor,
            llm_engine,
            reflex,
            system_control,
            effective_host,
            &mut on_stream,
            &mut visited,
            0,
        )
    }

    #[allow(clippy::too_many_arguments)]
    fn run_script_inner<F: FnMut(&str)>(
        &self,
        target: &str,
        opts: &RunOptions,
        executor: &dyn SyscallExecutor,
        llm_engine: &dyn LlmConstrainedEngine,
        reflex: &dyn ReflexController,
        system_control: Option<&dyn SystemControl>,
        plugin_host: &dyn PluginHost,
        on_stream: &mut F,
        visited: &mut BTreeSet<String>,
        depth: usize,
    ) -> ScriptRunOutcome {
        if depth > MAX_INCLUDE_DEPTH {
            let err = format!("@include nesting exceeded maximum depth ({MAX_INCLUDE_DEPTH})");
            return ScriptRunOutcome::Failed {
                report: empty_report(target),
                error: err,
            };
        }

        let (script_name, vpath, host) = match self.resolve_script_target(target) {
            Ok(t) => t,
            Err(error) => {
                return ScriptRunOutcome::Failed {
                    report: empty_report(target),
                    error,
                };
            }
        };

        if !visited.insert(vpath.clone()) {
            let error = format!("cyclic @include detected for '{vpath}'");
            return ScriptRunOutcome::Failed {
                report: empty_report(&script_name),
                error,
            };
        }

        let src = match fs::read_to_string(&host) {
            Ok(s) => s,
            Err(e) => {
                visited.remove(&vpath);
                return ScriptRunOutcome::Failed {
                    report: empty_report(&script_name),
                    error: format!("failed reading '{vpath}': {e}"),
                };
            }
        };

        let parsed = match parse_script(&src) {
            Ok(p) => p,
            Err(e) => {
                visited.remove(&vpath);
                return ScriptRunOutcome::Failed {
                    report: empty_report(&script_name),
                    error: format!("{vpath}: {e}"),
                };
            }
        };

        let resolved_params = match bind_params(&parsed, &opts.args) {
            Ok(p) => p,
            Err(error) => {
                visited.remove(&vpath);
                return ScriptRunOutcome::Failed {
                    report: empty_report(&script_name),
                    error,
                };
            }
        };

        let active_lock = if opts.dry_run {
            None
        } else {
            self.load_matching_lockfile(&script_name, &parsed.source_sha256, &resolved_params)
        };
        let used_lockfile = active_lock.is_some();

        let effective_on_error = if opts.force_rollback_policy {
            OnErrorPolicy::Rollback
        } else {
            parsed.on_error
        };

        let effective_auto_confirm = compute_auto_confirm(&parsed, &vpath, opts);
        let steps_total = parsed.count_executable_steps();

        let mut ctx = ExecState {
            script_name: script_name.clone(),
            vpath: vpath.clone(),
            on_error: effective_on_error,
            reply_policy: parsed.reply,
            auto_confirm: effective_auto_confirm,
            dry_run: opts.dry_run,
            verbose: opts.verbose,
            vars: resolved_params.clone(),
            history: Vec::new(),
            last_ok: true,
            steps_executed: 0,
            steps_total,
            transcript: String::new(),
            committed_snapshots: Vec::new(),
            recorded_nl_tools: BTreeMap::new(),
            active_lock: active_lock.as_ref(),
        };

        let banner = format!(
            "[script] running '{}' ({}{})\n",
            script_name,
            vpath,
            if opts.dry_run {
                ", dry-run"
            } else if used_lockfile {
                ", locked Tier-0 fast path"
            } else {
                ""
            }
        );
        emit_both(&mut ctx.transcript, on_stream, &banner);

        let run_res = self.exec_stmt_block(
            &parsed.statements,
            &mut ctx,
            opts,
            executor,
            llm_engine,
            reflex,
            system_control,
            plugin_host,
            on_stream,
            visited,
            depth,
        );

        visited.remove(&vpath);

        match run_res {
            Ok(()) => {
                if opts.auto_cache_lockfile
                    && !opts.dry_run
                    && !used_lockfile
                    && !ctx.recorded_nl_tools.is_empty()
                {
                    let lock = ScriptLockfile {
                        version: 1,
                        script_name: script_name.clone(),
                        source_sha256: parsed.source_sha256.clone(),
                        resolved_params,
                        line_tools: ctx.recorded_nl_tools.clone(),
                    };
                    if let Ok(saved) = self.save_lockfile(&lock) {
                        let msg = format!(
                            "[script] cached {} natural-language step(s) -> {}\n",
                            lock.line_tools.len(),
                            saved.display()
                        );
                        emit_both(&mut ctx.transcript, on_stream, &msg);
                    }
                }

                let done = format!(
                    "[script] '{}' completed ({} step(s) executed)\n",
                    script_name, ctx.steps_executed
                );
                emit_both(&mut ctx.transcript, on_stream, &done);
                self.append_log(&script_name, done.trim_end().to_string());

                ScriptRunOutcome::Completed(ScriptRunReport {
                    script: script_name,
                    path: vpath,
                    steps_executed: ctx.steps_executed,
                    steps_total: ctx.steps_total,
                    used_lockfile,
                    rolled_back: false,
                    transcript: ctx.transcript,
                })
            }
            Err(err) => {
                let mut rolled_back = false;
                if effective_on_error == OnErrorPolicy::Rollback
                    && !ctx.committed_snapshots.is_empty()
                {
                    rolled_back = true;
                    let hdr = format!(
                        "[script-rollback] '{}' failed ({err}) -> unwinding {} prior reversible step(s) in LIFO order\n",
                        script_name,
                        ctx.committed_snapshots.len()
                    );
                    emit_both(&mut ctx.transcript, on_stream, &hdr);
                    for (tool_label, snap) in ctx.committed_snapshots.drain(..).rev() {
                        match executor.restore_snapshot(&snap) {
                            Ok(summary) => {
                                let line = format!(
                                    "  [reverted] {tool_label}: {summary}\n"
                                );
                                emit_both(&mut ctx.transcript, on_stream, &line);
                            }
                            Err(restore_err) => {
                                let line = format!(
                                    "  [rollback-err] {tool_label}: {restore_err}\n"
                                );
                                emit_both(&mut ctx.transcript, on_stream, &line);
                            }
                        }
                    }
                } else {
                    let fail_msg = format!("[err] script '{}' aborted: {err}\n", script_name);
                    emit_both(&mut ctx.transcript, on_stream, &fail_msg);
                }

                self.append_log(
                    &script_name,
                    format!("FAILED: {err} (rolled_back={rolled_back})"),
                );

                ScriptRunOutcome::Failed {
                    report: ScriptRunReport {
                        script: script_name,
                        path: vpath,
                        steps_executed: ctx.steps_executed,
                        steps_total: ctx.steps_total,
                        used_lockfile,
                        rolled_back,
                        transcript: ctx.transcript,
                    },
                    error: err,
                }
            }
        }
    }

    #[allow(clippy::too_many_arguments)]
    fn exec_stmt_block<F: FnMut(&str)>(
        &self,
        stmts: &[ScriptStmt],
        ctx: &mut ExecState<'_>,
        opts: &RunOptions,
        executor: &dyn SyscallExecutor,
        llm_engine: &dyn LlmConstrainedEngine,
        reflex: &dyn ReflexController,
        system_control: Option<&dyn SystemControl>,
        plugin_host: &dyn PluginHost,
        on_stream: &mut F,
        visited: &mut BTreeSet<String>,
        depth: usize,
    ) -> Result<(), String> {
        for stmt in stmts {
            match stmt {
                ScriptStmt::Let { name, value, line } => {
                    let expanded = expand_vars(value, &ctx.vars, *line)?;
                    ctx.vars.insert(name.clone(), expanded);
                }
                ScriptStmt::Sleep { duration_ms, line } => {
                    ctx.steps_executed += 1;
                    let msg = format!(
                        "[step {}/{} L{line}] @sleep {}ms\n",
                        ctx.steps_executed, ctx.steps_total, duration_ms
                    );
                    emit_both(&mut ctx.transcript, on_stream, &msg);
                    if !ctx.dry_run {
                        std::thread::sleep(Duration::from_millis(*duration_ms));
                    }
                }
                ScriptStmt::Include { target, line } => {
                    ctx.steps_executed += 1;
                    let expanded_target = expand_vars(target, &ctx.vars, *line)?;
                    let sub_opts = RunOptions {
                        args: Vec::new(),
                        dry_run: ctx.dry_run,
                        force_rollback_policy: ctx.on_error == OnErrorPolicy::Rollback,
                        caller_auto_approve: ctx.auto_confirm,
                        interactive_session: opts.interactive_session,
                        verbose: ctx.verbose,
                        auto_cache_lockfile: false,
                    };
                    match self.run_script_inner(
                        &expanded_target,
                        &sub_opts,
                        executor,
                        llm_engine,
                        reflex,
                        system_control,
                        plugin_host,
                        on_stream,
                        visited,
                        depth + 1,
                    ) {
                        ScriptRunOutcome::Completed(rep) => {
                            ctx.last_ok = true;
                            ctx.transcript.push_str(&rep.transcript);
                        }
                        ScriptRunOutcome::Failed { report, error } => {
                            ctx.last_ok = false;
                            ctx.transcript.push_str(&report.transcript);
                            if ctx.on_error != OnErrorPolicy::Continue {
                                return Err(format!("line {line} (@include {expanded_target}): {error}"));
                            }
                        }
                    }
                }
                ScriptStmt::When {
                    predicate,
                    then_body,
                    else_body,
                    line,
                } => {
                    let cond = eval_when_predicate(predicate, &ctx.vars, ctx.last_ok, executor, *line)?;
                    let branch = if cond { then_body } else { else_body };
                    self.exec_stmt_block(
                        branch,
                        ctx,
                        opts,
                        executor,
                        llm_engine,
                        reflex,
                        system_control,
                        plugin_host,
                        on_stream,
                        visited,
                        depth,
                    )?;
                }
                ScriptStmt::Tier0 { raw, line } => {
                    ctx.steps_executed += 1;
                    let expanded = expand_multiline_vars(raw, &ctx.vars, *line)?;
                    let first_line_preview = expanded.lines().next().unwrap_or("");
                    let step_hdr = format!(
                        "[step {}/{} L{line}] {first_line_preview}\n",
                        ctx.steps_executed, ctx.steps_total
                    );
                    emit_both(&mut ctx.transcript, on_stream, &step_hdr);

                    let action = match parse_script_tier0_line(&expanded) {
                        Ok(a) => a,
                        Err(e) => {
                            ctx.last_ok = false;
                            if ctx.on_error == OnErrorPolicy::Continue {
                                let warn = format!("[err] line {line}: {e}\n");
                                emit_both(&mut ctx.transcript, on_stream, &warn);
                                continue;
                            }
                            return Err(format!("line {line}: {e}"));
                        }
                    };

                    if let Err(step_err) = exec_tier0_action(
                        action,
                        *line,
                        ctx,
                        executor,
                        llm_engine,
                        reflex,
                        system_control,
                        plugin_host,
                        on_stream,
                    ) {
                        ctx.last_ok = false;
                        if ctx.on_error == OnErrorPolicy::Continue {
                            let warn = format!("[err] line {line}: {step_err}\n");
                            emit_both(&mut ctx.transcript, on_stream, &warn);
                            continue;
                        }
                        return Err(format!("line {line}: {step_err}"));
                    }
                    ctx.last_ok = true;
                }
                ScriptStmt::NaturalLanguage {
                    prompt,
                    force_live_ask,
                    line,
                } => {
                    ctx.steps_executed += 1;
                    let expanded_prompt = expand_multiline_vars(prompt, &ctx.vars, *line)?;
                    let preview: String = expanded_prompt
                        .lines()
                        .next()
                        .unwrap_or("")
                        .chars()
                        .take(72)
                        .collect();
                    let step_hdr = format!(
                        "[step {}/{} L{line}] {}{preview}\n",
                        ctx.steps_executed,
                        ctx.steps_total,
                        if *force_live_ask { "@ask " } else { "" }
                    );
                    emit_both(&mut ctx.transcript, on_stream, &step_hdr);

                    if let Err(step_err) = exec_natural_language_step(
                        &expanded_prompt,
                        *force_live_ask,
                        *line,
                        ctx,
                        executor,
                        llm_engine,
                        reflex,
                        plugin_host,
                        on_stream,
                    ) {
                        ctx.last_ok = false;
                        if ctx.on_error == OnErrorPolicy::Continue {
                            let warn = format!("[err] line {line}: {step_err}\n");
                            emit_both(&mut ctx.transcript, on_stream, &warn);
                            continue;
                        }
                        return Err(format!("line {line}: {step_err}"));
                    }
                    ctx.last_ok = true;
                }
            }
        }
        Ok(())
    }
}

struct ExecState<'a> {
    #[allow(dead_code)]
    script_name: String,
    #[allow(dead_code)]
    vpath: String,
    on_error: OnErrorPolicy,
    reply_policy: ReplyPolicy,
    auto_confirm: bool,
    dry_run: bool,
    verbose: bool,
    vars: BTreeMap<String, String>,
    history: Vec<ConversationTurn>,
    last_ok: bool,
    steps_executed: usize,
    steps_total: usize,
    transcript: String,
    committed_snapshots: Vec<(String, StateSnapshot)>,
    recorded_nl_tools: BTreeMap<usize, Vec<SysAdminTool>>,
    active_lock: Option<&'a ScriptLockfile>,
}

#[allow(clippy::too_many_arguments)]
fn exec_tier0_action<F: FnMut(&str)>(
    action: ScriptTier0Action,
    line: usize,
    ctx: &mut ExecState<'_>,
    executor: &dyn SyscallExecutor,
    llm_engine: &dyn LlmConstrainedEngine,
    reflex: &dyn ReflexController,
    system_control: Option<&dyn SystemControl>,
    plugin_host: &dyn PluginHost,
    on_stream: &mut F,
) -> Result<(), String> {
    match action {
        ScriptTier0Action::Ping => {
            let msg = format!("PONG pid={}\n", std::process::id());
            emit_both(&mut ctx.transcript, on_stream, &msg);
            Ok(())
        }
        ScriptTier0Action::Auto(val) => {
            ctx.auto_confirm = match val {
                Some(b) => b,
                None => !ctx.auto_confirm,
            };
            let msg = format!(
                "[auto] script destructive confirmation: {}\n",
                if ctx.auto_confirm { "ON" } else { "OFF" }
            );
            emit_both(&mut ctx.transcript, on_stream, &msg);
            Ok(())
        }
        ScriptTier0Action::Events { limit } => {
            for ev in reflex.recent_events(limit) {
                let l = format!("{ev}\n");
                emit_both(&mut ctx.transcript, on_stream, &l);
            }
            Ok(())
        }
        ScriptTier0Action::Model(action) => match action {
            ScriptModelAction::Status => {
                let info = llm_engine.model_info();
                let msg = format!(
                    "[model] loaded={} arch={} path={}\n",
                    info.loaded, info.arch, info.model_path
                );
                emit_both(&mut ctx.transcript, on_stream, &msg);
                Ok(())
            }
            ScriptModelAction::Unload => {
                if ctx.dry_run {
                    emit_both(&mut ctx.transcript, on_stream, "[dry-run] !model unload\n");
                    return Ok(());
                }
                let msg = llm_engine.unload_model()?;
                emit_both(&mut ctx.transcript, on_stream, &format!("[model] {msg}\n"));
                Ok(())
            }
            ScriptModelAction::Load => {
                if ctx.dry_run {
                    emit_both(&mut ctx.transcript, on_stream, "[dry-run] !model load\n");
                    return Ok(());
                }
                let m = llm_engine.reload_model()?;
                let msg = format!(
                    "[model] state=loaded arch={} path={} load_ms={}\n",
                    m.info.arch, m.info.model_path, m.load_ms
                );
                emit_both(&mut ctx.transcript, on_stream, &msg);
                Ok(())
            }
        },
        ScriptTier0Action::Bench { opts, json } => {
            if ctx.dry_run {
                emit_both(&mut ctx.transcript, on_stream, "[dry-run] !bench\n");
                return Ok(());
            }
            let Some(sc) = system_control else {
                return Err("SystemControl unavailable in this context".to_string());
            };
            let report = sc.run_benchmark(opts)?;
            if json {
                let s = serde_json::to_string(&report)
                    .map_err(|e| format!("bench serialize: {e}"))?;
                emit_both(
                    &mut ctx.transcript,
                    on_stream,
                    &format!("[bench-json] {s}\n"),
                );
            } else {
                emit_both(&mut ctx.transcript, on_stream, &format!("{report}"));
            }
            Ok(())
        }
        ScriptTier0Action::ProveNoShell => {
            if ctx.dry_run {
                emit_both(&mut ctx.transcript, on_stream, "[dry-run] !prove-noshell\n");
                return Ok(());
            }
            let Some(sc) = system_control else {
                return Err("SystemControl unavailable in this context".to_string());
            };
            let proof = sc.prove_no_shell();
            let msg = format!("[noshell] {}\n", proof.summary);
            emit_both(&mut ctx.transcript, on_stream, &msg);
            Ok(())
        }
        ScriptTier0Action::Chaos(kind) => {
            if ctx.dry_run {
                let msg = format!("[dry-run] !chaos {kind:?}\n");
                emit_both(&mut ctx.transcript, on_stream, &msg);
                return Ok(());
            }
            let Some(sc) = system_control else {
                return Err("SystemControl unavailable in this context".to_string());
            };
            let out = sc.trigger_chaos(kind)?;
            let msg = format!("[chaos] {out}\n");
            emit_both(&mut ctx.transcript, on_stream, &msg);
            Ok(())
        }
        ScriptTier0Action::Shutdown(mode) => {
            if !ctx.auto_confirm {
                return Err(format!(
                    "destructive shutdown ({mode:?}) requires @confirm auto or --yes"
                ));
            }
            if ctx.dry_run {
                let msg = format!("[dry-run] shutdown {mode:?}\n");
                emit_both(&mut ctx.transcript, on_stream, &msg);
                return Ok(());
            }
            let Some(sc) = system_control else {
                return Err("SystemControl unavailable in this context".to_string());
            };
            sc.request_shutdown(mode)
        }
        ScriptTier0Action::Tool(tool) => {
            execute_single_guarded_tool(&tool, line, ctx, executor, reflex, plugin_host, on_stream)
                .map(|_| ())
        }
        ScriptTier0Action::PluginCall(call) => {
            let tool = if plugin_host.get_plugin(&call.name).is_some() {
                plugin_host.resolve_call(&call)?
            } else {
                SysAdminTool::from_plugin_call(&call, None)?
            };
            execute_single_guarded_tool(&tool, line, ctx, executor, reflex, plugin_host, on_stream)
                .map(|_| ())
        }
    }
}

#[allow(clippy::too_many_arguments)]
fn exec_natural_language_step<F: FnMut(&str)>(
    prompt: &str,
    force_live_ask: bool,
    line: usize,
    ctx: &mut ExecState<'_>,
    executor: &dyn SyscallExecutor,
    llm_engine: &dyn LlmConstrainedEngine,
    reflex: &dyn ReflexController,
    plugin_host: &dyn PluginHost,
    on_stream: &mut F,
) -> Result<(), String> {
    ctx.history.push(ConversationTurn {
        role: TurnRole::User,
        content: prompt.to_string(),
    });

    // Fast path: if a SHA-256-verified lockfile has pre-resolved tools for this non-@ask line,
    // replay them deterministically without waking `gemma-worker`!
    if !force_live_ask {
        if let Some(locked_tools) = ctx.active_lock.and_then(|l| l.line_tools.get(&line)) {
            let mut summaries = Vec::new();
            for tool in locked_tools {
                let call_str = tool.format_pythonic();
                let hdr = format!("[locked] {call_str}\n");
                emit_both(&mut ctx.transcript, on_stream, &hdr);
                let summary = execute_single_guarded_tool(
                    tool,
                    line,
                    ctx,
                    executor,
                    reflex,
                    plugin_host,
                    on_stream,
                )?;
                ctx.history.push(ConversationTurn {
                    role: TurnRole::ToolCall,
                    content: call_str,
                });
                ctx.history.push(ConversationTurn {
                    role: TurnRole::ToolResult,
                    content: summary.clone(),
                });
                summaries.push(summary);
            }
            ctx.history.push(ConversationTurn {
                role: TurnRole::Assistant,
                content: format!("Done — {}.", summaries.join("; ")),
            });
            return Ok(());
        }
    }

    let events = reflex.recent_events(5);
    let mut step_tools = Vec::new();

    for step_idx in 0..MAX_SCRIPT_REACT_STEPS {
        let candidates = plugin_host.retrieve_top_k(
            prompt,
            &ctx.history,
            &events,
            DEFAULT_TOP_K_PLUGINS,
        );
        let step_out = llm_engine.infer_agent_step_with_plugins(
            &ctx.history,
            &events,
            step_idx,
            &candidates,
        )?;
        match step_out.decision {
            AgentDecision::Reply => break,
            AgentDecision::Tool { tool } => {
                let call_str = tool.format_pythonic();
                let hdr = format!(
                    "[gemma] {call_str} ({} tok, {} ms)\n",
                    step_out.generated_tokens, step_out.elapsed_ms
                );
                emit_both(&mut ctx.transcript, on_stream, &hdr);

                let summary = execute_single_guarded_tool(
                    &tool,
                    line,
                    ctx,
                    executor,
                    reflex,
                    plugin_host,
                    on_stream,
                )?;
                step_tools.push(tool);

                ctx.history.push(ConversationTurn {
                    role: TurnRole::ToolCall,
                    content: call_str,
                });
                ctx.history.push(ConversationTurn {
                    role: TurnRole::ToolResult,
                    content: summary,
                });

                if ctx.dry_run {
                    break;
                }
            }
        }
    }

    if !force_live_ask && !step_tools.is_empty() {
        ctx.recorded_nl_tools.insert(line, step_tools.clone());
    }

    let should_stream_reply = match ctx.reply_policy {
        ReplyPolicy::Off => false,
        ReplyPolicy::All => !ctx.dry_run,
        ReplyPolicy::Auto => !ctx.dry_run && (force_live_ask || step_tools.is_empty() || ctx.verbose),
    };

    if should_stream_reply {
        emit_both(&mut ctx.transcript, on_stream, "[reply] ");
        let mut reply_buf = String::new();
        match llm_engine.stream_english_reply(&ctx.history, &events, &mut |chunk| {
            if !chunk.is_empty() {
                ctx.transcript.push_str(chunk);
                on_stream(chunk);
                reply_buf.push_str(chunk);
            }
        }) {
            Ok(ret) => {
                if reply_buf.is_empty() && !ret.is_empty() {
                    emit_both(&mut ctx.transcript, on_stream, &ret);
                    reply_buf = ret;
                }
                if !reply_buf.ends_with('\n') {
                    emit_both(&mut ctx.transcript, on_stream, "\n");
                }
                ctx.history.push(ConversationTurn {
                    role: TurnRole::Assistant,
                    content: reply_buf.trim_end().to_string(),
                });
            }
            Err(_) => {
                emit_both(&mut ctx.transcript, on_stream, "\n");
            }
        }
    } else {
        ctx.history.push(ConversationTurn {
            role: TurnRole::Assistant,
            content: "Completed.".to_string(),
        });
    }

    Ok(())
}

fn execute_single_guarded_tool<F: FnMut(&str)>(
    raw_tool: &SysAdminTool,
    line: usize,
    ctx: &mut ExecState<'_>,
    executor: &dyn SyscallExecutor,
    reflex: &dyn ReflexController,
    plugin_host: &dyn PluginHost,
    on_stream: &mut F,
) -> Result<String, String> {
    let revalidated_plugin = match raw_tool {
        SysAdminTool::InvokePlugin { plugin, args, .. } => {
            Some(plugin_host.resolve_call(&abi_contract::PluginCall {
                name: plugin.clone(),
                args: args.clone(),
            })?)
        }
        SysAdminTool::ForEach(spec) => {
            if let abi_contract::ForEachAction::Call { ref plugin, ref args } = spec.action {
                if abi_contract::builtin_core_bind(plugin).is_none() {
                    let ext_spec = plugin_host
                        .get_plugin(plugin)
                        .ok_or_else(|| format!("unknown external plugin '{plugin}' in for_each"))?;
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
                    Some(SysAdminTool::ForEach(updated))
                } else {
                    None
                }
            } else {
                None
            }
        }
        _ => None,
    };
    let tool = revalidated_plugin.as_ref().unwrap_or(raw_tool);
    tool.validate().map_err(|e| e.to_string())?;

    if ctx.dry_run {
        let call_str = tool.format_pythonic();
        let msg = format!(
            "  [dry-run] {:?}: {call_str}\n",
            tool.safety_class()
        );
        emit_both(&mut ctx.transcript, on_stream, &msg);
        return Ok(format!("dry-run {}", tool.display_name()));
    }

    let pre_tx_snapshot = if ctx.on_error == OnErrorPolicy::Rollback
        && tool.safety_class() == abi_contract::ToolSafetyClass::Reversible
    {
        executor.snapshot_before(tool)?
    } else {
        None
    };

    match reflex.execute_guarded(tool, executor, ctx.auto_confirm) {
        GuardedExecutionOutcome::Executed(res) => {
            let rendered = res.to_string();
            emit_both(&mut ctx.transcript, on_stream, &rendered);
            if res.ok {
                if matches!(
                    tool,
                    SysAdminTool::InstallPackage { .. } | SysAdminTool::RemovePackage { .. }
                ) {
                    let _ = plugin_host.reload_external_plugins();
                }
                if let Some(snap) = pre_tx_snapshot {
                    let label = match &snap {
                        StateSnapshot::ExternalPlugin { plugin, package, .. } => {
                            format!("{plugin} (apk/{package}, L{line})")
                        }
                        _ => format!("{} (L{line})", tool.display_name()),
                    };
                    ctx.committed_snapshots.push((label, snap));
                }
                Ok(res.concise_summary())
            } else {
                Err(res
                    .error
                    .unwrap_or_else(|| format!("{} failed", tool.display_name())))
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
            emit_both(&mut ctx.transcript, on_stream, &rendered);
            Err(format!(
                "{} failed health probe ({probe_error}); step auto-reverted ({restored_summary})",
                tool.display_name()
            ))
        }
        GuardedExecutionOutcome::ConfirmationRequired { prompt, .. } => Err(format!(
            "destructive tool '{}' blocked ({prompt}) — pass --yes, toggle !auto on, or declare '@confirm auto'",
            tool.display_name()
        )),
        GuardedExecutionOutcome::Rejected(reason) => Err(format!("rejected: {reason}")),
    }
}

fn compile_stmts_recursive(
    stmts: &[ScriptStmt],
    vars: &mut BTreeMap<String, String>,
    events: &[abi_contract::KernelEvent],
    llm_engine: &dyn LlmConstrainedEngine,
    plugin_host: &dyn PluginHost,
    out: &mut BTreeMap<usize, Vec<SysAdminTool>>,
) -> Result<(), String> {
    for stmt in stmts {
        match stmt {
            ScriptStmt::Let { name, value, line } => {
                let v = expand_vars(value, vars, *line)?;
                vars.insert(name.clone(), v);
            }
            ScriptStmt::NaturalLanguage {
                prompt,
                force_live_ask,
                line,
            } => {
                if *force_live_ask {
                    continue;
                }
                let expanded = expand_multiline_vars(prompt, vars, *line)?;
                let candidates = plugin_host.retrieve_top_k(
                    &expanded,
                    &[],
                    events,
                    DEFAULT_TOP_K_PLUGINS,
                );
                let turns = [ConversationTurn {
                    role: TurnRole::User,
                    content: expanded.clone(),
                }];
                let step_out =
                    llm_engine.infer_agent_step_with_plugins(&turns, events, 0, &candidates)?;
                match step_out.decision {
                    AgentDecision::Tool { tool } => {
                        tool.validate().map_err(|e| e.to_string())?;
                        out.insert(*line, vec![tool]);
                    }
                    AgentDecision::Reply => {
                        return Err(format!(
                            "line {line}: natural-language line '{expanded}' resolved to reply() instead of a tool"
                        ));
                    }
                }
            }
            ScriptStmt::When {
                then_body,
                else_body,
                ..
            } => {
                let mut then_vars = vars.clone();
                let mut else_vars = vars.clone();
                compile_stmts_recursive(
                    then_body,
                    &mut then_vars,
                    events,
                    llm_engine,
                    plugin_host,
                    out,
                )?;
                compile_stmts_recursive(
                    else_body,
                    &mut else_vars,
                    events,
                    llm_engine,
                    plugin_host,
                    out,
                )?;
            }
            _ => {}
        }
    }
    Ok(())
}

fn eval_when_predicate(
    pred: &WhenPredicate,
    vars: &BTreeMap<String, String>,
    last_ok: bool,
    executor: &dyn SyscallExecutor,
    line: usize,
) -> Result<bool, String> {
    match pred {
        WhenPredicate::Not(inner) => {
            Ok(!eval_when_predicate(inner, vars, last_ok, executor, line)?)
        }
        WhenPredicate::LastOk => Ok(last_ok),
        WhenPredicate::SvcRunning(svc_tpl) => {
            let svc = expand_vars(svc_tpl, vars, line)?;
            let res = executor.execute(&SysAdminTool::ListServices);
            let Some(ToolOutput::Services(list)) = res.output else {
                return Ok(false);
            };
            Ok(list
                .iter()
                .any(|s| s.name == svc && s.state.eq_ignore_ascii_case("running")))
        }
        WhenPredicate::PkgInstalled(pkg_tpl) => {
            let pkg = expand_vars(pkg_tpl, vars, line)?;
            let res = executor.execute(&SysAdminTool::ListInstalledPackages);
            let Some(ToolOutput::Packages(list)) = res.output else {
                return Ok(false);
            };
            Ok(list.iter().any(|p| p.name == pkg && p.installed))
        }
        WhenPredicate::FileExists(path_tpl) => {
            let file_path = expand_vars(path_tpl, vars, line)?;
            let res = executor.execute(&SysAdminTool::ReadConfigFile { file_path });
            Ok(res.ok)
        }
        WhenPredicate::NetUp(iface_tpl) => {
            let iface = expand_vars(iface_tpl, vars, line)?;
            let res = executor.execute(&SysAdminTool::ListNetInterfaces);
            let Some(ToolOutput::Network(links)) = res.output else {
                return Ok(false);
            };
            Ok(links.iter().any(|l| l.name == iface && l.is_up))
        }
        WhenPredicate::WifiConnected => {
            let res = executor.execute(&SysAdminTool::GetWifiStatus);
            let Some(ToolOutput::WifiStatus(ws)) = res.output else {
                return Ok(false);
            };
            Ok(ws.connected)
        }
        WhenPredicate::GpioHigh { chip, pin } => {
            let res = executor.execute(&SysAdminTool::GpioRead {
                chip: *chip,
                pin: *pin,
            });
            let Some(ToolOutput::GpioValue(gv)) = res.output else {
                return Ok(false);
            };
            Ok(gv.high)
        }
        WhenPredicate::ThermalAbove(min_mc) => {
            let res = executor.execute(&SysAdminTool::GetHardwareTelemetry);
            let Some(ToolOutput::Hardware(hw)) = res.output else {
                return Ok(false);
            };
            Ok(hw.thermal_millicelsius.iter().any(|(_, mc)| *mc >= *min_mc))
        }
        WhenPredicate::BlePowered => {
            let res = executor.execute(&SysAdminTool::BleStatus);
            let Some(ToolOutput::BleAdapter(st)) = res.output else {
                return Ok(false);
            };
            Ok(st.present && st.powered)
        }
        WhenPredicate::BleAdvertising => {
            let res = executor.execute(&SysAdminTool::BleStatus);
            let Some(ToolOutput::BleAdapter(st)) = res.output else {
                return Ok(false);
            };
            Ok(!st.active_adv_instances.is_empty())
        }
        WhenPredicate::BleBonded(mac_tpl) => {
            let mac = expand_vars(mac_tpl, vars, line)?;
            let res = executor.execute(&SysAdminTool::BleStatus);
            let Some(ToolOutput::BleAdapter(st)) = res.output else {
                return Ok(false);
            };
            Ok(st.bonds.iter().any(|b| b.bdaddr.eq_ignore_ascii_case(&mac)))
        }
        WhenPredicate::BlePresent { target, min_rssi } => {
            let expanded = expand_vars(target, vars, line)?;
            let res = executor.execute(&SysAdminTool::BleScan {
                duration_ms: Some(500),
                filter: Some(expanded),
                decode_iot: Some(false),
            });
            let Some(ToolOutput::BleDevices(devs)) = res.output else {
                return Ok(false);
            };
            let threshold = min_rssi.unwrap_or(-127);
            Ok(devs.iter().any(|d| d.rssi_dbm >= threshold))
        }
    }
}

pub fn bind_params(
    parsed: &ParsedScript,
    cli_args: &[String],
) -> Result<BTreeMap<String, String>, String> {
    let mut provided = BTreeMap::new();
    for raw in cli_args {
        let Some((k, v)) = raw.split_once('=') else {
            return Err(format!("script argument '{raw}' must use key=value syntax"));
        };
        let key = k.trim();
        if !is_valid_var_name(key) {
            return Err(format!("invalid parameter name '{key}'"));
        }
        if v.contains('\0') || v.contains('\r') || v.contains('\n') || v.contains("..") {
            return Err(format!("unsafe characters in parameter '{key}'"));
        }
        provided.insert(key.to_string(), v.to_string());
    }

    let mut bound = BTreeMap::new();
    for spec in &parsed.params {
        if let Some(val) = provided.remove(&spec.name) {
            bound.insert(spec.name.clone(), val);
        } else if let Some(def) = &spec.default {
            bound.insert(spec.name.clone(), def.clone());
        } else {
            let desc = spec
                .description
                .as_deref()
                .map(|d| format!(" ({d})"))
                .unwrap_or_default();
            return Err(format!(
                "missing required script parameter '{}=<value>'{desc}",
                spec.name
            ));
        }
    }

    for (extra_k, extra_v) in provided {
        bound.insert(extra_k, extra_v);
    }
    Ok(bound)
}

fn compute_auto_confirm(parsed: &ParsedScript, vpath: &str, opts: &RunOptions) -> bool {
    if opts.caller_auto_approve {
        return true;
    }
    match parsed.confirm {
        Some(ConfirmPolicy::Deny) => false,
        Some(ConfirmPolicy::Auto) => {
            // System scripts in /etc/svc0/scripts, /boot/firstboot.svc0, or interactive sessions
            // may declare `@confirm auto` to run unattended maintenance safely.
            opts.interactive_session
                || vpath.starts_with("/etc/svc0/scripts/")
                || vpath.starts_with("/boot/")
                || vpath.starts_with("/data/scripts/")
        }
        Some(ConfirmPolicy::Interactive) | None => false,
    }
}

fn verify_safe_script_file(root: &Path, host_path: &Path, vpath: &str) -> Result<(), String> {
    let meta = fs::symlink_metadata(host_path)
        .map_err(|e| format!("failed to inspect script '{vpath}': {e}"))?;
    if meta.file_type().is_symlink() {
        return Err(format!("refusing symlinked script '{vpath}'"));
    }
    if !meta.is_file() {
        return Err(format!("script '{vpath}' is not a regular file"));
    }
    if meta.len() > MAX_SCRIPT_BYTES as u64 {
        return Err(format!("script '{vpath}' exceeds 16 KiB safety cap"));
    }
    if root != Path::new("/") {
        let canon_root = fs::canonicalize(root)
            .map_err(|e| format!("failed to canonicalize root: {e}"))?;
        let canon_file = fs::canonicalize(host_path)
            .map_err(|e| format!("failed to canonicalize '{vpath}': {e}"))?;
        if !canon_file.starts_with(&canon_root) {
            return Err(format!("script '{vpath}' escapes root directory"));
        }
    }
    Ok(())
}

fn write_atomic_0644(target: &Path, data: &[u8]) -> Result<(), String> {
    let parent = target
        .parent()
        .ok_or_else(|| format!("missing parent directory for '{}'", target.display()))?;
    fs::create_dir_all(parent)
        .map_err(|e| format!("failed creating '{}': {e}", parent.display()))?;
    let tmp = parent.join(format!(
        ".svc0-script-tmp-{}-{}",
        std::process::id(),
        target
            .file_name()
            .and_then(|s| s.to_str())
            .unwrap_or("script")
    ));
    let res = (|| -> Result<(), String> {
        let mut f = OpenOptions::new()
            .write(true)
            .create(true)
            .truncate(true)
            .mode(0o644)
            .open(&tmp)
            .map_err(|e| format!("failed opening temp file '{}': {e}", tmp.display()))?;
        f.write_all(data)
            .map_err(|e| format!("failed writing temp file '{}': {e}", tmp.display()))?;
        f.sync_all()
            .map_err(|e| format!("failed syncing temp file '{}': {e}", tmp.display()))?;
        drop(f);
        fs::set_permissions(&tmp, fs::Permissions::from_mode(0o644))
            .map_err(|e| format!("failed chmod 0644 on '{}': {e}", tmp.display()))?;
        fs::rename(&tmp, target)
            .map_err(|e| format!("atomic rename to '{}' failed: {e}", target.display()))
    })();
    if res.is_err() {
        let _ = fs::remove_file(&tmp);
    }
    res
}

fn load_disabled_set(root: &Path) -> BTreeSet<String> {
    let p = if root == Path::new("/") {
        PathBuf::from("/etc/svc0/scripts/triggers.json")
    } else {
        root.join("etc/svc0/scripts/triggers.json")
    };
    let Ok(raw) = fs::read_to_string(p) else {
        return BTreeSet::new();
    };
    serde_json::from_str::<Vec<String>>(&raw)
        .map(|v| v.into_iter().collect())
        .unwrap_or_default()
}

fn persist_disabled_set(root: &Path, disabled: &BTreeSet<String>) -> Result<(), String> {
    let p = if root == Path::new("/") {
        PathBuf::from("/etc/svc0/scripts/triggers.json")
    } else {
        root.join("etc/svc0/scripts/triggers.json")
    };
    let list: Vec<&String> = disabled.iter().collect();
    let json = serde_json::to_vec_pretty(&list)
        .map_err(|e| format!("failed serializing trigger state: {e}"))?;
    write_atomic_0644(&p, &json)
}

fn empty_report(name: &str) -> ScriptRunReport {
    ScriptRunReport {
        script: name.to_string(),
        path: String::new(),
        steps_executed: 0,
        steps_total: 0,
        used_lockfile: false,
        rolled_back: false,
        transcript: String::new(),
    }
}

fn emit_both<F: FnMut(&str)>(transcript: &mut String, on_stream: &mut F, chunk: &str) {
    let _ = transcript.write_str(chunk);
    on_stream(chunk);
}

/// Convenience helper for `CompositeSyscallExecutor` handling `ListScripts` and `RunScript`.
pub fn execute_script_tool(
    engine: &Arc<ScriptEngine>,
    tool: &SysAdminTool,
    executor: &dyn SyscallExecutor,
    llm_engine: &dyn LlmConstrainedEngine,
    reflex: &dyn ReflexController,
    system_control: Option<&dyn SystemControl>,
) -> Option<Result<ToolOutput, String>> {
    match tool {
        SysAdminTool::ListScripts => Some(engine.list_scripts().map(ToolOutput::Scripts)),
        SysAdminTool::RunScript { script, args } => {
            let opts = RunOptions {
                args: args.clone(),
                dry_run: false,
                force_rollback_policy: false,
                caller_auto_approve: false,
                interactive_session: false,
                verbose: false,
                auto_cache_lockfile: false,
            };
            Some(
                match engine.run_script_streaming(
                    script,
                    &opts,
                    executor,
                    llm_engine,
                    reflex,
                    system_control,
                    |_| {},
                ) {
                    ScriptRunOutcome::Completed(rep) => Ok(ToolOutput::ScriptRun(rep)),
                    ScriptRunOutcome::Failed { report, error } => Err(format!(
                        "{error}\n{}",
                        report.transcript.trim_end()
                    )),
                },
            )
        }
        _ => None,
    }
}

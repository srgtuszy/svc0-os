//! Zero-shell, REPL-native natural-language + Tier-0 IoT scripting engine (`crates/script-engine`).
//!
//! Enforces `#![forbid(unsafe_code)]`, deterministic `${var}` interpolation without subshells,
//! `<<EOF` multi-line blocks, SHA-256 `.svc0.lock.json` Tier-0 compilation, `LIFO` `StateSnapshot`
//! transactional rollback, and reactive Raspberry Pi 5 IoT `@trigger` scheduling.

#![forbid(unsafe_code)]

pub mod ast;
pub mod interp;
pub mod parser;
pub mod scheduler;
pub mod tier0_exec;

pub use ast::{
    ConfirmPolicy, GpioEdge, OnErrorPolicy, ParamSpec, ParsedScript, ReplyPolicy, ScriptLockfile,
    ScriptStmt, TriggerSpec, WhenPredicate, MAX_SCRIPT_BYTES,
};
pub use interp::{
    bind_params, execute_script_tool, RunOptions, ScriptEngine, ScriptEngineConfig,
    ScriptRunOutcome,
};
pub use parser::{expand_multiline_vars, expand_vars, parse_duration_ms, parse_script, sha256_hex};
pub use scheduler::{
    kernel_event_matches, run_firstboot_if_needed, spawn_script_scheduler, ScriptSchedulerHandle,
};
pub use tier0_exec::{
    parse_gpio_cli, parse_i2c_cli, parse_plugin_alias_args, parse_plugin_call_tokens,
    parse_plugin_kv_args, parse_script_tier0_line, ScriptTier0Action,
};

#[cfg(test)]
mod tests {
    use super::*;
    use abi_contract::{
        GuardedExecutionOutcome, KernelEvent, LlmInferenceOutcome, MemoryStats, ModelRuntimeInfo,
        ProcessSummary, PsiResource, ReflexController, StateSnapshot, SysAdminTool,
        SyscallExecutor, ToolOutput, ToolResult, ToolSafetyClass,
    };
    use std::collections::BTreeMap;
    use std::path::PathBuf;
    use std::sync::atomic::{AtomicU64, Ordering};
    use std::sync::{Arc, Mutex};

    static TEST_SEQ: AtomicU64 = AtomicU64::new(1);

    fn temp_root() -> PathBuf {
        let seq = TEST_SEQ.fetch_add(1, Ordering::Relaxed);
        let p = std::env::temp_dir().join(format!(
            "svc0-script-engine-{}-{seq}",
            std::process::id()
        ));
        let _ = std::fs::remove_dir_all(&p);
        std::fs::create_dir_all(&p).unwrap();
        p
    }

    struct TestEnv {
        files: Mutex<BTreeMap<String, String>>,
        gpio: Mutex<BTreeMap<u8, bool>>,
        fail_on_path: Option<String>,
        llm_calls: AtomicU64,
    }

    impl TestEnv {
        fn new(fail_on_path: Option<&str>) -> Self {
            Self {
                files: Mutex::new(BTreeMap::new()),
                gpio: Mutex::new(BTreeMap::new()),
                fail_on_path: fail_on_path.map(str::to_string),
                llm_calls: AtomicU64::new(0),
            }
        }
    }

    impl SyscallExecutor for TestEnv {
        fn execute(&self, tool: &SysAdminTool) -> ToolResult {
            match tool {
                SysAdminTool::GetMemoryStats => ToolResult::success(
                    tool,
                    5,
                    ToolOutput::Memory(MemoryStats {
                        total_kib: 2_097_152,
                        available_kib: 1_500_000,
                        free_kib: 1_200_000,
                        cached_kib: 200_000,
                        anon_pages_kib: 80_000,
                        slab_kib: 16_000,
                    }),
                ),
                SysAdminTool::WriteManagedFile { file_path, content } => {
                    if self.fail_on_path.as_deref() == Some(file_path.as_str()) {
                        return ToolResult::failure(tool, 10, "simulated disk write fault");
                    }
                    self.files
                        .lock()
                        .unwrap()
                        .insert(file_path.clone(), content.clone());
                    ToolResult::success(
                        tool,
                        10,
                        ToolOutput::Mutated {
                            summary: format!("wrote {file_path}"),
                        },
                    )
                }
                SysAdminTool::ReadConfigFile { file_path } => {
                    match self.files.lock().unwrap().get(file_path).cloned() {
                        Some(c) => ToolResult::success(
                            tool,
                            4,
                            ToolOutput::FileContent(abi_contract::ManagedFileContent {
                                path: file_path.clone(),
                                bytes: c.len(),
                                content: c,
                            }),
                        ),
                        None => ToolResult::failure(tool, 4, "not found"),
                    }
                }
                SysAdminTool::GpioWrite { pin, high, .. } => {
                    self.gpio.lock().unwrap().insert(*pin, *high);
                    ToolResult::success(
                        tool,
                        8,
                        ToolOutput::Mutated {
                            summary: format!("gpio {pin} = {high}"),
                        },
                    )
                }
                SysAdminTool::GpioRead { pin, .. } => {
                    let high = *self.gpio.lock().unwrap().get(pin).unwrap_or(&false);
                    ToolResult::success(
                        tool,
                        4,
                        ToolOutput::GpioValue(abi_contract::GpioLineValue {
                            chip: 4,
                            pin: *pin,
                            high,
                            backend: "test".into(),
                        }),
                    )
                }
                SysAdminTool::KillProcess { pid, .. } => ToolResult::success(
                    tool,
                    6,
                    ToolOutput::Mutated {
                        summary: format!("killed {pid}"),
                    },
                ),
                other => ToolResult::failure(other, 1, "unhandled in test"),
            }
        }

        fn snapshot_before(&self, tool: &SysAdminTool) -> Result<Option<StateSnapshot>, String> {
            match tool {
                SysAdminTool::WriteManagedFile { file_path, .. } => {
                    let prev = self.files.lock().unwrap().get(file_path).cloned();
                    Ok(Some(StateSnapshot::ManagedFile {
                        path: file_path.clone(),
                        existed: prev.is_some(),
                        previous_bytes: prev.unwrap_or_default().into_bytes(),
                        previous_mode: 0o644,
                    }))
                }
                SysAdminTool::GpioWrite { pin, .. } => {
                    let prev = self.gpio.lock().unwrap().get(pin).copied();
                    Ok(Some(StateSnapshot::GpioLine {
                        chip: 4,
                        pin: *pin,
                        previous_high: prev,
                    }))
                }
                _ => Ok(None),
            }
        }

        fn restore_snapshot(&self, snapshot: &StateSnapshot) -> Result<String, String> {
            match snapshot {
                StateSnapshot::ManagedFile {
                    path,
                    existed,
                    previous_bytes,
                    ..
                } => {
                    let mut map = self.files.lock().unwrap();
                    if *existed {
                        map.insert(
                            path.clone(),
                            String::from_utf8_lossy(previous_bytes).into_owned(),
                        );
                        Ok(format!("restored {path}"))
                    } else {
                        map.remove(path);
                        Ok(format!("removed {path}"))
                    }
                }
                StateSnapshot::GpioLine {
                    pin, previous_high, ..
                } => {
                    let mut g = self.gpio.lock().unwrap();
                    if let Some(h) = previous_high {
                        g.insert(*pin, *h);
                    } else {
                        g.remove(pin);
                    }
                    Ok(format!("reverted gpio {pin}"))
                }
                _ => Ok("noop".into()),
            }
        }

        fn health_probe(&self, _snapshot: &StateSnapshot) -> Result<(), String> {
            Ok(())
        }

        fn describe_pid(&self, pid: u32) -> Option<ProcessSummary> {
            Some(ProcessSummary {
                pid,
                ppid: 1,
                state: 'S',
                rss_kib: 1024,
                threads: 1,
                name: "worker".into(),
            })
        }
    }

    impl abi_contract::LlmConstrainedEngine for TestEnv {
        fn infer_tool(
            &self,
            user_prompt: &str,
            _recent_events: &[KernelEvent],
        ) -> Result<LlmInferenceOutcome, String> {
            self.llm_calls.fetch_add(1, Ordering::SeqCst);
            let tool = if user_prompt.to_ascii_lowercase().contains("gpio 4 high") {
                SysAdminTool::GpioWrite {
                    chip: None,
                    pin: 4,
                    high: true,
                }
            } else {
                SysAdminTool::GetMemoryStats
            };
            let raw_json = serde_json::to_string(&tool).unwrap();
            Ok(LlmInferenceOutcome {
                raw_json,
                tool,
                generated_tokens: 7,
                elapsed_ms: 12,
                tokens_per_sec: 150.0,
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

    impl ReflexController for TestEnv {
        fn execute_guarded(
            &self,
            tool: &SysAdminTool,
            executor: &dyn SyscallExecutor,
            confirmed_destructive: bool,
        ) -> GuardedExecutionOutcome {
            if let Err(e) = tool.validate() {
                return GuardedExecutionOutcome::Rejected(e.to_string());
            }
            if tool.safety_class() == ToolSafetyClass::Destructive && !confirmed_destructive {
                return GuardedExecutionOutcome::ConfirmationRequired {
                    tool: tool.clone(),
                    prompt: "Confirm? [y/N]".into(),
                };
            }
            GuardedExecutionOutcome::Executed(executor.execute(tool))
        }

        fn recent_events(&self, _limit: usize) -> Vec<KernelEvent> {
            Vec::new()
        }

        fn pet_watchdog(&self) -> Result<(), String> {
            Ok(())
        }
    }

    #[test]
    fn parses_heredoc_params_triggers_when_and_rejects_subshells() {
        let src = r#"#!svc0
# IoT Greenhouse Controller
@param fan_pin = "4" "Relay GPIO pin"
@trigger on thermal >= 72C
@cooldown 45s
@on-error rollback

@let banner = "Greenhouse Active"
!write /var/www/index.html <<EOF
<h1>${banner}</h1>
<p>Fan Pin: ${fan_pin}</p>
EOF

Turn gpio 4 high to cool the enclosure.

@when gpio-high 4
  @ask Summarize current memory and cooling status.
@else
  !mem
@end
"#;
        let parsed = parse_script(src).expect("valid script");
        assert_eq!(parsed.description, "IoT Greenhouse Controller");
        assert_eq!(parsed.params.len(), 1);
        assert_eq!(parsed.params[0].name, "fan_pin");
        assert_eq!(parsed.on_error, OnErrorPolicy::Rollback);
        assert_eq!(parsed.cooldown_ms, 45_000);
        assert_eq!(
            parsed.trigger,
            Some(TriggerSpec::OnThermal {
                min_millicelsius: 72_000
            })
        );

        let mut vars = BTreeMap::new();
        vars.insert("cmd".into(), "evil\n!reboot".into());
        let clean = expand_vars("hello ${cmd}", &vars, 1).unwrap();
        assert_eq!(clean, "hello evil!reboot", "injected newlines must be stripped");

        assert!(
            expand_vars("bad $(reboot)", &vars, 1).is_err(),
            "subshell syntax must be rejected"
        );
    }

    #[test]
    fn executes_hybrid_script_compiles_lockfile_and_rolls_back_lifo_on_failure() {
        let root = temp_root();
        let engine = Arc::new(ScriptEngine::new(ScriptEngineConfig {
            root_dir: root.clone(),
        }));

        // 1. Hybrid execution + auto-lockfile caching (`0` LLM calls on second run!)
        let iot_script = r#"# RPi5 fan & status script
@param title = "PiNode"
!write /var/www/node.txt <<EOF
node=${title}
EOF
Turn gpio 4 high now.
@when gpio-high 4
  !write /var/www/fan.txt running
@end
"#;
        engine.save_script("fan-ctl", iot_script).expect("save");
        let env = TestEnv::new(None);
        let opts = RunOptions {
            auto_cache_lockfile: true,
            ..RunOptions::default()
        };

        let out1 = engine.run_script_streaming("fan-ctl", &opts, &env, &env, &env, None, |_| {});
        assert!(matches!(out1, ScriptRunOutcome::Completed(ref r) if !r.used_lockfile));
        assert_eq!(env.llm_calls.load(Ordering::SeqCst), 1);
        assert_eq!(
            env.files.lock().unwrap().get("/var/www/node.txt").map(String::as_str),
            Some("node=PiNode\n")
        );
        assert_eq!(
            env.files.lock().unwrap().get("/var/www/fan.txt").map(String::as_str),
            Some("running")
        );

        // Second run hits `.svc0.lock.json` -> `llm_calls` stays 1!
        let out2 = engine.run_script_streaming("fan-ctl", &opts, &env, &env, &env, None, |_| {});
        match out2 {
            ScriptRunOutcome::Completed(rep) => assert!(rep.used_lockfile),
            other => panic!("expected Completed with lockfile, got {other:?}"),
        }
        assert_eq!(env.llm_calls.load(Ordering::SeqCst), 1);

        // 2. Transactional `@on-error rollback` unwinds prior file + GPIO mutations in LIFO order!
        let tx_script = r#"# Atomic multi-step deploy
@on-error rollback
!write /etc/app.conf v2-config
!gpio set 17 high
!write /var/www/broken.txt trigger-fault
"#;
        engine.save_script("atomic-deploy", tx_script).unwrap();
        let fault_env = TestEnv::new(Some("/var/www/broken.txt"));
        fault_env
            .files
            .lock()
            .unwrap()
            .insert("/etc/app.conf".into(), "v1-stable".into());

        let tx_out = engine.run_script_streaming(
            "atomic-deploy",
            &RunOptions::default(),
            &fault_env,
            &fault_env,
            &fault_env,
            None,
            |_| {},
        );
        match tx_out {
            ScriptRunOutcome::Failed { report, .. } => assert!(report.rolled_back),
            other => panic!("expected Failed with rollback, got {other:?}"),
        }
        assert_eq!(
            fault_env.files.lock().unwrap().get("/etc/app.conf").map(String::as_str),
            Some("v1-stable"),
            "step 1 file overwrite must revert to v1-stable"
        );
        assert!(
            !fault_env.gpio.lock().unwrap().contains_key(&17),
            "step 2 GPIO write must revert"
        );

        // 3. Destructive step is blocked unless confirmed
        let dest_script = "!kill 4242\n";
        engine.save_script("kill-test", dest_script).unwrap();
        let blocked = engine.run_script_streaming(
            "kill-test",
            &RunOptions::default(),
            &env,
            &env,
            &env,
            None,
            |_| {},
        );
        assert!(matches!(blocked, ScriptRunOutcome::Failed { .. }));

        // 4. Firstboot SD-card provisioning runs once and skips on matching SHA-256
        std::fs::create_dir_all(root.join("boot")).unwrap();
        std::fs::write(
            root.join("boot/firstboot.svc0"),
            "# SD-card bootstrap\n!write /var/www/booted.txt yes\n",
        )
        .unwrap();
        let fb1 = run_firstboot_if_needed(&engine, &env, &env, &env, None)
            .expect("should run firstboot")
            .expect("firstboot ok");
        assert!(fb1.contains("completed"));
        assert_eq!(
            env.files.lock().unwrap().get("/var/www/booted.txt").map(String::as_str),
            Some("yes")
        );
        assert!(
            run_firstboot_if_needed(&engine, &env, &env, &env, None).is_none(),
            "unchanged firstboot.svc0 must not re-run"
        );

        // 5. Event matching check
        let trig = TriggerSpec::OnPsi {
            resource: PsiResource::Memory,
            min_avg10: 15.0,
        };
        assert!(kernel_event_matches(
            &trig,
            &KernelEvent::PsiSpike {
                resource: PsiResource::Memory,
                some_avg10: 20.0,
                full_avg10: 5.0,
            }
        ));

        let _ = std::fs::remove_dir_all(&root);
    }

    struct PluginTestHost {
        specs: Mutex<Vec<abi_contract::PluginSpec>>,
    }

    impl PluginTestHost {
        fn new(specs: Vec<abi_contract::PluginSpec>) -> Self {
            Self {
                specs: Mutex::new(specs),
            }
        }
    }

    impl abi_contract::PluginHost for PluginTestHost {
        fn list_plugins(&self, filter: abi_contract::PluginFilter) -> Vec<abi_contract::PluginSpec> {
            self.specs
                .lock()
                .unwrap()
                .iter()
                .filter(|s| match filter {
                    abi_contract::PluginFilter::All => true,
                    abi_contract::PluginFilter::Core => {
                        matches!(s.source, abi_contract::PluginSource::Core { .. })
                    }
                    abi_contract::PluginFilter::Package => {
                        matches!(s.source, abi_contract::PluginSource::Package { .. })
                    }
                })
                .cloned()
                .collect()
        }

        fn get_plugin(&self, name: &str) -> Option<abi_contract::PluginSpec> {
            self.specs
                .lock()
                .unwrap()
                .iter()
                .find(|s| s.name == name)
                .cloned()
        }

        fn resolve_tier0_alias(&self, bang_cmd: &str) -> Option<abi_contract::PluginSpec> {
            self.specs
                .lock()
                .unwrap()
                .iter()
                .find(|s| s.enabled && s.tier0_alias.as_deref() == Some(bang_cmd))
                .cloned()
        }

        fn set_plugin_enabled(
            &self,
            name: &str,
            enabled: bool,
        ) -> Result<abi_contract::PluginSpec, String> {
            let mut guard = self.specs.lock().unwrap();
            let spec = guard
                .iter_mut()
                .find(|s| s.name == name)
                .ok_or_else(|| format!("plugin '{name}' not found"))?;
            spec.enabled = enabled;
            Ok(spec.clone())
        }

        fn reload_external_plugins(&self) -> Result<usize, String> {
            Ok(self
                .specs
                .lock()
                .unwrap()
                .iter()
                .filter(|s| matches!(s.source, abi_contract::PluginSource::Package { .. }))
                .count())
        }

        fn retrieve_top_k(
            &self,
            query: &str,
            history: &[abi_contract::ConversationTurn],
            recent_events: &[KernelEvent],
            k: usize,
        ) -> Vec<abi_contract::PluginSpec> {
            let guard = self.specs.lock().unwrap();
            plugin_registry::TopKPluginRetriever::retrieve(
                &guard,
                query,
                history,
                recent_events,
                k,
            )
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
                matches!(spec.source, abi_contract::PluginSource::Package { .. }).then_some(spec.safety);
            SysAdminTool::from_plugin_call(call, ext_safety)
        }
    }

    struct PluginAwareScriptEnv {
        inner: TestEnv,
        plugin_calls: Mutex<Vec<SysAdminTool>>,
        restored_external: Mutex<Vec<String>>,
        observed_candidates: Mutex<Vec<Vec<String>>>,
        next_nl_tool: Mutex<Option<SysAdminTool>>,
    }

    impl PluginAwareScriptEnv {
        fn new(fail_on_path: Option<&str>) -> Self {
            Self {
                inner: TestEnv::new(fail_on_path),
                plugin_calls: Mutex::new(Vec::new()),
                restored_external: Mutex::new(Vec::new()),
                observed_candidates: Mutex::new(Vec::new()),
                next_nl_tool: Mutex::new(None),
            }
        }
    }

    impl SyscallExecutor for PluginAwareScriptEnv {
        fn execute(&self, tool: &SysAdminTool) -> ToolResult {
            match tool {
                SysAdminTool::InvokePlugin { plugin, args, .. } => {
                    self.plugin_calls.lock().unwrap().push(tool.clone());
                    ToolResult::success(
                        tool,
                        11,
                        ToolOutput::Plugin {
                            plugin: plugin.clone(),
                            summary: format!("ran {plugin} args={}", args.len()),
                            body: "ok".into(),
                        },
                    )
                }
                other => self.inner.execute(other),
            }
        }

        fn snapshot_before(&self, tool: &SysAdminTool) -> Result<Option<StateSnapshot>, String> {
            match tool {
                SysAdminTool::InvokePlugin {
                    plugin,
                    safety: ToolSafetyClass::Reversible,
                    ..
                } => Ok(Some(StateSnapshot::ExternalPlugin {
                    plugin: plugin.clone(),
                    package: "chrony-plugin".into(),
                    state_data: b"prev-state".to_vec(),
                    backed_up_files: Vec::new(),
                    probe_service: None,
                })),
                other => self.inner.snapshot_before(other),
            }
        }

        fn restore_snapshot(&self, snapshot: &StateSnapshot) -> Result<String, String> {
            match snapshot {
                StateSnapshot::ExternalPlugin {
                    plugin,
                    package,
                    state_data,
                    ..
                } => {
                    self.restored_external.lock().unwrap().push(format!(
                        "{plugin}:{package}:{}",
                        String::from_utf8_lossy(state_data)
                    ));
                    Ok(format!("restored external plugin {plugin}"))
                }
                other => self.inner.restore_snapshot(other),
            }
        }

        fn health_probe(&self, snapshot: &StateSnapshot) -> Result<(), String> {
            self.inner.health_probe(snapshot)
        }

        fn describe_pid(&self, pid: u32) -> Option<ProcessSummary> {
            self.inner.describe_pid(pid)
        }
    }

    impl abi_contract::LlmConstrainedEngine for PluginAwareScriptEnv {
        fn infer_tool(
            &self,
            user_prompt: &str,
            recent_events: &[KernelEvent],
        ) -> Result<LlmInferenceOutcome, String> {
            self.inner.infer_tool(user_prompt, recent_events)
        }

        fn infer_agent_step_with_plugins(
            &self,
            history: &[abi_contract::ConversationTurn],
            recent_events: &[KernelEvent],
            step_index: usize,
            candidate_plugins: &[abi_contract::PluginSpec],
        ) -> Result<abi_contract::AgentStepOutcome, String> {
            self.observed_candidates.lock().unwrap().push(
                candidate_plugins
                    .iter()
                    .map(|p| p.name.clone())
                    .collect(),
            );
            if step_index > 0 {
                return Ok(abi_contract::AgentStepOutcome {
                    raw_json: "reply()".into(),
                    decision: abi_contract::AgentDecision::Reply,
                    generated_tokens: 1,
                    elapsed_ms: 1,
                    tokens_per_sec: 100.0,
                });
            }
            if let Some(tool) = self.next_nl_tool.lock().unwrap().clone() {
                self.inner.llm_calls.fetch_add(1, Ordering::SeqCst);
                return Ok(abi_contract::AgentStepOutcome {
                    raw_json: tool.format_pythonic(),
                    decision: abi_contract::AgentDecision::Tool { tool },
                    generated_tokens: 8,
                    elapsed_ms: 10,
                    tokens_per_sec: 200.0,
                });
            }
            self.infer_agent_step(history, recent_events, step_index)
        }

        fn model_info(&self) -> ModelRuntimeInfo {
            self.inner.model_info()
        }
    }

    impl ReflexController for PluginAwareScriptEnv {
        fn execute_guarded(
            &self,
            tool: &SysAdminTool,
            executor: &dyn SyscallExecutor,
            confirmed_destructive: bool,
        ) -> GuardedExecutionOutcome {
            self.inner
                .execute_guarded(tool, executor, confirmed_destructive)
        }

        fn recent_events(&self, limit: usize) -> Vec<KernelEvent> {
            self.inner.recent_events(limit)
        }

        fn pet_watchdog(&self) -> Result<(), String> {
            self.inner.pet_watchdog()
        }
    }

    fn sample_external_plugin_spec(name: &str, safety: ToolSafetyClass) -> abi_contract::PluginSpec {
        abi_contract::PluginSpec {
            name: name.to_string(),
            summary: "Sync NTP clock with server".to_string(),
            keywords: vec!["ntp".into(), "clock".into()],
            safety,
            params: vec![
                abi_contract::PluginParamSpec {
                    name: "server".into(),
                    ty: abi_contract::ParamType::Str {
                        constraint: abi_contract::StringConstraint::PrintableAscii {
                            min_len: 1,
                            max_len: 64,
                        },
                    },
                    required: true,
                    description: "NTP server".into(),
                },
                abi_contract::PluginParamSpec {
                    name: "burst".into(),
                    ty: abi_contract::ParamType::Bool,
                    required: false,
                    description: "Enable iburst".into(),
                },
                abi_contract::PluginParamSpec {
                    name: "retries".into(),
                    ty: abi_contract::ParamType::Uint { min: 1, max: 10 },
                    required: false,
                    description: "Retry count".into(),
                },
                abi_contract::PluginParamSpec {
                    name: "tags".into(),
                    ty: abi_contract::ParamType::StrList {
                        max_items: 4,
                        item: abi_contract::StringConstraint::SafeToken { max_len: 32 },
                    },
                    required: false,
                    description: "Optional tags".into(),
                },
            ],
            tier0_alias: Some("!ntp".into()),
            timeout_ms: 2_000,
            enabled: true,
            source: abi_contract::PluginSource::Package {
                package: "chrony".into(),
                manifest_path: "/usr/lib/svc0/plugins/chrony.plugin".into(),
                sha256_verified: true,
            },
            exec: abi_contract::PluginExecSpec::Argv {
                binary: "chronyc".into(),
                args_template: vec!["${server}".into()],
                snapshot_files: Vec::new(),
                probe_service: None,
            },
        }
    }

    #[test]
    fn script_plugin_call_lockfile_topk_pythonic_and_external_rollback() {
        let root = temp_root();
        let mut specs = plugin_registry::core_plugin_specs();
        specs.push(sample_external_plugin_spec(
            "ntp_sync",
            ToolSafetyClass::Reversible,
        ));
        let host = Arc::new(PluginTestHost::new(specs));
        let engine = Arc::new(ScriptEngine::with_plugin_host(
            ScriptEngineConfig { root_dir: root.clone() },
            host,
        ));

        // 1. `!plugin call` with quoted string, bool, uint, and list + natural-language InvokePlugin
        let script = r#"# Plugin script test
!plugin call get_memory_stats
!plugin call ntp_sync server="time.cloudflare.com" burst=true retries=3 tags=["edge","rpi5"]
Synchronize time via ntp_sync now.
"#;
        engine.save_script("ntp-sync", script).unwrap();

        let env = PluginAwareScriptEnv::new(None);
        let mut ext_args = BTreeMap::new();
        ext_args.insert(
            "server".into(),
            abi_contract::PluginValue::Str("pool.ntp.org".into()),
        );
        let nl_plugin_tool = SysAdminTool::InvokePlugin {
            plugin: "ntp_sync".into(),
            args: ext_args,
            safety: ToolSafetyClass::Reversible,
        };
        *env.next_nl_tool.lock().unwrap() = Some(nl_plugin_tool.clone());

        // Compile to `.svc0.lock.json` and verify Top-K candidates were passed!
        let compile_msg = engine
            .compile_script("ntp-sync", &[], &env, &env)
            .expect("compile_script");
        assert!(compile_msg.contains("compiled 'ntp-sync'"), "{compile_msg}");
        assert!(
            env.observed_candidates
                .lock()
                .unwrap()
                .iter()
                .any(|c| c.contains(&"ntp_sync".to_string())),
            "compile_script must pass Top-K candidate_plugins"
        );

        // Execute using lockfile -> replays `InvokePlugin` without LLM calls and formats Pythonic!
        let llm_before = env.inner.llm_calls.load(Ordering::SeqCst);
        let locked_out = engine.run_script_streaming(
            "ntp-sync",
            &RunOptions::default(),
            &env,
            &env,
            &env,
            None,
            |_| {},
        );
        match locked_out {
            ScriptRunOutcome::Completed(rep) => {
                assert!(rep.used_lockfile, "{}", rep.transcript);
                assert!(
                    rep.transcript.contains("[locked] ntp_sync(server=\"pool.ntp.org\")"),
                    "{}",
                    rep.transcript
                );
                assert!(rep.transcript.contains("[ok] ntp_sync"), "{}", rep.transcript);
            }
            other => panic!("expected Completed, got {other:?}"),
        }
        assert_eq!(env.inner.llm_calls.load(Ordering::SeqCst), llm_before);
        assert_eq!(env.plugin_calls.lock().unwrap().len(), 2);

        // Live NL execution (using @ask so lockfile is bypassed) passes Top-K & Pythonic `[gemma]`!
        let live_script = "# Live NL plugin call\n@ask Sync clock via ntp_sync\n";
        engine.save_script("ntp-live", live_script).unwrap();
        env.observed_candidates.lock().unwrap().clear();
        let live_out = engine.run_script_streaming(
            "ntp-live",
            &RunOptions::default(),
            &env,
            &env,
            &env,
            None,
            |_| {},
        );
        match live_out {
            ScriptRunOutcome::Completed(rep) => {
                assert!(
                    rep.transcript.contains("[gemma] ntp_sync(server=\"pool.ntp.org\")"),
                    "{}",
                    rep.transcript
                );
            }
            other => panic!("expected Completed, got {other:?}"),
        }
        assert!(
            !env.observed_candidates.lock().unwrap().is_empty(),
            "live NL script step must pass Top-K candidates"
        );

        // 2. ExternalPlugin LIFO rollback in `@on-error rollback` script!
        let rb_script = r#"@on-error rollback
!plugin call ntp_sync server=time.nist.gov
!write /var/www/fail.txt boom
"#;
        engine.save_script("ntp-rollback", rb_script).unwrap();
        let rb_env = PluginAwareScriptEnv::new(Some("/var/www/fail.txt"));
        let rb_out = engine.run_script_streaming(
            "ntp-rollback",
            &RunOptions::default(),
            &rb_env,
            &rb_env,
            &rb_env,
            None,
            |_| {},
        );
        match rb_out {
            ScriptRunOutcome::Failed { report, .. } => {
                assert!(report.rolled_back, "{}", report.transcript);
                assert!(
                    report
                        .transcript
                        .contains("[reverted] ntp_sync (apk/chrony-plugin, L2): restored external plugin ntp_sync"),
                    "{}",
                    report.transcript
                );
            }
            other => panic!("expected Failed with rollback, got {other:?}"),
        }
        assert_eq!(
            *rb_env.restored_external.lock().unwrap(),
            vec!["ntp_sync:chrony-plugin:prev-state".to_string()]
        );

        let _ = std::fs::remove_dir_all(&root);
    }
}

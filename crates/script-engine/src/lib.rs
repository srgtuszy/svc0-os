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
    BleSensorMetric, ConfirmPolicy, GpioEdge, OnErrorPolicy, ParamSpec, ParsedScript, ReplyPolicy,
    ScriptLockfile, ScriptStmt, ThresholdOp, TriggerSpec, WhenPredicate, MAX_SCRIPT_BYTES,
};
pub use interp::{
    bind_params, execute_script_tool, RunOptions, ScriptEngine, ScriptEngineConfig,
    ScriptRunOutcome,
};
pub use parser::{expand_multiline_vars, expand_vars, parse_duration_ms, parse_script, sha256_hex};
pub use scheduler::{
    extract_event_script_args, kernel_event_matches, run_firstboot_if_needed,
    spawn_script_scheduler, ScriptSchedulerHandle,
};
pub use tier0_exec::{
    parse_ble_cli, parse_each_cli, parse_gpio_cli, parse_i2c_cli, parse_plugin_alias_args,
    parse_plugin_call_tokens, parse_plugin_kv_args, parse_script_tier0_line, ScriptTier0Action,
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
        ble_powered: Mutex<bool>,
        ble_adv_instances: Mutex<Vec<u8>>,
        ble_bonds: Mutex<Vec<abi_contract::BleBondSummary>>,
        ble_scan_devices: Mutex<Vec<abi_contract::BleDeviceSummary>>,
        ble_adapter_cfg: Mutex<String>,
        ble_gatt_srv_cfg: Mutex<String>,
        fail_on_ble_serve: bool,
        fail_on_path: Option<String>,
        llm_calls: AtomicU64,
    }

    impl TestEnv {
        fn new(fail_on_path: Option<&str>) -> Self {
            Self {
                files: Mutex::new(BTreeMap::new()),
                gpio: Mutex::new(BTreeMap::new()),
                ble_powered: Mutex::new(true),
                ble_adv_instances: Mutex::new(Vec::new()),
                ble_bonds: Mutex::new(Vec::new()),
                ble_scan_devices: Mutex::new(Vec::new()),
                ble_adapter_cfg: Mutex::new("initial-adapter".into()),
                ble_gatt_srv_cfg: Mutex::new("initial-gatt-srv".into()),
                fail_on_ble_serve: false,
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
                SysAdminTool::BleStatus => {
                    let powered = *self.ble_powered.lock().unwrap();
                    let active_adv_instances = self.ble_adv_instances.lock().unwrap().clone();
                    let bonds = self.ble_bonds.lock().unwrap().clone();
                    ToolResult::success(
                        tool,
                        5,
                        ToolOutput::BleAdapter(abi_contract::BleAdapterStatus {
                            controller_index: 0,
                            present: true,
                            bdaddr: "DC:A6:32:00:11:22".into(),
                            name: "svc0-ble".into(),
                            powered,
                            le_enabled: powered,
                            connectable: true,
                            bondable: true,
                            sc_mode: abi_contract::BleScMode::On,
                            io_cap: abi_contract::BleIoCapability::DisplayOnly,
                            privacy: true,
                            passkey_armed: false,
                            active_adv_instances,
                            connected_peers: Vec::new(),
                            bonds,
                            gatt_server_active: false,
                            backend: "test-mock".into(),
                        }),
                    )
                }
                SysAdminTool::BleScan { filter, .. } => {
                    let devs: Vec<_> = self
                        .ble_scan_devices
                        .lock()
                        .unwrap()
                        .iter()
                        .filter(|d| {
                            filter.as_ref().map_or(true, |f| {
                                let fl = f.to_ascii_lowercase();
                                d.bdaddr.to_ascii_lowercase().contains(&fl)
                                    || d.name
                                        .as_deref()
                                        .is_some_and(|n| n.to_ascii_lowercase().contains(&fl))
                            })
                        })
                        .cloned()
                        .collect();
                    ToolResult::success(tool, 10, ToolOutput::BleDevices(devs))
                }
                SysAdminTool::BleConfigureAdapter { powered, name, .. } => {
                    if let Some(p) = powered {
                        *self.ble_powered.lock().unwrap() = *p;
                    }
                    *self.ble_adapter_cfg.lock().unwrap() =
                        format!("configured:{name:?}:{powered:?}");
                    ToolResult::success(
                        tool,
                        8,
                        ToolOutput::Mutated {
                            summary: "ble adapter updated".into(),
                        },
                    )
                }
                SysAdminTool::BleConfigureAdvertising {
                    enabled, instance, ..
                } => {
                    let inst = instance.unwrap_or(1);
                    let mut advs = self.ble_adv_instances.lock().unwrap();
                    if *enabled {
                        if !advs.contains(&inst) {
                            advs.push(inst);
                        }
                    } else {
                        advs.retain(|&x| x != inst);
                    }
                    ToolResult::success(
                        tool,
                        8,
                        ToolOutput::Mutated {
                            summary: format!("ble adv {inst} enabled={enabled}"),
                        },
                    )
                }
                SysAdminTool::BleConfigureGattServer { enabled, profile, .. } => {
                    if self.fail_on_ble_serve {
                        return ToolResult::failure(tool, 9, "simulated gatt server fault");
                    }
                    *self.ble_gatt_srv_cfg.lock().unwrap() =
                        format!("srv:{enabled}:{profile:?}");
                    ToolResult::success(
                        tool,
                        9,
                        ToolOutput::Mutated {
                            summary: "ble gatt server updated".into(),
                        },
                    )
                }
                SysAdminTool::BlePairDevice {
                    bdaddr,
                    addr_type,
                    security,
                    ..
                } => {
                    self.ble_bonds.lock().unwrap().push(abi_contract::BleBondSummary {
                        bdaddr: bdaddr.clone(),
                        addr_type: addr_type.unwrap_or(abi_contract::BleAddrType::Public),
                        security: security.unwrap_or(abi_contract::BleSecurityLevel::Medium),
                        authenticated: true,
                        has_irk: true,
                    });
                    ToolResult::success(
                        tool,
                        12,
                        ToolOutput::Mutated {
                            summary: format!("paired {bdaddr}"),
                        },
                    )
                }
                SysAdminTool::BleGattWrite {
                    bdaddr,
                    target,
                    value_hex,
                    ..
                } => ToolResult::success(
                    tool,
                    7,
                    ToolOutput::Mutated {
                        summary: format!("wrote {bdaddr} {target}={value_hex}"),
                    },
                ),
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
                SysAdminTool::BleConfigureAdapter { .. } => Ok(Some(StateSnapshot::BleAdapterConfig {
                    previous_json: self.ble_adapter_cfg.lock().unwrap().clone(),
                })),
                SysAdminTool::BleConfigureAdvertising { instance, .. } => {
                    let inst = instance.unwrap_or(1);
                    let active = self.ble_adv_instances.lock().unwrap().contains(&inst);
                    Ok(Some(StateSnapshot::BleAdvertising {
                        instance: inst,
                        previous_json: active.then(|| format!("active:{inst}")),
                    }))
                }
                SysAdminTool::BlePairDevice { bdaddr, .. } => {
                    let bonds = self.ble_bonds.lock().unwrap();
                    let had_bond = bonds.iter().any(|b| b.bdaddr.eq_ignore_ascii_case(bdaddr));
                    let prev_json = serde_json::to_vec(&*bonds).ok();
                    Ok(Some(StateSnapshot::BleBond {
                        bdaddr: bdaddr.clone(),
                        previous_bonds_json: prev_json,
                        had_bond,
                    }))
                }
                SysAdminTool::BleGattWrite {
                    bdaddr,
                    target,
                    addr_type,
                    security,
                    ..
                } => Ok(Some(StateSnapshot::BleGattCharacteristic {
                    bdaddr: bdaddr.clone(),
                    addr_type: addr_type.unwrap_or(abi_contract::BleAddrType::Public),
                    security: security.unwrap_or(abi_contract::BleSecurityLevel::Low),
                    target: target.clone(),
                    previous_value_hex: Some("00".into()),
                })),
                SysAdminTool::BleConfigureGattServer { .. } => {
                    Ok(Some(StateSnapshot::BleLocalGattTable {
                        previous_json: self.ble_gatt_srv_cfg.lock().unwrap().clone(),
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
                StateSnapshot::BleAdapterConfig { previous_json } => {
                    *self.ble_adapter_cfg.lock().unwrap() = previous_json.clone();
                    Ok(format!("restored ble adapter ({previous_json})"))
                }
                StateSnapshot::BleAdvertising {
                    instance,
                    previous_json,
                } => {
                    let mut advs = self.ble_adv_instances.lock().unwrap();
                    if previous_json.is_some() {
                        if !advs.contains(instance) {
                            advs.push(*instance);
                        }
                    } else {
                        advs.retain(|&x| x != *instance);
                    }
                    Ok(format!("restored ble adv {instance}"))
                }
                StateSnapshot::BleBond {
                    bdaddr,
                    previous_bonds_json,
                    ..
                } => {
                    let mut bonds = self.ble_bonds.lock().unwrap();
                    if let Some(raw) = previous_bonds_json {
                        *bonds = serde_json::from_slice(raw).unwrap_or_default();
                    } else {
                        bonds.clear();
                    }
                    Ok(format!("restored ble bond {bdaddr}"))
                }
                StateSnapshot::BleLocalGattTable { previous_json } => {
                    *self.ble_gatt_srv_cfg.lock().unwrap() = previous_json.clone();
                    Ok(format!("restored ble gatt table ({previous_json})"))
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
                age_sec: 0,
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
            iterable_source: None,
            iterable_bind: None,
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

    #[test]
    fn parses_all_ble_cli_subcommands_and_payload_encodings() {
        use abi_contract::{
            BleAddrType, BleAdvPreset, BleGattPermission, BleIoCapability, BleScMode,
            BleSecurityLevel,
        };

        // status / bonds / wired !ble
        assert_eq!(parse_ble_cli("").unwrap(), SysAdminTool::BleStatus);
        assert_eq!(parse_ble_cli("status").unwrap(), SysAdminTool::BleStatus);
        assert_eq!(parse_ble_cli("bonds").unwrap(), SysAdminTool::BleStatus);
        assert_eq!(
            parse_script_tier0_line("!ble status").unwrap(),
            ScriptTier0Action::Tool(SysAdminTool::BleStatus)
        );

        // config & auth (including sc-only shorthand)
        assert_eq!(
            parse_ble_cli(
                "config --power on --name \"svc0 edge\" --connectable on --bondable off --sc only --io kb-display --privacy on --passkey 246810"
            )
            .unwrap(),
            SysAdminTool::BleConfigureAdapter {
                powered: Some(true),
                name: Some("svc0 edge".into()),
                connectable: Some(true),
                bondable: Some(false),
                sc_mode: Some(BleScMode::Only),
                io_cap: Some(BleIoCapability::KeyboardDisplay),
                privacy: Some(true),
                passkey: Some(246810),
            }
        );
        assert_eq!(
            parse_ble_cli("auth sc-only --io yesno --passkey 000123").unwrap(),
            SysAdminTool::BleConfigureAdapter {
                powered: None,
                name: None,
                connectable: None,
                bondable: None,
                sc_mode: Some(BleScMode::Only),
                io_cap: Some(BleIoCapability::DisplayYesNo),
                privacy: None,
                passkey: Some(123),
            }
        );

        // scan
        assert_eq!(
            parse_ble_cli("scan 2500 --iot --filter ATC").unwrap(),
            SysAdminTool::BleScan {
                duration_ms: Some(2500),
                filter: Some("ATC".into()),
                decode_iot: Some(true),
            }
        );

        // adv: raw / bthome / ibeacon / eddystone / peripheral / off
        assert_eq!(
            parse_ble_cli(
                "adv raw 020106050973766330 --scan-rsp 03031a18 --interval-ms 250 --tx-power 4 --connectable on --instance 2"
            )
            .unwrap(),
            SysAdminTool::BleConfigureAdvertising {
                enabled: true,
                instance: Some(2),
                preset: Some(BleAdvPreset::Custom),
                raw_adv_hex: Some("020106050973766330".into()),
                raw_scan_rsp_hex: Some("03031a18".into()),
                beacon_target: None,
                interval_ms: Some(250),
                tx_power_dbm: Some(4),
                connectable: Some(true),
                raw_unchecked: None,
            }
        );
        // Invalid LTV rejected unless --raw-unchecked is supplied
        assert!(parse_ble_cli("adv raw 09097376").is_err());
        assert!(parse_ble_cli("adv raw 09097376 --raw-unchecked").is_ok());

        assert_eq!(
            parse_ble_cli("adv bthome --interval-ms 1000 --tx-power -4 --instance 1").unwrap(),
            SysAdminTool::BleConfigureAdvertising {
                enabled: true,
                instance: Some(1),
                preset: Some(BleAdvPreset::BthomeTelemetry),
                raw_adv_hex: None,
                raw_scan_rsp_hex: None,
                beacon_target: None,
                interval_ms: Some(1000),
                tx_power_dbm: Some(-4),
                connectable: None,
                raw_unchecked: None,
            }
        );

        assert_eq!(
            parse_ble_cli(
                "adv ibeacon 74278bda-b644-4520-8f0c-720eaf059935:1:42 --tx-power -10 --interval-ms 500"
            )
            .unwrap(),
            SysAdminTool::BleConfigureAdvertising {
                enabled: true,
                instance: None,
                preset: Some(BleAdvPreset::Ibeacon),
                raw_adv_hex: None,
                raw_scan_rsp_hex: None,
                beacon_target: Some("74278bda-b644-4520-8f0c-720eaf059935:1:42".into()),
                interval_ms: Some(500),
                tx_power_dbm: Some(-10),
                connectable: None,
                raw_unchecked: None,
            }
        );
        assert!(parse_ble_cli("adv ibeacon --tx-power -59").is_err());
        assert_eq!(
            parse_ble_cli("adv ibeacon 74278bda-b644-4520-8f0c-720eaf059935 7 9").unwrap(),
            SysAdminTool::BleConfigureAdvertising {
                enabled: true,
                instance: None,
                preset: Some(BleAdvPreset::Ibeacon),
                raw_adv_hex: None,
                raw_scan_rsp_hex: None,
                beacon_target: Some("74278bda-b644-4520-8f0c-720eaf059935:7:9".into()),
                interval_ms: None,
                tx_power_dbm: None,
                connectable: None,
                raw_unchecked: None,
            }
        );

        assert_eq!(
            parse_ble_cli("adv eddystone https://svc0.local --instance 3").unwrap(),
            SysAdminTool::BleConfigureAdvertising {
                enabled: true,
                instance: Some(3),
                preset: Some(BleAdvPreset::EddystoneUrl),
                raw_adv_hex: None,
                raw_scan_rsp_hex: None,
                beacon_target: Some("https://svc0.local".into()),
                interval_ms: None,
                tx_power_dbm: None,
                connectable: None,
                raw_unchecked: None,
            }
        );

        assert_eq!(
            parse_ble_cli("adv peripheral --interval-ms 200").unwrap(),
            SysAdminTool::BleConfigureAdvertising {
                enabled: true,
                instance: None,
                preset: Some(BleAdvPreset::GattPeripheral),
                raw_adv_hex: None,
                raw_scan_rsp_hex: None,
                beacon_target: None,
                interval_ms: Some(200),
                tx_power_dbm: None,
                connectable: Some(true),
                raw_unchecked: None,
            }
        );

        assert_eq!(
            parse_ble_cli("adv off --instance 2").unwrap(),
            SysAdminTool::BleConfigureAdvertising {
                enabled: false,
                instance: Some(2),
                preset: None,
                raw_adv_hex: None,
                raw_scan_rsp_hex: None,
                beacon_target: None,
                interval_ms: None,
                tx_power_dbm: None,
                connectable: None,
                raw_unchecked: None,
            }
        );

        // pair / unpair / gatt / read
        assert_eq!(
            parse_ble_cli("pair AA:BB:CC:11:22:33 random --sec fips --passkey 654321").unwrap(),
            SysAdminTool::BlePairDevice {
                bdaddr: "AA:BB:CC:11:22:33".into(),
                addr_type: Some(BleAddrType::Random),
                security: Some(BleSecurityLevel::Fips),
                passkey: Some(654321),
            }
        );
        assert_eq!(
            parse_ble_cli("unpair AA:BB:CC:11:22:33").unwrap(),
            SysAdminTool::BleUnpairDevice {
                bdaddr: "AA:BB:CC:11:22:33".into(),
            }
        );
        assert_eq!(
            parse_ble_cli("gatt AA:BB:CC:11:22:33 public --sec high").unwrap(),
            SysAdminTool::BleGattInspect {
                bdaddr: "AA:BB:CC:11:22:33".into(),
                addr_type: Some(BleAddrType::Public),
                security: Some(BleSecurityLevel::High),
            }
        );
        assert_eq!(
            parse_ble_cli("read AA:BB:CC:11:22:33 2a6e random --sec medium").unwrap(),
            SysAdminTool::BleGattRead {
                bdaddr: "AA:BB:CC:11:22:33".into(),
                target: "2a6e".into(),
                addr_type: Some(BleAddrType::Random),
                security: Some(BleSecurityLevel::Medium),
            }
        );

        // write payload encodings: hex, utf8:, u8:, u16le:, i16le:
        assert_eq!(
            parse_ble_cli("write AA:BB:CC:11:22:33 2a6e 0x01FF --no-rsp random --sec high").unwrap(),
            SysAdminTool::BleGattWrite {
                bdaddr: "AA:BB:CC:11:22:33".into(),
                target: "2a6e".into(),
                value_hex: "01ff".into(),
                with_response: Some(false),
                addr_type: Some(BleAddrType::Random),
                security: Some(BleSecurityLevel::High),
            }
        );
        assert_eq!(
            parse_ble_cli("write AA:BB:CC:11:22:33 handle:0x0012 utf8:\"hi!\"").unwrap(),
            SysAdminTool::BleGattWrite {
                bdaddr: "AA:BB:CC:11:22:33".into(),
                target: "handle:0x0012".into(),
                value_hex: "686921".into(),
                with_response: None,
                addr_type: None,
                security: None,
            }
        );
        assert_eq!(
            parse_ble_cli("write AA:BB:CC:11:22:33 led u8:255").unwrap(),
            SysAdminTool::BleGattWrite {
                bdaddr: "AA:BB:CC:11:22:33".into(),
                target: "led".into(),
                value_hex: "ff".into(),
                with_response: None,
                addr_type: None,
                security: None,
            }
        );
        assert_eq!(
            parse_ble_cli("write AA:BB:CC:11:22:33 temp u16le:2580").unwrap(),
            SysAdminTool::BleGattWrite {
                bdaddr: "AA:BB:CC:11:22:33".into(),
                target: "temp".into(),
                value_hex: "140a".into(),
                with_response: None,
                addr_type: None,
                security: None,
            }
        );
        assert_eq!(
            parse_ble_cli("write AA:BB:CC:11:22:33 temp i16le:-500").unwrap(),
            SysAdminTool::BleGattWrite {
                bdaddr: "AA:BB:CC:11:22:33".into(),
                target: "temp".into(),
                value_hex: "0cfe".into(),
                with_response: None,
                addr_type: None,
                security: None,
            }
        );

        // serve: off / env-telemetry / nordic-uart / custom
        assert_eq!(
            parse_ble_cli("serve off").unwrap(),
            SysAdminTool::BleConfigureGattServer {
                enabled: false,
                profile: None,
                service_uuid: None,
                char_uuid: None,
                value_hex: None,
                permissions: None,
                security: None,
            }
        );
        assert_eq!(
            parse_ble_cli("serve env-telemetry --sec high").unwrap(),
            SysAdminTool::BleConfigureGattServer {
                enabled: true,
                profile: Some("env_telemetry".into()),
                service_uuid: None,
                char_uuid: None,
                value_hex: None,
                permissions: None,
                security: Some(BleSecurityLevel::High),
            }
        );
        assert_eq!(
            parse_ble_cli("serve nordic-uart --sec fips").unwrap(),
            SysAdminTool::BleConfigureGattServer {
                enabled: true,
                profile: Some("nordic_uart".into()),
                service_uuid: None,
                char_uuid: None,
                value_hex: None,
                permissions: None,
                security: Some(BleSecurityLevel::Fips),
            }
        );
        assert_eq!(
            parse_ble_cli("serve custom 181a 2a6e u16le:2350 --perm rwn --sec medium").unwrap(),
            SysAdminTool::BleConfigureGattServer {
                enabled: true,
                profile: Some("custom".into()),
                service_uuid: Some("181a".into()),
                char_uuid: Some("2a6e".into()),
                value_hex: Some("2e09".into()),
                permissions: Some(BleGattPermission::ReadWriteNotify),
                security: Some(BleSecurityLevel::Medium),
            }
        );

        // Validation enforced inside parse_ble_cli
        assert!(parse_ble_cli("pair invalid-mac").is_err());
        assert!(parse_ble_cli("config --passkey 1000000").is_err());
        assert!(parse_ble_cli("adv off --instance 9").is_err());
        assert!(parse_ble_cli("write AA:BB:CC:11:22:33 2a6e utf8:").is_err());
        assert!(parse_ble_cli("scan 50").is_err());
    }

    #[test]
    fn parses_seeded_ble_svc0_templates_cleanly() {
        let thermostat = r#"# Passive BTHome/MiThermometer/RuuviTag BLE thermal guard driving RP1 GPIO relay
@param relay_pin = "17" "RP1 GPIO output pin for cooling relay"
@trigger on ble-sensor * temp >= 28C
@cooldown 30s
@on-error rollback

!gpio set ${relay_pin} high
!write /var/www/ble-last-alert.txt sensor=${ble_addr} rssi=${ble_rssi} temp_c=${ble_temp_c}
"#;
        let p_therm = parse_script(thermostat).expect("thermostat script");
        assert_eq!(
            p_therm.trigger,
            Some(TriggerSpec::OnBleSensor {
                filter: None,
                metric: BleSensorMetric::Temperature,
                op: ThresholdOp::Ge,
                threshold: 28.0,
            })
        );
        assert_eq!(p_therm.on_error, OnErrorPolicy::Rollback);

        let beacon = r#"# Periodic BTHome v2 node health advertisement broadcaster (disabled until enabled via !script enable)
@trigger every 30s
@on-error continue

@when ble-powered
  !ble adv bthome --interval-ms 1000
@end
"#;
        let p_beacon = parse_script(beacon).expect("beacon script");
        assert_eq!(
            p_beacon.trigger,
            Some(TriggerSpec::Every { interval_ms: 30_000 })
        );

        let secure_gatt = r#"# Harden BLE controller with LE Secure Connections + RPA privacy + Environmental GATT server
@param passkey = "246810" "6-digit MITM passkey for BLE Secure Connections"
@on-error rollback

!ble config --power on --connectable on --bondable on --sc only --io display --privacy on --passkey ${passkey}
!ble serve env-telemetry --sec high
"#;
        let p_gatt = parse_script(secure_gatt).expect("secure gatt script");
        assert_eq!(p_gatt.params.len(), 1);
        assert_eq!(p_gatt.on_error, OnErrorPolicy::Rollback);
        assert_eq!(p_gatt.count_executable_steps(), 2);
    }

    #[test]
    fn executes_ble_when_predicates_triggers_event_args_and_rollback() {
        let root = temp_root();
        let engine = Arc::new(ScriptEngine::new(ScriptEngineConfig {
            root_dir: root.clone(),
        }));
        let env = TestEnv::new(None);

        // Seed a bonded peer and scanned device
        env.ble_bonds.lock().unwrap().push(abi_contract::BleBondSummary {
            bdaddr: "11:22:33:44:55:66".into(),
            addr_type: abi_contract::BleAddrType::Public,
            security: abi_contract::BleSecurityLevel::Fips,
            authenticated: true,
            has_irk: true,
        });
        env.ble_scan_devices
            .lock()
            .unwrap()
            .push(abi_contract::BleDeviceSummary {
                bdaddr: "A4:C1:38:01:02:03".into(),
                addr_type: abi_contract::BleAddrType::Public,
                rssi_dbm: -62,
                name: Some("ATC_Thermo".into()),
                connectable: false,
                service_uuids: vec!["fcd2".into()],
                manufacturer_id: None,
                adv_hex: "020106".into(),
                sensor: None,
            });

        // 1. @when ble-powered, ble-bonded, ble-present, ble-advertising
        let when_script = r#"# BLE @when predicates
@param peer = "11:22:33:44:55:66"
@when ble-powered
  !write /var/www/ble-pwr.txt on
@end
@when ble-bonded ${peer}
  !write /var/www/ble-bond.txt yes
@end
@when ble-present ATC_Thermo rssi >= -70
  !ble adv bthome --interval-ms 500
@end
@when ble-advertising
  !write /var/www/ble-adv.txt active
@end
"#;
        engine.save_script("ble-when", when_script).unwrap();
        let when_out = engine.run_script_streaming(
            "ble-when",
            &RunOptions::default(),
            &env,
            &env,
            &env,
            None,
            |_| {},
        );
        assert!(matches!(when_out, ScriptRunOutcome::Completed(_)));
        assert_eq!(
            env.files.lock().unwrap().get("/var/www/ble-pwr.txt").map(String::as_str),
            Some("on")
        );
        assert_eq!(
            env.files.lock().unwrap().get("/var/www/ble-bond.txt").map(String::as_str),
            Some("yes")
        );
        assert_eq!(
            env.files.lock().unwrap().get("/var/www/ble-adv.txt").map(String::as_str),
            Some("active")
        );

        // 2. Reactive @trigger on ble-sensor + extract_event_script_args + interpolation
        let thermostat = r#"# BLE thermal guard
@param relay_pin = "17"
@trigger on ble-sensor * temp >= 28C
@cooldown 30s
@on-error rollback

!gpio set ${relay_pin} high
!write /var/www/ble-last-alert.txt sensor=${ble_addr} rssi=${ble_rssi} temp_c=${ble_temp_c}
"#;
        engine.save_script("ble-thermostat", thermostat).unwrap();
        let parsed_therm = parse_script(thermostat).unwrap();

        let ble_ev = KernelEvent::BleAdvertisement {
            bdaddr: "A4:C1:38:01:02:03\n!reboot".into(),
            rssi_dbm: -58,
            name: Some("ATC..Thermo".into()),
            adv_hex: "020106".into(),
            sensor: Some(abi_contract::BleSensorTelemetry {
                format: "BTHome v2".into(),
                temperature_c: Some(29.5),
                humidity_pct: Some(52.0),
                pressure_hpa: Some(1013.2),
                battery_pct: Some(88),
                voltage_mv: Some(2950),
                illuminance_lux: Some(120.0),
                motion: Some(true),
                contact_open: Some(false),
                button_event: None,
                extra: None,
            }),
        };
        assert!(kernel_event_matches(
            parsed_therm.trigger.as_ref().unwrap(),
            &ble_ev
        ));

        let ev_args = extract_event_script_args(&ble_ev);
        let run_ev = engine.run_script_streaming(
            "ble-thermostat",
            &RunOptions {
                args: ev_args,
                ..RunOptions::default()
            },
            &env,
            &env,
            &env,
            None,
            |_| {},
        );
        assert!(matches!(run_ev, ScriptRunOutcome::Completed(_)));
        assert_eq!(env.gpio.lock().unwrap().get(&17), Some(&true));
        assert_eq!(
            env.files
                .lock()
                .unwrap()
                .get("/var/www/ble-last-alert.txt")
                .map(String::as_str),
            Some("sensor=A4:C1:38:01:02:03_reboot rssi=-58 temp_c=29.5")
        );

        // 3. @trigger on ble-adv / ble-notify / ble-write + boolean/unit sensor triggers
        let trig_adv = parse_script("@trigger on ble-adv ATC rssi >= -70\n!mem\n")
            .unwrap()
            .trigger
            .unwrap();
        assert!(kernel_event_matches(&trig_adv, &ble_ev));

        let trig_motion = parse_script("@trigger on ble-sensor * motion == true\n!mem\n")
            .unwrap()
            .trigger
            .unwrap();
        assert!(kernel_event_matches(&trig_motion, &ble_ev));

        let trig_contact = parse_script("@trigger on ble-sensor * contact == closed\n!mem\n")
            .unwrap()
            .trigger
            .unwrap();
        assert!(kernel_event_matches(&trig_contact, &ble_ev));

        let trig_volt = parse_script("@trigger on ble-sensor * voltage => 2900mV\n!mem\n")
            .unwrap()
            .trigger
            .unwrap();
        assert!(kernel_event_matches(&trig_volt, &ble_ev));

        let trig_write = parse_script("@trigger on ble-write 2a6e\n!mem\n")
            .unwrap()
            .trigger
            .unwrap();
        let write_ev = KernelEvent::BleGattWrite {
            peer_bdaddr: "11:22:33:44:55:66".into(),
            uuid: "00002a6e-0000-1000-8000-00805f9b34fb".into(),
            value_hex: "2e09".into(),
        };
        assert!(kernel_event_matches(&trig_write, &write_ev));
        let write_args = extract_event_script_args(&write_ev);
        assert!(write_args.contains(&"ble_addr=11:22:33:44:55:66".to_string()));
        assert!(write_args.contains(&"ble_value_hex=2e09".to_string()));

        let trig_notify = parse_script("@trigger on ble-notify * 2a37\n!mem\n")
            .unwrap()
            .trigger
            .unwrap();
        let notify_ev = KernelEvent::BleGattNotification {
            bdaddr: "11:22:33:44:55:66".into(),
            uuid: "2a37".into(),
            handle: 0x0015,
            value_hex: "0048".into(),
        };
        assert!(kernel_event_matches(&trig_notify, &notify_ev));

        // 4. @on-error rollback unwinds StateSnapshot::Ble* in LIFO order
        let mut fault_env = TestEnv::new(None);
        fault_env.fail_on_ble_serve = true;
        let rb_script = r#"# Atomic BLE harden + rollback
@on-error rollback
!ble config --power on --name "broken-node" --sc only --passkey 246810
!ble adv bthome --instance 3 --interval-ms 500
!ble pair 22:33:44:55:66:77 random --sec high --passkey 246810
!ble serve env-telemetry --sec high
"#;
        engine.save_script("ble-rollback", rb_script).unwrap();
        let rb_out = engine.run_script_streaming(
            "ble-rollback",
            &RunOptions::default(),
            &fault_env,
            &fault_env,
            &fault_env,
            None,
            |_| {},
        );
        match rb_out {
            ScriptRunOutcome::Failed { report, .. } => assert!(report.rolled_back),
            other => panic!("expected Failed with rollback, got {other:?}"),
        }
        assert_eq!(
            fault_env.ble_adapter_cfg.lock().unwrap().as_str(),
            "initial-adapter"
        );
        assert!(!fault_env.ble_adv_instances.lock().unwrap().contains(&3));
        assert!(fault_env.ble_bonds.lock().unwrap().is_empty());

        let _ = std::fs::remove_dir_all(&root);
    }

    #[test]
    fn rejects_multibyte_utf8_ble_inputs_without_panicking() {
        let hostile_scripts = [
            "@trigger on ble-adv aaaé\n!mem\n",
            "@trigger on ble-adv rssé\n!mem\n",
            "@trigger on ble-adv é\n!mem\n",
            "@trigger on ble-adv foo aaaé\n!mem\n",
            "@trigger on ble-adv rssi >= -70é\n!mem\n",
            "@trigger on ble-sensor * temp >= 28é\n!mem\n",
            "@when ble-present foo aaaé\n!mem\n@end\n",
            "@when ble-present é\n!mem\n@end\n",
            "@when ble-bonded é\n!mem\n@end\n",
            "@param é = \"1\"\n!mem\n",
            "@let é = 1\n!mem\n",
        ];
        for src in hostile_scripts {
            let res = std::panic::catch_unwind(|| parse_script(src));
            assert!(res.is_ok(), "parse_script panicked on input: {src:?}");
        }
        for must_err in [
            "@trigger on ble-adv foo aaaé\n!mem\n",
            "@trigger on ble-adv rssi >= -70é\n!mem\n",
            "@trigger on ble-sensor * temp >= 28é\n!mem\n",
            "@when ble-present foo aaaé\n!mem\n@end\n",
        ] {
            let parsed = std::panic::catch_unwind(|| parse_script(must_err))
                .expect("must not panic");
            assert!(parsed.is_err(), "expected Err for {must_err:?}");
        }
        assert!(std::panic::catch_unwind(|| parse_ble_cli("scan --filter aaaé")).is_ok());
        assert!(std::panic::catch_unwind(|| parse_ble_cli("é")).is_ok());
    }

    #[test]
    fn sanitizes_event_args_against_cli_token_injection() {
        let ev = KernelEvent::BleAdvertisement {
            bdaddr: "AA:BB:CC:11:22:33".into(),
            rssi_dbm: -64,
            name: Some("a b --flag".into()),
            adv_hex: "020106".into(),
            sensor: None,
        };
        let args = extract_event_script_args(&ev);
        let ble_name = args
            .iter()
            .find(|a| a.starts_with("ble_name="))
            .expect("ble_name present");
        let val = ble_name.strip_prefix("ble_name=").unwrap();
        assert!(!val.contains(char::is_whitespace), "no whitespace: {val}");
        assert!(!val.starts_with('-'), "no leading dash: {val}");
        assert_eq!(val, "a_b_--flag");

        let ev_leading_dash = KernelEvent::BleAdvertisement {
            bdaddr: "--evil\x1b[2J\x07..".into(),
            rssi_dbm: -70,
            name: Some("--flag-name-that-exceeds-sixty-four-characters-to-verify-hard-truncation-cap-0123456789".into()),
            adv_hex: "020106".into(),
            sensor: None,
        };
        let args2 = extract_event_script_args(&ev_leading_dash);
        let addr2 = args2.iter().find(|a| a.starts_with("ble_addr=")).unwrap();
        let addr_val = addr2.strip_prefix("ble_addr=").unwrap();
        assert!(!addr_val.starts_with('-'));
        assert!(!addr_val.contains(".."));
        assert!(!addr_val.chars().any(|c| c.is_control()));

        let name2 = args2
            .iter()
            .find(|a| a.starts_with("ble_name="))
            .unwrap()
            .strip_prefix("ble_name=")
            .unwrap();
        assert!(!name2.starts_with('-'));
        assert!(name2.len() <= 64);

        let write_ev = KernelEvent::BleGattWrite {
            peer_bdaddr: "11:22:33:44:55:66".into(),
            uuid: "00002a6e-0000-1000-8000-00805f9b34fb".into(),
            value_hex: "2e09".into(),
        };
        let write_args = extract_event_script_args(&write_ev);
        assert!(write_args.contains(&"ble_uuid=00002a6e-0000-1000-8000-00805f9b34fb".to_string()));
    }
}

//! Unified `PID 1` [`SyscallExecutor`] composing kernel telemetry/net/file syscalls
//! (`KernelSyscallExecutor`), pure-Rust Alpine APK package management (`ApkPackageManager`),
//! `cgroup v2` zero-shell service supervision (`ServiceSupervisor`), `wlan0` Wi-Fi (`WifiManager`),
//! and verified Alpine `.apk` plugin execution (`PluginRegistry`).

use crate::wifi::WifiManager;
use abi_contract::{
    CommandExecOutput, LlmConstrainedEngine, PluginCall, PluginExecSpec, PluginHost,
    PluginLifecycleOp, PluginSource, PluginSpec, PluginValue, ProcessSummary, ReflexController,
    StateSnapshot, StdioPluginRequest, StdioPluginResponse, SysAdminTool, SyscallExecutor,
    ToolOutput, ToolResult, ToolSafetyClass, MAX_PLUGIN_STATE_BYTES,
};
use pkg_manager::db::normalize_archive_rel_path;
use pkg_manager::ApkPackageManager;
use plugin_registry::PluginRegistry;
use script_engine::{execute_script_tool, ScriptEngine};
use std::collections::BTreeMap;
use std::fs;
use std::os::unix::fs::PermissionsExt as _;
use std::path::{Path, PathBuf};
use std::sync::Arc;
use std::time::{Duration, Instant};
use svc_supervisor::ServiceSupervisor;
use syscall_tools::KernelSyscallExecutor;

#[cfg(test)]
type StdioTestRunner = Arc<
    dyn Fn(&str, &[String], Option<&[u8]>) -> Result<CommandExecOutput, String> + Send + Sync,
>;

pub struct CompositeSyscallExecutor {
    kernel: KernelSyscallExecutor,
    pkg: Arc<ApkPackageManager>,
    supervisor: Arc<ServiceSupervisor>,
    wifi: Arc<WifiManager>,
    script_engine: Arc<ScriptEngine>,
    llm_engine: Arc<dyn LlmConstrainedEngine>,
    reflex: Arc<dyn ReflexController>,
    #[allow(dead_code)]
    plugin_registry: Arc<PluginRegistry>,
    plugin_host: Arc<dyn PluginHost>,
    #[cfg(test)]
    stdio_test_runner: Option<StdioTestRunner>,
}

impl CompositeSyscallExecutor {
    #[allow(dead_code)]
    pub fn new(
        kernel: KernelSyscallExecutor,
        pkg: Arc<ApkPackageManager>,
        supervisor: Arc<ServiceSupervisor>,
        wifi: Arc<WifiManager>,
        script_engine: Arc<ScriptEngine>,
        llm_engine: Arc<dyn LlmConstrainedEngine>,
        reflex: Arc<dyn ReflexController>,
    ) -> Self {
        Self::with_plugin_registry(
            kernel,
            pkg,
            supervisor,
            wifi,
            script_engine,
            llm_engine,
            reflex,
            Arc::new(PluginRegistry::with_core_plugins()),
        )
    }

    #[allow(clippy::too_many_arguments)]
    pub fn with_plugin_registry(
        kernel: KernelSyscallExecutor,
        pkg: Arc<ApkPackageManager>,
        supervisor: Arc<ServiceSupervisor>,
        wifi: Arc<WifiManager>,
        script_engine: Arc<ScriptEngine>,
        llm_engine: Arc<dyn LlmConstrainedEngine>,
        reflex: Arc<dyn ReflexController>,
        plugin_registry: Arc<PluginRegistry>,
    ) -> Self {
        let plugin_host: Arc<dyn PluginHost> = Arc::clone(&plugin_registry) as Arc<dyn PluginHost>;
        Self {
            kernel,
            pkg,
            supervisor,
            wifi,
            script_engine,
            llm_engine,
            reflex,
            plugin_registry,
            plugin_host,
            #[cfg(test)]
            stdio_test_runner: None,
        }
    }

    #[allow(dead_code)]
    pub fn plugin_registry(&self) -> &Arc<PluginRegistry> {
        &self.plugin_registry
    }

    #[cfg(test)]
    #[allow(clippy::too_many_arguments)]
    pub(crate) fn with_test_plugin_host(
        kernel: KernelSyscallExecutor,
        pkg: Arc<ApkPackageManager>,
        supervisor: Arc<ServiceSupervisor>,
        wifi: Arc<WifiManager>,
        script_engine: Arc<ScriptEngine>,
        llm_engine: Arc<dyn LlmConstrainedEngine>,
        reflex: Arc<dyn ReflexController>,
        plugin_host: Arc<dyn PluginHost>,
        stdio_test_runner: Option<StdioTestRunner>,
    ) -> Self {
        Self {
            kernel,
            pkg,
            supervisor,
            wifi,
            script_engine,
            llm_engine,
            reflex,
            plugin_registry: Arc::new(PluginRegistry::new_empty()),
            plugin_host,
            stdio_test_runner,
        }
    }

    fn lookup_enabled_plugin(
        &self,
        plugin: &str,
        args: &BTreeMap<String, PluginValue>,
        claimed_safety: ToolSafetyClass,
    ) -> Result<PluginSpec, String> {
        let spec = self
            .plugin_host
            .get_plugin(plugin)
            .ok_or_else(|| format!("unknown plugin '{plugin}'"))?;
        if !spec.enabled {
            return Err(format!("plugin '{plugin}' is disabled"));
        }
        if matches!(
            spec.source,
            PluginSource::Package {
                sha256_verified: false,
                ..
            }
        ) {
            return Err(format!(
                "plugin '{plugin}' manifest is not SHA-256 verified against pkgdb"
            ));
        }
        if spec.safety != claimed_safety {
            return Err(format!(
                "plugin '{plugin}' safety class mismatch: manifest requires {:?}, call claimed {:?}",
                spec.safety, claimed_safety
            ));
        }
        let call = PluginCall {
            name: plugin.to_string(),
            args: args.clone(),
        };
        spec.validate_call(&call)?;
        Ok(spec)
    }

    fn run_plugin_exec(
        &self,
        plugin_name: &str,
        binary: &str,
        args: &[String],
        stdin_payload: Option<&[u8]>,
        timeout: Duration,
    ) -> Result<CommandExecOutput, String> {
        #[cfg(test)]
        if let Some(ref runner) = self.stdio_test_runner {
            return runner(binary, args, stdin_payload);
        }
        self.supervisor
            .run_plugin_binary(plugin_name, binary, args, stdin_payload, timeout)
    }

    fn execute_invoke_plugin(
        &self,
        plugin: &str,
        args: &BTreeMap<String, PluginValue>,
        claimed_safety: ToolSafetyClass,
    ) -> Result<ToolOutput, String> {
        let spec = self.lookup_enabled_plugin(plugin, args, claimed_safety)?;
        let timeout = Duration::from_millis(spec.timeout_ms);

        match &spec.exec {
            PluginExecSpec::CoreInProcess => Err(format!(
                "plugin '{plugin}' uses CoreInProcess and cannot be invoked via InvokePlugin"
            )),
            PluginExecSpec::Argv {
                binary,
                args_template,
                ..
            } => {
                let expanded = expand_argv_template(&spec, args_template, args)?;
                let out = self
                    .supervisor
                    .run_plugin_binary(&spec.name, binary, &expanded, None, timeout)?;
                if out.timed_out {
                    return Err(format!(
                        "plugin '{}' timed out after {} ms",
                        spec.name, spec.timeout_ms
                    ));
                }
                if out.exit_code != 0 {
                    let detail = if !out.stderr.trim().is_empty() {
                        out.stderr.trim()
                    } else {
                        out.stdout.trim()
                    };
                    return Err(format!(
                        "plugin '{}' exited with code {}: {}",
                        spec.name, out.exit_code, detail
                    ));
                }
                let body = out.stdout.trim_end().to_string();
                let summary: String = body
                    .lines()
                    .next()
                    .unwrap_or("ok")
                    .trim()
                    .chars()
                    .take(160)
                    .collect();
                Ok(ToolOutput::Plugin {
                    plugin: spec.name,
                    summary: if summary.is_empty() {
                        "ok".to_string()
                    } else {
                        summary
                    },
                    body,
                })
            }
            PluginExecSpec::Stdio { binary, .. } => {
                let resp = self.invoke_stdio_op(
                    &spec,
                    binary,
                    PluginLifecycleOp::Execute,
                    args,
                    None,
                    timeout,
                )?;
                if !resp.ok {
                    return Err(resp.error.unwrap_or_else(|| {
                        format!("stdio plugin '{}' returned ok=false", spec.name)
                    }));
                }
                Ok(ToolOutput::Plugin {
                    plugin: spec.name,
                    summary: if resp.summary.trim().is_empty() {
                        "ok".to_string()
                    } else {
                        resp.summary
                    },
                    body: resp.body,
                })
            }
            PluginExecSpec::Script { script_path } => {
                let kv_args = plugin_args_to_script_kv(args);
                let script_tool = SysAdminTool::RunScript {
                    script: script_path.clone(),
                    args: kv_args,
                };
                match execute_script_tool(
                    &self.script_engine,
                    &script_tool,
                    self,
                    self.llm_engine.as_ref(),
                    self.reflex.as_ref(),
                    None,
                ) {
                    Some(res) => res,
                    None => Err(format!(
                        "script plugin '{}' failed to dispatch script '{}'",
                        spec.name, script_path
                    )),
                }
            }
        }
    }

    fn invoke_stdio_op(
        &self,
        spec: &PluginSpec,
        binary: &str,
        op: PluginLifecycleOp,
        args: &BTreeMap<String, PluginValue>,
        state_hex: Option<String>,
        timeout: Duration,
    ) -> Result<StdioPluginResponse, String> {
        let req = StdioPluginRequest {
            op,
            plugin: spec.name.clone(),
            args: args.clone(),
            state_hex,
        };
        let mut payload = serde_json::to_vec(&req)
            .map_err(|e| format!("failed serializing StdioPluginRequest: {e}"))?;
        if payload.len() < MAX_PLUGIN_STATE_BYTES {
            payload.push(b'\n');
        }
        if payload.len() > MAX_PLUGIN_STATE_BYTES {
            return Err(format!(
                "StdioPluginRequest for '{}' exceeds {MAX_PLUGIN_STATE_BYTES} bytes",
                spec.name
            ));
        }

        let op_arg = vec![op.as_arg().to_string()];
        let out = self.run_plugin_exec(&spec.name, binary, &op_arg, Some(&payload), timeout)?;
        if out.timed_out {
            return Err(format!(
                "stdio plugin '{}' ({}) timed out after {} ms",
                spec.name,
                op.as_arg(),
                spec.timeout_ms
            ));
        }

        let trimmed = out.stdout.trim();
        if let Ok(resp) = serde_json::from_str::<StdioPluginResponse>(trimmed) {
            if out.exit_code != 0 && resp.ok {
                return Err(format!(
                    "stdio plugin '{}' ({}) exited with code {} despite ok=true",
                    spec.name,
                    op.as_arg(),
                    out.exit_code
                ));
            }
            return Ok(resp);
        }

        if out.exit_code != 0 {
            let detail = if !out.stderr.trim().is_empty() {
                out.stderr.trim()
            } else {
                trimmed
            };
            return Err(format!(
                "stdio plugin '{}' ({}) exited with code {}: {}",
                spec.name,
                op.as_arg(),
                out.exit_code,
                detail
            ));
        }

        Err(format!(
            "stdio plugin '{}' ({}) returned invalid StdioPluginResponse JSON: {}",
            spec.name,
            op.as_arg(),
            trimmed.chars().take(160).collect::<String>()
        ))
    }

    fn execute_v02_tool(&self, tool: &SysAdminTool) -> Option<Result<ToolOutput, String>> {
        match tool {
            SysAdminTool::SearchPackages { query } => {
                Some(self.pkg.search(query).map(ToolOutput::Packages))
            }
            SysAdminTool::ListInstalledPackages => {
                Some(self.pkg.list_installed().map(ToolOutput::Packages))
            }
            SysAdminTool::InstallPackage { name } => Some(self.pkg.install_package(name).map(|summary| {
                let _ = self.plugin_host.reload_external_plugins();
                ToolOutput::Mutated { summary }
            })),
            SysAdminTool::RemovePackage { name } => Some(self.pkg.remove_package(name).map(|summary| {
                let _ = self.plugin_host.reload_external_plugins();
                ToolOutput::Mutated { summary }
            })),
            SysAdminTool::ListServices => {
                Some(self.supervisor.list_services().map(ToolOutput::Services))
            }
            SysAdminTool::ReadServiceLogs {
                service,
                lines,
                since_sec,
            } => Some(
                self.supervisor
                    .read_logs(service, *lines, *since_sec)
                    .map(ToolOutput::ServiceLogs),
            ),
            SysAdminTool::UpsertService {
                service,
                binary,
                args,
                port,
            } => Some(
                self.supervisor
                    .upsert_service(service, binary, args, *port)
                    .map(|summary| ToolOutput::Mutated { summary }),
            ),
            SysAdminTool::ControlService { service, action } => Some(
                self.supervisor
                    .control_service(service, *action)
                    .map(|summary| ToolOutput::Mutated { summary }),
            ),
            SysAdminTool::RunPackageBinary { binary, args } => Some(
                self.supervisor
                    .run_binary(binary, args)
                    .map(ToolOutput::CommandExec),
            ),
            SysAdminTool::GetWifiStatus => Some(
                self.wifi
                    .status(&self.supervisor)
                    .map(ToolOutput::WifiStatus),
            ),
            SysAdminTool::ScanWifiNetworks => {
                Some(self.wifi.scan(&self.supervisor).map(ToolOutput::WifiScan))
            }
            SysAdminTool::ConnectWifi { ssid, psk } => Some(
                self.wifi
                    .connect(&self.supervisor, ssid, psk.as_deref())
                    .map(|summary| ToolOutput::Mutated { summary }),
            ),
            SysAdminTool::ListScripts | SysAdminTool::RunScript { .. } => execute_script_tool(
                &self.script_engine,
                tool,
                self,
                self.llm_engine.as_ref(),
                self.reflex.as_ref(),
                None,
            ),
            SysAdminTool::InvokePlugin {
                plugin,
                args,
                safety,
            } => Some(self.execute_invoke_plugin(plugin, args, *safety)),
            SysAdminTool::ForEach(spec) => Some(abi_contract::execute_foreach_on_executor(self, spec)),
            _ => None,
        }
    }
}

impl SyscallExecutor for CompositeSyscallExecutor {
    fn execute(&self, tool: &SysAdminTool) -> ToolResult {
        let start = Instant::now();
        if let Err(e) = tool.validate() {
            return ToolResult::failure(tool, start.elapsed().as_micros() as u64, e.to_string());
        }
        if let Some(res) = self.execute_v02_tool(tool) {
            return match res {
                Ok(output) => {
                    ToolResult::success(tool, start.elapsed().as_micros() as u64, output)
                }
                Err(err) => ToolResult::failure(tool, start.elapsed().as_micros() as u64, err),
            };
        }
        self.kernel.execute(tool)
    }

    fn snapshot_before(&self, tool: &SysAdminTool) -> Result<Option<StateSnapshot>, String> {
        tool.validate().map_err(|e| e.to_string())?;
        match tool {
            SysAdminTool::InstallPackage { name } => {
                self.pkg.snapshot_before_install(name).map(Some)
            }
            SysAdminTool::UpsertService { .. } | SysAdminTool::ControlService { .. } => {
                self.supervisor.snapshot_service(tool)
            }
            SysAdminTool::ConnectWifi { .. } => {
                self.wifi.snapshot_before_connect(&self.supervisor).map(Some)
            }
            SysAdminTool::InvokePlugin {
                plugin,
                args,
                safety,
            } => {
                let spec = self.lookup_enabled_plugin(plugin, args, *safety)?;
                if spec.safety != ToolSafetyClass::Reversible {
                    return Ok(None);
                }
                let package = match &spec.source {
                    PluginSource::Package { package, .. } => package.clone(),
                    PluginSource::Core { .. } => "core".to_string(),
                };
                let root_dir = &self.supervisor.config().root_dir;
                let timeout = Duration::from_millis(spec.timeout_ms);

                match &spec.exec {
                    PluginExecSpec::Argv {
                        snapshot_files,
                        probe_service,
                        ..
                    } => {
                        let backed_up_files = backup_snapshot_files(root_dir, snapshot_files)?;
                        Ok(Some(StateSnapshot::ExternalPlugin {
                            plugin: spec.name,
                            package,
                            state_data: Vec::new(),
                            backed_up_files,
                            probe_service: probe_service.clone(),
                        }))
                    }
                    PluginExecSpec::Stdio {
                        binary,
                        snapshot_files,
                        probe_service,
                    } => {
                        let backed_up_files = backup_snapshot_files(root_dir, snapshot_files)?;
                        let resp = self.invoke_stdio_op(
                            &spec,
                            binary,
                            PluginLifecycleOp::Snapshot,
                            args,
                            None,
                            timeout,
                        )?;
                        if !resp.ok {
                            return Err(resp.error.unwrap_or_else(|| {
                                format!("stdio plugin '{}' snapshot returned ok=false", spec.name)
                            }));
                        }
                        let state_data = match resp.state_hex {
                            Some(ref hex) if !hex.is_empty() => {
                                let decoded = decode_hex(hex)?;
                                if decoded.len() > MAX_PLUGIN_STATE_BYTES {
                                    return Err(format!(
                                        "plugin '{}' snapshot state ({} bytes) exceeds {MAX_PLUGIN_STATE_BYTES} bytes",
                                        spec.name,
                                        decoded.len()
                                    ));
                                }
                                decoded
                            }
                            _ => Vec::new(),
                        };
                        Ok(Some(StateSnapshot::ExternalPlugin {
                            plugin: spec.name,
                            package,
                            state_data,
                            backed_up_files,
                            probe_service: probe_service.clone(),
                        }))
                    }
                    PluginExecSpec::CoreInProcess | PluginExecSpec::Script { .. } => Ok(None),
                }
            }
            SysAdminTool::ForEach(spec) => abi_contract::snapshot_foreach_on_executor(self, spec),
            _ => self.kernel.snapshot_before(tool),
        }
    }

    fn restore_snapshot(&self, snapshot: &StateSnapshot) -> Result<String, String> {
        match snapshot {
            StateSnapshot::PackageTransaction { .. } => {
                let msg = self.pkg.restore_transaction(snapshot)?;
                let _ = self.plugin_host.reload_external_plugins();
                Ok(msg)
            }
            StateSnapshot::ServiceSpec { .. } => self.supervisor.restore_service(snapshot),
            StateSnapshot::WifiConnection { .. } => {
                self.wifi.restore_wifi(&self.supervisor, snapshot)
            }
            StateSnapshot::ExternalPlugin {
                plugin,
                state_data,
                backed_up_files,
                ..
            } => {
                let root_dir = &self.supervisor.config().root_dir;
                restore_snapshot_files(root_dir, backed_up_files)?;

                let mut stdio_summary = None;
                if let Some(spec) = self.plugin_host.get_plugin(plugin) {
                    if let PluginExecSpec::Stdio { ref binary, .. } = spec.exec {
                        let timeout = Duration::from_millis(spec.timeout_ms);
                        let state_hex = (!state_data.is_empty()).then(|| encode_hex(state_data));
                        let resp = self.invoke_stdio_op(
                            &spec,
                            binary,
                            PluginLifecycleOp::Restore,
                            &BTreeMap::new(),
                            state_hex,
                            timeout,
                        )?;
                        if !resp.ok {
                            return Err(resp.error.unwrap_or_else(|| {
                                format!("stdio plugin '{plugin}' restore returned ok=false")
                            }));
                        }
                        if !resp.summary.trim().is_empty() {
                            stdio_summary = Some(resp.summary);
                        }
                    }
                }

                Ok(match stdio_summary {
                    Some(msg) => format!(
                        "rolled back external plugin '{plugin}' (restored {} file(s); {msg})",
                        backed_up_files.len()
                    ),
                    None => format!(
                        "rolled back external plugin '{plugin}' (restored {} file(s))",
                        backed_up_files.len()
                    ),
                })
            }
            StateSnapshot::Batch { snapshots } => {
                let mut summaries = Vec::with_capacity(snapshots.len());
                for snap in snapshots.iter().rev() {
                    summaries.push(self.restore_snapshot(snap)?);
                }
                Ok(format!(
                    "batch LIFO rollback ({}): {}",
                    summaries.len(),
                    summaries.join("; ")
                ))
            }
            _ => self.kernel.restore_snapshot(snapshot),
        }
    }

    fn health_probe(&self, snapshot: &StateSnapshot) -> Result<(), String> {
        match snapshot {
            StateSnapshot::PackageTransaction { package_name, .. } => {
                let installed = self.pkg.list_installed()?;
                if installed.iter().any(|p| p.name == *package_name) {
                    Ok(())
                } else {
                    Err(format!(
                        "package '{package_name}' missing from pkgdb after install"
                    ))
                }
            }
            StateSnapshot::ServiceSpec { .. } => self.supervisor.probe_service(snapshot),
            StateSnapshot::WifiConnection { .. } => {
                self.wifi.probe_wifi(&self.supervisor, snapshot)
            }
            StateSnapshot::ExternalPlugin {
                plugin,
                state_data,
                probe_service,
                ..
            } => {
                if let Some(svc) = probe_service {
                    let svc_snap = StateSnapshot::ServiceSpec {
                        service: svc.clone(),
                        previous_spec_json: None,
                        was_running: true,
                        expected_port: None,
                    };
                    self.supervisor.probe_service(&svc_snap)?;
                }

                let spec = self
                    .plugin_host
                    .get_plugin(plugin)
                    .ok_or_else(|| format!("plugin '{plugin}' disappeared before health probe"))?;
                if let PluginExecSpec::Stdio { ref binary, .. } = spec.exec {
                    let timeout = Duration::from_millis(spec.timeout_ms);
                    let state_hex = (!state_data.is_empty()).then(|| encode_hex(state_data));
                    let resp = self.invoke_stdio_op(
                        &spec,
                        binary,
                        PluginLifecycleOp::Probe,
                        &BTreeMap::new(),
                        state_hex,
                        timeout,
                    )?;
                    if !resp.ok {
                        return Err(resp.error.unwrap_or_else(|| {
                            format!("stdio plugin '{plugin}' health probe returned ok=false")
                        }));
                    }
                }
                Ok(())
            }
            StateSnapshot::Batch { snapshots } => {
                for snap in snapshots {
                    self.health_probe(snap)?;
                }
                Ok(())
            }
            _ => self.kernel.health_probe(snapshot),
        }
    }

    fn describe_pid(&self, pid: u32) -> Option<ProcessSummary> {
        self.kernel.describe_pid(pid)
    }

    fn collect_iterable_items(
        &self,
        source: &str,
    ) -> Result<Vec<abi_contract::IterableItem>, String> {
        use abi_contract::{IterableFieldKind, IterableItem, PluginFilter};

        match source {
            "processes" | "net_interfaces" | "ble_bonds" => {
                self.kernel.collect_iterable_items(source)
            }
            "services" => {
                let svcs = self.supervisor.list_services()?;
                Ok(svcs
                    .into_iter()
                    .map(|s| IterableItem {
                        id: s.name.clone(),
                        id_is_int: false,
                        label: format!("{}({},pid={:?},port={:?})", s.name, s.state, s.pid, s.port),
                        fields: BTreeMap::from([
                            ("binary".into(), PluginValue::Str(s.binary)),
                            ("name".into(), PluginValue::Str(s.name)),
                            ("port".into(), PluginValue::Uint(u64::from(s.port.unwrap_or(0)))),
                            ("restart_count".into(), PluginValue::Uint(u64::from(s.restart_count))),
                            ("state".into(), PluginValue::Str(s.state)),
                        ]),
                        protected_from_mutation: false,
                    })
                    .collect())
            }
            "packages" => {
                let pkgs = self.pkg.list_installed()?;
                Ok(pkgs
                    .into_iter()
                    .map(|p| {
                        let prot = p.name == "musl";
                        IterableItem {
                            id: p.name.clone(),
                            id_is_int: false,
                            label: format!("{}-{}", p.name, p.version),
                            fields: BTreeMap::from([
                                ("installed_bytes".into(), PluginValue::Uint(p.installed_bytes)),
                                ("name".into(), PluginValue::Str(p.name)),
                                ("version".into(), PluginValue::Str(p.version)),
                            ]),
                            protected_from_mutation: prot,
                        }
                    })
                    .collect())
            }
            "scripts" => {
                let scripts = self.script_engine.list_scripts()?;
                Ok(scripts
                    .into_iter()
                    .map(|sc| {
                        let trig = sc.trigger.unwrap_or_else(|| "manual".to_string());
                        IterableItem {
                            id: sc.name.clone(),
                            id_is_int: false,
                            label: format!("{}(trigger={},enabled={})", sc.name, trig, sc.enabled),
                            fields: BTreeMap::from([
                                ("enabled".into(), PluginValue::Bool(sc.enabled)),
                                ("name".into(), PluginValue::Str(sc.name)),
                                ("trigger".into(), PluginValue::Str(trig)),
                            ]),
                            protected_from_mutation: false,
                        }
                    })
                    .collect())
            }
            other => {
                let provider = self
                    .plugin_host
                    .list_plugins(PluginFilter::All)
                    .into_iter()
                    .find(|p| {
                        p.enabled
                            && p.iterable_source
                                .as_ref()
                                .is_some_and(|src| src.source_id == other)
                    })
                    .ok_or_else(|| format!("unknown iterable source '{other}'"))?;
                let src_spec = provider.iterable_source.clone().unwrap();
                let out = self.execute_invoke_plugin(
                    &provider.name,
                    &BTreeMap::new(),
                    ToolSafetyClass::ReadOnly,
                )?;
                let body = match out {
                    ToolOutput::Plugin { body, .. } => body,
                    _ => return Ok(Vec::new()),
                };
                let rows: Vec<serde_json::Value> = serde_json::from_str(body.trim())
                    .map_err(|e| format!("iterable source '{other}' must emit JSON array: {e}"))?;
                let mut items = Vec::with_capacity(rows.len());
                for row in rows {
                    let Some(obj) = row.as_object() else {
                        continue;
                    };
                    let mut fields = BTreeMap::new();
                    for (fname, fkind) in &src_spec.fields {
                        if let Some(jv) = obj.get(fname) {
                            let pv = match fkind {
                                IterableFieldKind::Str => jv
                                    .as_str()
                                    .map(|s| PluginValue::Str(s.to_string()))
                                    .unwrap_or_else(|| PluginValue::Str(jv.to_string())),
                                IterableFieldKind::Int => {
                                    PluginValue::Int(jv.as_i64().unwrap_or(0))
                                }
                                IterableFieldKind::Bool => {
                                    PluginValue::Bool(jv.as_bool().unwrap_or(false))
                                }
                            };
                            fields.insert(fname.clone(), pv);
                        }
                    }
                    let Some(id_pv) = fields.get(&src_spec.id_field) else {
                        continue;
                    };
                    let (id_str, id_is_int) = match id_pv {
                        PluginValue::Uint(u) => (u.to_string(), true),
                        PluginValue::Int(n) => (n.to_string(), true),
                        PluginValue::Str(s) => (s.clone(), false),
                        PluginValue::Bool(b) => (b.to_string(), false),
                        PluginValue::StrList(_) => continue,
                    };
                    items.push(IterableItem {
                        label: format!("{}={}", src_spec.id_field, id_str),
                        id: id_str,
                        id_is_int,
                        fields,
                        protected_from_mutation: false,
                    });
                }
                Ok(items)
            }
        }
    }

    fn bind_foreach_call(
        &self,
        source: &str,
        plugin: &str,
        unbound_args: &BTreeMap<String, PluginValue>,
        id_val: PluginValue,
    ) -> Result<SysAdminTool, String> {
        let spec = self
            .plugin_host
            .get_plugin(plugin)
            .ok_or_else(|| format!("unknown plugin '{plugin}' in for_each"))?;
        let bind = spec.iterable_bind.as_ref().ok_or_else(|| {
            format!("plugin '{plugin}' does not declare an iterable_bind")
        })?;
        if bind.source != source {
            return Err(format!(
                "plugin '{plugin}' binds source '{}', not '{source}'",
                bind.source
            ));
        }
        let mut full_args = unbound_args.clone();
        full_args.insert(bind.param.clone(), id_val);
        self.plugin_host.resolve_call(&PluginCall {
            name: plugin.to_string(),
            args: full_args,
        })
    }
}

fn format_scalar_plugin_value(val: &PluginValue) -> Option<String> {
    match val {
        PluginValue::Bool(b) => Some(if *b { "true" } else { "false" }.to_string()),
        PluginValue::Uint(n) => Some(n.to_string()),
        PluginValue::Int(n) => Some(n.to_string()),
        PluginValue::Str(s) => Some(s.clone()),
        PluginValue::StrList(_) => None,
    }
}

fn expand_argv_template(
    spec: &PluginSpec,
    args_template: &[String],
    args: &BTreeMap<String, PluginValue>,
) -> Result<Vec<String>, String> {
    let mut out = Vec::new();
    for tmpl in args_template {
        if let Some(key) = tmpl.strip_prefix("${").and_then(|s| s.strip_suffix('}')) {
            if !key.is_empty() && !key.contains('{') && !key.contains('}') {
                match args.get(key) {
                    Some(PluginValue::StrList(items)) => {
                        for item in items {
                            if item.starts_with('-') {
                                return Err(format!(
                                    "leading '-' disallowed in argv parameter '{key}' for plugin '{}'",
                                    spec.name
                                ));
                            }
                            out.push(item.clone());
                        }
                    }
                    Some(val) => {
                        if let Some(s) = format_scalar_plugin_value(val) {
                            if matches!(val, PluginValue::Str(_)) && s.starts_with('-') {
                                return Err(format!(
                                    "leading '-' disallowed in argv parameter '{key}' for plugin '{}'",
                                    spec.name
                                ));
                            }
                            out.push(s);
                        }
                    }
                    None => {
                        if !spec.params.iter().any(|p| p.name == key) {
                            return Err(format!(
                                "unknown placeholder '${{{key}}}' in args_template for plugin '{}'",
                                spec.name
                            ));
                        }
                    }
                }
                continue;
            }
        }

        if !tmpl.contains("${") {
            out.push(tmpl.clone());
            continue;
        }

        let mut expanded = String::with_capacity(tmpl.len());
        let mut rest = tmpl.as_str();
        while let Some(start) = rest.find("${") {
            expanded.push_str(&rest[..start]);
            let after_open = &rest[start + 2..];
            let Some(end) = after_open.find('}') else {
                return Err(format!(
                    "unclosed placeholder in args_template '{tmpl}' for plugin '{}'",
                    spec.name
                ));
            };
            let key = &after_open[..end];
            match args.get(key) {
                Some(PluginValue::StrList(_)) => {
                    return Err(format!(
                        "list parameter '{key}' cannot be embedded inside template token '{tmpl}'"
                    ));
                }
                Some(val) => {
                    if let Some(s) = format_scalar_plugin_value(val) {
                        expanded.push_str(&s);
                    }
                }
                None => {
                    if !spec.params.iter().any(|p| p.name == key) {
                        return Err(format!(
                            "unknown placeholder '${{{key}}}' in args_template for plugin '{}'",
                            spec.name
                        ));
                    }
                }
            }
            rest = &after_open[end + 1..];
        }
        expanded.push_str(rest);
        out.push(expanded);
    }
    Ok(out)
}

fn plugin_args_to_script_kv(args: &BTreeMap<String, PluginValue>) -> Vec<String> {
    args.iter()
        .map(|(k, v)| {
            let val_s = match v {
                PluginValue::Bool(b) => if *b { "true" } else { "false" }.to_string(),
                PluginValue::Uint(n) => n.to_string(),
                PluginValue::Int(n) => n.to_string(),
                PluginValue::Str(s) => s.clone(),
                PluginValue::StrList(items) => items.join(","),
            };
            format!("{k}={val_s}")
        })
        .collect()
}

fn resolve_snapshot_disk_path(root_dir: &Path, raw_path: &str) -> Result<PathBuf, String> {
    abi_contract::StringConstraint::ManagedFilePath.validate_str(raw_path)?;
    let rel_str = raw_path.trim_start_matches('/');
    let rel_path = normalize_archive_rel_path(Path::new(rel_str))?
        .ok_or_else(|| format!("empty snapshot_file path '{raw_path}'"))?;
    let mut cursor = root_dir.to_path_buf();
    if let Some(parent) = rel_path.parent() {
        for comp in parent.components() {
            if let std::path::Component::Normal(seg) = comp {
                cursor.push(seg);
                if let Ok(meta) = fs::symlink_metadata(&cursor) {
                    if meta.file_type().is_symlink() {
                        return Err(format!(
                            "snapshot_file '{raw_path}' traverses symlink directory '{}'",
                            cursor.display()
                        ));
                    }
                }
            }
        }
    }
    Ok(root_dir.join(rel_path))
}

fn backup_snapshot_files(
    root_dir: &Path,
    snapshot_files: &[String],
) -> Result<Vec<(String, Option<Vec<u8>>, u32)>, String> {
    if snapshot_files.len() > 8 {
        return Err(format!(
            "too many snapshot_files ({} > 8)",
            snapshot_files.len()
        ));
    }
    let mut backups = Vec::with_capacity(snapshot_files.len());
    for raw_path in snapshot_files {
        let disk_path = resolve_snapshot_disk_path(root_dir, raw_path)?;
        match fs::symlink_metadata(&disk_path) {
            Ok(meta) => {
                if !meta.file_type().is_file() {
                    return Err(format!(
                        "snapshot_file '{}' ('{}') is not a regular file",
                        raw_path,
                        disk_path.display()
                    ));
                }
                if meta.len() > abi_contract::MAX_MANAGED_FILE_BYTES as u64 {
                    return Err(format!(
                        "snapshot_file '{}' ({} bytes) exceeds {} byte cap",
                        raw_path,
                        meta.len(),
                        abi_contract::MAX_MANAGED_FILE_BYTES
                    ));
                }
                let bytes = fs::read(&disk_path).map_err(|e| {
                    format!(
                        "failed reading snapshot_file '{}' ('{}'): {e}",
                        raw_path,
                        disk_path.display()
                    )
                })?;
                let mode = meta.permissions().mode() & 0o777;
                backups.push((raw_path.clone(), Some(bytes), mode));
            }
            Err(e) if e.kind() == std::io::ErrorKind::NotFound => {
                backups.push((raw_path.clone(), None, 0o644));
            }
            Err(e) => {
                return Err(format!(
                    "failed inspecting snapshot_file '{}' ('{}'): {e}",
                    raw_path,
                    disk_path.display()
                ));
            }
        }
    }
    Ok(backups)
}

fn restore_snapshot_files(
    root_dir: &Path,
    backed_up_files: &[(String, Option<Vec<u8>>, u32)],
) -> Result<(), String> {
    if backed_up_files.len() > 8 {
        return Err(format!(
            "too many backed_up_files ({} > 8)",
            backed_up_files.len()
        ));
    }
    for (raw_path, prev_bytes, mode) in backed_up_files {
        let disk_path = resolve_snapshot_disk_path(root_dir, raw_path)?;
        if let Ok(meta) = fs::symlink_metadata(&disk_path) {
            if meta.file_type().is_symlink() {
                return Err(format!(
                    "refusing to restore snapshot_file '{raw_path}' over symlink '{}'",
                    disk_path.display()
                ));
            }
        }
        match prev_bytes {
            Some(bytes) => {
                if let Some(parent) = disk_path.parent() {
                    fs::create_dir_all(parent).map_err(|e| {
                        format!(
                            "failed creating parent dir '{}' during plugin restore: {e}",
                            parent.display()
                        )
                    })?;
                }
                let tmp_name = format!(
                    ".{}.svc0-restore.tmp",
                    disk_path
                        .file_name()
                        .and_then(|s| s.to_str())
                        .unwrap_or("file")
                );
                let tmp_path = disk_path.with_file_name(tmp_name);
                fs::write(&tmp_path, bytes).map_err(|e| {
                    format!(
                        "failed writing temp restore file '{}' for '{}': {e}",
                        tmp_path.display(),
                        raw_path
                    )
                })?;
                fs::set_permissions(&tmp_path, fs::Permissions::from_mode(mode & 0o777)).map_err(
                    |e| {
                        let _ = fs::remove_file(&tmp_path);
                        format!(
                            "failed restoring permissions on '{}' ('{}'): {e}",
                            raw_path,
                            tmp_path.display()
                        )
                    },
                )?;
                fs::rename(&tmp_path, &disk_path).map_err(|e| {
                    let _ = fs::remove_file(&tmp_path);
                    format!(
                        "failed atomically renaming restore file '{}' -> '{}': {e}",
                        tmp_path.display(),
                        disk_path.display()
                    )
                })?;
            }
            None => match fs::remove_file(&disk_path) {
                Ok(()) => {}
                Err(e) if e.kind() == std::io::ErrorKind::NotFound => {}
                Err(e) => {
                    return Err(format!(
                        "failed deleting plugin-created file '{}' ('{}') during restore: {e}",
                        raw_path,
                        disk_path.display()
                    ));
                }
            },
        }
    }
    Ok(())
}

fn encode_hex(bytes: &[u8]) -> String {
    const HEX: &[u8; 16] = b"0123456789abcdef";
    let mut out = String::with_capacity(bytes.len() * 2);
    for &b in bytes {
        out.push(HEX[(b >> 4) as usize] as char);
        out.push(HEX[(b & 0x0f) as usize] as char);
    }
    out
}

fn decode_hex(s: &str) -> Result<Vec<u8>, String> {
    let trimmed = s.trim();
    if trimmed.len() % 2 != 0 {
        return Err("odd-length hex string in state_hex".to_string());
    }
    let bytes = trimmed.as_bytes();
    let mut out = Vec::with_capacity(bytes.len() / 2);
    for pair in bytes.chunks_exact(2) {
        let hi = hex_nibble(pair[0])?;
        let lo = hex_nibble(pair[1])?;
        out.push((hi << 4) | lo);
    }
    Ok(out)
}

fn hex_nibble(b: u8) -> Result<u8, String> {
    match b {
        b'0'..=b'9' => Ok(b - b'0'),
        b'a'..=b'f' => Ok(b - b'a' + 10),
        b'A'..=b'F' => Ok(b - b'A' + 10),
        _ => Err(format!("invalid hex digit '{}' in state_hex", b as char)),
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use abi_contract::{
        AgentStepOutcome, ConversationTurn, GuardedExecutionOutcome, KernelEvent,
        LlmInferenceOutcome, ModelRuntimeInfo, ParamType, PluginFilter, PluginParamSpec,
        StringConstraint,
    };
    use kernel_reflex::EpollReflexController;
    use pkg_manager::repo_builder::{build_signed_repo, SyntheticApkSpec};
    use pkg_manager::ApkConfig;
    use script_engine::ScriptEngineConfig;
    use std::sync::atomic::{AtomicUsize, Ordering};
    use std::sync::RwLock;
    use std::time::{SystemTime, UNIX_EPOCH};
    use svc_supervisor::SupervisorConfig;

    struct DummyLlm;
    impl LlmConstrainedEngine for DummyLlm {
        fn infer_tool(&self, _: &str, _: &[KernelEvent]) -> Result<LlmInferenceOutcome, String> {
            Err("unused".into())
        }
        fn model_info(&self) -> ModelRuntimeInfo {
            ModelRuntimeInfo {
                loaded: false,
                arch: "dummy".into(),
                model_path: String::new(),
                quantized_format: String::new(),
                pinned_idle_cpus: Vec::new(),
                system_kv_tokens: 0,
            }
        }
        fn infer_agent_step(
            &self,
            _: &[ConversationTurn],
            _: &[KernelEvent],
            _: usize,
        ) -> Result<AgentStepOutcome, String> {
            Err("unused".into())
        }
    }

    struct MockPluginHost {
        specs: RwLock<Vec<PluginSpec>>,
        reload_calls: AtomicUsize,
    }

    impl MockPluginHost {
        fn new(specs: Vec<PluginSpec>) -> Self {
            Self {
                specs: RwLock::new(specs),
                reload_calls: AtomicUsize::new(0),
            }
        }
    }

    impl PluginHost for MockPluginHost {
        fn list_plugins(&self, _: PluginFilter) -> Vec<PluginSpec> {
            self.specs.read().unwrap().clone()
        }
        fn get_plugin(&self, name: &str) -> Option<PluginSpec> {
            self.specs
                .read()
                .unwrap()
                .iter()
                .find(|s| s.name == name)
                .cloned()
        }
        fn resolve_tier0_alias(&self, bang_cmd: &str) -> Option<PluginSpec> {
            self.specs
                .read()
                .unwrap()
                .iter()
                .find(|s| s.enabled && s.tier0_alias.as_deref() == Some(bang_cmd))
                .cloned()
        }
        fn set_plugin_enabled(&self, name: &str, enabled: bool) -> Result<PluginSpec, String> {
            let mut g = self.specs.write().unwrap();
            let s = g
                .iter_mut()
                .find(|s| s.name == name)
                .ok_or_else(|| format!("missing '{name}'"))?;
            s.enabled = enabled;
            Ok(s.clone())
        }
        fn reload_external_plugins(&self) -> Result<usize, String> {
            self.reload_calls.fetch_add(1, Ordering::SeqCst);
            Ok(self.specs.read().unwrap().len())
        }
        fn retrieve_top_k(
            &self,
            _: &str,
            _: &[ConversationTurn],
            _: &[KernelEvent],
            k: usize,
        ) -> Vec<PluginSpec> {
            self.specs.read().unwrap().iter().take(k).cloned().collect()
        }
        fn resolve_call(&self, call: &PluginCall) -> Result<SysAdminTool, String> {
            let spec = self.get_plugin(&call.name).ok_or("missing")?;
            spec.validate_call(call)?;
            SysAdminTool::from_plugin_call(call, Some(spec.safety))
        }
    }

    fn temp_sandbox(prefix: &str) -> PathBuf {
        let nanos = SystemTime::now()
            .duration_since(UNIX_EPOCH)
            .unwrap()
            .as_nanos();
        let dir = std::env::temp_dir().join(format!(
            "svc0-pid1-exec-{prefix}-{}-{nanos}",
            std::process::id()
        ));
        fs::create_dir_all(&dir).unwrap();
        dir
    }

    fn make_executor(
        root: &Path,
        plugin_host: Arc<dyn PluginHost>,
        stdio_runner: Option<StdioTestRunner>,
    ) -> (CompositeSyscallExecutor, Arc<EpollReflexController>) {
        let pkg = Arc::new(ApkPackageManager::new(ApkConfig {
            root_dir: root.to_path_buf(),
            cache_dir: root.join("var/cache/apk"),
            db_path: root.join("var/lib/svc0/pkgdb.json"),
            arch: "x86_64".to_string(),
            repositories: Vec::new(),
            extra_keys_dir: Some(root.join("etc/apk/keys")),
            allow_untrusted: false,
        }));
        let sup = Arc::new(ServiceSupervisor::new(SupervisorConfig {
            root_dir: root.to_path_buf(),
            services_dir: root.join("etc/svc0/services"),
            cgroup_root: root.join("cgroup"),
            search_dirs: vec![
                root.join("usr/bin"),
                root.join("usr/libexec/svc0/plugins"),
            ],
            verifier: None,
            ..SupervisorConfig::default()
        }));
        let wifi = Arc::new(WifiManager::new());
        let script_engine = Arc::new(ScriptEngine::new(ScriptEngineConfig {
            root_dir: root.to_path_buf(),
        }));
        let llm: Arc<dyn LlmConstrainedEngine> = Arc::new(DummyLlm);
        let reflex = Arc::new(EpollReflexController::new());
        let reflex_trait: Arc<dyn ReflexController> = reflex.clone();

        let exec = CompositeSyscallExecutor::with_test_plugin_host(
            KernelSyscallExecutor::new(),
            pkg,
            sup,
            wifi,
            script_engine,
            llm,
            reflex_trait,
            plugin_host,
            stdio_runner,
        );
        (exec, reflex)
    }

    #[test]
    fn argv_reversible_plugin_snapshot_failed_probe_auto_restores() {
        let root = temp_sandbox("argv-rollback");
        let bin_dir = root.join("usr/libexec/svc0/plugins");
        let etc_dir = root.join("etc/svc0");
        fs::create_dir_all(&bin_dir).unwrap();
        fs::create_dir_all(&etc_dir).unwrap();

        let cp_src = ["/bin/cp", "/usr/bin/cp"]
            .into_iter()
            .map(Path::new)
            .find(|p| p.exists())
            .expect("host cp binary");
        let plugin_cp = bin_dir.join("copy_cfg");
        fs::copy(cp_src, &plugin_cp).unwrap();
        fs::set_permissions(&plugin_cp, fs::Permissions::from_mode(0o755)).unwrap();

        let src_cfg = etc_dir.join("new.conf");
        let dst_cfg = etc_dir.join("live.conf");
        fs::write(&src_cfg, b"mode=broken\n").unwrap();
        fs::write(&dst_cfg, b"mode=healthy\n").unwrap();
        fs::set_permissions(&dst_cfg, fs::Permissions::from_mode(0o640)).unwrap();

        let spec = PluginSpec {
            name: "apply_cfg".to_string(),
            summary: "Copy config into place with service health probe".to_string(),
            keywords: vec!["config".into()],
            safety: ToolSafetyClass::Reversible,
            params: vec![
                PluginParamSpec {
                    name: "src".into(),
                    ty: ParamType::Str {
                        constraint: StringConstraint::SafeToken { max_len: 128 },
                    },
                    required: true,
                    description: "Source path".into(),
                },
                PluginParamSpec {
                    name: "dst".into(),
                    ty: ParamType::Str {
                        constraint: StringConstraint::SafeToken { max_len: 128 },
                    },
                    required: true,
                    description: "Dest path".into(),
                },
            ],
            tier0_alias: None,
            timeout_ms: 3000,
            enabled: true,
            source: PluginSource::Package {
                package: "svc0-plugin-cfg".into(),
                manifest_path: "/usr/lib/svc0/plugins/apply_cfg.plugin".into(),
                sha256_verified: true,
            },
            exec: PluginExecSpec::Argv {
                binary: "/usr/libexec/svc0/plugins/copy_cfg".into(),
                args_template: vec!["${src}".into(), "${dst}".into()],
                snapshot_files: vec!["/etc/svc0/live.conf".into()],
                probe_service: Some("missing-health-svc".into()),
            },
            iterable_source: None,
            iterable_bind: None,
        };

        let host = Arc::new(MockPluginHost::new(vec![spec]));
        let (exec, reflex) = make_executor(&root, host, None);

        let mut args = BTreeMap::new();
        args.insert(
            "src".into(),
            PluginValue::Str(src_cfg.to_string_lossy().into_owned()),
        );
        args.insert(
            "dst".into(),
            PluginValue::Str(dst_cfg.to_string_lossy().into_owned()),
        );
        let tool = SysAdminTool::InvokePlugin {
            plugin: "apply_cfg".into(),
            args,
            safety: ToolSafetyClass::Reversible,
        };

        let outcome = reflex.execute_guarded(&tool, &exec, false);
        match outcome {
            GuardedExecutionOutcome::RolledBack {
                attempted,
                probe_error,
                restored_summary,
            } => {
                assert!(attempted.ok);
                assert!(probe_error.contains("missing-health-svc"));
                assert!(restored_summary.contains("apply_cfg"));
            }
            other => panic!("expected RolledBack outcome, got {other:?}"),
        }

        // Verify live.conf bytes + POSIX mode were automatically restored!
        assert_eq!(fs::read(&dst_cfg).unwrap(), b"mode=healthy\n");
        assert_eq!(
            fs::symlink_metadata(&dst_cfg).unwrap().permissions().mode() & 0o777,
            0o640
        );

        let _ = fs::remove_dir_all(&root);
    }

    #[test]
    fn stdio_reversible_plugin_snapshot_failed_probe_auto_restores() {
        let root = temp_sandbox("stdio-rollback");
        let etc_dir = root.join("etc/svc0");
        fs::create_dir_all(&etc_dir).unwrap();
        let kv_file = etc_dir.join("kv.json");
        fs::write(&kv_file, br#"{"k":"old"}"#).unwrap();

        let spec = PluginSpec {
            name: "kv_put".to_string(),
            summary: "Store key-value pair atomically".to_string(),
            keywords: vec!["kv".into()],
            safety: ToolSafetyClass::Reversible,
            params: vec![
                PluginParamSpec {
                    name: "key".into(),
                    ty: ParamType::Str {
                        constraint: StringConstraint::Identifier {
                            max_len: 32,
                            allow_dot_plus: false,
                            exclude_shells: true,
                            require_alpha_start: false,
                        },
                    },
                    required: true,
                    description: String::new(),
                },
                PluginParamSpec {
                    name: "value".into(),
                    ty: ParamType::Str {
                        constraint: StringConstraint::SafeToken { max_len: 64 },
                    },
                    required: true,
                    description: String::new(),
                },
            ],
            tier0_alias: Some("!kvput".into()),
            timeout_ms: 3000,
            enabled: true,
            source: PluginSource::Package {
                package: "svc0-plugin-kv".into(),
                manifest_path: "/usr/lib/svc0/plugins/kv_put.plugin".into(),
                sha256_verified: true,
            },
            exec: PluginExecSpec::Stdio {
                binary: "/usr/libexec/svc0/plugins/kv_put".into(),
                snapshot_files: vec!["/etc/svc0/kv.json".into()],
                probe_service: None,
            },
            iterable_source: None,
            iterable_bind: None,
        };

        let kv_file_for_runner = kv_file.clone();
        let restore_called = Arc::new(AtomicUsize::new(0));
        let restore_called_clone = Arc::clone(&restore_called);

        let runner: StdioTestRunner = Arc::new(move |binary, args, stdin_bytes| {
            assert_eq!(binary, "/usr/libexec/svc0/plugins/kv_put");
            let req: StdioPluginRequest =
                serde_json::from_slice(stdin_bytes.expect("stdin JSON")).expect("parse request");
            let op_arg = args.first().map(String::as_str).unwrap_or("");
            assert_eq!(req.op.as_arg(), op_arg);

            let resp = match req.op {
                PluginLifecycleOp::Snapshot => StdioPluginResponse {
                    ok: true,
                    summary: "captured kv snapshot".into(),
                    body: String::new(),
                    state_hex: Some(encode_hex(b"prior-token-state")),
                    error: None,
                },
                PluginLifecycleOp::Execute => {
                    fs::write(&kv_file_for_runner, br#"{"k":"bad_value"}"#).unwrap();
                    StdioPluginResponse {
                        ok: true,
                        summary: "wrote key k".into(),
                        body: r#"{"k":"bad_value"}"#.into(),
                        state_hex: None,
                        error: None,
                    }
                }
                PluginLifecycleOp::Probe => {
                    assert_eq!(
                        req.state_hex.as_deref(),
                        Some(encode_hex(b"prior-token-state").as_str())
                    );
                    StdioPluginResponse {
                        ok: false,
                        summary: String::new(),
                        body: String::new(),
                        state_hex: None,
                        error: Some("kv integrity check failed".into()),
                    }
                }
                PluginLifecycleOp::Restore => {
                    assert_eq!(
                        req.state_hex.as_deref(),
                        Some(encode_hex(b"prior-token-state").as_str())
                    );
                    restore_called_clone.fetch_add(1, Ordering::SeqCst);
                    StdioPluginResponse {
                        ok: true,
                        summary: "restored kv state".into(),
                        body: String::new(),
                        state_hex: None,
                        error: None,
                    }
                }
            };

            Ok(CommandExecOutput {
                binary: binary.to_string(),
                args: args.to_vec(),
                exit_code: 0,
                stdout: serde_json::to_string(&resp).unwrap(),
                stderr: String::new(),
                timed_out: false,
            })
        });

        let host = Arc::new(MockPluginHost::new(vec![spec]));
        let (exec, reflex) = make_executor(&root, host, Some(runner));

        let mut args = BTreeMap::new();
        args.insert("key".into(), PluginValue::Str("k".into()));
        args.insert("value".into(), PluginValue::Str("bad_value".into()));
        let tool = SysAdminTool::InvokePlugin {
            plugin: "kv_put".into(),
            args,
            safety: ToolSafetyClass::Reversible,
        };

        match reflex.execute_guarded(&tool, &exec, false) {
            GuardedExecutionOutcome::RolledBack {
                attempted,
                probe_error,
                restored_summary,
            } => {
                assert!(attempted.ok);
                assert!(probe_error.contains("kv integrity check failed"));
                assert!(restored_summary.contains("restored kv state"));
            }
            other => panic!("expected RolledBack outcome, got {other:?}"),
        }

        assert_eq!(restore_called.load(Ordering::SeqCst), 1);
        assert_eq!(fs::read(&kv_file).unwrap(), br#"{"k":"old"}"#);

        let _ = fs::remove_dir_all(&root);
    }

    #[test]
    fn install_remove_and_rollback_trigger_plugin_hot_reload() {
        let root = temp_sandbox("hot-reload");
        let repo_root = root.join("repo");
        let keys_dir = root.join("etc/apk/keys");
        fs::create_dir_all(&keys_dir).unwrap();

        let specs = vec![SyntheticApkSpec::new("hello-plug", "1.0-r0")
            .with_file("etc/hello.txt", b"hi\n".to_vec(), 0o644)];
        let (key_name, pub_pem) = build_signed_repo(&repo_root, "x86_64", &specs).unwrap();
        fs::write(keys_dir.join(key_name), pub_pem).unwrap();
        fs::write(
            root.join("etc/apk/repositories"),
            format!("file://{}\n", repo_root.display()),
        )
        .unwrap();

        let host = Arc::new(MockPluginHost::new(Vec::new()));
        let (exec, _reflex) = make_executor(&root, host.clone(), None);

        let install = SysAdminTool::InstallPackage {
            name: "hello-plug".into(),
        };
        let snap = exec.snapshot_before(&install).unwrap().unwrap();
        let res = exec.execute(&install);
        assert!(res.ok, "install failed: {:?}", res.error);
        assert_eq!(host.reload_calls.load(Ordering::SeqCst), 1);

        exec.restore_snapshot(&snap).unwrap();
        assert_eq!(host.reload_calls.load(Ordering::SeqCst), 2);

        assert!(exec.execute(&install).ok);
        assert_eq!(host.reload_calls.load(Ordering::SeqCst), 3);

        let remove = SysAdminTool::RemovePackage {
            name: "hello-plug".into(),
        };
        assert!(exec.execute(&remove).ok);
        assert_eq!(host.reload_calls.load(Ordering::SeqCst), 4);

        let _ = fs::remove_dir_all(&root);
    }
}

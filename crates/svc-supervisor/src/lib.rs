//! Zero-shell direct-`execve` process and `cgroup v2` service supervisor (`crates/svc-supervisor`).
//!
//! Spawns verified installed ELF binaries via `fork()` + `execve(path, argv, envp)` (never a shell),
//! isolates daemons inside `/sys/fs/cgroup/svc0.slice/<service>`, captures ring-buffered logs,
//! persists service specs on `/data` (`/etc/svc0/services`), and runs liveness + TCP health probes
//! for `/dev/watchdog` automatic rollback integration.

mod cgroup;
mod config;
mod exec;

#[cfg(test)]
mod tests;

pub use config::{BinaryVerifier, ServiceSpecFile, SupervisorConfig};

use abi_contract::{
    CommandExecOutput, ServiceAction, ServiceLogOutput, ServiceSummary, StateSnapshot,
    SysAdminTool, MAX_SERVICE_LOG_LINES,
};
use cgroup::{
    poll_child_state, read_service_memory_kib, stop_child_gracefully, ChildWaitState,
};
use config::{validate_binary_and_args, validate_service_name};
use exec::{
    execve_verified, resolve_verified_binary, run_oneshot_binary, run_plugin_oneshot,
    spawn_ring_log_reader,
};
use std::collections::{BTreeMap, VecDeque};
use std::fs;
use std::io;
use std::net::{SocketAddr, TcpStream};
use std::path::PathBuf;
use std::sync::{Arc, Mutex};
use std::thread;
use std::time::{Duration, Instant};

const STOP_GRACE_PERIOD: Duration = Duration::from_millis(250);
const PROBE_TCP_ATTEMPTS: usize = 12;
const PROBE_TCP_TIMEOUT: Duration = Duration::from_millis(50);
const PROBE_TCP_INTERVAL: Duration = Duration::from_millis(50);

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
struct RunningInstance {
    pid: u32,
    starttime: Option<u64>,
}

#[derive(Debug)]
struct ManagedService {
    spec: ServiceSpecFile,
    running: Option<RunningInstance>,
    last_exit_code: Option<i32>,
    restart_count: u32,
    logs: Arc<Mutex<VecDeque<(Instant, String)>>>,
}

impl ManagedService {
    fn new_from_spec(spec: ServiceSpecFile) -> Self {
        Self {
            spec,
            running: None,
            last_exit_code: None,
            restart_count: 0,
            logs: Arc::new(Mutex::new(VecDeque::new())),
        }
    }

    fn refresh_state(&mut self) {
        if let Some(inst) = self.running {
            if let ChildWaitState::Exited(code) = poll_child_state(inst.pid, inst.starttime) {
                self.running = None;
                self.last_exit_code = Some(code);
            }
        }
    }

    fn state_label(&self) -> &'static str {
        if self.running.is_some() {
            "running"
        } else if !self.spec.enabled {
            "stopped"
        } else {
            match self.last_exit_code {
                Some(0) => "exited",
                Some(_) => "failed",
                None => "stopped",
            }
        }
    }
}

/// Zero-shell process and `cgroup v2` daemon supervisor.
#[derive(Debug)]
pub struct ServiceSupervisor {
    config: SupervisorConfig,
    services: Mutex<BTreeMap<String, ManagedService>>,
}

impl Default for ServiceSupervisor {
    fn default() -> Self {
        Self::new(SupervisorConfig::default())
    }
}

impl Drop for ServiceSupervisor {
    fn drop(&mut self) {
        self.stop_all();
    }
}

impl ServiceSupervisor {
    /// Construct a [`ServiceSupervisor`] and load persisted `<service>.json` specs from `config.services_dir`.
    pub fn new(config: SupervisorConfig) -> Self {
        let mut loaded = BTreeMap::new();
        if let Ok(entries) = fs::read_dir(&config.services_dir) {
            for entry in entries.flatten() {
                let path = entry.path();
                let Some(fname) = path.file_name().and_then(|s| s.to_str()) else {
                    continue;
                };
                if fname.starts_with('.') || !fname.ends_with(".json") {
                    continue;
                }
                let Ok(raw) = fs::read_to_string(&path) else {
                    continue;
                };
                let Ok(spec) = serde_json::from_str::<ServiceSpecFile>(&raw) else {
                    continue;
                };
                if validate_service_name(&spec.service).is_err()
                    || validate_binary_and_args(&spec.binary, &spec.args).is_err()
                    || spec.port == Some(0)
                {
                    continue;
                }
                loaded.insert(spec.service.clone(), ManagedService::new_from_spec(spec));
            }
        }

        Self {
            config,
            services: Mutex::new(loaded),
        }
    }

    /// Return supervisor configuration.
    pub fn config(&self) -> &SupervisorConfig {
        &self.config
    }

    fn spec_path(&self, service: &str) -> PathBuf {
        self.config.services_dir.join(format!("{service}.json"))
    }

    fn write_spec_file(&self, spec: &ServiceSpecFile) -> Result<(), String> {
        fs::create_dir_all(&self.config.services_dir).map_err(|e| {
            format!(
                "failed to create services_dir '{}': {e}",
                self.config.services_dir.display()
            )
        })?;
        let json = serde_json::to_string_pretty(spec)
            .map_err(|e| format!("failed to serialize service spec '{}': {e}", spec.service))?;
        let tmp_path = self
            .config
            .services_dir
            .join(format!(".{}.json.tmp", spec.service));
        let dst_path = self.spec_path(&spec.service);
        fs::write(&tmp_path, json.as_bytes()).map_err(|e| {
            format!(
                "failed to write temporary spec '{}': {e}",
                tmp_path.display()
            )
        })?;
        fs::rename(&tmp_path, &dst_path).map_err(|e| {
            let _ = fs::remove_file(&tmp_path);
            format!(
                "failed to commit service spec '{}': {e}",
                dst_path.display()
            )
        })
    }

    fn remove_spec_file(&self, service: &str) -> Result<(), String> {
        let path = self.spec_path(service);
        match fs::remove_file(&path) {
            Ok(()) => Ok(()),
            Err(e) if e.kind() == io::ErrorKind::NotFound => Ok(()),
            Err(e) => Err(format!(
                "failed to delete service spec '{}': {e}",
                path.display()
            )),
        }
    }

    fn spawn_into_entry(&self, entry: &mut ManagedService) -> Result<u32, String> {
        let child = execve_verified(
            &self.config,
            Some(&entry.spec.service),
            &entry.spec.binary,
            &entry.spec.args,
        )?;
        spawn_ring_log_reader(child.stdout_pipe, "[stdout]", Arc::clone(&entry.logs));
        spawn_ring_log_reader(child.stderr_pipe, "[stderr]", Arc::clone(&entry.logs));
        let pid = child.pid;
        entry.running = Some(RunningInstance {
            pid,
            starttime: child.starttime,
        });
        entry.last_exit_code = None;
        Ok(pid)
    }

    /// List all registered services with live PIDs, states, and cgroup/RSS memory usage.
    pub fn list_services(&self) -> Result<Vec<ServiceSummary>, String> {
        let mut guard = self
            .services
            .lock()
            .map_err(|_| "service supervisor mutex poisoned".to_string())?;
        let mut summaries = Vec::with_capacity(guard.len());
        for (name, entry) in guard.iter_mut() {
            entry.refresh_state();
            let (pid, memory_kib) = match entry.running {
                Some(inst) => (
                    Some(inst.pid),
                    read_service_memory_kib(&self.config, name, inst.pid, inst.starttime),
                ),
                None => (None, 0),
            };
            summaries.push(ServiceSummary {
                name: name.clone(),
                state: entry.state_label().to_string(),
                pid,
                binary: entry.spec.binary.clone(),
                args: entry.spec.args.clone(),
                port: entry.spec.port,
                memory_kib,
                restart_count: entry.restart_count,
            });
        }
        Ok(summaries)
    }

    /// Read recent ring-buffered stdout/stderr lines for `service` (capped at [`MAX_SERVICE_LOG_LINES`]).
    pub fn read_logs(
        &self,
        service: &str,
        lines: Option<usize>,
        since_sec: Option<u32>,
    ) -> Result<ServiceLogOutput, String> {
        validate_service_name(service)?;
        let logs_arc = {
            let mut guard = self
                .services
                .lock()
                .map_err(|_| "service supervisor mutex poisoned".to_string())?;
            let entry = guard
                .get_mut(service)
                .ok_or_else(|| format!("service '{service}' not found"))?;
            entry.refresh_state();
            Arc::clone(&entry.logs)
        };

        let limit = lines
            .unwrap_or(MAX_SERVICE_LOG_LINES)
            .min(MAX_SERVICE_LOG_LINES);
        let max_age = since_sec.map(|sec| Duration::from_secs(u64::from(sec)));
        let ring = logs_arc
            .lock()
            .map_err(|_| "service log ring mutex poisoned".to_string())?;
        let filtered: Vec<String> = ring
            .iter()
            .filter(|(ts, _)| max_age.is_none_or(|win| ts.elapsed() <= win))
            .map(|(_, line)| line.clone())
            .collect();
        let skip = filtered.len().saturating_sub(limit);
        let collected = filtered.into_iter().skip(skip).collect();

        Ok(ServiceLogOutput {
            service: service.to_string(),
            lines: collected,
        })
    }

    /// Capture pre-mutation [`StateSnapshot::ServiceSpec`] before `UpsertService` or
    /// `ControlService { Start | Restart }`.
    pub fn snapshot_service(&self, tool: &SysAdminTool) -> Result<Option<StateSnapshot>, String> {
        match tool {
            SysAdminTool::UpsertService {
                service,
                binary,
                args,
                port,
            } => {
                validate_service_name(service)?;
                validate_binary_and_args(binary, args)?;
                if *port == Some(0) {
                    return Err("invalid TCP health-probe port 0".to_string());
                }
                let mut guard = self
                    .services
                    .lock()
                    .map_err(|_| "service supervisor mutex poisoned".to_string())?;
                if let Some(entry) = guard.get_mut(service) {
                    entry.refresh_state();
                    let was_running = entry.running.is_some();
                    let previous_spec_json = fs::read_to_string(self.spec_path(service))
                        .ok()
                        .or_else(|| serde_json::to_string_pretty(&entry.spec).ok());
                    Ok(Some(StateSnapshot::ServiceSpec {
                        service: service.clone(),
                        previous_spec_json,
                        was_running,
                        expected_port: *port,
                    }))
                } else {
                    let previous_spec_json = fs::read_to_string(self.spec_path(service)).ok();
                    Ok(Some(StateSnapshot::ServiceSpec {
                        service: service.clone(),
                        previous_spec_json,
                        was_running: false,
                        expected_port: *port,
                    }))
                }
            }
            SysAdminTool::ControlService {
                service,
                action: ServiceAction::Start | ServiceAction::Restart,
            } => {
                validate_service_name(service)?;
                let mut guard = self
                    .services
                    .lock()
                    .map_err(|_| "service supervisor mutex poisoned".to_string())?;
                let entry = guard
                    .get_mut(service)
                    .ok_or_else(|| format!("service '{service}' not found"))?;
                entry.refresh_state();
                let was_running = entry.running.is_some();
                let previous_spec_json = fs::read_to_string(self.spec_path(service))
                    .ok()
                    .or_else(|| serde_json::to_string_pretty(&entry.spec).ok());
                Ok(Some(StateSnapshot::ServiceSpec {
                    service: service.clone(),
                    previous_spec_json,
                    was_running,
                    expected_port: entry.spec.port,
                }))
            }
            _ => Ok(None),
        }
    }

    /// Register or update a supervised service, persist its spec (`enabled: true`), and start it.
    pub fn upsert_service(
        &self,
        service: &str,
        binary: &str,
        args: &[String],
        port: Option<u16>,
    ) -> Result<String, String> {
        validate_service_name(service)?;
        if port == Some(0) {
            return Err("invalid TCP health-probe port 0".to_string());
        }
        // Verify candidate binary before stopping any healthy existing instance.
        let _ = resolve_verified_binary(&self.config, binary, args)?;

        let spec = ServiceSpecFile {
            service: service.to_string(),
            binary: binary.to_string(),
            args: args.to_vec(),
            port,
            enabled: true,
        };

        let mut guard = self
            .services
            .lock()
            .map_err(|_| "service supervisor mutex poisoned".to_string())?;

        if let Some(existing) = guard.get_mut(service) {
            if let Some(inst) = existing.running.take() {
                stop_child_gracefully(inst.pid, inst.starttime, STOP_GRACE_PERIOD);
            }
        }

        self.write_spec_file(&spec)?;

        let entry = guard
            .entry(service.to_string())
            .or_insert_with(|| ManagedService::new_from_spec(spec.clone()));
        entry.spec = spec;
        if let Ok(mut ring) = entry.logs.lock() {
            ring.clear();
        }

        let pid = self.spawn_into_entry(entry)?;
        Ok(format!(
            "service '{service}' started (pid={pid}, binary={binary}, port={port:?})"
        ))
    }

    /// Start, stop, or restart a registered service.
    pub fn control_service(&self, service: &str, action: ServiceAction) -> Result<String, String> {
        validate_service_name(service)?;
        let mut guard = self
            .services
            .lock()
            .map_err(|_| "service supervisor mutex poisoned".to_string())?;
        let entry = guard
            .get_mut(service)
            .ok_or_else(|| format!("service '{service}' not found"))?;
        entry.refresh_state();

        match action {
            ServiceAction::Start => {
                entry.spec.enabled = true;
                self.write_spec_file(&entry.spec)?;
                if let Some(inst) = entry.running {
                    return Ok(format!(
                        "service '{service}' already running (pid={})",
                        inst.pid
                    ));
                }
                let pid = self.spawn_into_entry(entry)?;
                Ok(format!("service '{service}' started (pid={pid})"))
            }
            ServiceAction::Stop => {
                entry.spec.enabled = false;
                self.write_spec_file(&entry.spec)?;
                if let Some(inst) = entry.running.take() {
                    stop_child_gracefully(inst.pid, inst.starttime, STOP_GRACE_PERIOD);
                }
                entry.last_exit_code = None;
                Ok(format!("service '{service}' stopped"))
            }
            ServiceAction::Restart => {
                let _ = resolve_verified_binary(&self.config, &entry.spec.binary, &entry.spec.args)?;
                if let Some(inst) = entry.running.take() {
                    stop_child_gracefully(inst.pid, inst.starttime, STOP_GRACE_PERIOD);
                }
                entry.spec.enabled = true;
                self.write_spec_file(&entry.spec)?;
                let pid = self.spawn_into_entry(entry)?;
                entry.restart_count = entry.restart_count.saturating_add(1);
                Ok(format!(
                    "service '{service}' restarted (pid={pid}, restarts={})",
                    entry.restart_count
                ))
            }
        }
    }

    /// Roll back a failed service mutation from a [`StateSnapshot::ServiceSpec`].
    pub fn restore_service(&self, snapshot: &StateSnapshot) -> Result<String, String> {
        let StateSnapshot::ServiceSpec {
            service,
            previous_spec_json,
            was_running,
            ..
        } = snapshot
        else {
            return Err("restore_service requires StateSnapshot::ServiceSpec".to_string());
        };

        validate_service_name(service)?;
        let mut guard = self
            .services
            .lock()
            .map_err(|_| "service supervisor mutex poisoned".to_string())?;

        if let Some(entry) = guard.get_mut(service) {
            if let Some(inst) = entry.running.take() {
                stop_child_gracefully(inst.pid, inst.starttime, STOP_GRACE_PERIOD);
            }
        }

        match previous_spec_json {
            None => {
                self.remove_spec_file(service)?;
                guard.remove(service);
                Ok(format!(
                    "rolled back service '{service}': stopped failed instance and deleted spec"
                ))
            }
            Some(raw_json) => {
                let mut prev_spec: ServiceSpecFile = serde_json::from_str(raw_json)
                    .map_err(|e| format!("failed to parse previous spec for '{service}': {e}"))?;
                if *was_running {
                    prev_spec.enabled = true;
                }
                self.write_spec_file(&prev_spec)?;

                let entry = guard
                    .entry(service.clone())
                    .or_insert_with(|| ManagedService::new_from_spec(prev_spec.clone()));
                entry.spec = prev_spec;
                entry.running = None;
                entry.last_exit_code = None;
                if let Ok(mut ring) = entry.logs.lock() {
                    ring.clear();
                }

                if *was_running {
                    let pid = self.spawn_into_entry(entry)?;
                    entry.restart_count = entry.restart_count.saturating_add(1);
                    Ok(format!(
                        "rolled back service '{service}': restored previous spec and restarted (pid={pid})"
                    ))
                } else {
                    Ok(format!(
                        "rolled back service '{service}': restored previous spec (stopped)"
                    ))
                }
            }
        }
    }

    fn inspect_probe_target(
        &self,
        service: &str,
    ) -> Result<(bool, Option<u16>, Arc<Mutex<VecDeque<(Instant, String)>>>), String> {
        let mut guard = self
            .services
            .lock()
            .map_err(|_| "service supervisor mutex poisoned".to_string())?;
        let entry = guard
            .get_mut(service)
            .ok_or_else(|| format!("service '{service}' not registered"))?;
        entry.refresh_state();
        Ok((
            entry.running.is_some(),
            entry.spec.port,
            Arc::clone(&entry.logs),
        ))
    }

    /// Probe child process liveness and optional TCP port readiness (`127.0.0.1:<port>`).
    ///
    /// On failure, includes up to the last 3 captured log lines in the `Err` reason.
    pub fn probe_service(&self, snapshot: &StateSnapshot) -> Result<(), String> {
        let StateSnapshot::ServiceSpec {
            service,
            expected_port,
            ..
        } = snapshot
        else {
            return Err("probe_service requires StateSnapshot::ServiceSpec".to_string());
        };

        let (alive_initial, spec_port, logs_arc) = self.inspect_probe_target(service)?;
        if !alive_initial {
            thread::sleep(Duration::from_millis(15));
            return Err(format!(
                "service '{service}' process exited prematurely; last logs: {}",
                format_last_three_logs(&logs_arc)
            ));
        }

        let target_port = (*expected_port).or(spec_port);
        if let Some(port) = target_port {
            let addr = SocketAddr::from(([127, 0, 0, 1], port));
            for attempt in 0..PROBE_TCP_ATTEMPTS {
                let (still_alive, _, _) = self.inspect_probe_target(service)?;
                if !still_alive {
                    thread::sleep(Duration::from_millis(15));
                    return Err(format!(
                        "service '{service}' process exited before binding 127.0.0.1:{port}; last logs: {}",
                        format_last_three_logs(&logs_arc)
                    ));
                }

                if let Ok(stream) = TcpStream::connect_timeout(&addr, PROBE_TCP_TIMEOUT) {
                    drop(stream);
                    let (alive_after_connect, _, _) = self.inspect_probe_target(service)?;
                    if alive_after_connect {
                        return Ok(());
                    }
                    thread::sleep(Duration::from_millis(15));
                    return Err(format!(
                        "service '{service}' exited immediately after TCP connect on 127.0.0.1:{port}; last logs: {}",
                        format_last_three_logs(&logs_arc)
                    ));
                }

                if attempt + 1 < PROBE_TCP_ATTEMPTS {
                    thread::sleep(PROBE_TCP_INTERVAL);
                }
            }

            thread::sleep(Duration::from_millis(15));
            return Err(format!(
                "service '{service}' failed TCP health probe on 127.0.0.1:{port} after {PROBE_TCP_ATTEMPTS} attempts; last logs: {}",
                format_last_three_logs(&logs_arc)
            ));
        }

        // For non-TCP daemons, pause briefly so immediate crashers (`/bin/false`, bad argv)
        // finish dynamic-linker startup and exit before declaring healthy.
        thread::sleep(Duration::from_millis(30));
        let (alive_settled, _, _) = self.inspect_probe_target(service)?;
        if !alive_settled {
            thread::sleep(Duration::from_millis(15));
            return Err(format!(
                "service '{service}' process exited prematurely; last logs: {}",
                format_last_three_logs(&logs_arc)
            ));
        }

        Ok(())
    }

    /// Run a one-shot verified ELF binary directly via `execve(argv)` with timeout and 8 KiB output caps.
    pub fn run_binary(&self, binary: &str, args: &[String]) -> Result<CommandExecOutput, String> {
        run_oneshot_binary(&self.config, binary, args)
    }

    /// Run a verified plugin ELF binary inside cgroup slice `_plugin_<plugin_name>` with optional
    /// bounded `stdin_payload` (`<= MAX_PLUGIN_STATE_BYTES`), clamped timeout (`100ms..=15s`),
    /// and 8 KiB stdout/stderr caps.
    pub fn run_plugin_binary(
        &self,
        plugin_name: &str,
        binary: &str,
        args: &[String],
        stdin_payload: Option<&[u8]>,
        timeout: Duration,
    ) -> Result<CommandExecOutput, String> {
        run_plugin_oneshot(
            &self.config,
            plugin_name,
            binary,
            args,
            stdin_payload,
            timeout,
        )
    }

    /// Start all persisted services marked `enabled: true`.
    pub fn autostart_enabled_services(&self) -> Vec<Result<String, String>> {
        let names: Vec<String> = match self.services.lock() {
            Ok(guard) => guard
                .iter()
                .filter(|(_, entry)| entry.spec.enabled)
                .map(|(name, _)| name.clone())
                .collect(),
            Err(_) => return vec![Err("service supervisor mutex poisoned".to_string())],
        };

        names
            .into_iter()
            .map(|name| self.control_service(&name, ServiceAction::Start))
            .collect()
    }

    /// Stop all currently running supervised service processes cleanly without altering
    /// persisted `enabled` flags on disk.
    pub fn stop_all(&self) {
        if let Ok(mut guard) = self.services.lock() {
            for entry in guard.values_mut() {
                if let Some(inst) = entry.running.take() {
                    stop_child_gracefully(inst.pid, inst.starttime, STOP_GRACE_PERIOD);
                }
            }
        }
    }
}

fn format_last_three_logs(logs: &Arc<Mutex<VecDeque<(Instant, String)>>>) -> String {
    let Ok(guard) = logs.lock() else {
        return "<log mutex poisoned>".to_string();
    };
    let tail: Vec<&str> = guard
        .iter()
        .rev()
        .take(3)
        .collect::<Vec<_>>()
        .into_iter()
        .rev()
        .map(|(_, s)| s.as_str())
        .collect();
    if tail.is_empty() {
        "<no logs captured>".to_string()
    } else {
        tail.join(" | ")
    }
}

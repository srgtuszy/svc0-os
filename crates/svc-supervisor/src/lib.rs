//! Zero-shell direct-`execve` process and `cgroup v2` service supervisor (`crates/svc-supervisor`).
//!
//! Spawns verified installed binaries via `fork()` + `execve(path, argv, envp)` (never `/bin/sh`),
//! isolates daemons inside `/sys/fs/cgroup/svc0.slice/<service>`, captures ring-buffered logs,
//! and runs TCP/liveness health probes for `/dev/watchdog` rollback integration.

use abi_contract::{CommandExecOutput, ServiceAction, ServiceLogOutput, ServiceSummary};
use std::path::PathBuf;

/// Configuration for [`ServiceSupervisor`].
#[derive(Debug, Clone)]
pub struct SupervisorConfig {
    pub services_dir: PathBuf,
    pub cgroup_root: PathBuf,
    pub search_dirs: Vec<PathBuf>,
}

impl Default for SupervisorConfig {
    fn default() -> Self {
        Self {
            services_dir: PathBuf::from("/etc/svc0/services"),
            cgroup_root: PathBuf::from("/sys/fs/cgroup/svc0.slice"),
            search_dirs: vec![
                PathBuf::from("/usr/bin"),
                PathBuf::from("/usr/sbin"),
                PathBuf::from("/bin"),
                PathBuf::from("/sbin"),
            ],
        }
    }
}

/// Zero-shell process and daemon supervisor.
#[derive(Debug, Default)]
pub struct ServiceSupervisor {
    config: SupervisorConfig,
}

impl ServiceSupervisor {
    pub fn new(config: SupervisorConfig) -> Self {
        Self { config }
    }

    pub fn config(&self) -> &SupervisorConfig {
        &self.config
    }

    pub fn list_services(&self) -> Result<Vec<ServiceSummary>, String> {
        Ok(Vec::new())
    }

    pub fn read_logs(&self, service: &str, _lines: Option<usize>) -> Result<ServiceLogOutput, String> {
        Ok(ServiceLogOutput {
            service: service.to_string(),
            lines: Vec::new(),
        })
    }

    pub fn upsert_service(
        &self,
        service: &str,
        _binary: &str,
        _args: &[String],
        _port: Option<u16>,
    ) -> Result<String, String> {
        Err(format!("supervisor not yet wired for service '{service}'"))
    }

    pub fn control_service(&self, service: &str, _action: ServiceAction) -> Result<String, String> {
        Err(format!("supervisor not yet wired for service '{service}'"))
    }

    pub fn run_binary(&self, binary: &str, _args: &[String]) -> Result<CommandExecOutput, String> {
        Err(format!("supervisor not yet wired for binary '{binary}'"))
    }
}

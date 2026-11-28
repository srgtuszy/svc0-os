//! Unified `PID 1` [`SyscallExecutor`] composing kernel telemetry/net/file syscalls
//! (`KernelSyscallExecutor`), pure-Rust Alpine APK package management (`ApkPackageManager`),
//! `cgroup v2` zero-shell service supervision (`ServiceSupervisor`), and `wlan0` Wi-Fi (`WifiManager`).

use crate::wifi::WifiManager;
use abi_contract::{
    LlmConstrainedEngine, ProcessSummary, ReflexController, StateSnapshot, SysAdminTool,
    SyscallExecutor, ToolOutput, ToolResult,
};
use pkg_manager::ApkPackageManager;
use script_engine::{execute_script_tool, ScriptEngine};
use std::sync::Arc;
use std::time::Instant;
use svc_supervisor::ServiceSupervisor;
use syscall_tools::KernelSyscallExecutor;

pub struct CompositeSyscallExecutor {
    kernel: KernelSyscallExecutor,
    pkg: Arc<ApkPackageManager>,
    supervisor: Arc<ServiceSupervisor>,
    wifi: Arc<WifiManager>,
    script_engine: Arc<ScriptEngine>,
    llm_engine: Arc<dyn LlmConstrainedEngine>,
    reflex: Arc<dyn ReflexController>,
}

impl CompositeSyscallExecutor {
    pub fn new(
        kernel: KernelSyscallExecutor,
        pkg: Arc<ApkPackageManager>,
        supervisor: Arc<ServiceSupervisor>,
        wifi: Arc<WifiManager>,
        script_engine: Arc<ScriptEngine>,
        llm_engine: Arc<dyn LlmConstrainedEngine>,
        reflex: Arc<dyn ReflexController>,
    ) -> Self {
        Self {
            kernel,
            pkg,
            supervisor,
            wifi,
            script_engine,
            llm_engine,
            reflex,
        }
    }

    fn execute_v02_tool(&self, tool: &SysAdminTool) -> Option<Result<ToolOutput, String>> {
        match tool {
            SysAdminTool::SearchPackages { query } => {
                Some(self.pkg.search(query).map(ToolOutput::Packages))
            }
            SysAdminTool::ListInstalledPackages => {
                Some(self.pkg.list_installed().map(ToolOutput::Packages))
            }
            SysAdminTool::InstallPackage { name } => Some(
                self.pkg
                    .install_package(name)
                    .map(|summary| ToolOutput::Mutated { summary }),
            ),
            SysAdminTool::RemovePackage { name } => Some(
                self.pkg
                    .remove_package(name)
                    .map(|summary| ToolOutput::Mutated { summary }),
            ),
            SysAdminTool::ListServices => {
                Some(self.supervisor.list_services().map(ToolOutput::Services))
            }
            SysAdminTool::ReadServiceLogs { service, lines } => Some(
                self.supervisor
                    .read_logs(service, *lines)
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
            _ => self.kernel.snapshot_before(tool),
        }
    }

    fn restore_snapshot(&self, snapshot: &StateSnapshot) -> Result<String, String> {
        match snapshot {
            StateSnapshot::PackageTransaction { .. } => self.pkg.restore_transaction(snapshot),
            StateSnapshot::ServiceSpec { .. } => self.supervisor.restore_service(snapshot),
            StateSnapshot::WifiConnection { .. } => {
                self.wifi.restore_wifi(&self.supervisor, snapshot)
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
            _ => self.kernel.health_probe(snapshot),
        }
    }

    fn describe_pid(&self, pid: u32) -> Option<ProcessSummary> {
        self.kernel.describe_pid(pid)
    }
}

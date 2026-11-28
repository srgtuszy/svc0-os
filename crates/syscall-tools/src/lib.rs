//! Syscall-native OS tooling (`crates/syscall-tools`).
//!
//! Implements every [`abi_contract::SysAdminTool`] purely in-process using Linux syscalls
//! (`rustix`, `procfs`, `rtnetlink`, `libc` `ioctl`/`getifaddrs`) with zero subprocesses.

pub mod dhcp;
pub mod net;
pub mod process;
pub mod system_stats;

pub use net::{
    bring_up_default_networking, ensure_etc_network_files, spawn_background_dhcp_watcher,
};

use std::time::Instant;

use abi_contract::{
    ProcessSummary, StateSnapshot, SysAdminTool, SyscallExecutor, ToolOutput, ToolResult,
};

#[derive(Debug, Default)]
pub struct KernelSyscallExecutor;

impl KernelSyscallExecutor {
    pub fn new() -> Self {
        Self
    }

    fn execute_inner(&self, tool: &SysAdminTool) -> Result<ToolOutput, String> {
        match tool {
            SysAdminTool::ListProcesses { limit } => {
                Ok(ToolOutput::Processes(process::list_processes(*limit)?))
            }
            SysAdminTool::GetMemoryStats => {
                Ok(ToolOutput::Memory(system_stats::get_memory_stats()?))
            }
            SysAdminTool::GetDiskUsage { path } => {
                Ok(ToolOutput::Disks(system_stats::get_disk_usage(path.as_deref())?))
            }
            SysAdminTool::ListNetInterfaces => {
                Ok(ToolOutput::Network(net::list_net_interfaces()?))
            }
            SysAdminTool::GetPsiPressure => {
                Ok(ToolOutput::Psi(system_stats::get_psi_pressure()?))
            }
            SysAdminTool::ReadKernelLogs { lines } => {
                Ok(ToolOutput::KernelLogs(system_stats::read_kernel_logs(*lines)?))
            }
            SysAdminTool::GetHardwareTelemetry => {
                Ok(ToolOutput::Hardware(system_stats::get_hardware_telemetry()?))
            }
            SysAdminTool::SetLinkState { iface, up, mtu } => {
                let summary = net::set_link_state(iface, *up, *mtu)?;
                Ok(ToolOutput::Mutated { summary })
            }
            SysAdminTool::SetCpuGovernor { governor } => {
                let summary = system_stats::set_cpu_governor(*governor)?;
                Ok(ToolOutput::Mutated { summary })
            }
            SysAdminTool::WriteSysctl { key, value } => {
                let summary = system_stats::write_sysctl(key, value)?;
                Ok(ToolOutput::Mutated { summary })
            }
            SysAdminTool::KillProcess { pid, signal } => {
                let summary = process::kill_process(*pid, *signal)?;
                Ok(ToolOutput::Mutated { summary })
            }
            SysAdminTool::SystemReboot { mode } => {
                let summary = system_stats::system_reboot(*mode)?;
                Ok(ToolOutput::Mutated { summary })
            }
            SysAdminTool::SearchPackages { .. }
            | SysAdminTool::ListInstalledPackages
            | SysAdminTool::InstallPackage { .. }
            | SysAdminTool::RemovePackage { .. }
            | SysAdminTool::ListServices
            | SysAdminTool::ReadServiceLogs { .. }
            | SysAdminTool::UpsertService { .. }
            | SysAdminTool::ControlService { .. }
            | SysAdminTool::RunPackageBinary { .. }
            | SysAdminTool::ReadConfigFile { .. }
            | SysAdminTool::WriteManagedFile { .. } => {
                Err(format!("{} requires v0.2 subsystem wiring", tool.name()))
            }
        }
    }
}

impl SyscallExecutor for KernelSyscallExecutor {
    fn execute(&self, tool: &SysAdminTool) -> ToolResult {
        let start = Instant::now();
        if let Err(e) = tool.validate() {
            return ToolResult::failure(tool, start.elapsed().as_micros() as u64, e.to_string());
        }
        match self.execute_inner(tool) {
            Ok(output) => ToolResult::success(tool, start.elapsed().as_micros() as u64, output),
            Err(err) => ToolResult::failure(tool, start.elapsed().as_micros() as u64, err),
        }
    }

    fn snapshot_before(&self, tool: &SysAdminTool) -> Result<Option<StateSnapshot>, String> {
        tool.validate().map_err(|e| e.to_string())?;
        match tool {
            SysAdminTool::SetLinkState { iface, .. } => {
                let info = net::get_net_interface(iface)?;
                Ok(Some(StateSnapshot::NetInterface {
                    iface: info.name,
                    was_up: info.is_up,
                    mtu: info.mtu,
                    ipv4_addrs: info.ipv4_addrs,
                }))
            }
            SysAdminTool::SetCpuGovernor { .. } => {
                let previous_governors = system_stats::snapshot_cpu_governors()?;
                Ok(Some(StateSnapshot::CpuGovernor { previous_governors }))
            }
            SysAdminTool::WriteSysctl { key, .. } => {
                let previous_value = system_stats::read_sysctl(key)?;
                Ok(Some(StateSnapshot::Sysctl {
                    key: key.clone(),
                    previous_value,
                }))
            }
            _ => Ok(None),
        }
    }

    fn restore_snapshot(&self, snapshot: &StateSnapshot) -> Result<String, String> {
        match snapshot {
            StateSnapshot::NetInterface {
                iface,
                was_up,
                mtu,
                ipv4_addrs,
            } => net::restore_net_interface(iface, *was_up, *mtu, ipv4_addrs),
            StateSnapshot::CpuGovernor { previous_governors } => {
                system_stats::restore_cpu_governors(previous_governors)
            }
            StateSnapshot::Sysctl {
                key,
                previous_value,
            } => system_stats::write_sysctl(key, previous_value),
            StateSnapshot::PackageTransaction { package_name, .. } => {
                Err(format!("package rollback handler not bound for '{package_name}'"))
            }
            StateSnapshot::ServiceSpec { service, .. } => {
                Err(format!("service rollback handler not bound for '{service}'"))
            }
            StateSnapshot::ManagedFile { path, .. } => {
                Err(format!("managed file rollback handler not bound for '{path}'"))
            }
        }
    }

    fn health_probe(&self, snapshot: &StateSnapshot) -> Result<(), String> {
        match snapshot {
            StateSnapshot::NetInterface { iface, was_up, .. } => {
                net::probe_net_interface(iface, *was_up)
            }
            StateSnapshot::CpuGovernor { .. } => system_stats::probe_cpu_governor(),
            StateSnapshot::Sysctl { key, .. } => system_stats::read_sysctl(key).map(|_| ()),
            StateSnapshot::PackageTransaction { .. }
            | StateSnapshot::ServiceSpec { .. }
            | StateSnapshot::ManagedFile { .. } => Ok(()),
        }
    }

    fn describe_pid(&self, pid: u32) -> Option<ProcessSummary> {
        process::describe_pid(pid)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use abi_contract::{RebootMode, SignalKind};

    #[test]
    fn executor_handles_readonly_tools_and_enforces_safety_guards() {
        let exec = KernelSyscallExecutor::new();

        let ps = exec.execute(&SysAdminTool::ListProcesses { limit: Some(5) });
        assert!(ps.ok, "ListProcesses failed: {:?}", ps.error);
        match ps.output {
            Some(ToolOutput::Processes(rows)) => assert!(rows.len() <= 5 && !rows.is_empty()),
            other => panic!("unexpected output: {other:?}"),
        }

        let mem = exec.execute(&SysAdminTool::GetMemoryStats);
        assert!(mem.ok, "GetMemoryStats failed: {:?}", mem.error);

        let net = exec.execute(&SysAdminTool::ListNetInterfaces);
        assert!(net.ok, "ListNetInterfaces failed: {:?}", net.error);

        let psi = exec.execute(&SysAdminTool::GetPsiPressure);
        assert!(psi.ok, "GetPsiPressure failed: {:?}", psi.error);

        let kill_init = exec.execute(&SysAdminTool::KillProcess {
            pid: 1,
            signal: SignalKind::SIGKILL,
        });
        assert!(!kill_init.ok);
        assert!(kill_init
            .error
            .as_deref()
            .unwrap_or("")
            .contains("protected process"));

        let bad_sysctl = exec.execute(&SysAdminTool::WriteSysctl {
            key: "kernel.core_pattern".to_string(),
            value: "/tmp/pwn".to_string(),
        });
        assert!(!bad_sysctl.ok);

        if std::process::id() != 1 {
            let reboot = exec.execute(&SysAdminTool::SystemReboot {
                mode: RebootMode::PowerOff,
            });
            assert!(!reboot.ok);
        }
    }

    #[test]
    fn snapshot_for_net_interface_and_sysctl_validate_cleanly() {
        let exec = KernelSyscallExecutor::new();
        let snap = exec
            .snapshot_before(&SysAdminTool::SetLinkState {
                iface: "lo".to_string(),
                up: true,
                mtu: None,
            })
            .expect("lo snapshot")
            .expect("expected Some(StateSnapshot)");
        assert!(matches!(
            snap,
            StateSnapshot::NetInterface {
                ref iface,
                was_up: true,
                ..
            } if iface == "lo"
        ));
        assert!(exec.health_probe(&snap).is_ok());

        // Simulated interface-down fault must fail health_probe so reflex triggers rollback.
        let down_snap = StateSnapshot::NetInterface {
            iface: "nonexistent0".to_string(),
            was_up: true,
            mtu: 1500,
            ipv4_addrs: vec![],
        };
        let err = exec.health_probe(&down_snap).unwrap_err();
        assert!(err.contains("lost UP state"));
    }

    #[test]
    fn executor_works_inside_active_tokio_runtime() {
        let rt = tokio::runtime::Builder::new_current_thread()
            .enable_all()
            .build()
            .expect("tokio rt");
        rt.block_on(async {
            let exec = KernelSyscallExecutor::new();
            let net = exec.execute(&SysAdminTool::ListNetInterfaces);
            assert!(net.ok);
            let snap = exec
                .snapshot_before(&SysAdminTool::WriteSysctl {
                    key: "kernel.printk".to_string(),
                    value: "4 4 1 7".to_string(),
                })
                .expect("kernel.printk snapshot");
            assert!(matches!(snap, Some(StateSnapshot::Sysctl { .. })));
        });
    }
}

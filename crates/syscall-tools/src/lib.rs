//! Syscall-native OS tooling (`crates/syscall-tools`).
//!
//! Implements every [`abi_contract::SysAdminTool`] purely in-process using Linux syscalls
//! (`rustix`, `procfs`, `rtnetlink`, `libc` `ioctl`/`getifaddrs`) with zero subprocesses.

pub mod bench;
pub mod ble;
pub mod dhcp;
pub mod iot;
pub mod managed_files;
pub mod net;
pub mod process;
pub mod system_stats;

pub use ble::{ensure_ble_background_agent, vhci::VhciTestController};
pub use net::{
    acquire_dhcp_on_interface, bring_up_default_networking, ensure_etc_network_files,
    get_net_interface, set_link_state, spawn_background_dhcp_watcher,
};

use std::path::{Path, PathBuf};
use std::sync::{Arc, Mutex, OnceLock};
use std::time::Instant;

use abi_contract::{
    KernelEvent, ProcessSummary, StateSnapshot, SysAdminTool, SyscallExecutor, ToolOutput,
    ToolResult,
};

type BleEventSink = Arc<dyn Fn(KernelEvent) + Send + Sync>;

fn ble_event_sink_slot() -> &'static Mutex<Option<BleEventSink>> {
    static SINK: OnceLock<Mutex<Option<BleEventSink>>> = OnceLock::new();
    SINK.get_or_init(|| Mutex::new(None))
}

/// Register the PID 1 `KernelEvent` sink receiving asynchronous BLE advertisements,
/// GATT notifications, local GATT server writes, and SMP pairing events.
pub fn register_ble_event_sink(sink: BleEventSink) {
    if let Ok(mut guard) = ble_event_sink_slot().lock() {
        *guard = Some(sink);
    }
}

/// Emit an asynchronous BLE `KernelEvent` to the registered PID 1 reflex sink, if any.
pub fn emit_ble_event(ev: KernelEvent) {
    let sink = ble_event_sink_slot().lock().ok().and_then(|g| g.clone());
    if let Some(cb) = sink {
        cb(ev);
    }
}

#[derive(Debug, Clone)]
pub struct KernelSyscallExecutor {
    root: PathBuf,
}

impl Default for KernelSyscallExecutor {
    fn default() -> Self {
        Self::new()
    }
}

impl KernelSyscallExecutor {
    pub fn new() -> Self {
        Self {
            root: PathBuf::from("/"),
        }
    }

    pub fn with_root(root: PathBuf) -> Self {
        Self { root }
    }

    pub fn root(&self) -> &Path {
        &self.root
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
            SysAdminTool::ReadKernelLogs { lines, since_sec } => Ok(ToolOutput::KernelLogs(
                system_stats::read_kernel_logs(*lines, *since_sec)?,
            )),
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
            SysAdminTool::ReadConfigFile { file_path } => Ok(ToolOutput::FileContent(
                managed_files::read_config_file(&self.root, file_path)?,
            )),
            SysAdminTool::WriteManagedFile { file_path, content } => {
                let summary = managed_files::write_managed_file(&self.root, file_path, content)?;
                Ok(ToolOutput::Mutated { summary })
            }
            SysAdminTool::GpioInfo => Ok(ToolOutput::GpioChips(iot::list_gpio_chips(&self.root)?)),
            SysAdminTool::GpioRead { chip, pin } => {
                Ok(ToolOutput::GpioValue(iot::gpio_read(&self.root, *chip, *pin)?))
            }
            SysAdminTool::GpioWrite { chip, pin, high } => {
                let summary = iot::gpio_write(&self.root, *chip, *pin, *high)?;
                Ok(ToolOutput::Mutated { summary })
            }
            SysAdminTool::I2cScan { bus } => {
                Ok(ToolOutput::I2cBusScan(iot::i2c_scan(&self.root, *bus)?))
            }
            SysAdminTool::I2cReadReg {
                bus,
                addr,
                reg,
                len,
            } => Ok(ToolOutput::I2cData(iot::i2c_read_reg(
                &self.root, *bus, *addr, *reg, *len,
            )?)),
            SysAdminTool::I2cWriteReg {
                bus,
                addr,
                reg,
                value,
            } => {
                let summary = iot::i2c_write_reg(&self.root, *bus, *addr, *reg, *value)?;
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
            | SysAdminTool::GetWifiStatus
            | SysAdminTool::ScanWifiNetworks
            | SysAdminTool::ConnectWifi { .. }
            | SysAdminTool::ListScripts
            | SysAdminTool::RunScript { .. }
            | SysAdminTool::InvokePlugin { .. } => {
                Err(format!("{} requires v0.2 subsystem wiring", tool.display_name()))
            }
            SysAdminTool::BleStatus
            | SysAdminTool::BleConfigureAdapter { .. }
            | SysAdminTool::BleScan { .. }
            | SysAdminTool::BleConfigureAdvertising { .. }
            | SysAdminTool::BlePairDevice { .. }
            | SysAdminTool::BleUnpairDevice { .. }
            | SysAdminTool::BleGattInspect { .. }
            | SysAdminTool::BleGattRead { .. }
            | SysAdminTool::BleGattWrite { .. }
            | SysAdminTool::BleConfigureGattServer { .. } => ble::execute_ble_tool(&self.root, tool),
            SysAdminTool::ForEach(spec) => abi_contract::execute_foreach_on_executor(self, spec),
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
            SysAdminTool::WriteManagedFile { file_path, .. } => Ok(Some(
                managed_files::snapshot_managed_file(&self.root, file_path)?,
            )),
            SysAdminTool::GpioWrite { chip, pin, .. } => {
                Ok(Some(iot::snapshot_gpio_line(&self.root, *chip, *pin)?))
            }
            SysAdminTool::I2cWriteReg { bus, addr, reg, .. } => Ok(Some(iot::snapshot_i2c_reg(
                &self.root, *bus, *addr, *reg,
            )?)),
            SysAdminTool::BleConfigureAdapter { .. }
            | SysAdminTool::BleConfigureAdvertising { .. }
            | SysAdminTool::BlePairDevice { .. }
            | SysAdminTool::BleGattWrite { .. }
            | SysAdminTool::BleConfigureGattServer { .. } => {
                ble::snapshot_ble_before(&self.root, tool)
            }
            SysAdminTool::ForEach(spec) => abi_contract::snapshot_foreach_on_executor(self, spec),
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
            StateSnapshot::ManagedFile { .. } => {
                managed_files::restore_managed_file(&self.root, snapshot)
            }
            StateSnapshot::GpioLine { .. } => iot::restore_gpio_line(&self.root, snapshot),
            StateSnapshot::I2cRegister { .. } => iot::restore_i2c_reg(&self.root, snapshot),
            StateSnapshot::PackageTransaction { package_name, .. } => {
                Err(format!("package rollback handler not bound for '{package_name}'"))
            }
            StateSnapshot::ServiceSpec { service, .. } => {
                Err(format!("service rollback handler not bound for '{service}'"))
            }
            StateSnapshot::WifiConnection { interface, .. } => {
                Err(format!("Wi-Fi rollback handler not bound for '{interface}'"))
            }
            StateSnapshot::ExternalPlugin { plugin, .. } => {
                Err(format!("external plugin rollback handler not bound for '{plugin}'"))
            }
            StateSnapshot::BleAdapterConfig { .. }
            | StateSnapshot::BleAdvertising { .. }
            | StateSnapshot::BleBond { .. }
            | StateSnapshot::BleGattCharacteristic { .. }
            | StateSnapshot::BleLocalGattTable { .. } => {
                ble::restore_ble_snapshot(&self.root, snapshot)
            }
            StateSnapshot::Batch { snapshots } => {
                let mut summaries = Vec::with_capacity(snapshots.len());
                for snap in snapshots.iter().rev() {
                    summaries.push(self.restore_snapshot(snap)?);
                }
                Ok(format!("batch LIFO rollback ({}): {}", summaries.len(), summaries.join("; ")))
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
            StateSnapshot::ManagedFile { .. } => {
                managed_files::probe_managed_file(&self.root, snapshot)
            }
            StateSnapshot::GpioLine { .. } => iot::probe_gpio_line(&self.root, snapshot),
            StateSnapshot::I2cRegister { .. } => iot::probe_i2c_reg(&self.root, snapshot),
            StateSnapshot::PackageTransaction { .. }
            | StateSnapshot::ServiceSpec { .. }
            | StateSnapshot::WifiConnection { .. }
            | StateSnapshot::ExternalPlugin { .. } => Ok(()),
            StateSnapshot::BleAdapterConfig { .. }
            | StateSnapshot::BleAdvertising { .. }
            | StateSnapshot::BleBond { .. }
            | StateSnapshot::BleGattCharacteristic { .. }
            | StateSnapshot::BleLocalGattTable { .. } => {
                ble::probe_ble_snapshot(&self.root, snapshot)
            }
            StateSnapshot::Batch { snapshots } => {
                for snap in snapshots {
                    self.health_probe(snap)?;
                }
                Ok(())
            }
        }
    }

    fn describe_pid(&self, pid: u32) -> Option<ProcessSummary> {
        process::describe_pid(pid)
    }

    fn collect_iterable_items(
        &self,
        source: &str,
    ) -> Result<Vec<abi_contract::IterableItem>, String> {
        use abi_contract::{IterableItem, PluginValue, ToolOutput};
        use std::collections::BTreeMap;

        match source {
            "processes" => process::collect_process_iterable_items(),
            "net_interfaces" => {
                let links = net::list_net_interfaces()?;
                Ok(links
                    .into_iter()
                    .map(|n| IterableItem {
                        id: n.name.clone(),
                        id_is_int: false,
                        label: format!("{}(up={},mtu={})", n.name, n.is_up, n.mtu),
                        fields: BTreeMap::from([
                            ("mtu".into(), PluginValue::Int(n.mtu as i64)),
                            ("name".into(), PluginValue::Str(n.name)),
                            ("up".into(), PluginValue::Bool(n.is_up)),
                        ]),
                        protected_from_mutation: false,
                    })
                    .collect())
            }
            "ble_bonds" => match ble::execute_ble_tool(&self.root, &SysAdminTool::BleStatus)? {
                ToolOutput::BleAdapter(st) => Ok(st
                    .bonds
                    .into_iter()
                    .map(|b| {
                        let at = format!("{:?}", b.addr_type).to_ascii_lowercase();
                        let sec = format!("{:?}", b.security).to_ascii_lowercase();
                        IterableItem {
                            id: b.bdaddr.clone(),
                            id_is_int: false,
                            label: format!("{}({},{})", b.bdaddr, at, sec),
                            fields: BTreeMap::from([
                                ("addr_type".into(), PluginValue::Str(at)),
                                ("bdaddr".into(), PluginValue::Str(b.bdaddr)),
                                ("security".into(), PluginValue::Str(sec)),
                            ]),
                            protected_from_mutation: false,
                        }
                    })
                    .collect()),
                _ => Ok(Vec::new()),
            },
            other => Err(format!("unknown or unsupported kernel iterable source '{other}'")),
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use abi_contract::{RebootMode, SignalKind};
    use std::fs;
    use std::sync::atomic::{AtomicU64, Ordering};

    static EXEC_TEST_SEQ: AtomicU64 = AtomicU64::new(1);

    fn temp_exec_root() -> PathBuf {
        let id = EXEC_TEST_SEQ.fetch_add(1, Ordering::Relaxed);
        let dir = std::env::temp_dir().join(format!(
            "svc0-exec-root-{}-{id}",
            std::process::id()
        ));
        let _ = fs::remove_dir_all(&dir);
        fs::create_dir_all(&dir).expect("create temp exec root");
        dir
    }

    #[test]
    fn executor_defaults_to_slash_root() {
        assert_eq!(KernelSyscallExecutor::new().root(), Path::new("/"));
        assert_eq!(KernelSyscallExecutor::default().root(), Path::new("/"));
    }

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
    fn executor_wires_managed_files_read_write_snapshot_probe_and_rollback() {
        let root = temp_exec_root();
        let exec = KernelSyscallExecutor::with_root(root.clone());

        let write_new = SysAdminTool::WriteManagedFile {
            file_path: "/var/www/index.html".to_string(),
            content: "<!doctype html><title>svc0</title>\n".to_string(),
        };

        let snap_new = exec
            .snapshot_before(&write_new)
            .expect("snapshot new file")
            .expect("Some(StateSnapshot::ManagedFile)");
        assert!(matches!(
            snap_new,
            StateSnapshot::ManagedFile { existed: false, .. }
        ));

        let res_write = exec.execute(&write_new);
        assert!(res_write.ok, "WriteManagedFile failed: {:?}", res_write.error);
        assert!(exec.health_probe(&snap_new).is_ok());

        let res_read = exec.execute(&SysAdminTool::ReadConfigFile {
            file_path: "/var/www/index.html".to_string(),
        });
        assert!(res_read.ok, "ReadConfigFile failed: {:?}", res_read.error);
        match res_read.output {
            Some(ToolOutput::FileContent(fc)) => {
                assert_eq!(fc.path, "/var/www/index.html");
                assert_eq!(fc.content, "<!doctype html><title>svc0</title>\n");
            }
            other => panic!("unexpected output: {other:?}"),
        }

        // Overwrite existing file, snapshot, then rollback to v1
        let write_v2 = SysAdminTool::WriteManagedFile {
            file_path: "/var/www/index.html".to_string(),
            content: "v2-broken-content\n".to_string(),
        };
        let snap_v1 = exec
            .snapshot_before(&write_v2)
            .expect("snapshot v1")
            .expect("Some(StateSnapshot)");
        assert!(exec.execute(&write_v2).ok);

        exec.restore_snapshot(&snap_v1).expect("restore v1");
        let after_restore_v1 = exec.execute(&SysAdminTool::ReadConfigFile {
            file_path: "/var/www/index.html".to_string(),
        });
        match after_restore_v1.output {
            Some(ToolOutput::FileContent(fc)) => {
                assert_eq!(fc.content, "<!doctype html><title>svc0</title>\n");
            }
            other => panic!("unexpected output: {other:?}"),
        }

        // Rollback of initial creation removes the file completely, and probe fails if absent
        exec.restore_snapshot(&snap_new).expect("restore absent");
        assert!(!root.join("var/www/index.html").exists());
        assert!(exec.health_probe(&snap_new).is_err());

        // Protected paths rejected at executor gate
        for bad in ["/etc/shadow", "/etc/apk/keys/k.pub", "/etc/../etc/passwd"] {
            let r = exec.execute(&SysAdminTool::ReadConfigFile {
                file_path: bad.to_string(),
            });
            assert!(!r.ok, "expected rejection for {bad}");
        }

        let _ = fs::remove_dir_all(&root);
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

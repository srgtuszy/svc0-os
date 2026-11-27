//! Frozen Phase-0 ABI contract shared across all `svc0-os` subsystems.
//!
//! Defines:
//! - [`SysAdminTool`] and [`ToolSafetyClass`] (JSON-Schema-derived syscall contract)
//! - [`ToolResult`] and bounded telemetry output payloads
//! - [`KernelEvent`] and [`StateSnapshot`] for `epoll` reflexes and dead-man's-switch rollback
//! - Pure-Rust subsystem traits ([`SyscallExecutor`], [`LlmConstrainedEngine`], [`ReflexController`], [`SystemControl`])

use core::fmt;
use schemars::JsonSchema;
use serde::{Deserialize, Serialize};

/// Hard ceiling on process rows returned to prevent LLM KV-cache prefill bloat.
pub const MAX_PROCESS_ROWS: usize = 15;
/// Hard ceiling on kernel log lines returned per call.
pub const MAX_KMSG_LINES: usize = 25;

/// 3-tier safety classification governing execution and watchdog rollback.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize, JsonSchema)]
#[serde(rename_all = "snake_case")]
pub enum ToolSafetyClass {
    /// Pure read-only telemetry (`ps`, `mem`, `df`, `net`, `psi`, `kmsg`). Executes immediately.
    ReadOnly,
    /// Reversible kernel state mutation (`rtnetlink` link/MTU, `sysctl`, CPU governor).
    /// Captures a pre-mutation [`StateSnapshot`], arms `/dev/watchdog` + health probe,
    /// and automatically reverts if the probe fails.
    Reversible,
    /// Terminates processes or power-cycles the machine (`kill`, `reboot`).
    /// Blocks `pid <= 1` unconditionally and requires `[y/N]` confirmation unless `!auto on` is set.
    Destructive,
}

/// Supported POSIX signals for `KillProcess`.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize, JsonSchema)]
pub enum SignalKind {
    SIGTERM,
    SIGKILL,
}

/// Supported Linux `cpufreq` scaling governors.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize, JsonSchema)]
#[serde(rename_all = "snake_case")]
pub enum CpuGovernor {
    Performance,
    Schedutil,
    Powersave,
}

impl CpuGovernor {
    pub fn as_sysfs_str(self) -> &'static str {
        match self {
            Self::Performance => "performance",
            Self::Schedutil => "schedutil",
            Self::Powersave => "powersave",
        }
    }
}

/// Clean shutdown or restart mode passed to `reboot(2)`.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize, JsonSchema)]
#[serde(rename_all = "snake_case")]
pub enum RebootMode {
    PowerOff,
    Restart,
}

/// Schema-locked syscall tool enum.
///
/// Every Tier-1 Gemma inference pass is constrained via a deterministic token-level
/// DFA derived from this enum's JSON Schema so shell commands or unknown tools have
/// zero probability (`-inf` logit).
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize, JsonSchema)]
#[serde(tag = "tool", rename_all = "snake_case")]
pub enum SysAdminTool {
    /// List top processes sorted descending by resident memory (RSS), capped at 15 rows.
    ListProcesses {
        #[serde(default)]
        limit: Option<usize>,
    },
    /// Read system memory telemetry (`/proc/meminfo`).
    GetMemoryStats,
    /// Query filesystem usage (`statvfs`) across mounted paths or a specific mountpoint.
    GetDiskUsage {
        #[serde(default)]
        path: Option<String>,
    },
    /// List network interfaces, link states, MTU, and IP addresses.
    ListNetInterfaces,
    /// Read cgroup v2 Pressure Stall Information (`/proc/pressure/{cpu,memory,io}`).
    GetPsiPressure,
    /// Read recent kernel ring-buffer messages (`/dev/kmsg`).
    ReadKernelLogs {
        #[serde(default)]
        lines: Option<usize>,
    },
    /// Read CPU governor, online core count, thermal zones, and optional Stage-2 rail sensors.
    GetHardwareTelemetry,
    /// Bring a network interface up or down (and optionally update MTU) via `rtnetlink`.
    SetLinkState {
        iface: String,
        up: bool,
        #[serde(default)]
        mtu: Option<u32>,
    },
    /// Set the Linux CPU frequency scaling governor across online cores.
    SetCpuGovernor {
        governor: CpuGovernor,
    },
    /// Write an allowlisted `/proc/sys` kernel parameter with automatic rollback support.
    WriteSysctl {
        key: String,
        value: String,
    },
    /// Send `SIGTERM` or `SIGKILL` to a target process (`pid <= 1` is strictly rejected).
    KillProcess {
        pid: u32,
        signal: SignalKind,
    },
    /// Sync filesystems and cleanly power off or restart via `reboot(2)`.
    SystemReboot {
        mode: RebootMode,
    },
}

impl SysAdminTool {
    /// Canonical snake_case variant identifier.
    pub fn name(&self) -> &'static str {
        match self {
            Self::ListProcesses { .. } => "list_processes",
            Self::GetMemoryStats => "get_memory_stats",
            Self::GetDiskUsage { .. } => "get_disk_usage",
            Self::ListNetInterfaces => "list_net_interfaces",
            Self::GetPsiPressure => "get_psi_pressure",
            Self::ReadKernelLogs { .. } => "read_kernel_logs",
            Self::GetHardwareTelemetry => "get_hardware_telemetry",
            Self::SetLinkState { .. } => "set_link_state",
            Self::SetCpuGovernor { .. } => "set_cpu_governor",
            Self::WriteSysctl { .. } => "write_sysctl",
            Self::KillProcess { .. } => "kill_process",
            Self::SystemReboot { .. } => "system_reboot",
        }
    }

    /// Safety tier governing pre-execution snapshots, watchdog arming, and confirmation gates.
    pub fn safety_class(&self) -> ToolSafetyClass {
        match self {
            Self::ListProcesses { .. }
            | Self::GetMemoryStats
            | Self::GetDiskUsage { .. }
            | Self::ListNetInterfaces
            | Self::GetPsiPressure
            | Self::ReadKernelLogs { .. }
            | Self::GetHardwareTelemetry => ToolSafetyClass::ReadOnly,

            Self::SetLinkState { .. }
            | Self::SetCpuGovernor { .. }
            | Self::WriteSysctl { .. } => ToolSafetyClass::Reversible,

            Self::KillProcess { .. } | Self::SystemReboot { .. } => ToolSafetyClass::Destructive,
        }
    }

    /// Validate domain invariants before touching kernel syscalls.
    pub fn validate(&self) -> Result<(), ContractValidationError> {
        match self {
            Self::KillProcess { pid, .. } if *pid <= 1 => {
                Err(ContractValidationError::ProtectedPid(*pid))
            }
            Self::SetLinkState { iface, mtu, .. } => {
                if iface.is_empty() || iface.len() > 15 || iface.contains('/') {
                    return Err(ContractValidationError::InvalidInterface(iface.clone()));
                }
                if let Some(m) = mtu {
                    if !(68..=65535).contains(m) {
                        return Err(ContractValidationError::InvalidMtu(*m));
                    }
                }
                Ok(())
            }
            Self::WriteSysctl { key, .. } => {
                if key.is_empty() || key.contains("..") || key.starts_with('/') {
                    return Err(ContractValidationError::DisallowedSysctl(key.clone()));
                }
                Ok(())
            }
            _ => Ok(()),
        }
    }

    /// Generate the root `schemars` JSON Schema used by `llm-harness`.
    pub fn json_schema() -> schemars::schema::RootSchema {
        schemars::schema_for!(SysAdminTool)
    }
}

#[derive(Debug, Clone, PartialEq, Eq, thiserror::Error)]
pub enum ContractValidationError {
    #[error("refusing to signal protected process pid={0} (PID 0/1 is immutable)")]
    ProtectedPid(u32),
    #[error("invalid network interface name '{0}'")]
    InvalidInterface(String),
    #[error("MTU {0} out of valid IPv4/Ethernet bounds (68..=65535)")]
    InvalidMtu(u32),
    #[error("disallowed sysctl key '{0}'")]
    DisallowedSysctl(String),
}

// ---------------------------------------------------------------------------
// Bounded Telemetry Output Types
// ---------------------------------------------------------------------------

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct ProcessSummary {
    pub pid: u32,
    pub ppid: u32,
    pub state: char,
    pub rss_kib: u64,
    pub threads: u32,
    pub name: String,
}

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct MemoryStats {
    pub total_kib: u64,
    pub available_kib: u64,
    pub free_kib: u64,
    pub cached_kib: u64,
    pub anon_pages_kib: u64,
    pub slab_kib: u64,
}

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct DiskStats {
    pub mount_point: String,
    pub fs_type: String,
    pub total_bytes: u64,
    pub available_bytes: u64,
    pub used_bytes: u64,
    pub read_only: bool,
}

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct NetInterfaceInfo {
    pub index: u32,
    pub name: String,
    pub is_up: bool,
    pub lower_up: bool,
    pub loopback: bool,
    pub mtu: u32,
    pub ipv4_addrs: Vec<String>,
    pub rx_bytes: u64,
    pub tx_bytes: u64,
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct PsiMetricWindow {
    pub some_avg10: f32,
    pub some_avg60: f32,
    pub full_avg10: f32,
    pub full_avg60: f32,
    pub some_total_us: u64,
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct PsiReport {
    pub cpu: PsiMetricWindow,
    pub memory: PsiMetricWindow,
    pub io: PsiMetricWindow,
}

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct KmsgEntry {
    pub level: u8,
    pub seq: u64,
    pub timestamp_us: u64,
    pub message: String,
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct HardwareTelemetry {
    pub arch: String,
    pub online_cpus: u32,
    pub scaling_governor: Option<String>,
    pub thermal_millicelsius: Vec<(String, i64)>,
    pub rail_millivolts: Vec<(String, i32)>,
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(tag = "kind", content = "data", rename_all = "snake_case")]
pub enum ToolOutput {
    Processes(Vec<ProcessSummary>),
    Memory(MemoryStats),
    Disks(Vec<DiskStats>),
    Network(Vec<NetInterfaceInfo>),
    Psi(PsiReport),
    KernelLogs(Vec<KmsgEntry>),
    Hardware(HardwareTelemetry),
    Mutated { summary: String },
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct ToolResult {
    pub ok: bool,
    pub tool_name: String,
    pub safety_class: ToolSafetyClass,
    pub latency_us: u64,
    pub output: Option<ToolOutput>,
    pub error: Option<String>,
}

impl ToolResult {
    pub fn success(
        tool: &SysAdminTool,
        latency_us: u64,
        output: ToolOutput,
    ) -> Self {
        Self {
            ok: true,
            tool_name: tool.name().to_string(),
            safety_class: tool.safety_class(),
            latency_us,
            output: Some(output),
            error: None,
        }
    }

    pub fn failure(
        tool: &SysAdminTool,
        latency_us: u64,
        err: impl Into<String>,
    ) -> Self {
        Self {
            ok: false,
            tool_name: tool.name().to_string(),
            safety_class: tool.safety_class(),
            latency_us,
            output: None,
            error: Some(err.into()),
        }
    }
}

impl fmt::Display for ToolResult {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        if !self.ok {
            return writeln!(
                f,
                "[err] {} ({} us): {}",
                self.tool_name,
                self.latency_us,
                self.error.as_deref().unwrap_or("unknown error")
            );
        }
        writeln!(
            f,
            "[ok] {} ({:?}, {} us)",
            self.tool_name, self.safety_class, self.latency_us
        )?;
        match &self.output {
            Some(ToolOutput::Processes(rows)) => {
                writeln!(f, "  {:>6} {:>6} {:>3} {:>10} {:>4}  NAME", "PID", "PPID", "ST", "RSS(KiB)", "THR")?;
                for p in rows {
                    writeln!(
                        f,
                        "  {:>6} {:>6} {:>3} {:>10} {:>4}  {}",
                        p.pid, p.ppid, p.state, p.rss_kib, p.threads, p.name
                    )?;
                }
            }
            Some(ToolOutput::Memory(m)) => {
                writeln!(
                    f,
                    "  MemTotal: {:>8} KiB | MemAvail: {:>8} KiB | MemFree: {:>8} KiB",
                    m.total_kib, m.available_kib, m.free_kib
                )?;
                writeln!(
                    f,
                    "  AnonRSS:  {:>8} KiB | Cached:   {:>8} KiB | Slab:    {:>8} KiB",
                    m.anon_pages_kib, m.cached_kib, m.slab_kib
                )?;
            }
            Some(ToolOutput::Disks(disks)) => {
                writeln!(f, "  {:<12} {:<8} {:>10} {:>10} {:>5}", "MOUNT", "FSTYPE", "USED(KiB)", "AVAIL(KiB)", "MODE")?;
                for d in disks {
                    writeln!(
                        f,
                        "  {:<12} {:<8} {:>10} {:>10} {:>5}",
                        d.mount_point,
                        d.fs_type,
                        d.used_bytes / 1024,
                        d.available_bytes / 1024,
                        if d.read_only { "ro" } else { "rw" }
                    )?;
                }
            }
            Some(ToolOutput::Network(links)) => {
                for n in links {
                    writeln!(
                        f,
                        "  {}: <{}{}> mtu {} addrs={:?} rx={}B tx={}B",
                        n.name,
                        if n.is_up { "UP" } else { "DOWN" },
                        if n.lower_up { ",LOWER_UP" } else { "" },
                        n.mtu,
                        n.ipv4_addrs,
                        n.rx_bytes,
                        n.tx_bytes
                    )?;
                }
            }
            Some(ToolOutput::Psi(psi)) => {
                writeln!(
                    f,
                    "  cpu    some avg10={:.2}% avg60={:.2}% total={}us",
                    psi.cpu.some_avg10, psi.cpu.some_avg60, psi.cpu.some_total_us
                )?;
                writeln!(
                    f,
                    "  memory some avg10={:.2}% full avg10={:.2}% total={}us",
                    psi.memory.some_avg10, psi.memory.full_avg10, psi.memory.some_total_us
                )?;
                writeln!(
                    f,
                    "  io     some avg10={:.2}% full avg10={:.2}% total={}us",
                    psi.io.some_avg10, psi.io.full_avg10, psi.io.some_total_us
                )?;
            }
            Some(ToolOutput::KernelLogs(entries)) => {
                for e in entries {
                    writeln!(f, "  [<{}> {:>8}us] {}", e.level, e.timestamp_us, e.message)?;
                }
            }
            Some(ToolOutput::Hardware(hw)) => {
                writeln!(
                    f,
                    "  arch={} online_cpus={} governor={}",
                    hw.arch,
                    hw.online_cpus,
                    hw.scaling_governor.as_deref().unwrap_or("n/a")
                )?;
            }
            Some(ToolOutput::Mutated { summary }) => {
                writeln!(f, "  {}", summary)?;
            }
            None => {}
        }
        Ok(())
    }
}

// ---------------------------------------------------------------------------
// Kernel Reflex Events, Snapshots & Safety Outcomes
// ---------------------------------------------------------------------------

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum PsiResource {
    Cpu,
    Memory,
    Io,
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(tag = "event", rename_all = "snake_case")]
pub enum KernelEvent {
    PsiSpike {
        resource: PsiResource,
        some_avg10: f32,
        full_avg10: f32,
    },
    KernelLogAlert {
        level: u8,
        seq: u64,
        message: String,
    },
    Uevent {
        action: String,
        subsystem: String,
        devpath: String,
    },
    RollbackTriggered {
        tool_name: String,
        reason: String,
        restored_summary: String,
    },
}

impl fmt::Display for KernelEvent {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::PsiSpike {
                resource,
                some_avg10,
                full_avg10,
            } => write!(
                f,
                "[reflex] PSI {:?} pressure spike: some_avg10={:.2}% full_avg10={:.2}%",
                resource, some_avg10, full_avg10
            ),
            Self::KernelLogAlert { level, message, .. } => {
                write!(f, "[reflex] kmsg<{}>: {}", level, message)
            }
            Self::Uevent {
                action,
                subsystem,
                devpath,
            } => write!(f, "[reflex] uevent {} [{}] {}", action, subsystem, devpath),
            Self::RollbackTriggered {
                tool_name,
                reason,
                restored_summary,
            } => write!(
                f,
                "[rollback] {} auto-reverted ({}) -> {}",
                tool_name, reason, restored_summary
            ),
        }
    }
}

/// Pre-mutation kernel state captured prior to executing a `Reversible` tool.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub enum StateSnapshot {
    NetInterface {
        iface: String,
        was_up: bool,
        mtu: u32,
        ipv4_addrs: Vec<String>,
    },
    CpuGovernor {
        previous_governors: Vec<(u32, String)>,
    },
    Sysctl {
        key: String,
        previous_value: String,
    },
}

/// Built-in fork-only fault injectors for live self-healing and resilience verification.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum ChaosKind {
    /// Fork an in-binary child process that touches anonymous pages to trigger PSI/RSS spikes.
    MemHog { megabytes: usize },
    /// Drop primary non-loopback interface (`eth0`) to demonstrate connectivity fault detection.
    NetDrop,
    /// Reap all active synthetic chaos children cleanly.
    StopAll,
}

/// Empirical result of `!prove-noshell` demonstrating both `seccomp` `EPERM` and `ENOENT`.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct NoShellProof {
    pub sh_exists_in_vfs: bool,
    pub execve_errno: i32,
    pub execve_error_name: String,
    pub summary: String,
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct ModelRuntimeInfo {
    pub loaded: bool,
    pub arch: String,
    pub model_path: String,
    pub quantized_format: String,
    pub pinned_idle_cpus: Vec<usize>,
    pub system_kv_tokens: usize,
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct LlmInferenceOutcome {
    pub raw_json: String,
    pub tool: SysAdminTool,
    pub generated_tokens: usize,
    pub elapsed_ms: u64,
    pub tokens_per_sec: f32,
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub enum GuardedExecutionOutcome {
    Executed(ToolResult),
    RolledBack {
        attempted: ToolResult,
        probe_error: String,
        restored_summary: String,
    },
    ConfirmationRequired {
        tool: SysAdminTool,
        prompt: String,
    },
    Rejected(String),
}

// ---------------------------------------------------------------------------
// Subsystem Traits
// ---------------------------------------------------------------------------

pub trait SyscallExecutor: Send + Sync {
    fn execute(&self, tool: &SysAdminTool) -> ToolResult;
    fn snapshot_before(&self, tool: &SysAdminTool) -> Result<Option<StateSnapshot>, String>;
    fn restore_snapshot(&self, snapshot: &StateSnapshot) -> Result<String, String>;
    fn health_probe(&self, snapshot: &StateSnapshot) -> Result<(), String>;
    fn describe_pid(&self, pid: u32) -> Option<ProcessSummary>;
}

pub trait LlmConstrainedEngine: Send + Sync {
    fn infer_tool(
        &self,
        user_prompt: &str,
        recent_events: &[KernelEvent],
    ) -> Result<LlmInferenceOutcome, String>;
    fn model_info(&self) -> ModelRuntimeInfo;
}

pub trait ReflexController: Send + Sync {
    fn execute_guarded(
        &self,
        tool: &SysAdminTool,
        executor: &dyn SyscallExecutor,
        confirmed_destructive: bool,
    ) -> GuardedExecutionOutcome;
    fn recent_events(&self, limit: usize) -> Vec<KernelEvent>;
    fn pet_watchdog(&self) -> Result<(), String>;
}

pub trait SystemControl: Send + Sync {
    fn trigger_chaos(&self, kind: ChaosKind) -> Result<String, String>;
    fn prove_no_shell(&self) -> NoShellProof;
    fn request_shutdown(&self, mode: RebootMode) -> Result<(), String>;
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn safety_classes_match_contract() {
        assert_eq!(SysAdminTool::GetMemoryStats.safety_class(), ToolSafetyClass::ReadOnly);
        assert_eq!(
            SysAdminTool::SetLinkState {
                iface: "eth0".into(),
                up: false,
                mtu: None
            }
            .safety_class(),
            ToolSafetyClass::Reversible
        );
        assert_eq!(
            SysAdminTool::KillProcess {
                pid: 42,
                signal: SignalKind::SIGKILL
            }
            .safety_class(),
            ToolSafetyClass::Destructive
        );
    }

    #[test]
    fn pid_one_and_zero_are_unconditionally_protected() {
        for pid in [0, 1] {
            let tool = SysAdminTool::KillProcess {
                pid,
                signal: SignalKind::SIGKILL,
            };
            assert_eq!(
                tool.validate(),
                Err(ContractValidationError::ProtectedPid(pid))
            );
        }
        let valid = SysAdminTool::KillProcess {
            pid: 2,
            signal: SignalKind::SIGTERM,
        };
        assert!(valid.validate().is_ok());
    }

    #[test]
    fn serde_roundtrip_and_schema_generation_succeed() {
        let call = SysAdminTool::SetLinkState {
            iface: "eth0".into(),
            up: true,
            mtu: Some(1500),
        };
        let json = serde_json::to_string(&call).expect("serialize");
        assert!(json.contains(r#""tool":"set_link_state""#));
        let decoded: SysAdminTool = serde_json::from_str(&json).expect("deserialize");
        assert_eq!(decoded, call);

        let schema = SysAdminTool::json_schema();
        let schema_json = serde_json::to_string(&schema).expect("schema json");
        assert!(schema_json.contains("kill_process"));
        assert!(schema_json.contains("set_link_state"));
    }
}

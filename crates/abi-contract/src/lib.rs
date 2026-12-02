//! Frozen `v0.2.0` ABI contract shared across all `svc0-os` subsystems.
//!
//! Defines:
//! - [`SysAdminTool`], [`AgentDecision`], and [`ToolSafetyClass`] (JSON-Schema-derived contracts)
//! - [`ToolResult`], [`ConversationTurn`], and bounded telemetry/package/service output payloads
//! - [`KernelEvent`] and [`StateSnapshot`] for `epoll` reflexes and dead-man's-switch rollback
//! - Pure-Rust subsystem traits ([`SyscallExecutor`], [`LlmConstrainedEngine`], [`ReflexController`], [`SystemControl`])

use core::fmt;
use schemars::JsonSchema;
use serde::{Deserialize, Serialize};
use std::collections::BTreeMap;

pub mod iterator;
pub mod plugin;
pub use iterator::*;
pub use plugin::*;

/// Hard ceiling on process rows returned to prevent LLM KV-cache prefill bloat.
pub const MAX_PROCESS_ROWS: usize = 15;
/// Hard ceiling on kernel log lines returned per call.
pub const MAX_KMSG_LINES: usize = 25;
/// Hard ceiling on package search results returned per call.
pub const MAX_PACKAGE_ROWS: usize = 20;
/// Hard ceiling on service log lines returned per call.
pub const MAX_SERVICE_LOG_LINES: usize = 40;
/// Hard ceiling on log lookback window in seconds (`86,400` s = 24 hours).
pub const MAX_LOG_SINCE_SEC: u32 = 86_400;
/// Hard ceiling on CLI arguments passed to a supervised or one-shot binary.
pub const MAX_BINARY_ARGS: usize = 8;
/// Hard ceiling on managed file content written via `WriteManagedFile` (16 KiB).
pub const MAX_MANAGED_FILE_BYTES: usize = 16 * 1024;
/// Hard ceiling on BLE scan results returned per call (sorted descending by RSSI).
pub const MAX_BLE_SCAN_ROWS: usize = 20;
/// Hard ceiling on BLE Advertisement / Scan-Response hex payload length (`502` hex chars = `251` B Ext Adv).
pub const MAX_BLE_ADV_HEX_CHARS: usize = 502;
/// Hard ceiling on BLE GATT attribute write hex payload length (`1024` hex chars = `512` B ATT max).
pub const MAX_BLE_GATT_HEX_CHARS: usize = 1024;

/// Shell binary names unconditionally banned from `InstallPackage`, `RemovePackage`,
/// `UpsertService`, and `RunPackageBinary`.
pub const FORBIDDEN_SHELL_BINARIES: &[&str] = &[
    "sh",
    "ash",
    "bash",
    "dash",
    "zsh",
    "ksh",
    "csh",
    "tcsh",
    "fish",
    concat!("busy", "box"),
];

/// Return `true` when `s` matches a forbidden shell stem (`sh`, `bash`, `busybox`, etc.)
/// either exact case-insensitively or followed by a non-alphabetic separator or version
/// (`bash-1.0`, `busybox_static`, `sh5`, `ash.real`), while permitting legitimate package
/// and binary names whose alphabetic stem continues (`openssh`, `sshfs`, `shadow`, `sha256sum`).
pub fn is_forbidden_shell_binary(s: &str) -> bool {
    let bytes = s.as_bytes();
    FORBIDDEN_SHELL_BINARIES.iter().any(|sh| {
        let sh_b = sh.as_bytes();
        if bytes.len() < sh_b.len() || !bytes[..sh_b.len()].eq_ignore_ascii_case(sh_b) {
            return false;
        }
        match bytes.get(sh_b.len()) {
            None => true,
            Some(&next_b) => !next_b.is_ascii_alphabetic(),
        }
    })
}

/// Managed directory prefixes allowed for `ReadConfigFile` and `WriteManagedFile`.
pub const ALLOWED_MANAGED_FILE_PREFIXES: &[&str] = &["/etc/", "/var/www/", "/data/"];

/// Sensitive paths denied to `ReadConfigFile` and `WriteManagedFile`.
pub const PROTECTED_FILE_PATHS: &[&str] = &[
    "/etc/shadow",
    "/etc/gshadow",
    "/etc/passwd",
    "/etc/group",
    "/etc/ssh/ssh_host_ed25519_key",
    "/data/etc/ssh/ssh_host_ed25519_key",
    "/data/overlay/lower/etc/ssh/ssh_host_ed25519_key",
    "/data/overlay/upper/etc/ssh/ssh_host_ed25519_key",
    "/etc/ssh/authorized_keys",
    "/data/etc/ssh/authorized_keys",
    "/data/overlay/lower/etc/ssh/authorized_keys",
    "/data/overlay/upper/etc/ssh/authorized_keys",
    "/boot/authorized_keys",
    "/var/lib/svc0/ssh/boot_authorized_keys.sha256",
    "/data/var/lib/svc0/ssh/boot_authorized_keys.sha256",
    "/data/overlay/upper/var/lib/svc0/ssh/boot_authorized_keys.sha256",
    "/etc/wpa_supplicant/wpa_supplicant.conf",
    "/data/etc/wpa_supplicant/wpa_supplicant.conf",
    "/etc/wpa_supplicant.conf",
    "/data/etc/wpa_supplicant.conf",
    "/etc/svc0/plugins-state.json",
    "/data/etc/svc0/plugins-state.json",
    "/etc/svc0/packages.lock.json",
    "/data/etc/svc0/packages.lock.json",
    "/boot/wifi.conf",
    "/var/lib/svc0/ble/bonds.json",
    "/data/var/lib/svc0/ble/bonds.json",
    "/data/overlay/upper/var/lib/svc0/ble/bonds.json",
    "/boot/ble.conf",
];

/// Returns `true` if `p` targets `svc0` plugin manifests, service specs, state files,
/// or `.svc0.lock.json` compiled lockfiles that must never be mutated via `WriteManagedFile`.
pub fn is_protected_svc0_control_path(p: &str) -> bool {
    p == "/etc/svc0/plugins"
        || p.starts_with("/etc/svc0/plugins/")
        || p == "/data/etc/svc0/plugins"
        || p.starts_with("/data/etc/svc0/plugins/")
        || p == "/etc/svc0/services"
        || p.starts_with("/etc/svc0/services/")
        || p == "/data/etc/svc0/services"
        || p.starts_with("/data/etc/svc0/services/")
        || p.ends_with(".lock.json")
}

/// 3-tier safety classification governing execution and watchdog rollback.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize, JsonSchema)]
#[serde(rename_all = "snake_case")]
pub enum ToolSafetyClass {
    /// Pure read-only telemetry or diagnostic inspection. Executes immediately.
    ReadOnly,
    /// Reversible mutation (`rtnetlink`, `sysctl`, governor, APK install, service start/config, managed file).
    /// Captures a pre-mutation [`StateSnapshot`], arms `/dev/watchdog` + health probe,
    /// and automatically reverts if the probe fails.
    Reversible,
    /// Terminates processes, stops services, removes packages, executes mutating binaries, or reboots.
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

/// Lifecycle control action for a supervised background service.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize, JsonSchema)]
#[serde(rename_all = "snake_case")]
pub enum ServiceAction {
    Start,
    Stop,
    Restart,
}

/// Bluetooth Low Energy device address type (`BDADDR_LE_PUBLIC` vs `BDADDR_LE_RANDOM`).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize, JsonSchema)]
#[serde(rename_all = "snake_case")]
pub enum BleAddrType {
    Public,
    Random,
}

/// Kernel `BT_SECURITY` link encryption and authentication tier (`low`=1, `medium`=2, `high`=3 MITM, `fips`=4 SC+MITM).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize, JsonSchema)]
#[serde(rename_all = "snake_case")]
pub enum BleSecurityLevel {
    Low,
    Medium,
    High,
    Fips,
}

/// Controller LE Secure Connections (`MGMT_OP_SET_SC`) enforcement mode.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize, JsonSchema)]
#[serde(rename_all = "snake_case")]
pub enum BleScMode {
    Off,
    On,
    Only,
}

/// SMP Pairing Input/Output capability (`MGMT_OP_SET_IO_CAPABILITY`).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize, JsonSchema)]
#[serde(rename_all = "snake_case")]
pub enum BleIoCapability {
    NoInputNoOutput,
    DisplayOnly,
    DisplayYesNo,
    KeyboardOnly,
    KeyboardDisplay,
}

/// High-level or custom BLE advertising payload preset (`custom`, `bthome_telemetry`, `ibeacon`, `eddystone_url`, `gatt_peripheral`).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize, JsonSchema)]
#[serde(rename_all = "snake_case")]
pub enum BleAdvPreset {
    Custom,
    BthomeTelemetry,
    Ibeacon,
    EddystoneUrl,
    GattPeripheral,
}

/// Attribute access and notification flags for a local GATT Peripheral characteristic.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize, JsonSchema)]
#[serde(rename_all = "snake_case")]
pub enum BleGattPermission {
    Read,
    ReadWrite,
    ReadNotify,
    ReadWriteNotify,
}

fn deserialize_strict_unit<'de, D>(deserializer: D) -> Result<(), D::Error>
where
    D: serde::Deserializer<'de>,
{
    struct StrictEmptyMapVisitor;
    impl<'de> serde::de::Visitor<'de> for StrictEmptyMapVisitor {
        type Value = ();

        fn expecting(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
            f.write_str("unit variant with no extra fields")
        }

        fn visit_unit<E: serde::de::Error>(self) -> Result<(), E> {
            Ok(())
        }

        fn visit_map<M: serde::de::MapAccess<'de>>(self, mut map: M) -> Result<(), M::Error> {
            if let Some(key) = map.next_key::<String>()? {
                return Err(serde::de::Error::unknown_field(&key, &[]));
            }
            Ok(())
        }
    }

    deserializer.deserialize_struct("StrictUnit", &[], StrictEmptyMapVisitor)
}

/// Schema-locked syscall, package, service, and config tool enum.
///
/// Every Tier-1 Gemma tool-selection pass is constrained via a deterministic token-level
/// DFA derived from this enum's JSON Schema so shell commands or unknown tools have
/// zero probability (`-inf` logit).
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize, JsonSchema)]
#[serde(tag = "tool", rename_all = "snake_case", deny_unknown_fields)]
pub enum SysAdminTool {
    /// List top processes sorted descending by resident memory (RSS), capped at 15 rows.
    ListProcesses {
        #[serde(default)]
        limit: Option<usize>,
    },
    /// Read system memory telemetry (`/proc/meminfo`).
    #[serde(deserialize_with = "deserialize_strict_unit")]
    GetMemoryStats,
    /// Query filesystem usage (`statvfs`) across mounted paths or a specific mountpoint.
    GetDiskUsage {
        #[serde(default)]
        path: Option<String>,
    },
    /// List network interfaces, link states, MTU, and IP addresses.
    #[serde(deserialize_with = "deserialize_strict_unit")]
    ListNetInterfaces,
    /// Read cgroup v2 Pressure Stall Information (`/proc/pressure/{cpu,memory,io}`).
    #[serde(deserialize_with = "deserialize_strict_unit")]
    GetPsiPressure,
    /// Read recent kernel ring-buffer messages (`/dev/kmsg`).
    ReadKernelLogs {
        #[serde(default)]
        lines: Option<usize>,
        #[serde(default)]
        since_sec: Option<u32>,
    },
    /// Read CPU governor, online core count, thermal zones, and optional Stage-2 rail sensors.
    #[serde(deserialize_with = "deserialize_strict_unit")]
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
    /// Search the Alpine `APKINDEX` package catalog by name or keyword.
    SearchPackages {
        query: String,
    },
    /// List all Alpine packages currently installed on `/data` / `overlayfs`.
    #[serde(deserialize_with = "deserialize_strict_unit")]
    ListInstalledPackages,
    /// Cryptographically verify, resolve dependencies, and transactionally install an Alpine package.
    InstallPackage {
        name: String,
    },
    /// Remove an installed Alpine package and clean up its tracked files.
    RemovePackage {
        name: String,
    },
    /// List all supervised services, their PIDs, cgroup memory usage, and states.
    #[serde(deserialize_with = "deserialize_strict_unit")]
    ListServices,
    /// Read recent ring-buffered stdout/stderr lines from a supervised service.
    ReadServiceLogs {
        service: String,
        #[serde(default)]
        lines: Option<usize>,
        #[serde(default)]
        since_sec: Option<u32>,
    },
    /// Register or update a supervised daemon in a dedicated cgroup v2 slice and start it.
    UpsertService {
        service: String,
        binary: String,
        #[serde(default)]
        args: Vec<String>,
        #[serde(default)]
        port: Option<u16>,
    },
    /// Start, stop, or restart an existing supervised service.
    ControlService {
        service: String,
        action: ServiceAction,
    },
    /// Run a verified installed package binary directly via `execve(argv)` (never `/bin/sh`).
    RunPackageBinary {
        binary: String,
        #[serde(default)]
        args: Vec<String>,
    },
    /// Read a managed configuration or web/app text file under `/etc/`, `/var/www/`, or `/data/`.
    ReadConfigFile {
        file_path: String,
    },
    /// Atomically write a managed text file under `/etc/`, `/var/www/`, or `/data/` with rollback backup.
    WriteManagedFile {
        file_path: String,
        content: String,
    },
    /// Read wireless interface status, current SSID, signal strength, and IPv4 lease (`wlan0`).
    #[serde(deserialize_with = "deserialize_strict_unit")]
    GetWifiStatus,
    /// Scan nearby 2.4/5 GHz Wi-Fi networks sorted by signal strength (`iw dev wlan0 scan`).
    #[serde(deserialize_with = "deserialize_strict_unit")]
    ScanWifiNetworks,
    /// Connect `wlan0` to a WPA2/WPA3-PSK (or open) Wi-Fi network with automatic rollback on failure.
    ConnectWifi {
        ssid: String,
        #[serde(default)]
        psk: Option<String>,
    },
    /// List available GPIO character-device controllers (`/dev/gpiochip*`), labels, and line counts.
    #[serde(deserialize_with = "deserialize_strict_unit")]
    GpioInfo,
    /// Read digital logic level (`high`/`low`) from a GPIO pin (`chip` defaults to RPi5 RP1 header).
    GpioRead {
        #[serde(default)]
        chip: Option<u8>,
        pin: u8,
    },
    /// Drive a GPIO output line `high` (`true`) or `low` (`false`) with `StateSnapshot` rollback.
    GpioWrite {
        #[serde(default)]
        chip: Option<u8>,
        pin: u8,
        high: bool,
    },
    /// Scan 7-bit peripheral addresses (`0x08..=0x77`) on `/dev/i2c-<bus>`.
    I2cScan {
        bus: u8,
    },
    /// Read `1..=32` bytes starting at `reg` from 7-bit I2C peripheral `addr` on `/dev/i2c-<bus>`.
    I2cReadReg {
        bus: u8,
        addr: u8,
        reg: u8,
        #[serde(default)]
        len: Option<u8>,
    },
    /// Write a single byte `value` to `reg` on 7-bit I2C peripheral `addr` with rollback snapshot.
    I2cWriteReg {
        bus: u8,
        addr: u8,
        reg: u8,
        value: u8,
    },
    /// List `.svc0` automation scripts across `/data/scripts`, `/etc/svc0/scripts`, and `/boot`.
    #[serde(deserialize_with = "deserialize_strict_unit")]
    ListScripts,
    /// Execute a `.svc0` script by name or path with optional `key=value` parameters.
    RunScript {
        script: String,
        #[serde(default)]
        args: Vec<String>,
    },
    /// Invoke a verified external Alpine-packaged plugin registered in `PluginRegistry`.
    #[schemars(skip)]
    InvokePlugin {
        plugin: String,
        #[serde(default)]
        args: BTreeMap<String, PluginValue>,
        safety: ToolSafetyClass,
    },
    /// Filter an iterable OS or plugin collection and list or bind a tool across matched items.
    #[schemars(skip)]
    ForEach(ForEachSpec),
    /// Inspect BLE controller status (`hci0`), radio/security settings, active advertisements, and bonds.
    #[serde(deserialize_with = "deserialize_strict_unit")]
    BleStatus,
    /// Configure BLE controller radio, authentication (`SC`, `IO` capability, passkey), and privacy (`RPA`).
    BleConfigureAdapter {
        #[serde(default)]
        powered: Option<bool>,
        #[serde(default)]
        name: Option<String>,
        #[serde(default)]
        connectable: Option<bool>,
        #[serde(default)]
        bondable: Option<bool>,
        #[serde(default)]
        sc_mode: Option<BleScMode>,
        #[serde(default)]
        io_cap: Option<BleIoCapability>,
        #[serde(default)]
        privacy: Option<bool>,
        #[serde(default)]
        passkey: Option<u32>,
    },
    /// Scan nearby BLE devices and optionally decode IoT beacons (`BTHome v2`, `MiThermometer`, `RuuviTag`, `iBeacon`, `Eddystone`).
    BleScan {
        #[serde(default)]
        duration_ms: Option<u32>,
        #[serde(default)]
        filter: Option<String>,
        #[serde(default)]
        decode_iot: Option<bool>,
    },
    /// Configure or stop a BLE advertisement instance (IoT presets or custom raw AD / Scan-Response hex packets).
    BleConfigureAdvertising {
        enabled: bool,
        #[serde(default)]
        instance: Option<u8>,
        #[serde(default)]
        preset: Option<BleAdvPreset>,
        #[serde(default)]
        raw_adv_hex: Option<String>,
        #[serde(default)]
        raw_scan_rsp_hex: Option<String>,
        #[serde(default)]
        beacon_target: Option<String>,
        #[serde(default)]
        interval_ms: Option<u32>,
        #[serde(default)]
        tx_power_dbm: Option<i32>,
        #[serde(default)]
        connectable: Option<bool>,
        #[serde(default)]
        raw_unchecked: Option<bool>,
    },
    /// Initiate SMP pairing and persistent `0600` LTK/IRK bonding with a BLE device.
    BlePairDevice {
        bdaddr: String,
        #[serde(default)]
        addr_type: Option<BleAddrType>,
        #[serde(default)]
        security: Option<BleSecurityLevel>,
        #[serde(default)]
        passkey: Option<u32>,
    },
    /// Remove a BLE device's SMP bond keys from the kernel controller and `/var/lib/svc0/ble/bonds.json`.
    BleUnpairDevice {
        bdaddr: String,
    },
    /// Connect as GATT Central (`L2CAP ATT_CID=4`) and inspect remote services, characteristics, and IoT profiles.
    BleGattInspect {
        bdaddr: String,
        #[serde(default)]
        addr_type: Option<BleAddrType>,
        #[serde(default)]
        security: Option<BleSecurityLevel>,
    },
    /// Read a remote BLE GATT characteristic by UUID, standard IoT alias, or ATT handle.
    BleGattRead {
        bdaddr: String,
        target: String,
        #[serde(default)]
        addr_type: Option<BleAddrType>,
        #[serde(default)]
        security: Option<BleSecurityLevel>,
    },
    /// Write hex bytes to a remote BLE GATT characteristic (`WRITE_REQ` or `WRITE_CMD`) with rollback snapshot.
    BleGattWrite {
        bdaddr: String,
        target: String,
        value_hex: String,
        #[serde(default)]
        with_response: Option<bool>,
        #[serde(default)]
        addr_type: Option<BleAddrType>,
        #[serde(default)]
        security: Option<BleSecurityLevel>,
    },
    /// Configure the local GATT Peripheral server (`env_telemetry`, `nordic_uart`, or custom UUIDs + security level).
    BleConfigureGattServer {
        enabled: bool,
        #[serde(default)]
        profile: Option<String>,
        #[serde(default)]
        service_uuid: Option<String>,
        #[serde(default)]
        char_uuid: Option<String>,
        #[serde(default)]
        value_hex: Option<String>,
        #[serde(default)]
        permissions: Option<BleGattPermission>,
        #[serde(default)]
        security: Option<BleSecurityLevel>,
    },
}

/// Multi-step conversational agent turn decision constrained by `AgentDecisionMasker`.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize, JsonSchema)]
#[serde(tag = "action", rename_all = "snake_case", deny_unknown_fields)]
pub enum AgentDecision {
    /// Invoke a single schema-valid [`SysAdminTool`] and observe its result on the next step.
    Tool { tool: SysAdminTool },
    /// Conclude tool execution and stream a plain-English response to the user.
    #[serde(deserialize_with = "deserialize_strict_unit")]
    Reply,
}

impl AgentDecision {
    pub fn json_schema() -> schemars::schema::RootSchema {
        schemars::schema_for!(AgentDecision)
    }
}

fn is_valid_identifier(s: &str, max_len: usize, allow_dot_plus: bool) -> bool {
    if s.is_empty() || s.len() > max_len {
        return false;
    }
    s.bytes().all(|b| {
        b.is_ascii_alphanumeric()
            || b == b'_'
            || b == b'-'
            || (allow_dot_plus && (b == b'.' || b == b'+'))
    })
}

fn is_valid_service_identifier(s: &str) -> bool {
    is_valid_identifier(s, 32, false) && s.as_bytes()[0].is_ascii_alphabetic()
}

pub(crate) fn is_valid_managed_file_path(p: &str) -> bool {
    if p.is_empty()
        || p.len() > 512
        || p.contains("..")
        || p.contains("//")
        || p.contains("/./")
        || p.ends_with("/.")
        || p.contains('\0')
        || p.ends_with('/')
        || !ALLOWED_MANAGED_FILE_PREFIXES
            .iter()
            .any(|prefix| p.starts_with(prefix))
    {
        return false;
    }
    if PROTECTED_FILE_PATHS.contains(&p)
        || p.starts_with("/etc/apk/keys")
        || is_protected_svc0_control_path(p)
    {
        return false;
    }
    p.bytes()
        .all(|b| b.is_ascii_alphanumeric() || matches!(b, b'_' | b'.' | b'/' | b'-'))
}

/// Heuristic classifying pure version/help/read-only diagnostic CLI invocations as `ReadOnly`
/// while keeping arbitrary or mutating invocations `Destructive` (`[y/N]`).
pub fn is_readonly_binary_invocation(binary: &str, args: &[String]) -> bool {
    if args.len() == 1 && matches!(args[0].as_str(), "--version" | "-V" | "--help" | "-h") {
        return true;
    }
    match binary {
        "uname" | "whoami" | "id" | "date" | "uptime" | "ls" | "cat" | "head" | "tail" => {
            args.iter().all(|a| !a.contains("..") && !a.starts_with("/etc/shadow"))
        }
        "git" => matches!(
            args.first().map(String::as_str),
            Some("status" | "log" | "diff" | "branch" | "--version")
        ),
        "curl" => !args.iter().any(|a| {
            matches!(
                a.as_str(),
                "-o" | "-O" | "-d" | "--data" | "-F" | "-T" | "-X" | "--request" | "--upload-file"
            ) || a.starts_with("-o")
                || a.starts_with("-d")
                || a.starts_with("--output")
        }),
        _ => false,
    }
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
            Self::SearchPackages { .. } => "search_packages",
            Self::ListInstalledPackages => "list_installed_packages",
            Self::InstallPackage { .. } => "install_package",
            Self::RemovePackage { .. } => "remove_package",
            Self::ListServices => "list_services",
            Self::ReadServiceLogs { .. } => "read_service_logs",
            Self::UpsertService { .. } => "upsert_service",
            Self::ControlService { .. } => "control_service",
            Self::RunPackageBinary { .. } => "run_package_binary",
            Self::ReadConfigFile { .. } => "read_config_file",
            Self::WriteManagedFile { .. } => "write_managed_file",
            Self::GetWifiStatus => "get_wifi_status",
            Self::ScanWifiNetworks => "scan_wifi_networks",
            Self::ConnectWifi { .. } => "connect_wifi",
            Self::GpioInfo => "gpio_info",
            Self::GpioRead { .. } => "gpio_read",
            Self::GpioWrite { .. } => "gpio_write",
            Self::I2cScan { .. } => "i2c_scan",
            Self::I2cReadReg { .. } => "i2c_read_reg",
            Self::I2cWriteReg { .. } => "i2c_write_reg",
            Self::ListScripts => "list_scripts",
            Self::RunScript { .. } => "run_script",
            Self::BleStatus => "ble_status",
            Self::BleConfigureAdapter { .. } => "ble_configure_adapter",
            Self::BleScan { .. } => "ble_scan",
            Self::BleConfigureAdvertising { .. } => "ble_configure_advertising",
            Self::BlePairDevice { .. } => "ble_pair_device",
            Self::BleUnpairDevice { .. } => "ble_unpair_device",
            Self::BleGattInspect { .. } => "ble_gatt_inspect",
            Self::BleGattRead { .. } => "ble_gatt_read",
            Self::BleGattWrite { .. } => "ble_gatt_write",
            Self::BleConfigureGattServer { .. } => "ble_configure_gatt_server",
            Self::InvokePlugin { .. } => "invoke_plugin",
            Self::ForEach(_) => "for_each",
        }
    }

    /// Human- and log-facing tool/plugin name (returns the dynamic plugin name for `InvokePlugin`).
    pub fn display_name(&self) -> &str {
        match self {
            Self::InvokePlugin { plugin, .. } => plugin.as_str(),
            other => other.name(),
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
            | Self::GetHardwareTelemetry
            | Self::SearchPackages { .. }
            | Self::ListInstalledPackages
            | Self::ListServices
            | Self::ReadServiceLogs { .. }
            | Self::ReadConfigFile { .. }
            | Self::GetWifiStatus
            | Self::ScanWifiNetworks
            | Self::GpioInfo
            | Self::GpioRead { .. }
            | Self::I2cScan { .. }
            | Self::I2cReadReg { .. }
            | Self::ListScripts
            | Self::RunScript { .. }
            | Self::BleStatus
            | Self::BleScan { .. }
            | Self::BleGattInspect { .. }
            | Self::BleGattRead { .. } => ToolSafetyClass::ReadOnly,

            Self::SetLinkState { .. }
            | Self::SetCpuGovernor { .. }
            | Self::WriteSysctl { .. }
            | Self::InstallPackage { .. }
            | Self::UpsertService { .. }
            | Self::WriteManagedFile { .. }
            | Self::ConnectWifi { .. }
            | Self::GpioWrite { .. }
            | Self::I2cWriteReg { .. }
            | Self::BleConfigureAdapter { .. }
            | Self::BleConfigureAdvertising { .. }
            | Self::BlePairDevice { .. }
            | Self::BleGattWrite { .. }
            | Self::BleConfigureGattServer { .. } => ToolSafetyClass::Reversible,

            Self::ControlService { action, .. } => match action {
                ServiceAction::Start | ServiceAction::Restart => ToolSafetyClass::Reversible,
                ServiceAction::Stop => ToolSafetyClass::Destructive,
            },

            Self::RunPackageBinary { binary, args } => {
                if is_readonly_binary_invocation(binary, args) {
                    ToolSafetyClass::ReadOnly
                } else {
                    ToolSafetyClass::Destructive
                }
            }

            Self::KillProcess { .. }
            | Self::RemovePackage { .. }
            | Self::BleUnpairDevice { .. }
            | Self::SystemReboot { .. } => ToolSafetyClass::Destructive,

            Self::InvokePlugin { safety, .. } => *safety,
            Self::ForEach(spec) => spec.safety,
        }
    }

    /// Validate domain invariants before touching kernel syscalls, package DB, or supervisor.
    pub fn validate(&self) -> Result<(), ContractValidationError> {
        match self {
            Self::KillProcess { pid, .. } if *pid <= 1 => {
                Err(ContractValidationError::ProtectedPid(*pid))
            }
            Self::GetDiskUsage { path: Some(p) } => {
                if !p.starts_with('/') || p.contains("..") || p.contains('\0') {
                    return Err(ContractValidationError::InvalidManagedPath(p.clone()));
                }
                Ok(())
            }
            Self::SetLinkState { iface, mtu, .. } => {
                if iface.is_empty() || iface.len() > 15 || iface.contains('/') || iface.contains("..")
                {
                    return Err(ContractValidationError::InvalidInterface(iface.clone()));
                }
                if let Some(m) = mtu {
                    if !(68..=65535).contains(m) {
                        return Err(ContractValidationError::InvalidMtu(*m));
                    }
                }
                Ok(())
            }
            Self::WriteSysctl { key, value } => {
                if key.is_empty() || key.contains("..") || key.starts_with('/') {
                    return Err(ContractValidationError::DisallowedSysctl(key.clone()));
                }
                if value.is_empty() || value.contains('\0') {
                    return Err(ContractValidationError::DisallowedSysctl(key.clone()));
                }
                Ok(())
            }
            Self::SearchPackages { query } => {
                if !is_valid_identifier(query, 48, true) {
                    return Err(ContractValidationError::InvalidPackageName(query.clone()));
                }
                Ok(())
            }
            Self::InstallPackage { name } | Self::RemovePackage { name } => {
                if !is_valid_identifier(name, 48, true)
                    || name.starts_with('.')
                    || name.starts_with('-')
                    || is_forbidden_shell_binary(name)
                {
                    return Err(ContractValidationError::InvalidPackageName(name.clone()));
                }
                Ok(())
            }
            Self::ReadKernelLogs { since_sec, .. } => {
                if let Some(s) = since_sec {
                    if *s == 0 || *s > MAX_LOG_SINCE_SEC {
                        return Err(ContractValidationError::InvalidLogWindow(*s));
                    }
                }
                Ok(())
            }
            Self::ReadServiceLogs {
                service, since_sec, ..
            } => {
                if !is_valid_service_identifier(service) {
                    return Err(ContractValidationError::InvalidServiceName(service.clone()));
                }
                if let Some(s) = since_sec {
                    if *s == 0 || *s > MAX_LOG_SINCE_SEC {
                        return Err(ContractValidationError::InvalidLogWindow(*s));
                    }
                }
                Ok(())
            }
            Self::ControlService { service, .. } => {
                if !is_valid_service_identifier(service) {
                    return Err(ContractValidationError::InvalidServiceName(service.clone()));
                }
                Ok(())
            }
            Self::UpsertService {
                service,
                binary,
                args,
                port,
            } => {
                if !is_valid_service_identifier(service) {
                    return Err(ContractValidationError::InvalidServiceName(service.clone()));
                }
                validate_binary_and_args(binary, args)?;
                if let Some(0) = port {
                    return Err(ContractValidationError::InvalidPort(0));
                }
                Ok(())
            }
            Self::RunPackageBinary { binary, args } => validate_binary_and_args(binary, args),
            Self::ReadConfigFile { file_path } => {
                if !is_valid_managed_file_path(file_path) {
                    return Err(ContractValidationError::InvalidManagedPath(
                        file_path.clone(),
                    ));
                }
                Ok(())
            }
            Self::WriteManagedFile { file_path, content } => {
                if !is_valid_managed_file_path(file_path) {
                    return Err(ContractValidationError::InvalidManagedPath(
                        file_path.clone(),
                    ));
                }
                if content.len() > MAX_MANAGED_FILE_BYTES || content.contains('\0') {
                    return Err(ContractValidationError::InvalidFileContent(
                        "content exceeds 16 KiB or contains NUL bytes".to_string(),
                    ));
                }
                Ok(())
            }
            Self::ConnectWifi { ssid, psk } => {
                if ssid.is_empty()
                    || ssid.len() > 32
                    || ssid.bytes().any(|b| !(0x20..=0x7E).contains(&b) || b == b'"' || b == b'\\')
                {
                    return Err(ContractValidationError::InvalidWifiConfig(
                        "SSID must be 1..=32 printable ASCII characters without quotes or backslashes"
                            .to_string(),
                    ));
                }
                if let Some(pass) = psk {
                    if pass.len() < 8
                        || pass.len() > 63
                        || pass
                            .bytes()
                            .any(|b| !(0x20..=0x7E).contains(&b) || b == b'"' || b == b'\\')
                    {
                        return Err(ContractValidationError::InvalidWifiConfig(
                            "WPA2/WPA3 PSK must be 8..=63 printable ASCII characters".to_string(),
                        ));
                    }
                }
                Ok(())
            }
            Self::GpioRead { chip, pin } | Self::GpioWrite { chip, pin, .. } => {
                if chip.unwrap_or(0) > 15 {
                    return Err(ContractValidationError::InvalidGpioSpec(format!(
                        "GPIO chip index {} out of bounds (0..=15)",
                        chip.unwrap_or(0)
                    )));
                }
                if *pin > 63 {
                    return Err(ContractValidationError::InvalidGpioSpec(format!(
                        "GPIO pin offset {pin} out of bounds (0..=63)"
                    )));
                }
                Ok(())
            }
            Self::I2cScan { bus } => {
                if *bus > 15 {
                    return Err(ContractValidationError::InvalidI2cSpec(format!(
                        "I2C bus {bus} out of bounds (0..=15)"
                    )));
                }
                Ok(())
            }
            Self::I2cReadReg {
                bus,
                addr,
                len,
                ..
            } => {
                if *bus > 15 {
                    return Err(ContractValidationError::InvalidI2cSpec(format!(
                        "I2C bus {bus} out of bounds (0..=15)"
                    )));
                }
                if !(0x08..=0x77).contains(addr) {
                    return Err(ContractValidationError::InvalidI2cSpec(format!(
                        "I2C 7-bit address 0x{addr:02x} out of valid peripheral range (0x08..=0x77)"
                    )));
                }
                let n = len.unwrap_or(1);
                if !(1..=32).contains(&n) {
                    return Err(ContractValidationError::InvalidI2cSpec(format!(
                        "I2C read length {n} out of bounds (1..=32)"
                    )));
                }
                Ok(())
            }
            Self::I2cWriteReg { bus, addr, .. } => {
                if *bus > 15 {
                    return Err(ContractValidationError::InvalidI2cSpec(format!(
                        "I2C bus {bus} out of bounds (0..=15)"
                    )));
                }
                if !(0x08..=0x77).contains(addr) {
                    return Err(ContractValidationError::InvalidI2cSpec(format!(
                        "I2C 7-bit address 0x{addr:02x} out of valid peripheral range (0x08..=0x77)"
                    )));
                }
                Ok(())
            }
            Self::RunScript { script, args } => validate_script_invocation(script, args),
            Self::InvokePlugin { plugin, args, .. } => {
                plugin::validate_invoke_plugin_variant(plugin, args)
            }
            Self::ForEach(spec) => spec.validate(),
            Self::BleConfigureAdapter { name, passkey, .. } => {
                if let Some(n) = name {
                    if n.is_empty()
                        || n.len() > 32
                        || n.bytes().any(|b| !(0x20..=0x7E).contains(&b) || b == b'"' || b == b'\\')
                    {
                        return Err(ContractValidationError::InvalidBleSpec(
                            "BLE adapter name must be 1..=32 printable ASCII characters".to_string(),
                        ));
                    }
                }
                if let Some(pk) = passkey {
                    if *pk > 999_999 {
                        return Err(ContractValidationError::InvalidBleSpec(format!(
                            "BLE SMP passkey {pk} out of 6-digit bounds (0..=999999)"
                        )));
                    }
                }
                Ok(())
            }
            Self::BleScan {
                duration_ms,
                filter,
                ..
            } => {
                if let Some(ms) = duration_ms {
                    if !(100..=30_000).contains(ms) {
                        return Err(ContractValidationError::InvalidBleSpec(format!(
                            "BLE scan duration {ms} ms out of bounds (100..=30000)"
                        )));
                    }
                }
                if let Some(f) = filter {
                    if f.is_empty()
                        || f.len() > 48
                        || f.bytes().any(|b| !(0x20..=0x7E).contains(&b) || b == b'"' || b == b'\\')
                    {
                        return Err(ContractValidationError::InvalidBleSpec(
                            "BLE scan filter must be 1..=48 printable ASCII characters".to_string(),
                        ));
                    }
                }
                Ok(())
            }
            Self::BleConfigureAdvertising {
                enabled,
                instance,
                preset,
                raw_adv_hex,
                raw_scan_rsp_hex,
                beacon_target,
                interval_ms,
                tx_power_dbm,
                raw_unchecked,
                ..
            } => {
                if let Some(inst) = instance {
                    if !(1..=5).contains(inst) {
                        return Err(ContractValidationError::InvalidBleSpec(format!(
                            "BLE advertising instance {inst} out of bounds (1..=5)"
                        )));
                    }
                }
                if let Some(ms) = interval_ms {
                    if !(20..=10_240).contains(ms) {
                        return Err(ContractValidationError::InvalidBleSpec(format!(
                            "BLE advertising interval {ms} ms out of bounds (20..=10240)"
                        )));
                    }
                }
                if let Some(dbm) = tx_power_dbm {
                    if !(-40..=20).contains(dbm) {
                        return Err(ContractValidationError::InvalidBleSpec(format!(
                            "BLE TX power {dbm} dBm out of bounds (-40..=20)"
                        )));
                    }
                }
                let unchecked = raw_unchecked.unwrap_or(false);
                if let Some(adv) = raw_adv_hex {
                    let bytes = decode_valid_hex(adv, MAX_BLE_ADV_HEX_CHARS).map_err(|e| {
                        ContractValidationError::InvalidBleSpec(format!("raw_adv_hex: {e}"))
                    })?;
                    if bytes.is_empty() {
                        return Err(ContractValidationError::InvalidBleSpec(
                            "raw_adv_hex must not be empty when specified".to_string(),
                        ));
                    }
                    if !unchecked {
                        validate_ble_ad_ltv(&bytes)
                            .map_err(ContractValidationError::InvalidBleSpec)?;
                    }
                } else if *enabled && matches!(preset, Some(BleAdvPreset::Custom) | None) && beacon_target.is_none() {
                    return Err(ContractValidationError::InvalidBleSpec(
                        "custom BLE advertising requires raw_adv_hex or a non-custom preset".to_string(),
                    ));
                }
                if let Some(rsp) = raw_scan_rsp_hex {
                    let bytes = decode_valid_hex(rsp, MAX_BLE_ADV_HEX_CHARS).map_err(|e| {
                        ContractValidationError::InvalidBleSpec(format!("raw_scan_rsp_hex: {e}"))
                    })?;
                    if !bytes.is_empty() && !unchecked {
                        validate_ble_ad_ltv(&bytes)
                            .map_err(ContractValidationError::InvalidBleSpec)?;
                    }
                }
                if let Some(bt) = beacon_target {
                    if bt.is_empty()
                        || bt.len() > 96
                        || bt.bytes().any(|b| !(0x20..=0x7E).contains(&b) || b == b'"' || b == b'\\')
                    {
                        return Err(ContractValidationError::InvalidBleSpec(
                            "beacon_target must be 1..=96 printable ASCII characters".to_string(),
                        ));
                    }
                }
                Ok(())
            }
            Self::BlePairDevice {
                bdaddr, passkey, ..
            } => {
                if !is_valid_bdaddr(bdaddr) {
                    return Err(ContractValidationError::InvalidBleSpec(format!(
                        "invalid BLE MAC address '{bdaddr}' (expected XX:XX:XX:XX:XX:XX)"
                    )));
                }
                if let Some(pk) = passkey {
                    if *pk > 999_999 {
                        return Err(ContractValidationError::InvalidBleSpec(format!(
                            "BLE SMP passkey {pk} out of 6-digit bounds (0..=999999)"
                        )));
                    }
                }
                Ok(())
            }
            Self::BleUnpairDevice { bdaddr } | Self::BleGattInspect { bdaddr, .. } => {
                if !is_valid_bdaddr(bdaddr) {
                    return Err(ContractValidationError::InvalidBleSpec(format!(
                        "invalid BLE MAC address '{bdaddr}' (expected XX:XX:XX:XX:XX:XX)"
                    )));
                }
                Ok(())
            }
            Self::BleGattRead { bdaddr, target, .. } => {
                if !is_valid_bdaddr(bdaddr) {
                    return Err(ContractValidationError::InvalidBleSpec(format!(
                        "invalid BLE MAC address '{bdaddr}' (expected XX:XX:XX:XX:XX:XX)"
                    )));
                }
                if !is_valid_ble_gatt_target(target) {
                    return Err(ContractValidationError::InvalidBleSpec(format!(
                        "invalid BLE GATT target '{target}' (expected short/128-bit UUID, alias, or handle:0xNNNN)"
                    )));
                }
                Ok(())
            }
            Self::BleGattWrite {
                bdaddr,
                target,
                value_hex,
                ..
            } => {
                if !is_valid_bdaddr(bdaddr) {
                    return Err(ContractValidationError::InvalidBleSpec(format!(
                        "invalid BLE MAC address '{bdaddr}' (expected XX:XX:XX:XX:XX:XX)"
                    )));
                }
                if !is_valid_ble_gatt_target(target) {
                    return Err(ContractValidationError::InvalidBleSpec(format!(
                        "invalid BLE GATT target '{target}' (expected short/128-bit UUID, alias, or handle:0xNNNN)"
                    )));
                }
                let bytes = decode_valid_hex(value_hex, MAX_BLE_GATT_HEX_CHARS).map_err(|e| {
                    ContractValidationError::InvalidBleSpec(format!("value_hex: {e}"))
                })?;
                if bytes.is_empty() {
                    return Err(ContractValidationError::InvalidBleSpec(
                        "BLE GATT write value_hex must contain at least 1 byte".to_string(),
                    ));
                }
                Ok(())
            }
            Self::BleConfigureGattServer {
                enabled,
                profile,
                service_uuid,
                char_uuid,
                value_hex,
                ..
            } => {
                if let Some(p) = profile {
                    if !is_valid_identifier(p, 32, false) {
                        return Err(ContractValidationError::InvalidBleSpec(format!(
                            "invalid GATT server profile '{p}'"
                        )));
                    }
                }
                if let Some(su) = service_uuid {
                    if !is_valid_ble_uuid(su) {
                        return Err(ContractValidationError::InvalidBleSpec(format!(
                            "invalid BLE service_uuid '{su}'"
                        )));
                    }
                }
                if let Some(cu) = char_uuid {
                    if !is_valid_ble_uuid(cu) {
                        return Err(ContractValidationError::InvalidBleSpec(format!(
                            "invalid BLE char_uuid '{cu}'"
                        )));
                    }
                }
                if let Some(vh) = value_hex {
                    let _ = decode_valid_hex(vh, MAX_BLE_GATT_HEX_CHARS).map_err(|e| {
                        ContractValidationError::InvalidBleSpec(format!("value_hex: {e}"))
                    })?;
                }
                if *enabled && profile.is_none() && service_uuid.is_none() {
                    return Err(ContractValidationError::InvalidBleSpec(
                        "enabling BLE GATT server requires profile or service_uuid".to_string(),
                    ));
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

fn validate_binary_and_args(
    binary: &str,
    args: &[String],
) -> Result<(), ContractValidationError> {
    if !is_valid_identifier(binary, 32, true)
        || binary.starts_with('.')
        || binary.starts_with('-')
        || is_forbidden_shell_binary(binary)
    {
        return Err(ContractValidationError::ForbiddenBinary(binary.to_string()));
    }
    if args.len() > MAX_BINARY_ARGS {
        return Err(ContractValidationError::TooManyBinaryArgs(args.len()));
    }
    for a in args {
        let stripped_bin = a.strip_prefix("/bin/").or_else(|| a.strip_prefix("/usr/bin/"));
        let is_shell_arg = stripped_bin.is_some_and(is_forbidden_shell_binary);
        if a.is_empty()
            || a.len() > 512
            || a.contains('\0')
            || a.contains("..")
            || is_shell_arg
        {
            return Err(ContractValidationError::InvalidBinaryArg(a.clone()));
        }
    }
    Ok(())
}

/// Validate `.svc0` script target identifier or managed script path and `key=value` parameters.
pub fn validate_script_invocation(
    script: &str,
    args: &[String],
) -> Result<(), ContractValidationError> {
    if script.is_empty() || script.len() > 256 || script.contains("..") || script.contains('\0') {
        return Err(ContractValidationError::InvalidScriptSpec(format!(
            "invalid script name or path '{script}'"
        )));
    }
    if script.starts_with('/') {
        let allowed_script_prefix = script.starts_with("/data/scripts/")
            || script.starts_with("/etc/svc0/scripts/")
            || script.starts_with("/boot/");
        if !allowed_script_prefix
            || !script.ends_with(".svc0")
            || !script
                .bytes()
                .all(|b| b.is_ascii_alphanumeric() || matches!(b, b'_' | b'.' | b'/' | b'-'))
        {
            return Err(ContractValidationError::InvalidScriptSpec(format!(
                "script path '{script}' must reside under /data/scripts/, /etc/svc0/scripts/, or /boot/ and end with .svc0"
            )));
        }
    } else {
        let first = script.as_bytes()[0];
        if !(first.is_ascii_alphanumeric() || first == b'_')
            || !script
                .bytes()
                .all(|b| b.is_ascii_alphanumeric() || matches!(b, b'_' | b'.' | b'-'))
            || script.len() > 64
        {
            return Err(ContractValidationError::InvalidScriptSpec(format!(
                "invalid script identifier '{script}'"
            )));
        }
    }

    if args.len() > MAX_BINARY_ARGS {
        return Err(ContractValidationError::TooManyBinaryArgs(args.len()));
    }
    for arg in args {
        if arg.is_empty()
            || arg.len() > 256
            || arg.contains('\0')
            || arg.contains('\r')
            || arg.contains('\n')
            || arg.contains("..")
        {
            return Err(ContractValidationError::InvalidScriptSpec(format!(
                "invalid script argument '{arg}'"
            )));
        }
        let Some((k, _v)) = arg.split_once('=') else {
            return Err(ContractValidationError::InvalidScriptSpec(format!(
                "script argument '{arg}' must have key=value format"
            )));
        };
        if k.is_empty()
            || k.len() > 32
            || !(k.as_bytes()[0].is_ascii_alphabetic() || k.as_bytes()[0] == b'_')
            || !k.bytes().all(|b| b.is_ascii_alphanumeric() || b == b'_')
        {
            return Err(ContractValidationError::InvalidScriptSpec(format!(
                "invalid script parameter name '{k}'"
            )));
        }
    }
    Ok(())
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
    #[error("invalid package name or query '{0}'")]
    InvalidPackageName(String),
    #[error("invalid service identifier '{0}'")]
    InvalidServiceName(String),
    #[error("log lookback window {0}s out of bounds (1..={MAX_LOG_SINCE_SEC})")]
    InvalidLogWindow(u32),
    #[error("forbidden or invalid binary '{0}' (shells and path traversal are banned)")]
    ForbiddenBinary(String),
    #[error("too many binary arguments ({0} > {MAX_BINARY_ARGS})")]
    TooManyBinaryArgs(usize),
    #[error("invalid or unsafe binary argument '{0}'")]
    InvalidBinaryArg(String),
    #[error("invalid TCP health-probe port {0}")]
    InvalidPort(u16),
    #[error("disallowed managed file path '{0}' (must reside under /etc/, /var/www/, or /data/ and avoid protected files)")]
    InvalidManagedPath(String),
    #[error("invalid managed file content: {0}")]
    InvalidFileContent(String),
    #[error("invalid Wi-Fi configuration: {0}")]
    InvalidWifiConfig(String),
    #[error("invalid GPIO specification: {0}")]
    InvalidGpioSpec(String),
    #[error("invalid I2C specification: {0}")]
    InvalidI2cSpec(String),
    #[error("invalid script invocation: {0}")]
    InvalidScriptSpec(String),
    #[error("invalid plugin invocation: {0}")]
    InvalidPluginCall(String),
    #[error("invalid BLE specification: {0}")]
    InvalidBleSpec(String),
}

/// Validate canonical 6-octet BLE MAC address (`"AA:BB:CC:DD:EE:FF"`).
pub fn is_valid_bdaddr(s: &str) -> bool {
    let b = s.as_bytes();
    if b.len() != 17 {
        return false;
    }
    for i in 0..17 {
        if i % 3 == 2 {
            if b[i] != b':' {
                return false;
            }
        } else if !b[i].is_ascii_hexdigit() {
            return false;
        }
    }
    true
}

/// Validate 16-bit short UUID (`"181a"`) or canonical 128-bit UUID (`"8-4-4-4-12"` hex).
pub fn is_valid_ble_uuid(s: &str) -> bool {
    let stripped = s.strip_prefix("0x").or_else(|| s.strip_prefix("0X")).unwrap_or(s);
    if stripped.len() == 4 {
        return stripped.bytes().all(|b| b.is_ascii_hexdigit());
    }
    let b = s.as_bytes();
    if b.len() != 36 {
        return false;
    }
    for (idx, &ch) in b.iter().enumerate() {
        if matches!(idx, 8 | 13 | 18 | 23) {
            if ch != b'-' {
                return false;
            }
        } else if !ch.is_ascii_hexdigit() {
            return false;
        }
    }
    true
}

/// Strip all Unicode/ASCII control characters (`0x00..=0x1F`, `0x7F`, C1 `0x80..=0x9F`) from
/// untrusted RF / peripheral text so advertisements or GATT values cannot inject terminal
/// escape sequences (`ESC`, `BEL`, `CR`/`LF`) or forge console log lines.
pub fn sanitize_untrusted_text(s: &str) -> String {
    s.chars().filter(|c| !c.is_control()).collect()
}

/// Validate BLE GATT target selector (UUID, `handle:0x0012` / `0x0012`, or standard IoT alias).
pub fn is_valid_ble_gatt_target(s: &str) -> bool {
    if is_valid_ble_uuid(s) {
        return true;
    }
    if let Some(h_raw) = s.strip_prefix("handle:") {
        let hex = h_raw
            .strip_prefix("0x")
            .or_else(|| h_raw.strip_prefix("0X"));
        let parsed = match hex {
            Some(hx) if !hx.is_empty() && hx.bytes().all(|b| b.is_ascii_hexdigit()) => {
                u16::from_str_radix(hx, 16).ok()
            }
            None if !h_raw.is_empty() && h_raw.bytes().all(|b| b.is_ascii_digit()) => {
                h_raw.parse::<u16>().ok()
            }
            _ => None,
        };
        return parsed.is_some_and(|v| v >= 1);
    }
    if let Some(hx) = s.strip_prefix("0x").or_else(|| s.strip_prefix("0X")) {
        if (1..=4).contains(&hx.len()) && hx.bytes().all(|b| b.is_ascii_hexdigit()) {
            return u16::from_str_radix(hx, 16).ok().is_some_and(|v| v >= 1);
        }
    }
    is_valid_identifier(s, 32, false)
}

/// Decode an even-length ASCII hex string (accepting optional `0x` prefix) up to `max_hex_chars`.
pub fn decode_valid_hex(s: &str, max_hex_chars: usize) -> Result<Vec<u8>, String> {
    let clean = s.strip_prefix("0x").or_else(|| s.strip_prefix("0X")).unwrap_or(s);
    if clean.len() > max_hex_chars {
        return Err(format!(
            "hex length {} exceeds cap {}",
            clean.len(),
            max_hex_chars
        ));
    }
    if clean.len() % 2 != 0 {
        return Err("hex string must have an even number of nibbles".to_string());
    }
    if !clean.bytes().all(|b| b.is_ascii_hexdigit()) {
        return Err("hex string contains non-hexadecimal character".to_string());
    }
    let mut out = Vec::with_capacity(clean.len() / 2);
    let bytes = clean.as_bytes();
    let mut idx = 0;
    while idx < bytes.len() {
        let pair = core::str::from_utf8(&bytes[idx..idx + 2])
            .map_err(|_| "non-ASCII hex byte".to_string())?;
        let val = u8::from_str_radix(pair, 16)
            .map_err(|_| format!("invalid hex byte '{pair}'"))?;
        out.push(val);
        idx += 2;
    }
    Ok(out)
}

/// Validate Bluetooth Core Spec Vol 3 Part C Sec 11 Advertising Data (LTV: `[len, ad_type, value...]`).
pub fn validate_ble_ad_ltv(raw: &[u8]) -> Result<(), String> {
    if raw.len() > 251 {
        return Err(format!(
            "BLE AD payload ({} B) exceeds 251-byte Extended Advertising ceiling",
            raw.len()
        ));
    }
    let mut idx = 0usize;
    while idx < raw.len() {
        let len = usize::from(raw[idx]);
        if len == 0 {
            // Trailing zero-padding allowed by Core Spec only if all remaining bytes are 0
            if raw[idx..].iter().all(|&b| b == 0) {
                return Ok(());
            }
            return Err(format!("zero-length AD element at byte offset {idx} followed by non-zero data"));
        }
        if idx + 1 + len > raw.len() {
            return Err(format!(
                "truncated BLE AD LTV structure at offset {idx}: declared len={len} exceeds remaining {} B",
                raw.len().saturating_sub(idx + 1)
            ));
        }
        idx += 1 + len;
    }
    Ok(())
}

// ---------------------------------------------------------------------------
// Bounded Telemetry, Package, Service & File Output Types
// ---------------------------------------------------------------------------

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct ProcessSummary {
    pub pid: u32,
    pub ppid: u32,
    pub state: char,
    pub rss_kib: u64,
    pub threads: u32,
    pub name: String,
    #[serde(default)]
    pub age_sec: u64,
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

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct PackageSummary {
    pub name: String,
    pub version: String,
    pub description: String,
    pub installed_bytes: u64,
    pub installed: bool,
}

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct ServiceSummary {
    pub name: String,
    pub state: String,
    pub pid: Option<u32>,
    pub binary: String,
    pub args: Vec<String>,
    pub port: Option<u16>,
    pub memory_kib: u64,
    pub restart_count: u32,
}

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct ServiceLogOutput {
    pub service: String,
    pub lines: Vec<String>,
}

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct CommandExecOutput {
    pub binary: String,
    pub args: Vec<String>,
    pub exit_code: i32,
    pub stdout: String,
    pub stderr: String,
    pub timed_out: bool,
}

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct ManagedFileContent {
    pub path: String,
    pub bytes: usize,
    pub content: String,
}

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct WifiNetworkInfo {
    pub ssid: String,
    pub signal_dbm: i32,
    pub security: String,
    pub connected: bool,
}

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct WifiStatusInfo {
    pub interface: String,
    pub present: bool,
    pub up: bool,
    pub connected: bool,
    pub ssid: Option<String>,
    pub signal_dbm: Option<i32>,
    pub ipv4_addrs: Vec<String>,
}

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct GpioChipSummary {
    pub chip: u8,
    pub name: String,
    pub label: String,
    pub lines: u32,
    pub is_rpi_header: bool,
}

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct GpioLineValue {
    pub chip: u8,
    pub pin: u8,
    pub high: bool,
    pub backend: String,
}

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct I2cScanReport {
    pub bus: u8,
    pub detected_addrs: Vec<u8>,
}

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct I2cRegData {
    pub bus: u8,
    pub addr: u8,
    pub reg: u8,
    pub bytes: Vec<u8>,
}

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct ScriptSummary {
    pub name: String,
    pub path: String,
    pub description: String,
    pub params: Vec<String>,
    pub trigger: Option<String>,
    pub enabled: bool,
    pub locked: bool,
    pub bytes: usize,
}

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct ScriptRunReport {
    pub script: String,
    pub path: String,
    pub steps_executed: usize,
    pub steps_total: usize,
    pub used_lockfile: bool,
    pub rolled_back: bool,
    pub transcript: String,
}

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct BleBondSummary {
    pub bdaddr: String,
    pub addr_type: BleAddrType,
    pub security: BleSecurityLevel,
    pub authenticated: bool,
    pub has_irk: bool,
}

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct BleAdapterStatus {
    pub controller_index: u16,
    pub present: bool,
    pub bdaddr: String,
    pub name: String,
    pub powered: bool,
    pub le_enabled: bool,
    pub connectable: bool,
    pub bondable: bool,
    pub sc_mode: BleScMode,
    pub io_cap: BleIoCapability,
    pub privacy: bool,
    pub passkey_armed: bool,
    pub active_adv_instances: Vec<u8>,
    pub connected_peers: Vec<String>,
    pub bonds: Vec<BleBondSummary>,
    pub gatt_server_active: bool,
    pub backend: String,
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct BleSensorTelemetry {
    pub format: String,
    pub temperature_c: Option<f32>,
    pub humidity_pct: Option<f32>,
    pub pressure_hpa: Option<f32>,
    pub battery_pct: Option<u8>,
    pub voltage_mv: Option<u16>,
    pub illuminance_lux: Option<f32>,
    pub motion: Option<bool>,
    pub contact_open: Option<bool>,
    pub button_event: Option<u8>,
    pub extra: Option<String>,
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct BleDeviceSummary {
    pub bdaddr: String,
    pub addr_type: BleAddrType,
    pub rssi_dbm: i8,
    pub name: Option<String>,
    pub connectable: bool,
    pub service_uuids: Vec<String>,
    pub manufacturer_id: Option<u16>,
    pub adv_hex: String,
    pub sensor: Option<BleSensorTelemetry>,
}

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct BleGattCharSummary {
    pub handle: u16,
    pub value_handle: u16,
    pub uuid: String,
    pub alias: Option<String>,
    pub properties: Vec<String>,
    pub cccd_handle: Option<u16>,
    pub sample_value_hex: Option<String>,
    pub decoded_summary: Option<String>,
}

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct BleGattServiceSummary {
    pub start_handle: u16,
    pub end_handle: u16,
    pub uuid: String,
    pub alias: Option<String>,
    pub characteristics: Vec<BleGattCharSummary>,
}

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct BleGattInspectReport {
    pub bdaddr: String,
    pub mtu: u16,
    pub security: BleSecurityLevel,
    pub services: Vec<BleGattServiceSummary>,
}

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct BleGattReadData {
    pub bdaddr: String,
    pub target: String,
    pub handle: u16,
    pub uuid: String,
    pub bytes: Vec<u8>,
    pub value_hex: String,
    pub utf8_lossy: Option<String>,
    pub decoded_summary: Option<String>,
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
    Packages(Vec<PackageSummary>),
    Services(Vec<ServiceSummary>),
    ServiceLogs(ServiceLogOutput),
    CommandExec(CommandExecOutput),
    FileContent(ManagedFileContent),
    WifiStatus(WifiStatusInfo),
    WifiScan(Vec<WifiNetworkInfo>),
    GpioChips(Vec<GpioChipSummary>),
    GpioValue(GpioLineValue),
    I2cBusScan(I2cScanReport),
    I2cData(I2cRegData),
    Scripts(Vec<ScriptSummary>),
    ScriptRun(ScriptRunReport),
    PluginList(Vec<PluginSummary>),
    Plugin {
        plugin: String,
        summary: String,
        body: String,
    },
    BleAdapter(BleAdapterStatus),
    BleDevices(Vec<BleDeviceSummary>),
    BleGattProfile(BleGattInspectReport),
    BleGattValue(BleGattReadData),
    IterableItems {
        source: String,
        summary: String,
        items: Vec<IterableItem>,
    },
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
    pub fn success(tool: &SysAdminTool, latency_us: u64, output: ToolOutput) -> Self {
        Self {
            ok: true,
            tool_name: tool.display_name().to_string(),
            safety_class: tool.safety_class(),
            latency_us,
            output: Some(output),
            error: None,
        }
    }

    pub fn failure(tool: &SysAdminTool, latency_us: u64, err: impl Into<String>) -> Self {
        Self {
            ok: false,
            tool_name: tool.display_name().to_string(),
            safety_class: tool.safety_class(),
            latency_us,
            output: None,
            error: Some(err.into()),
        }
    }

    /// Compact single-paragraph summary injected into multi-turn LLM context and English fallback.
    pub fn concise_summary(&self) -> String {
        if !self.ok {
            return format!(
                "{} failed: {}",
                self.tool_name,
                self.error.as_deref().unwrap_or("unknown error")
            );
        }
        match &self.output {
            Some(ToolOutput::Processes(rows)) => {
                let top: Vec<String> = rows
                    .iter()
                    .take(MAX_PROCESS_ROWS)
                    .map(|p| {
                        if p.age_sec > 0 {
                            format!("{}(pid={},{}KiB,age={}s)", p.name, p.pid, p.rss_kib, p.age_sec)
                        } else {
                            format!("{}(pid={},{}KiB)", p.name, p.pid, p.rss_kib)
                        }
                    })
                    .collect();
                format!("{} processes; top RSS: {}", rows.len(), top.join(", "))
            }
            Some(ToolOutput::Memory(m)) => format!(
                "RAM {:.1} MiB available of {:.1} MiB total (anon {:.1} MiB, cached {:.1} MiB)",
                m.available_kib as f64 / 1024.0,
                m.total_kib as f64 / 1024.0,
                m.anon_pages_kib as f64 / 1024.0,
                m.cached_kib as f64 / 1024.0,
            ),
            Some(ToolOutput::Disks(disks)) => {
                let parts: Vec<String> = disks
                    .iter()
                    .map(|d| {
                        format!(
                            "{} ({}, {}): {} MiB free / {} MiB",
                            d.mount_point,
                            d.fs_type,
                            if d.read_only { "ro" } else { "rw" },
                            d.available_bytes / (1024 * 1024),
                            d.total_bytes / (1024 * 1024),
                        )
                    })
                    .collect();
                parts.join("; ")
            }
            Some(ToolOutput::Network(links)) => {
                let parts: Vec<String> = links
                    .iter()
                    .map(|n| {
                        format!(
                            "{}={} addrs={:?}",
                            n.name,
                            if n.is_up { "UP" } else { "DOWN" },
                            n.ipv4_addrs
                        )
                    })
                    .collect();
                parts.join(", ")
            }
            Some(ToolOutput::Psi(psi)) => format!(
                "PSI avg10: cpu={:.2}% mem={:.2}% io={:.2}%",
                psi.cpu.some_avg10, psi.memory.some_avg10, psi.io.some_avg10
            ),
            Some(ToolOutput::KernelLogs(entries)) => {
                format!("read {} kernel log entries", entries.len())
            }
            Some(ToolOutput::Hardware(hw)) => format!(
                "arch={} cpus={} governor={}",
                hw.arch,
                hw.online_cpus,
                hw.scaling_governor.as_deref().unwrap_or("n/a")
            ),
            Some(ToolOutput::Packages(pkgs)) => {
                if pkgs.is_empty() {
                    "no matching packages".to_string()
                } else {
                    let names: Vec<String> = pkgs
                        .iter()
                        .take(8)
                        .map(|p| {
                            format!(
                                "{}-{}{}",
                                p.name,
                                p.version,
                                if p.installed { " [installed]" } else { "" }
                            )
                        })
                        .collect();
                    format!("{} package(s): {}", pkgs.len(), names.join(", "))
                }
            }
            Some(ToolOutput::Services(svcs)) => {
                if svcs.is_empty() {
                    "no supervised services registered".to_string()
                } else {
                    let items: Vec<String> = svcs
                        .iter()
                        .map(|s| format!("{}({}, pid={:?}, port={:?})", s.name, s.state, s.pid, s.port))
                        .collect();
                    items.join(", ")
                }
            }
            Some(ToolOutput::ServiceLogs(logs)) => {
                let tail: Vec<&str> = logs.lines.iter().rev().take(3).rev().map(String::as_str).collect();
                format!("{} ({} lines): {}", logs.service, logs.lines.len(), tail.join(" | "))
            }
            Some(ToolOutput::CommandExec(cmd)) => {
                let snippet = if !cmd.stdout.trim().is_empty() {
                    cmd.stdout.trim()
                } else {
                    cmd.stderr.trim()
                };
                let clipped: String = snippet.chars().take(160).collect();
                format!("{} {:?} -> exit={}: {}", cmd.binary, cmd.args, cmd.exit_code, clipped)
            }
            Some(ToolOutput::FileContent(fc)) => {
                let clipped: String = fc.content.chars().take(160).collect();
                format!("{} ({} B): {}", fc.path, fc.bytes, clipped)
            }
            Some(ToolOutput::WifiStatus(ws)) => {
                if !ws.present {
                    format!("wireless interface {} not present", ws.interface)
                } else if ws.connected {
                    format!(
                        "{} connected to '{}' (signal={} dBm, addrs={:?})",
                        ws.interface,
                        ws.ssid.as_deref().unwrap_or("?"),
                        ws.signal_dbm.unwrap_or(0),
                        ws.ipv4_addrs
                    )
                } else {
                    format!("{} disconnected (up={})", ws.interface, ws.up)
                }
            }
            Some(ToolOutput::WifiScan(nets)) => {
                if nets.is_empty() {
                    "no Wi-Fi networks found".to_string()
                } else {
                    let top: Vec<String> = nets
                        .iter()
                        .take(6)
                        .map(|n| format!("{} ({}dBm, {})", n.ssid, n.signal_dbm, n.security))
                        .collect();
                    format!("{} Wi-Fi network(s): {}", nets.len(), top.join(", "))
                }
            }
            Some(ToolOutput::GpioChips(chips)) => {
                if chips.is_empty() {
                    "no GPIO controllers detected".to_string()
                } else {
                    let items: Vec<String> = chips
                        .iter()
                        .map(|c| {
                            format!(
                                "gpiochip{}({}, {} lines{})",
                                c.chip,
                                c.label,
                                c.lines,
                                if c.is_rpi_header { ", RPi header" } else { "" }
                            )
                        })
                        .collect();
                    format!("{} GPIO chip(s): {}", chips.len(), items.join(", "))
                }
            }
            Some(ToolOutput::GpioValue(gv)) => format!(
                "gpiochip{} line {} = {} ({})",
                gv.chip,
                gv.pin,
                if gv.high { "HIGH (1)" } else { "LOW (0)" },
                gv.backend
            ),
            Some(ToolOutput::I2cBusScan(scan)) => {
                if scan.detected_addrs.is_empty() {
                    format!("i2c-{} scan: 0 devices responded", scan.bus)
                } else {
                    let hex: Vec<String> = scan
                        .detected_addrs
                        .iter()
                        .map(|a| format!("0x{a:02x}"))
                        .collect();
                    format!(
                        "i2c-{} scan: {} device(s) at {}",
                        scan.bus,
                        hex.len(),
                        hex.join(", ")
                    )
                }
            }
            Some(ToolOutput::I2cData(d)) => {
                let hex: Vec<String> = d.bytes.iter().map(|b| format!("0x{b:02x}")).collect();
                format!(
                    "i2c-{} 0x{:02x} reg 0x{:02x} ({} B): {}",
                    d.bus,
                    d.addr,
                    d.reg,
                    d.bytes.len(),
                    hex.join(" ")
                )
            }
            Some(ToolOutput::Scripts(scripts)) => {
                if scripts.is_empty() {
                    "no .svc0 scripts found".to_string()
                } else {
                    let items: Vec<String> = scripts
                        .iter()
                        .take(8)
                        .map(|s| {
                            let trig = s.trigger.as_deref().unwrap_or("manual");
                            format!("{}({}{})", s.name, trig, if s.locked { ",locked" } else { "" })
                        })
                        .collect();
                    format!("{} script(s): {}", scripts.len(), items.join(", "))
                }
            }
            Some(ToolOutput::ScriptRun(rep)) => format!(
                "script '{}' executed {}/{} step(s) (lockfile={}, rolled_back={})",
                rep.script, rep.steps_executed, rep.steps_total, rep.used_lockfile, rep.rolled_back
            ),
            Some(ToolOutput::PluginList(plugins)) => {
                if plugins.is_empty() {
                    "no plugins registered".to_string()
                } else {
                    let enabled = plugins.iter().filter(|p| p.enabled).count();
                    format!("{} plugin(s) registered ({enabled} enabled)", plugins.len())
                }
            }
            Some(ToolOutput::Plugin {
                plugin,
                summary,
                body,
            }) => {
                if !summary.trim().is_empty() {
                    summary.trim().chars().take(240).collect()
                } else if !body.trim().is_empty() {
                    let clipped: String = body.trim().chars().take(200).collect();
                    format!("{plugin}: {clipped}")
                } else {
                    format!("{plugin} succeeded")
                }
            }
            Some(ToolOutput::BleAdapter(st)) => {
                if !st.present {
                    format!("BLE controller hci{} not present ({})", st.controller_index, st.backend)
                } else {
                    format!(
                        "hci{} {} '{}' powered={} le={} sc={:?} io={:?} adv={:?} bonds={} gatt_srv={}",
                        st.controller_index,
                        st.bdaddr,
                        st.name,
                        st.powered,
                        st.le_enabled,
                        st.sc_mode,
                        st.io_cap,
                        st.active_adv_instances,
                        st.bonds.len(),
                        st.gatt_server_active,
                    )
                }
            }
            Some(ToolOutput::BleDevices(devs)) => {
                if devs.is_empty() {
                    "no BLE devices discovered".to_string()
                } else {
                    let top: Vec<String> = devs
                        .iter()
                        .take(5)
                        .map(|d| {
                            let label = d
                                .name
                                .as_deref()
                                .map(sanitize_untrusted_text)
                                .filter(|s| !s.is_empty())
                                .unwrap_or_else(|| "unnamed".to_string());
                            if let Some(s) = &d.sensor {
                                let fmt = sanitize_untrusted_text(&s.format);
                                let t = s
                                    .temperature_c
                                    .map(|v| format!(",{v:.1}C"))
                                    .unwrap_or_default();
                                format!("{}({},{}dBm,{}{})", d.bdaddr, label, d.rssi_dbm, fmt, t)
                            } else {
                                format!("{}({},{}dBm)", d.bdaddr, label, d.rssi_dbm)
                            }
                        })
                        .collect();
                    format!("{} BLE device(s): {}", devs.len(), top.join(", "))
                }
            }
            Some(ToolOutput::BleGattProfile(rep)) => format!(
                "BLE GATT {} (mtu={}, sec={:?}): {} service(s)",
                rep.bdaddr,
                rep.mtu,
                rep.security,
                rep.services.len()
            ),
            Some(ToolOutput::BleGattValue(val)) => {
                let extra = val
                    .decoded_summary
                    .as_deref()
                    .or(val.utf8_lossy.as_deref())
                    .map(|s| format!(" ({})", sanitize_untrusted_text(s)))
                    .unwrap_or_default();
                format!(
                    "BLE {} {} (0x{:04x}) = 0x{}{}",
                    val.bdaddr, val.uuid, val.handle, val.value_hex, extra
                )
            }
            Some(ToolOutput::IterableItems { summary, .. }) => summary.clone(),
            Some(ToolOutput::Mutated { summary }) => summary.clone(),
            None => format!("{} succeeded", self.tool_name),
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
                writeln!(
                    f,
                    "  {:>6} {:>6} {:>3} {:>10} {:>4}  NAME",
                    "PID", "PPID", "ST", "RSS(KiB)", "THR"
                )?;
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
                writeln!(
                    f,
                    "  {:<12} {:<8} {:>10} {:>10} {:>5}",
                    "MOUNT", "FSTYPE", "USED(KiB)", "AVAIL(KiB)", "MODE"
                )?;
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
                if !hw.thermal_millicelsius.is_empty() {
                    let zones: Vec<String> = hw
                        .thermal_millicelsius
                        .iter()
                        .map(|(lbl, mc)| format!("{lbl}={:.1}C", *mc as f64 / 1000.0))
                        .collect();
                    writeln!(f, "  thermals: {}", zones.join(", "))?;
                }
                if !hw.rail_millivolts.is_empty() {
                    let rails: Vec<String> = hw
                        .rail_millivolts
                        .iter()
                        .map(|(lbl, mv)| format!("{lbl}={mv}mV"))
                        .collect();
                    writeln!(f, "  rails: {}", rails.join(", "))?;
                }
            }
            Some(ToolOutput::Packages(pkgs)) => {
                if pkgs.is_empty() {
                    writeln!(f, "  (no packages)")?;
                } else {
                    writeln!(
                        f,
                        "  {:<22} {:<14} {:>10} {:<5}  DESCRIPTION",
                        "PACKAGE", "VERSION", "SIZE(KiB)", "INST"
                    )?;
                    for p in pkgs {
                        writeln!(
                            f,
                            "  {:<22} {:<14} {:>10} {:<5}  {}",
                            p.name,
                            p.version,
                            p.installed_bytes / 1024,
                            if p.installed { "yes" } else { "no" },
                            p.description
                        )?;
                    }
                }
            }
            Some(ToolOutput::Services(svcs)) => {
                if svcs.is_empty() {
                    writeln!(f, "  (no supervised services)")?;
                } else {
                    writeln!(
                        f,
                        "  {:<16} {:<10} {:>7} {:>9} {:>6}  COMMAND",
                        "SERVICE", "STATE", "PID", "RSS(KiB)", "PORT"
                    )?;
                    for s in svcs {
                        let pid_s = s.pid.map(|v| v.to_string()).unwrap_or_else(|| "-".into());
                        let port_s = s.port.map(|v| v.to_string()).unwrap_or_else(|| "-".into());
                        writeln!(
                            f,
                            "  {:<16} {:<10} {:>7} {:>9} {:>6}  {} {}",
                            s.name,
                            s.state,
                            pid_s,
                            s.memory_kib,
                            port_s,
                            s.binary,
                            s.args.join(" ")
                        )?;
                    }
                }
            }
            Some(ToolOutput::ServiceLogs(logs)) => {
                writeln!(f, "  --- logs: {} ({} lines) ---", logs.service, logs.lines.len())?;
                for l in &logs.lines {
                    writeln!(f, "  {l}")?;
                }
            }
            Some(ToolOutput::CommandExec(cmd)) => {
                writeln!(
                    f,
                    "  exec: {} {:?} -> exit={}{}",
                    cmd.binary,
                    cmd.args,
                    cmd.exit_code,
                    if cmd.timed_out { " [TIMED OUT]" } else { "" }
                )?;
                if !cmd.stdout.is_empty() {
                    for line in cmd.stdout.lines() {
                        writeln!(f, "  stdout: {line}")?;
                    }
                }
                if !cmd.stderr.is_empty() {
                    for line in cmd.stderr.lines() {
                        writeln!(f, "  stderr: {line}")?;
                    }
                }
            }
            Some(ToolOutput::FileContent(fc)) => {
                writeln!(f, "  --- {} ({} bytes) ---", fc.path, fc.bytes)?;
                for line in fc.content.lines() {
                    writeln!(f, "  {line}")?;
                }
            }
            Some(ToolOutput::WifiStatus(ws)) => {
                writeln!(
                    f,
                    "  {}: present={} up={} connected={} ssid={:?} signal_dbm={:?} addrs={:?}",
                    ws.interface, ws.present, ws.up, ws.connected, ws.ssid, ws.signal_dbm, ws.ipv4_addrs
                )?;
            }
            Some(ToolOutput::WifiScan(nets)) => {
                if nets.is_empty() {
                    writeln!(f, "  (no Wi-Fi networks detected)")?;
                } else {
                    writeln!(
                        f,
                        "  {:<28} {:>9} {:<14}  ACTIVE",
                        "SSID", "SIGNAL", "SECURITY"
                    )?;
                    for n in nets {
                        writeln!(
                            f,
                            "  {:<28} {:>6} dBm {:<14}  {}",
                            n.ssid,
                            n.signal_dbm,
                            n.security,
                            if n.connected { "*" } else { "" }
                        )?;
                    }
                }
            }
            Some(ToolOutput::GpioChips(chips)) => {
                if chips.is_empty() {
                    writeln!(f, "  (no GPIO controllers detected)")?;
                } else {
                    writeln!(
                        f,
                        "  {:<10} {:<16} {:<24} {:>6}  HEADER",
                        "CHIP", "NAME", "LABEL", "LINES"
                    )?;
                    for c in chips {
                        writeln!(
                            f,
                            "  gpiochip{:<2} {:<16} {:<24} {:>6}  {}",
                            c.chip,
                            c.name,
                            c.label,
                            c.lines,
                            if c.is_rpi_header { "rpi-40pin" } else { "-" }
                        )?;
                    }
                }
            }
            Some(ToolOutput::GpioValue(gv)) => {
                writeln!(
                    f,
                    "  gpiochip{} pin {} = {} ({}) [{}]",
                    gv.chip,
                    gv.pin,
                    if gv.high { 1 } else { 0 },
                    if gv.high { "HIGH" } else { "LOW" },
                    gv.backend
                )?;
            }
            Some(ToolOutput::I2cBusScan(scan)) => {
                if scan.detected_addrs.is_empty() {
                    writeln!(f, "  i2c-{}: (no devices responded on 0x08..=0x77)", scan.bus)?;
                } else {
                    let hex: Vec<String> = scan
                        .detected_addrs
                        .iter()
                        .map(|a| format!("0x{a:02x}"))
                        .collect();
                    writeln!(f, "  i2c-{}: {}", scan.bus, hex.join(" "))?;
                }
            }
            Some(ToolOutput::I2cData(d)) => {
                let hex: Vec<String> = d.bytes.iter().map(|b| format!("0x{b:02x}")).collect();
                writeln!(
                    f,
                    "  i2c-{} @ 0x{:02x} reg 0x{:02x}: [{}]",
                    d.bus,
                    d.addr,
                    d.reg,
                    hex.join(", ")
                )?;
            }
            Some(ToolOutput::Scripts(scripts)) => {
                if scripts.is_empty() {
                    writeln!(f, "  (no .svc0 scripts installed)")?;
                } else {
                    writeln!(
                        f,
                        "  {:<20} {:<18} {:<7} {:<6}  PATH & DESCRIPTION",
                        "SCRIPT", "TRIGGER", "ENABLED", "LOCKED"
                    )?;
                    for s in scripts {
                        let trig = s.trigger.as_deref().unwrap_or("manual");
                        writeln!(
                            f,
                            "  {:<20} {:<18} {:<7} {:<6}  {} — {}",
                            s.name,
                            trig,
                            if s.enabled { "yes" } else { "no" },
                            if s.locked { "yes" } else { "no" },
                            s.path,
                            s.description
                        )?;
                    }
                }
            }
            Some(ToolOutput::ScriptRun(rep)) => {
                writeln!(
                    f,
                    "  script={} path={} steps={}/{} lockfile={} rolled_back={}",
                    rep.script,
                    rep.path,
                    rep.steps_executed,
                    rep.steps_total,
                    rep.used_lockfile,
                    rep.rolled_back
                )?;
                for line in rep.transcript.lines() {
                    writeln!(f, "  {line}")?;
                }
            }
            Some(ToolOutput::PluginList(plugins)) => {
                if plugins.is_empty() {
                    writeln!(f, "  (no plugins registered)")?;
                } else {
                    writeln!(
                        f,
                        "  {:<24} {:<18} {:<12} {:<7} {:<10}  SUMMARY",
                        "PLUGIN", "SOURCE", "SAFETY", "ENABLED", "ALIAS"
                    )?;
                    for p in plugins {
                        let alias = p.tier0_alias.as_deref().unwrap_or("-");
                        writeln!(
                            f,
                            "  {:<24} {:<18} {:<12?} {:<7} {:<10}  {}",
                            p.name,
                            p.source,
                            p.safety,
                            if p.enabled { "yes" } else { "no" },
                            alias,
                            p.summary
                        )?;
                    }
                }
            }
            Some(ToolOutput::BleAdapter(st)) => {
                writeln!(
                    f,
                    "  hci{}: present={} bdaddr={} name={:?} powered={} le={} connectable={} bondable={} privacy={} [{}]",
                    st.controller_index,
                    st.present,
                    st.bdaddr,
                    st.name,
                    st.powered,
                    st.le_enabled,
                    st.connectable,
                    st.bondable,
                    st.privacy,
                    st.backend
                )?;
                writeln!(
                    f,
                    "  security: sc_mode={:?} io_cap={:?} passkey_armed={} adv_instances={:?} peers={:?} bonds={} gatt_server={}",
                    st.sc_mode,
                    st.io_cap,
                    st.passkey_armed,
                    st.active_adv_instances,
                    st.connected_peers,
                    st.bonds.len(),
                    st.gatt_server_active
                )?;
                for b in &st.bonds {
                    writeln!(
                        f,
                        "    bond: {} ({:?}, sec={:?}, auth={}, irk={})",
                        b.bdaddr, b.addr_type, b.security, b.authenticated, b.has_irk
                    )?;
                }
            }
            Some(ToolOutput::BleDevices(devs)) => {
                if devs.is_empty() {
                    writeln!(f, "  (no BLE devices discovered)")?;
                } else {
                    writeln!(
                        f,
                        "  {:<17} {:<7} {:>7} {:<20}  IOT / AD PAYLOAD",
                        "BDADDR", "TYPE", "RSSI", "NAME"
                    )?;
                    for d in devs {
                        let name = d
                            .name
                            .as_deref()
                            .map(sanitize_untrusted_text)
                            .filter(|s| !s.is_empty())
                            .unwrap_or_else(|| "-".to_string());
                        let iot_str = if let Some(s) = &d.sensor {
                            let mut fields = vec![sanitize_untrusted_text(&s.format)];
                            if let Some(t) = s.temperature_c {
                                fields.push(format!("temp={t:.2}C"));
                            }
                            if let Some(h) = s.humidity_pct {
                                fields.push(format!("hum={h:.1}%"));
                            }
                            if let Some(p) = s.pressure_hpa {
                                fields.push(format!("press={p:.1}hPa"));
                            }
                            if let Some(b) = s.battery_pct {
                                fields.push(format!("bat={b}%"));
                            }
                            if let Some(mv) = s.voltage_mv {
                                fields.push(format!("v={mv}mV"));
                            }
                            if let Some(m) = s.motion {
                                fields.push(format!("motion={m}"));
                            }
                            if let Some(c) = s.contact_open {
                                fields.push(format!("open={c}"));
                            }
                            if let Some(ex) = &s.extra {
                                fields.push(sanitize_untrusted_text(ex));
                            }
                            fields.join(" ")
                        } else {
                            format!("ad=0x{}", d.adv_hex)
                        };
                        writeln!(
                            f,
                            "  {:<17} {:<7?} {:>4}dBm {:<20}  {}",
                            d.bdaddr, d.addr_type, d.rssi_dbm, name, iot_str
                        )?;
                    }
                }
            }
            Some(ToolOutput::Plugin {
                summary, body, ..
            }) => {
                if !summary.is_empty() {
                    writeln!(f, "  {summary}")?;
                }
                if !body.is_empty() && body.trim() != summary.trim() {
                    for line in body.lines() {
                        writeln!(f, "  {line}")?;
                    }
                }
            }
            Some(ToolOutput::BleGattProfile(rep)) => {
                writeln!(
                    f,
                    "  peer={} mtu={} security={:?} services={}",
                    rep.bdaddr,
                    rep.mtu,
                    rep.security,
                    rep.services.len()
                )?;
                for svc in &rep.services {
                    let alias = svc
                        .alias
                        .as_deref()
                        .map(|a| format!(" ({a})"))
                        .unwrap_or_default();
                    writeln!(
                        f,
                        "  service 0x{:04x}..0x{:04x} {}{}",
                        svc.start_handle, svc.end_handle, svc.uuid, alias
                    )?;
                    for ch in &svc.characteristics {
                        let calias = ch
                            .alias
                            .as_deref()
                            .map(|a| format!(" ({a})"))
                            .unwrap_or_default();
                        let val = ch
                            .decoded_summary
                            .as_deref()
                            .or(ch.sample_value_hex.as_deref())
                            .map(|v| format!(" = {v}"))
                            .unwrap_or_default();
                        writeln!(
                            f,
                            "    char val=0x{:04x} {}{} props=[{}]{}",
                            ch.value_handle,
                            ch.uuid,
                            calias,
                            ch.properties.join(","),
                            val
                        )?;
                    }
                }
            }
            Some(ToolOutput::BleGattValue(val)) => {
                writeln!(
                    f,
                    "  peer={} target={} handle=0x{:04x} uuid={} hex=0x{}",
                    val.bdaddr, val.target, val.handle, val.uuid, val.value_hex
                )?;
                if let Some(dec) = &val.decoded_summary {
                    writeln!(f, "  decoded: {dec}")?;
                } else if let Some(txt) = &val.utf8_lossy {
                    writeln!(f, "  utf8: {txt:?}")?;
                }
            }
            Some(ToolOutput::IterableItems {
                summary, items, ..
            }) => {
                writeln!(f, "  {summary}")?;
                for item in items {
                    writeln!(f, "    - {}", item.label)?;
                }
            }
            Some(ToolOutput::Mutated { summary }) => {
                writeln!(f, "  {summary}")?;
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
    BleAdvertisement {
        bdaddr: String,
        rssi_dbm: i8,
        name: Option<String>,
        adv_hex: String,
        sensor: Option<BleSensorTelemetry>,
    },
    BleGattNotification {
        bdaddr: String,
        uuid: String,
        handle: u16,
        value_hex: String,
    },
    BleGattWrite {
        peer_bdaddr: String,
        uuid: String,
        value_hex: String,
    },
    BlePairingEvent {
        bdaddr: String,
        authenticated: bool,
        status: String,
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
            Self::BleAdvertisement {
                bdaddr,
                rssi_dbm,
                name,
                sensor,
                ..
            } => {
                let lbl = name
                    .as_deref()
                    .map(sanitize_untrusted_text)
                    .filter(|s| !s.is_empty())
                    .unwrap_or_else(|| "-".to_string());
                let iot = sensor
                    .as_ref()
                    .map(|s| format!(" [{}]", sanitize_untrusted_text(&s.format)))
                    .unwrap_or_default();
                write!(f, "[reflex] ble-adv {bdaddr} ({lbl}, {rssi_dbm} dBm){iot}")
            }
            Self::BleGattNotification {
                bdaddr,
                uuid,
                handle,
                value_hex,
            } => write!(
                f,
                "[reflex] ble-notify {bdaddr} {uuid} (0x{handle:04x}) = 0x{value_hex}"
            ),
            Self::BleGattWrite {
                peer_bdaddr,
                uuid,
                value_hex,
            } => write!(
                f,
                "[reflex] ble-write from {peer_bdaddr} -> {uuid} = 0x{value_hex}"
            ),
            Self::BlePairingEvent {
                bdaddr,
                authenticated,
                status,
            } => write!(
                f,
                "[reflex] ble-auth {bdaddr} (auth={authenticated}): {}",
                sanitize_untrusted_text(status)
            ),
        }
    }
}

/// Pre-mutation state captured prior to executing any `Reversible` tool.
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
    PackageTransaction {
        package_name: String,
        previous_pkgdb_json: String,
        preexisting_files: Vec<(String, Vec<u8>, u32)>,
    },
    ServiceSpec {
        service: String,
        previous_spec_json: Option<String>,
        was_running: bool,
        expected_port: Option<u16>,
    },
    ManagedFile {
        path: String,
        existed: bool,
        previous_bytes: Vec<u8>,
        previous_mode: u32,
    },
    WifiConnection {
        interface: String,
        previous_conf: Option<Vec<u8>>,
        was_service_running: bool,
    },
    GpioLine {
        chip: u8,
        pin: u8,
        previous_high: Option<bool>,
    },
    I2cRegister {
        bus: u8,
        addr: u8,
        reg: u8,
        previous_value: Option<u8>,
    },
    ExternalPlugin {
        plugin: String,
        package: String,
        state_data: Vec<u8>,
        backed_up_files: Vec<(String, Option<Vec<u8>>, u32)>,
        probe_service: Option<String>,
    },
    BleAdapterConfig {
        previous_json: String,
    },
    BleAdvertising {
        instance: u8,
        previous_json: Option<String>,
    },
    BleBond {
        bdaddr: String,
        previous_bonds_json: Option<Vec<u8>>,
        had_bond: bool,
    },
    BleGattCharacteristic {
        bdaddr: String,
        addr_type: BleAddrType,
        security: BleSecurityLevel,
        target: String,
        previous_value_hex: Option<String>,
    },
    BleLocalGattTable {
        previous_json: String,
    },
    Batch {
        snapshots: Vec<StateSnapshot>,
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

/// Multi-turn conversational agent step result returned by [`LlmConstrainedEngine::infer_agent_step`].
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct AgentStepOutcome {
    pub raw_json: String,
    pub decision: AgentDecision,
    pub generated_tokens: usize,
    pub elapsed_ms: u64,
    pub tokens_per_sec: f32,
}

/// Role in a per-session rolling [`ConversationTurn`] buffer.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum TurnRole {
    User,
    ToolCall,
    ToolResult,
    Assistant,
}

/// Single entry in the bounded per-session conversation transcript.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct ConversationTurn {
    pub role: TurnRole,
    pub content: String,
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

    /// Materialize items from a core or external `.plugin` iterable collection (`for_each`).
    fn collect_iterable_items(&self, _source: &str) -> Result<Vec<IterableItem>, String> {
        Err("iterable sources are not supported by this executor".to_string())
    }

    /// Bind one item's `id_val` into `plugin` for `source`, returning a validated [`SysAdminTool`].
    fn bind_foreach_call(
        &self,
        source: &str,
        plugin: &str,
        unbound_args: &BTreeMap<String, PluginValue>,
        id_val: PluginValue,
    ) -> Result<SysAdminTool, String> {
        let Some(bind) = builtin_core_bind(plugin) else {
            return Err(format!(
                "plugin '{plugin}' does not declare an iterable_bind for '{source}'"
            ));
        };
        if bind.source != source {
            return Err(format!(
                "plugin '{plugin}' binds source '{}', not '{source}'",
                bind.source
            ));
        }
        let mut full_args = unbound_args.clone();
        full_args.insert(bind.param, id_val);
        SysAdminTool::from_plugin_call(
            &PluginCall {
                name: plugin.to_string(),
                args: full_args,
            },
            None,
        )
    }
}

pub trait LlmConstrainedEngine: Send + Sync {
    fn infer_tool(
        &self,
        user_prompt: &str,
        recent_events: &[KernelEvent],
    ) -> Result<LlmInferenceOutcome, String>;

    /// Constrained single-tool routing restricted to `candidate_plugins` (Top-K subset).
    fn infer_tool_with_plugins(
        &self,
        user_prompt: &str,
        recent_events: &[KernelEvent],
        candidate_plugins: &[PluginSpec],
    ) -> Result<LlmInferenceOutcome, String> {
        let _ = candidate_plugins;
        self.infer_tool(user_prompt, recent_events)
    }

    fn model_info(&self) -> ModelRuntimeInfo;

    /// Multi-step conversational decision (`Tool` vs `Reply`) restricted to `candidate_plugins`.
    fn infer_agent_step_with_plugins(
        &self,
        history: &[ConversationTurn],
        recent_events: &[KernelEvent],
        step_index: usize,
        candidate_plugins: &[PluginSpec],
    ) -> Result<AgentStepOutcome, String> {
        let _ = candidate_plugins;
        self.infer_agent_step(history, recent_events, step_index)
    }

    /// Multi-step conversational decision (`Tool` vs `Reply`).
    ///
    /// Default implementation preserves full backwards compatibility for single-turn mocks
    /// and router-only models by invoking [`Self::infer_tool`] on `step_index == 0` and
    /// returning [`AgentDecision::Reply`] once at least one tool step has run.
    fn infer_agent_step(
        &self,
        history: &[ConversationTurn],
        recent_events: &[KernelEvent],
        step_index: usize,
    ) -> Result<AgentStepOutcome, String> {
        if step_index > 0 {
            return Ok(AgentStepOutcome {
                raw_json: r#"{"action":"reply"}"#.to_string(),
                decision: AgentDecision::Reply,
                generated_tokens: 1,
                elapsed_ms: 0,
                tokens_per_sec: 0.0,
            });
        }
        let prompt = history
            .iter()
            .rev()
            .find(|t| t.role == TurnRole::User)
            .map(|t| t.content.as_str())
            .unwrap_or("");
        let out = self.infer_tool(prompt, recent_events)?;
        Ok(AgentStepOutcome {
            raw_json: out.raw_json,
            decision: AgentDecision::Tool { tool: out.tool },
            generated_tokens: out.generated_tokens,
            elapsed_ms: out.elapsed_ms,
            tokens_per_sec: out.tokens_per_sec,
        })
    }

    /// Stream or synthesize a plain-English reply grounded in `history` and `recent_events`,
    /// invoking `on_token` with each incremental text chunk.
    fn stream_english_reply(
        &self,
        history: &[ConversationTurn],
        _recent_events: &[KernelEvent],
        on_token: &mut dyn FnMut(&str),
    ) -> Result<String, String> {
        let mut summaries = Vec::new();
        for turn in history.iter().rev() {
            match turn.role {
                TurnRole::ToolResult => summaries.push(turn.content.as_str()),
                TurnRole::User => break,
                _ => {}
            }
        }
        summaries.reverse();
        let reply = if summaries.is_empty() {
            "Ready.".to_string()
        } else {
            format!("Done — {}.", summaries.join("; "))
        };
        on_token(&reply);
        Ok(reply)
    }

    /// Run a phase-timed inference benchmark across canonical OS prompts (`!bench llm`).
    fn benchmark_inference(&self, _iterations: usize) -> Result<InferenceBenchReport, String> {
        Err("inference benchmarking is not supported by this LLM engine".to_string())
    }

    /// Unload resident GGUF weights and KV buffers inside `gemma-worker` to reclaim RAM.
    fn unload_model(&self) -> Result<String, String> {
        Err("model unload is not supported by this LLM engine".to_string())
    }

    /// Load or reload `/models/model.gguf` inside `gemma-worker` and report load timings.
    fn reload_model(&self) -> Result<ModelLoadMetrics, String> {
        Err("model reload is not supported by this LLM engine".to_string())
    }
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

    /// Execute the pure-Rust system & inference benchmark suite (`!bench`).
    fn run_benchmark(&self, _opts: BenchOptions) -> Result<BenchmarkSuiteReport, String> {
        Err("system benchmark is not wired in this context".to_string())
    }

    /// Inspect live `gemma-worker` process memory breakdown (`!model status`).
    fn inspect_worker_memory(&self) -> Option<ProcessMemoryDetail> {
        None
    }
}

// ---------------------------------------------------------------------------
// System, Storage, Footprint & Inference Benchmark Contracts (`!bench`)
// ---------------------------------------------------------------------------

/// Subsystem selector for `!bench`.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum BenchScope {
    All,
    Cpu,
    Memory,
    Disk,
    Llm,
}

/// Execution parameters for [`SystemControl::run_benchmark`].
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct BenchOptions {
    pub scope: BenchScope,
    /// Number of inference repetitions per prompt (default: `3`, `--quick`: `1`).
    pub iterations: usize,
    /// Sequential write/read test file size in MiB on `/data` (default: `16`, `--quick`: `4`).
    pub disk_mib: usize,
    /// Unload `gemma-worker` first to measure OS-only baseline RSS, then reload `/models/model.gguf`
    /// to capture exact cold/warm load time and isolated LLM heap/page-cache delta.
    pub measure_unload_delta: bool,
}

impl Default for BenchOptions {
    fn default() -> Self {
        Self {
            scope: BenchScope::All,
            iterations: 3,
            disk_mib: 16,
            measure_unload_delta: false,
        }
    }
}

/// Detailed per-process memory, scheduling, and security footprint from `/proc/<pid>/{status,smaps_rollup}`.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct ProcessMemoryDetail {
    pub pid: u32,
    pub ppid: u32,
    pub name: String,
    pub state: char,
    pub threads: u32,
    pub rss_kib: u64,
    pub rss_anon_kib: u64,
    pub rss_file_kib: u64,
    pub pss_kib: u64,
    pub private_dirty_kib: u64,
    pub vm_hwm_kib: u64,
    pub oom_score_adj: i32,
    pub seccomp_mode: u8,
    pub cpus_allowed: String,
    pub sched_policy: String,
}

/// System-wide and per-subsystem (`PID 1` vs `gemma-worker` vs supervised daemons) memory report.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct MemoryFootprintReport {
    pub system: MemoryStats,
    pub page_tables_kib: u64,
    pub kernel_stack_kib: u64,
    pub pid1: Option<ProcessMemoryDetail>,
    pub gemma_worker: Option<ProcessMemoryDetail>,
    pub services: Vec<ProcessMemoryDetail>,
    pub unloaded_system_anon_kib: Option<u64>,
    pub unloaded_worker_rss_anon_kib: Option<u64>,
    pub llm_heap_delta_kib: Option<u64>,
    pub llm_page_cache_kib: Option<u64>,
    pub post_infer_worker_rss_anon_kib: Option<u64>,
    pub post_infer_worker_rss_file_kib: Option<u64>,
}

/// Per-CPU utilization percentages (`/proc/stat` delta) and clock frequency.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct CoreCpuUsage {
    pub cpu_id: u32,
    pub busy_pct: f32,
    pub user_pct: f32,
    pub sys_pct: f32,
    pub iowait_pct: f32,
    pub irq_pct: f32,
    pub cur_freq_mhz: Option<u32>,
}

/// Microsecond latency distribution across repeated probes.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct LatencyPercentilesUs {
    pub samples: usize,
    pub min_us: u64,
    pub p50_us: u64,
    pub p95_us: u64,
    pub p99_us: u64,
    pub max_us: u64,
}

/// CPU utilization, frequency, thermals, compute reference, and `SCHED_IDLE` contention report.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct CpuBenchReport {
    pub arch: String,
    pub online_cpus: u32,
    pub scaling_governor: Option<String>,
    pub thermal_celsius_before: Vec<(String, f32)>,
    pub thermal_celsius_after: Vec<(String, f32)>,
    pub idle_total_busy_pct: f32,
    pub idle_iowait_pct: f32,
    pub per_core_idle: Vec<CoreCpuUsage>,
    pub single_core_f32_dot_mflops: f32,
    pub tier0_idle_latency: LatencyPercentilesUs,
    pub tier0_under_llm_load_latency: Option<LatencyPercentilesUs>,
    pub non_llm_cores_busy_under_load_pct: Option<f32>,
}

/// Cumulative or delta block I/O counters from `/proc/diskstats`.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct BlockDeviceIoStat {
    pub name: String,
    pub read_kib: u64,
    pub write_kib: u64,
    pub io_ticks_ms: u64,
}

/// Filesystem capacity, block device counters, and storage R/W + `fsync` throughput report.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct DiskBenchReport {
    pub mounts: Vec<DiskStats>,
    pub block_devices: Vec<BlockDeviceIoStat>,
    pub data_bench_path: Option<String>,
    pub data_bench_mib: usize,
    pub seq_write_mib_s: Option<f32>,
    pub seq_read_mib_s: Option<f32>,
    pub fsync_4k_latency: Option<LatencyPercentilesUs>,
    pub model_seq_read_mib_s: Option<f32>,
    pub skipped_reason: Option<String>,
}

/// Timing breakdown of a single model load / reload operation.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct ModelLoadMetrics {
    pub info: ModelRuntimeInfo,
    pub load_ms: u64,
    pub system_kv_prefill_ms: u64,
}

/// Phase-split prefill (TTFT) vs autoregressive decode metrics for one inference pass.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct InferencePhaseSample {
    pub label: String,
    pub mode: String,
    pub prefill_tokens: usize,
    pub ttft_ms: f32,
    pub prefill_tok_per_sec: f32,
    pub decode_tokens: usize,
    pub decode_ms: f32,
    pub decode_tok_per_sec: f32,
    pub total_ms: f32,
    pub output_preview: String,
}

/// Aggregate LLM load and phase-split prefill/decode speed report.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct InferenceBenchReport {
    pub model: ModelRuntimeInfo,
    pub load_ms: Option<u64>,
    pub system_kv_prefill_ms: Option<u64>,
    pub load_disk_read_kib: Option<u64>,
    pub constrained_ttft_p50_ms: f32,
    pub constrained_decode_p50_tok_s: f32,
    pub constrained_decode_p95_tok_s: f32,
    pub english_ttft_ms: Option<f32>,
    pub english_decode_tok_s: Option<f32>,
    pub samples: Vec<InferencePhaseSample>,
}

/// Unified system + storage + footprint + LLM inference benchmark report (`!bench`).
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct BenchmarkSuiteReport {
    pub schema_version: u32,
    pub uptime_ms: u64,
    pub psi: Option<PsiReport>,
    pub cpu: Option<CpuBenchReport>,
    pub memory: Option<MemoryFootprintReport>,
    pub disk: Option<DiskBenchReport>,
    pub llm: Option<InferenceBenchReport>,
    pub total_bench_ms: u64,
}

impl fmt::Display for BenchmarkSuiteReport {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        writeln!(
            f,
            "=== svc0-os Benchmark Scorecard (uptime={}ms, elapsed={}ms) ===",
            self.uptime_ms, self.total_bench_ms
        )?;

        if let Some(cpu) = &self.cpu {
            write!(
                f,
                "[CPU] arch={} cpus={} gov={} idle_busy={:.1}% (iowait={:.1}%) f32_dot={:.0} MFLOP/s",
                cpu.arch,
                cpu.online_cpus,
                cpu.scaling_governor.as_deref().unwrap_or("n/a"),
                cpu.idle_total_busy_pct,
                cpu.idle_iowait_pct,
                cpu.single_core_f32_dot_mflops,
            )?;
            if let Some(freq) = cpu.per_core_idle.first().and_then(|c| c.cur_freq_mhz) {
                write!(f, " freq={freq}MHz")?;
            }
            if let Some((_, t_after)) = cpu.thermal_celsius_after.first() {
                let t_before = cpu
                    .thermal_celsius_before
                    .first()
                    .map(|(_, b)| *b)
                    .unwrap_or(*t_after);
                write!(f, " temp={t_before:.1}C->{t_after:.1}C")?;
            }
            writeln!(f)?;
            writeln!(
                f,
                "  Tier-0 syscall (/proc/meminfo): idle p50={}us p95={}us p99={}us (n={})",
                cpu.tier0_idle_latency.p50_us,
                cpu.tier0_idle_latency.p95_us,
                cpu.tier0_idle_latency.p99_us,
                cpu.tier0_idle_latency.samples
            )?;
            if let Some(cont) = &cpu.tier0_under_llm_load_latency {
                let non_llm = cpu
                    .non_llm_cores_busy_under_load_pct
                    .map(|v| format!(" | non-LLM cores busy={v:.1}%"))
                    .unwrap_or_default();
                writeln!(
                    f,
                    "  SCHED_IDLE contention:         load p50={}us p95={}us p99={}us{non_llm}",
                    cont.p50_us, cont.p95_us, cont.p99_us
                )?;
            }
        }

        if let Some(mem) = &self.memory {
            writeln!(
                f,
                "[MEM] Total={:.1} MiB | Avail={:.1} MiB | Anon={:.1} MiB | PageCache={:.1} MiB | Slab={:.1} MiB | PgTbl={} KiB",
                mem.system.total_kib as f64 / 1024.0,
                mem.system.available_kib as f64 / 1024.0,
                mem.system.anon_pages_kib as f64 / 1024.0,
                mem.system.cached_kib as f64 / 1024.0,
                mem.system.slab_kib as f64 / 1024.0,
                mem.page_tables_kib,
            )?;
            if let Some(p1) = &mem.pid1 {
                writeln!(
                    f,
                    "  PID 1 (/init):        RssAnon={:>7.2} MiB | RssFile={:>6.2} MiB | Pss={:>7.2} MiB | thr={} cpus={}",
                    p1.rss_anon_kib as f64 / 1024.0,
                    p1.rss_file_kib as f64 / 1024.0,
                    p1.pss_kib as f64 / 1024.0,
                    p1.threads,
                    p1.cpus_allowed,
                )?;
            }
            if let Some(gw) = &mem.gemma_worker {
                writeln!(
                    f,
                    "  gemma-worker (pid={}): RssAnon={:>7.2} MiB | RssFile={:>6.2} MiB | Pss={:>7.2} MiB | HWM={:.1} MiB | sched={} cpus={} seccomp={}",
                    gw.pid,
                    gw.rss_anon_kib as f64 / 1024.0,
                    gw.rss_file_kib as f64 / 1024.0,
                    gw.pss_kib as f64 / 1024.0,
                    gw.vm_hwm_kib as f64 / 1024.0,
                    gw.sched_policy,
                    gw.cpus_allowed,
                    gw.seccomp_mode,
                )?;
            }
            if let Some(delta_kib) = mem.llm_heap_delta_kib {
                let unloaded_sys = mem
                    .unloaded_system_anon_kib
                    .map(|k| format!("{:.2} MiB", k as f64 / 1024.0))
                    .unwrap_or_else(|| "n/a".into());
                let post_anon = mem
                    .post_infer_worker_rss_anon_kib
                    .map(|k| format!("{:.2} MiB", k as f64 / 1024.0))
                    .unwrap_or_else(|| "n/a".into());
                let post_file = mem
                    .post_infer_worker_rss_file_kib
                    .map(|k| format!("{:.2} MiB", k as f64 / 1024.0))
                    .unwrap_or_else(|| "n/a".into());
                writeln!(
                    f,
                    "  LLM Footprint Delta:  OS-Unloaded Anon={unloaded_sys} | +LLM Heap={:.2} MiB | Post-Infer Heap={post_anon} (mmap File={post_file})",
                    delta_kib as f64 / 1024.0,
                )?;
            }
        }

        if let Some(disk) = &self.disk {
            let sw = disk
                .seq_write_mib_s
                .map(|v| format!("{v:.1} MiB/s"))
                .unwrap_or_else(|| "n/a".into());
            let sr = disk
                .seq_read_mib_s
                .map(|v| format!("{v:.1} MiB/s"))
                .unwrap_or_else(|| "n/a".into());
            let mr = disk
                .model_seq_read_mib_s
                .map(|v| format!("{v:.1} MiB/s"))
                .unwrap_or_else(|| "n/a".into());
            let fsync_s = disk
                .fsync_4k_latency
                .as_ref()
                .map(|l| format!("p50={:.2}ms p95={:.2}ms", l.p50_us as f64 / 1000.0, l.p95_us as f64 / 1000.0))
                .unwrap_or_else(|| "n/a".into());
            writeln!(
                f,
                "[DSK] /data ({} MiB): seq_write={sw} | seq_read={sr} | 4K_fsync=({fsync_s}) | /models read={mr}",
                disk.data_bench_mib
            )?;
            if let Some(reason) = &disk.skipped_reason {
                writeln!(f, "  note: {reason}")?;
            }
        }

        if let Some(llm) = &self.llm {
            let load_s = llm
                .load_ms
                .map(|ms| {
                    let kv = llm
                        .system_kv_prefill_ms
                        .map(|k| format!(" (sys_kv={k}ms)"))
                        .unwrap_or_default();
                    format!("{ms}ms{kv}")
                })
                .unwrap_or_else(|| "cached".into());
            let eng_s = match (llm.english_ttft_ms, llm.english_decode_tok_s) {
                (Some(ttft), Some(tps)) => format!("ttft={ttft:.1}ms decode={tps:.1} tok/s"),
                _ => "n/a".into(),
            };
            writeln!(
                f,
                "[LLM] arch={} fmt={} sys_kv={} tok | load={load_s}",
                llm.model.arch, llm.model.quantized_format, llm.model.system_kv_tokens
            )?;
            writeln!(
                f,
                "  Constrained Tool DFA: TTFT p50={:.1} ms | Decode p50={:.1} tok/s (p95={:.1} tok/s)",
                llm.constrained_ttft_p50_ms,
                llm.constrained_decode_p50_tok_s,
                llm.constrained_decode_p95_tok_s,
            )?;
            writeln!(f, "  English Reply Stream: {eng_s}")?;
        }

        if let Some(psi) = &self.psi {
            writeln!(
                f,
                "[PSI] avg10 cpu={:.2}% mem={:.2}% (full={:.2}%) io={:.2}% (full={:.2}%)",
                psi.cpu.some_avg10,
                psi.memory.some_avg10,
                psi.memory.full_avg10,
                psi.io.some_avg10,
                psi.io.full_avg10,
            )?;
        }

        Ok(())
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn safety_classes_match_contract() {
        assert_eq!(
            SysAdminTool::GetMemoryStats.safety_class(),
            ToolSafetyClass::ReadOnly
        );
        assert_eq!(
            SysAdminTool::SearchPackages {
                query: "caddy".into()
            }
            .safety_class(),
            ToolSafetyClass::ReadOnly
        );
        assert_eq!(
            SysAdminTool::InstallPackage {
                name: "caddy".into()
            }
            .safety_class(),
            ToolSafetyClass::Reversible
        );
        assert_eq!(
            SysAdminTool::RemovePackage {
                name: "caddy".into()
            }
            .safety_class(),
            ToolSafetyClass::Destructive
        );
        assert_eq!(
            SysAdminTool::ControlService {
                service: "web".into(),
                action: ServiceAction::Restart,
            }
            .safety_class(),
            ToolSafetyClass::Reversible
        );
        assert_eq!(
            SysAdminTool::ControlService {
                service: "web".into(),
                action: ServiceAction::Stop,
            }
            .safety_class(),
            ToolSafetyClass::Destructive
        );
        assert_eq!(
            SysAdminTool::RunPackageBinary {
                binary: "git".into(),
                args: vec!["--version".into()],
            }
            .safety_class(),
            ToolSafetyClass::ReadOnly
        );
        assert_eq!(
            SysAdminTool::RunPackageBinary {
                binary: "python3".into(),
                args: vec!["-c".into(), "print(1)".into()],
            }
            .safety_class(),
            ToolSafetyClass::Destructive
        );
    }

    #[test]
    fn pid_one_and_zero_and_shells_are_unconditionally_protected() {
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
        for sh in ["sh", "bash", "ash", "busybox", "/bin/sh", "../sh"] {
            let run = SysAdminTool::RunPackageBinary {
                binary: sh.into(),
                args: vec![],
            };
            assert!(run.validate().is_err(), "expected {sh} to be rejected");
        }
        let shadow = SysAdminTool::ReadConfigFile {
            file_path: "/etc/shadow".into(),
        };
        assert!(shadow.validate().is_err());

        let traversal = SysAdminTool::WriteManagedFile {
            file_path: "/etc/../bin/pwn".into(),
            content: "x".into(),
        };
        assert!(traversal.validate().is_err());

        let valid_file = SysAdminTool::WriteManagedFile {
            file_path: "/var/www/index.html".into(),
            content: "hello".into(),
        };
        assert!(valid_file.validate().is_ok());
    }

    #[test]
    fn serde_roundtrip_and_schema_generation_succeed() {
        let call = SysAdminTool::UpsertService {
            service: "web".into(),
            binary: "darkhttpd".into(),
            args: vec!["/var/www".into(), "--port".into(), "8080".into()],
            port: Some(8080),
        };
        let json = serde_json::to_string(&call).expect("serialize");
        assert!(json.contains(r#""tool":"upsert_service""#));
        let decoded: SysAdminTool = serde_json::from_str(&json).expect("deserialize");
        assert_eq!(decoded, call);

        let schema = SysAdminTool::json_schema();
        let schema_json = serde_json::to_string(&schema).expect("schema json");
        assert!(schema_json.contains("install_package"));
        assert!(schema_json.contains("upsert_service"));

        let agent_schema = AgentDecision::json_schema();
        let agent_json = serde_json::to_string(&agent_schema).expect("agent schema json");
        assert!(agent_json.contains("reply"));
        assert!(agent_json.contains("ble_configure_advertising"));
    }

    #[test]
    fn ble_validation_and_protected_bond_vault_guards_hold() {
        for protected in [
            "/var/lib/svc0/ble/bonds.json",
            "/data/var/lib/svc0/ble/bonds.json",
            "/boot/ble.conf",
        ] {
            assert!(
                SysAdminTool::ReadConfigFile {
                    file_path: protected.into()
                }
                .validate()
                .is_err(),
                "expected {protected} to be protected"
            );
        }

        // Valid custom AD LTV packet: Flags (02 01 06) + Complete Name "svc0" (05 09 73 76 63 30)
        let adv_ok = SysAdminTool::BleConfigureAdvertising {
            enabled: true,
            instance: Some(1),
            preset: Some(BleAdvPreset::Custom),
            raw_adv_hex: Some("020106050973766330".into()),
            raw_scan_rsp_hex: None,
            beacon_target: None,
            interval_ms: Some(250),
            tx_power_dbm: Some(4),
            connectable: Some(true),
            raw_unchecked: Some(false),
        };
        assert_eq!(adv_ok.safety_class(), ToolSafetyClass::Reversible);
        assert!(adv_ok.validate().is_ok());

        // Malformed AD LTV packet (declared len 0x09 exceeds remaining bytes) rejected unless raw_unchecked
        let adv_bad_ltv = SysAdminTool::BleConfigureAdvertising {
            enabled: true,
            instance: Some(1),
            preset: Some(BleAdvPreset::Custom),
            raw_adv_hex: Some("02010609097376".into()),
            raw_scan_rsp_hex: None,
            beacon_target: None,
            interval_ms: None,
            tx_power_dbm: None,
            connectable: None,
            raw_unchecked: Some(false),
        };
        assert!(adv_bad_ltv.validate().is_err());

        let pair_ok = SysAdminTool::BlePairDevice {
            bdaddr: "AA:BB:CC:11:22:33".into(),
            addr_type: Some(BleAddrType::Random),
            security: Some(BleSecurityLevel::Fips),
            passkey: Some(123_456),
        };
        assert_eq!(pair_ok.safety_class(), ToolSafetyClass::Reversible);
        assert!(pair_ok.validate().is_ok());

        let pair_bad_pk = SysAdminTool::BlePairDevice {
            bdaddr: "AA:BB:CC:11:22:33".into(),
            addr_type: None,
            security: None,
            passkey: Some(1_000_000),
        };
        assert!(pair_bad_pk.validate().is_err());

        let unpair = SysAdminTool::BleUnpairDevice {
            bdaddr: "AA:BB:CC:11:22:33".into(),
        };
        assert_eq!(unpair.safety_class(), ToolSafetyClass::Destructive);
        assert!(unpair.validate().is_ok());

        // Reject `+` prefix accepted by `from_str_radix` and non-canonical `//` / `/./` paths
        assert!(decode_valid_hex("+f+f", 16).is_err());
        assert!(!is_valid_ble_gatt_target("handle:+1"));
        for alias in [
            "/data/var/lib/svc0//ble/bonds.json",
            "/data/var/lib/svc0/ble/./bonds.json",
        ] {
            assert!(
                SysAdminTool::ReadConfigFile {
                    file_path: alias.into()
                }
                .validate()
                .is_err(),
                "expected {alias} to be rejected"
            );
        }

        // Terminal control sequences stripped from BleAdvertisement Display
        let ev = KernelEvent::BleAdvertisement {
            bdaddr: "C0:FF:EE:77:88:99".into(),
            rssi_dbm: -45,
            name: Some("\x1b[2J\x1b]0;pwn\x07sensor\r\nfake".into()),
            adv_hex: "020106".into(),
            sensor: None,
        };
        assert!(!ev.to_string().chars().any(|c| c.is_control()));

        // Unknown fields strictly rejected on both struct and unit variants
        for bad_json in [
            r#"{"tool":"ble_status","bdaddr":"AA:BB:CC:11:22:33"}"#,
            r#"{"tool":"get_memory_stats","extra":1}"#,
            r#"{"tool":"ble_scan","unknown":true}"#,
        ] {
            assert!(
                serde_json::from_str::<SysAdminTool>(bad_json).is_err(),
                "expected unknown field rejection on {bad_json}"
            );
        }
        assert!(
            serde_json::from_str::<AgentDecision>(r#"{"action":"reply","extra":1}"#).is_err(),
            "expected unknown field rejection on AgentDecision::Reply"
        );
        assert_eq!(
            serde_json::from_str::<SysAdminTool>(r#"{"tool":"ble_status"}"#).unwrap(),
            SysAdminTool::BleStatus
        );
        assert_eq!(
            serde_json::from_str::<AgentDecision>(r#"{"action":"reply"}"#).unwrap(),
            AgentDecision::Reply
        );
    }

    #[test]
    fn pythonic_call_roundtrip_core_and_external_plugins() {
        let tools = vec![
            SysAdminTool::GetMemoryStats,
            SysAdminTool::KillProcess {
                pid: 4242,
                signal: SignalKind::SIGTERM,
            },
            SysAdminTool::UpsertService {
                service: "web".into(),
                binary: "darkhttpd".into(),
                args: vec!["/var/www".into(), "--port".into(), "8080".into()],
                port: Some(8080),
            },
            SysAdminTool::SetLinkState {
                iface: "eth0".into(),
                up: true,
                mtu: Some(1500),
            },
            SysAdminTool::InvokePlugin {
                plugin: "kv_put".into(),
                args: BTreeMap::from([
                    ("key".into(), PluginValue::Str("region".into())),
                    ("value".into(), PluginValue::Str("eu-central".into())),
                ]),
                safety: ToolSafetyClass::Reversible,
            },
        ];

        for t in tools {
            let py = t.format_pythonic();
            let parsed = parse_any_sysadmin_tool(&py, |name| {
                (name == "kv_put").then_some(ToolSafetyClass::Reversible)
            })
            .expect("parse pythonic");
            assert_eq!(parsed, t, "roundtrip mismatch on {py}");
        }

        assert_eq!(
            parse_any_agent_decision("reply()", |_| None).unwrap(),
            AgentDecision::Reply
        );
        assert!(parse_any_sysadmin_tool("kill_process(pid=1, signal=\"SIGKILL\")", |_| None).is_err());
    }

    #[test]
    fn shell_stem_guard_blocks_versioned_shells_and_preserves_safe_packages() {
        for bad in [
            "sh",
            "bash",
            "bash-1.0",
            "bash_static",
            "bash5",
            "BASH-5.2",
            "ash-busybox",
            "dash.real",
            "zsh-vcs",
            "busybox",
            "busybox-1.36.1",
            "busybox_extras",
            "sh-2",
        ] {
            assert!(is_forbidden_shell_binary(bad), "expected {bad} to be blocked");
            assert!(
                SysAdminTool::RunPackageBinary {
                    binary: bad.into(),
                    args: vec![],
                }
                .validate()
                .is_err(),
                "RunPackageBinary accepted {bad}"
            );
            assert!(
                SysAdminTool::InstallPackage { name: bad.into() }
                    .validate()
                    .is_err(),
                "InstallPackage accepted {bad}"
            );
        }

        for good in [
            "openssh",
            "openssh-client",
            "sshfs",
            "libssh2",
            "shadow",
            "sha256sum",
            "shfmt",
            "chrony",
            "darkhttpd",
            "mosquitto",
            "fisherman",
            "bashful",
        ] {
            assert!(
                !is_forbidden_shell_binary(good),
                "expected {good} to be allowed"
            );
            assert!(
                SysAdminTool::RunPackageBinary {
                    binary: good.into(),
                    args: vec![],
                }
                .validate()
                .is_ok(),
                "RunPackageBinary rejected {good}"
            );
            assert!(
                SysAdminTool::InstallPackage { name: good.into() }
                    .validate()
                    .is_ok(),
                "InstallPackage rejected {good}"
            );
        }
    }
}

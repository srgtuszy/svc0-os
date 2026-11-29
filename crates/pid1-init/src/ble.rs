//! Headless `/boot/ble.conf` first-boot/re-boot BLE provisioner (`BleBootProvisioner`)
//! and asynchronous `KernelEvent` -> `EpollReflexController` bridge.

use abi_contract::{
    decode_valid_hex, is_valid_ble_uuid, validate_ble_ad_ltv, BleAdvPreset, BleIoCapability,
    BleScMode, BleSecurityLevel, GuardedExecutionOutcome, ReflexController, SysAdminTool,
    SyscallExecutor, MAX_BLE_ADV_HEX_CHARS,
};
use kernel_reflex::EpollReflexController;
use std::fs;
use std::os::unix::fs::PermissionsExt;
use std::path::{Path, PathBuf};
use std::sync::Arc;

const DEFAULT_BOOT_BLE_CONF: &str = "/boot/ble.conf";
const DEFAULT_DATA_BOOT_SHA_MARKER: &str = "/data/var/lib/svc0/ble/boot_conf.sha256";
const DEFAULT_BOOT_SHA_MARKER: &str = "/var/lib/svc0/ble/boot_conf.sha256";
const MAX_BLE_BOOT_CONF_BYTES: u64 = 16 * 1024;

/// Parsed beacon configuration from `/boot/ble.conf`.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum BleBootBeacon {
    BthomeTelemetry,
    GattPeripheral,
    EddystoneUrl(String),
    Ibeacon {
        uuid: String,
        major: u16,
        minor: u16,
    },
    RawHex(String),
}

/// Typed representation of `/boot/ble.conf` before conversion into validated [`SysAdminTool`] calls.
#[derive(Debug, Clone, Default, PartialEq, Eq)]
pub struct BleBootConf {
    pub powered: Option<bool>,
    pub name: Option<String>,
    pub connectable: Option<bool>,
    pub bondable: Option<bool>,
    pub sc_mode: Option<BleScMode>,
    pub io_cap: Option<BleIoCapability>,
    pub privacy: Option<bool>,
    pub passkey: Option<u32>,
    pub beacon: Option<BleBootBeacon>,
    pub interval_ms: Option<u32>,
    pub tx_power_dbm: Option<i32>,
    pub gatt_profile: Option<String>,
    pub gatt_security: Option<BleSecurityLevel>,
}

impl BleBootConf {
    fn has_adapter_settings(&self) -> bool {
        self.powered.is_some()
            || self.name.is_some()
            || self.connectable.is_some()
            || self.bondable.is_some()
            || self.sc_mode.is_some()
            || self.io_cap.is_some()
            || self.privacy.is_some()
            || self.passkey.is_some()
    }

    /// Convert this parsed `/boot/ble.conf` into an ordered list of validated [`SysAdminTool`] calls:
    /// 1. `BleConfigureAdapter` (if any adapter/security field is present)
    /// 2. `BleConfigureGattServer` (if `gatt_profile` is configured)
    /// 3. `BleConfigureAdvertising` (if `beacon` is configured)
    pub fn to_tools(&self) -> Result<Vec<SysAdminTool>, String> {
        let mut tools = Vec::new();

        if self.has_adapter_settings() {
            tools.push(SysAdminTool::BleConfigureAdapter {
                powered: self.powered,
                name: self.name.clone(),
                connectable: self.connectable,
                bondable: self.bondable,
                sc_mode: self.sc_mode,
                io_cap: self.io_cap,
                privacy: self.privacy,
                passkey: self.passkey,
            });
        }

        if let Some(profile) = &self.gatt_profile {
            tools.push(SysAdminTool::BleConfigureGattServer {
                enabled: true,
                profile: Some(profile.clone()),
                service_uuid: None,
                char_uuid: None,
                value_hex: None,
                permissions: None,
                security: self.gatt_security,
            });
        } else if self.gatt_security.is_some() {
            return Err("gatt_security requires gatt_profile in /boot/ble.conf".to_string());
        }

        if let Some(beacon) = &self.beacon {
            let (preset, raw_adv_hex, beacon_target) = match beacon {
                BleBootBeacon::BthomeTelemetry => {
                    (Some(BleAdvPreset::BthomeTelemetry), None, None)
                }
                BleBootBeacon::GattPeripheral => {
                    (Some(BleAdvPreset::GattPeripheral), None, None)
                }
                BleBootBeacon::EddystoneUrl(url) => {
                    (Some(BleAdvPreset::EddystoneUrl), None, Some(url.clone()))
                }
                BleBootBeacon::Ibeacon { uuid, major, minor } => (
                    Some(BleAdvPreset::Ibeacon),
                    None,
                    Some(format!("{uuid}:{major}:{minor}")),
                ),
                BleBootBeacon::RawHex(hex) => {
                    (Some(BleAdvPreset::Custom), Some(hex.clone()), None)
                }
            };

            tools.push(SysAdminTool::BleConfigureAdvertising {
                enabled: true,
                instance: Some(1),
                preset,
                raw_adv_hex,
                raw_scan_rsp_hex: None,
                beacon_target,
                interval_ms: self.interval_ms,
                tx_power_dbm: self.tx_power_dbm,
                connectable: self.connectable,
                raw_unchecked: None,
            });
        }

        for tool in &tools {
            tool.validate()
                .map_err(|e| format!("invalid {} generated from ble.conf: {e}", tool.name()))?;
        }

        Ok(tools)
    }
}

/// Headless `/boot/ble.conf` provisioner with SHA-256 tracking and non-blocking boot apply.
#[derive(Debug, Clone)]
pub struct BleBootProvisioner {
    boot_conf_path: PathBuf,
    data_sha_marker_path: PathBuf,
    fallback_sha_marker_path: PathBuf,
}

impl Default for BleBootProvisioner {
    fn default() -> Self {
        Self::new()
    }
}

impl BleBootProvisioner {
    pub fn new() -> Self {
        Self {
            boot_conf_path: PathBuf::from(DEFAULT_BOOT_BLE_CONF),
            data_sha_marker_path: PathBuf::from(DEFAULT_DATA_BOOT_SHA_MARKER),
            fallback_sha_marker_path: PathBuf::from(DEFAULT_BOOT_SHA_MARKER),
        }
    }

    #[cfg(test)]
    pub(crate) fn with_paths_for_test(
        boot_conf_path: PathBuf,
        data_sha_marker_path: PathBuf,
        fallback_sha_marker_path: PathBuf,
    ) -> Self {
        Self {
            boot_conf_path,
            data_sha_marker_path,
            fallback_sha_marker_path,
        }
    }

    fn resolve_sha_marker_path(&self) -> &Path {
        if self
            .data_sha_marker_path
            .parent()
            .is_some_and(Path::is_dir)
        {
            &self.data_sha_marker_path
        } else {
            &self.fallback_sha_marker_path
        }
    }

    /// Read, parse, validate, and apply `/boot/ble.conf` synchronously through `reflex.execute_guarded`
    /// so Reversible BLE mutations receive `StateSnapshot` capture and health probes.
    ///
    /// Because Linux kernel HCI adapter state (`powered`, `sc_mode`, advertising instances, and
    /// local GATT server table) is volatile across reboots, all validated tools are re-applied on
    /// every boot when `/boot/ble.conf` is present, and the current SHA-256 is recorded in
    /// `/data/var/lib/svc0/ble/boot_conf.sha256` (when `/data/var/lib/svc0/ble` exists) or
    /// `/var/lib/svc0/ble/boot_conf.sha256`.
    pub fn apply_now(
        &self,
        executor: &dyn SyscallExecutor,
        reflex: &dyn ReflexController,
    ) -> Result<usize, String> {
        if !self.boot_conf_path.is_file() {
            return Ok(0);
        }

        let meta = fs::metadata(&self.boot_conf_path).map_err(|e| {
            format!(
                "failed stating '{}': {e}",
                self.boot_conf_path.display()
            )
        })?;
        if meta.len() > MAX_BLE_BOOT_CONF_BYTES {
            return Err(format!(
                "'{}' size {} B exceeds {MAX_BLE_BOOT_CONF_BYTES} B cap",
                self.boot_conf_path.display(),
                meta.len()
            ));
        }

        let raw = fs::read_to_string(&self.boot_conf_path).map_err(|e| {
            format!(
                "failed reading '{}': {e}",
                self.boot_conf_path.display()
            )
        })?;
        if raw.len() as u64 > MAX_BLE_BOOT_CONF_BYTES {
            return Err(format!(
                "'{}' size {} B exceeds {MAX_BLE_BOOT_CONF_BYTES} B cap",
                self.boot_conf_path.display(),
                raw.len()
            ));
        }
        let sha = sha256_hex(raw.as_bytes());
        let sha_marker_path = self.resolve_sha_marker_path();
        let previously_applied = fs::read_to_string(sha_marker_path)
            .ok()
            .is_some_and(|s| s.trim() == sha);

        let conf = parse_boot_ble_conf(&raw)?;
        let tools = conf.to_tools()?;
        if tools.is_empty() {
            return Ok(0);
        }

        let mut applied = 0usize;
        for tool in &tools {
            match reflex.execute_guarded(tool, executor, false) {
                GuardedExecutionOutcome::Executed(res) => {
                    if !res.ok {
                        return Err(format!(
                            "{} failed: {}",
                            tool.name(),
                            res.error.unwrap_or_else(|| "unknown error".to_string())
                        ));
                    }
                }
                GuardedExecutionOutcome::RolledBack {
                    probe_error,
                    restored_summary,
                    ..
                } => {
                    return Err(format!(
                        "{} rolled back (health probe failed: {probe_error}; {restored_summary})",
                        tool.name()
                    ));
                }
                GuardedExecutionOutcome::ConfirmationRequired { prompt, .. } => {
                    return Err(format!(
                        "{} requires confirmation during bootfs apply: {prompt}",
                        tool.name()
                    ));
                }
                GuardedExecutionOutcome::Rejected(reason) => {
                    return Err(format!("{} rejected: {reason}", tool.name()));
                }
            }
            applied += 1;
        }

        if let Some(parent) = sha_marker_path.parent() {
            fs::create_dir_all(parent)
                .map_err(|e| format!("failed creating '{}': {e}", parent.display()))?;
            let _ = fs::set_permissions(parent, fs::Permissions::from_mode(0o700));
        }
        fs::write(sha_marker_path, format!("{sha}\n")).map_err(|e| {
            format!(
                "failed writing SHA-256 marker '{}': {e}",
                sha_marker_path.display()
            )
        })?;
        let _ = fs::set_permissions(sha_marker_path, fs::Permissions::from_mode(0o600));

        let mode = if previously_applied {
            "re-applied across reboot"
        } else {
            "provisioned"
        };
        eprintln!(
            "[ble] bootfs {mode}: {applied} tool(s) from {} (sha256={}..)",
            self.boot_conf_path.display(),
            &sha[..12]
        );
        Ok(applied)
    }

    /// Non-blocking `/boot/ble.conf` bootstrap spawned on a dedicated `"svc0-ble-boot"` thread
    /// so PID 1 reaches the interactive prompt in `< 400 ms`.
    pub fn bootstrap_from_bootfs(
        &self,
        executor: Arc<dyn SyscallExecutor>,
        reflex: Arc<dyn ReflexController>,
    ) {
        if !self.boot_conf_path.is_file() {
            return;
        }
        let provisioner = self.clone();
        let _ = std::thread::Builder::new()
            .name("svc0-ble-boot".to_string())
            .spawn(move || {
                if let Err(err) = provisioner.apply_now(executor.as_ref(), reflex.as_ref()) {
                    eprintln!("[ble] WARN: bootfs provisioning failed: {err}");
                }
            });
    }
}

/// Non-blocking PID 1 entrypoint applying `/boot/ble.conf` (if present) on `"svc0-ble-boot"`.
pub fn bootstrap_from_bootfs(
    executor: Arc<dyn SyscallExecutor>,
    reflex: Arc<dyn ReflexController>,
) {
    BleBootProvisioner::new().bootstrap_from_bootfs(executor, reflex);
}

/// Wire asynchronous BLE kernel/GATT/SMP events emitted by `syscall-tools` directly into
/// [`EpollReflexController`] so UART, SSH, and `script-engine` `@trigger on ble-*` react live.
pub fn wire_ble_reflex_bridge(reflex: Arc<EpollReflexController>) {
    syscall_tools::register_ble_event_sink(Arc::new(move |ev| {
        reflex.push_synthetic_or_external_event(ev);
    }));
}

/// Parse `/boot/ble.conf` (`key=value` lines, `#` comments, optional quotes) into [`BleBootConf`].
pub fn parse_boot_ble_conf(raw: &str) -> Result<BleBootConf, String> {
    if raw.len() as u64 > MAX_BLE_BOOT_CONF_BYTES {
        return Err(format!(
            "ble.conf size {} B exceeds {MAX_BLE_BOOT_CONF_BYTES} B cap",
            raw.len()
        ));
    }
    let mut conf = BleBootConf::default();

    for (idx, line) in raw.lines().enumerate() {
        let line_no = idx + 1;
        let trimmed = line.trim();
        if trimmed.is_empty() || trimmed.starts_with('#') {
            continue;
        }
        let Some((raw_key, raw_val)) = trimmed.split_once('=') else {
            return Err(format!(
                "ble.conf line {line_no}: expected 'key = value', found '{trimmed}'"
            ));
        };

        let key = raw_key.trim().to_ascii_lowercase();
        let val = parse_value_with_inline_comment(raw_val).map_err(|e| {
            format!("ble.conf line {line_no} ({key}): {e}")
        })?;

        match key.as_str() {
            "powered" => {
                conf.powered = Some(parse_bool(&val).map_err(|e| {
                    format!("ble.conf line {line_no} (powered): {e}")
                })?);
            }
            "name" => {
                if val.is_empty() {
                    return Err(format!("ble.conf line {line_no} (name): value cannot be empty"));
                }
                conf.name = Some(val);
            }
            "connectable" => {
                conf.connectable = Some(parse_bool(&val).map_err(|e| {
                    format!("ble.conf line {line_no} (connectable): {e}")
                })?);
            }
            "bondable" => {
                conf.bondable = Some(parse_bool(&val).map_err(|e| {
                    format!("ble.conf line {line_no} (bondable): {e}")
                })?);
            }
            "sc_mode" => {
                conf.sc_mode = Some(parse_sc_mode(&val).map_err(|e| {
                    format!("ble.conf line {line_no} (sc_mode): {e}")
                })?);
            }
            "io_cap" => {
                conf.io_cap = Some(parse_io_cap(&val).map_err(|e| {
                    format!("ble.conf line {line_no} (io_cap): {e}")
                })?);
            }
            "privacy" => {
                conf.privacy = Some(parse_bool(&val).map_err(|e| {
                    format!("ble.conf line {line_no} (privacy): {e}")
                })?);
            }
            "passkey" => {
                let pk = parse_passkey(&val).map_err(|e| {
                    format!("ble.conf line {line_no} (passkey): {e}")
                })?;
                conf.passkey = Some(pk);
            }
            "beacon" => {
                conf.beacon = Some(parse_beacon(&val).map_err(|e| {
                    format!("ble.conf line {line_no} (beacon): {e}")
                })?);
            }
            "interval_ms" => {
                let ms = val.parse::<u32>().map_err(|_| {
                    format!("ble.conf line {line_no} (interval_ms): invalid integer '{val}'")
                })?;
                if !(20..=10_240).contains(&ms) {
                    return Err(format!(
                        "ble.conf line {line_no} (interval_ms): {ms} out of bounds (20..=10240)"
                    ));
                }
                conf.interval_ms = Some(ms);
            }
            "tx_power_dbm" => {
                let dbm = val.parse::<i32>().map_err(|_| {
                    format!("ble.conf line {line_no} (tx_power_dbm): invalid integer '{val}'")
                })?;
                if !(-40..=20).contains(&dbm) {
                    return Err(format!(
                        "ble.conf line {line_no} (tx_power_dbm): {dbm} out of bounds (-40..=20)"
                    ));
                }
                conf.tx_power_dbm = Some(dbm);
            }
            "gatt_profile" => {
                let norm = val.to_ascii_lowercase();
                if !matches!(norm.as_str(), "env_telemetry" | "nordic_uart") {
                    return Err(format!(
                        "ble.conf line {line_no} (gatt_profile): unsupported profile '{val}' (expected env_telemetry or nordic_uart)"
                    ));
                }
                conf.gatt_profile = Some(norm);
            }
            "gatt_security" => {
                conf.gatt_security = Some(parse_security_level(&val).map_err(|e| {
                    format!("ble.conf line {line_no} (gatt_security): {e}")
                })?);
            }
            other => {
                return Err(format!("ble.conf line {line_no}: unknown key '{other}'"));
            }
        }
    }

    // Validate generated tools eagerly so callers get full contract validation even before apply.
    let _ = conf.to_tools()?;
    Ok(conf)
}

fn parse_value_with_inline_comment(raw_val: &str) -> Result<String, String> {
    let t = raw_val.trim();
    if let Some(quote) = t.chars().next().filter(|&c| c == '"' || c == '\'') {
        let rest = &t[quote.len_utf8()..];
        let Some(end_idx) = rest.find(quote) else {
            return Err("unmatched quote in value".to_string());
        };
        let inner = &rest[..end_idx];
        let trailing = rest[end_idx + quote.len_utf8()..].trim();
        if !trailing.is_empty() && !trailing.starts_with('#') {
            return Err(format!(
                "unexpected trailing characters after quote: '{trailing}'"
            ));
        }
        return Ok(inner.to_string());
    }
    let before_comment = match t.find('#') {
        Some(idx) => t[..idx].trim(),
        None => t,
    };
    if before_comment.contains('"') || before_comment.contains('\'') {
        return Err("unmatched quote in value".to_string());
    }
    Ok(before_comment.to_string())
}

fn parse_bool(v: &str) -> Result<bool, String> {
    match v.to_ascii_lowercase().as_str() {
        "true" | "1" | "yes" | "on" => Ok(true),
        "false" | "0" | "no" | "off" => Ok(false),
        _ => Err(format!("expected true|false, got '{v}'")),
    }
}

fn parse_sc_mode(v: &str) -> Result<BleScMode, String> {
    match v.to_ascii_lowercase().as_str() {
        "off" => Ok(BleScMode::Off),
        "on" => Ok(BleScMode::On),
        "only" => Ok(BleScMode::Only),
        _ => Err(format!("expected off|on|only, got '{v}'")),
    }
}

fn parse_io_cap(v: &str) -> Result<BleIoCapability, String> {
    match v.to_ascii_lowercase().as_str() {
        "no_input_no_output" | "no_io" => Ok(BleIoCapability::NoInputNoOutput),
        "display_only" | "display" => Ok(BleIoCapability::DisplayOnly),
        "display_yes_no" | "yesno" => Ok(BleIoCapability::DisplayYesNo),
        "keyboard_only" | "keyboard" => Ok(BleIoCapability::KeyboardOnly),
        "keyboard_display" | "kb_display" => Ok(BleIoCapability::KeyboardDisplay),
        _ => Err(format!("unsupported io_cap '{v}'")),
    }
}

fn parse_security_level(v: &str) -> Result<BleSecurityLevel, String> {
    match v.to_ascii_lowercase().as_str() {
        "low" => Ok(BleSecurityLevel::Low),
        "medium" => Ok(BleSecurityLevel::Medium),
        "high" => Ok(BleSecurityLevel::High),
        "fips" => Ok(BleSecurityLevel::Fips),
        _ => Err(format!("expected low|medium|high|fips, got '{v}'")),
    }
}

fn parse_passkey(v: &str) -> Result<u32, String> {
    if v.is_empty() || v.len() > 6 || !v.bytes().all(|b| b.is_ascii_digit()) {
        return Err(format!("expected 1..=6 digit numeric passkey, got '{v}'"));
    }
    let pk = v
        .parse::<u32>()
        .map_err(|_| format!("passkey '{v}' out of range"))?;
    if pk > 999_999 {
        return Err(format!("passkey {pk} exceeds 999999"));
    }
    Ok(pk)
}

fn parse_beacon(v: &str) -> Result<BleBootBeacon, String> {
    let lower = v.to_ascii_lowercase();
    match lower.as_str() {
        "bthome" | "bthome_telemetry" => return Ok(BleBootBeacon::BthomeTelemetry),
        "peripheral" | "gatt_peripheral" => return Ok(BleBootBeacon::GattPeripheral),
        _ => {}
    }

    if let Some((prefix, rest)) = v.split_once(':') {
        match prefix.to_ascii_lowercase().as_str() {
            "eddystone" => {
                let url = rest.trim();
                if url.is_empty() {
                    return Err("eddystone URL cannot be empty".to_string());
                }
                return Ok(BleBootBeacon::EddystoneUrl(url.to_string()));
            }
            "ibeacon" => {
                let parts: Vec<&str> = rest.split(':').collect();
                if parts.len() != 3 {
                    return Err(format!(
                        "expected ibeacon:<uuid>:<major>:<minor>, got '{v}'"
                    ));
                }
                let uuid = parts[0].trim();
                let is_32_hex =
                    uuid.len() == 32 && uuid.bytes().all(|b| b.is_ascii_hexdigit());
                let is_canonical_128 = uuid.len() == 36 && is_valid_ble_uuid(uuid);
                if !is_32_hex && !is_canonical_128 {
                    return Err(format!("invalid iBeacon UUID '{uuid}'"));
                }
                let major = parse_u16_dec_or_hex(parts[1].trim())
                    .map_err(|e| format!("invalid iBeacon major: {e}"))?;
                let minor = parse_u16_dec_or_hex(parts[2].trim())
                    .map_err(|e| format!("invalid iBeacon minor: {e}"))?;
                return Ok(BleBootBeacon::Ibeacon {
                    uuid: uuid.to_string(),
                    major,
                    minor,
                });
            }
            "raw" => {
                let hex = rest.trim();
                if hex.is_empty() {
                    return Err("raw:<adv_hex> payload cannot be empty".to_string());
                }
                let bytes = decode_valid_hex(hex, MAX_BLE_ADV_HEX_CHARS)?;
                if bytes.is_empty() {
                    return Err("raw:<adv_hex> decoded to 0 bytes".to_string());
                }
                validate_ble_ad_ltv(&bytes)?;
                return Ok(BleBootBeacon::RawHex(hex.to_string()));
            }
            _ => {}
        }
    }

    Err(format!("unsupported beacon preset '{v}'"))
}

fn parse_u16_dec_or_hex(s: &str) -> Result<u16, String> {
    if let Some(hx) = s.strip_prefix("0x").or_else(|| s.strip_prefix("0X")) {
        u16::from_str_radix(hx, 16).map_err(|_| format!("'{s}'"))
    } else {
        s.parse::<u16>().map_err(|_| format!("'{s}'"))
    }
}

/// Pure-Rust, zero-unsafe SHA-256 hex digest (FIPS 180-4) used for `/boot/ble.conf` tracking.
pub(crate) fn sha256_hex(data: &[u8]) -> String {
    const K: [u32; 64] = [
        0x428a2f98, 0x71374491, 0xb5c0fbcf, 0xe9b5dba5, 0x3956c25b, 0x59f111f1, 0x923f82a4,
        0xab1c5ed5, 0xd807aa98, 0x12835b01, 0x243185be, 0x550c7dc3, 0x72be5d74, 0x80deb1fe,
        0x9bdc06a7, 0xc19bf174, 0xe49b69c1, 0xefbe4786, 0x0fc19dc6, 0x240ca1cc, 0x2de92c6f,
        0x4a7484aa, 0x5cb0a9dc, 0x76f988da, 0x983e5152, 0xa831c66d, 0xb00327c8, 0xbf597fc7,
        0xc6e00bf3, 0xd5a79147, 0x06ca6351, 0x14292967, 0x27b70a85, 0x2e1b2138, 0x4d2c6dfc,
        0x53380d13, 0x650a7354, 0x766a0abb, 0x81c2c92e, 0x92722c85, 0xa2bfe8a1, 0xa81a664b,
        0xc24b8b70, 0xc76c51a3, 0xd192e819, 0xd6990624, 0xf40e3585, 0x106aa070, 0x19a4c116,
        0x1e376c08, 0x2748774c, 0x34b0bcb5, 0x391c0cb3, 0x4ed8aa4a, 0x5b9cca4f, 0x682e6ff3,
        0x748f82ee, 0x78a5636f, 0x84c87814, 0x8cc70208, 0x90befffa, 0xa4506ceb, 0xbef9a3f7,
        0xc67178f2,
    ];

    let mut h: [u32; 8] = [
        0x6a09e667, 0xbb67ae85, 0x3c6ef372, 0xa54ff53a, 0x510e527f, 0x9b05688c, 0x1f83d9ab,
        0x5be0cd19,
    ];

    let bit_len = (data.len() as u64).wrapping_mul(8);
    let mut padded = Vec::with_capacity(data.len() + 72);
    padded.extend_from_slice(data);
    padded.push(0x80);
    while (padded.len() % 64) != 56 {
        padded.push(0);
    }
    padded.extend_from_slice(&bit_len.to_be_bytes());

    for block in padded.chunks_exact(64) {
        let mut w = [0u32; 64];
        for (i, chunk) in block.chunks_exact(4).enumerate() {
            w[i] = u32::from_be_bytes([chunk[0], chunk[1], chunk[2], chunk[3]]);
        }
        for i in 16..64 {
            let s0 = w[i - 15].rotate_right(7) ^ w[i - 15].rotate_right(18) ^ (w[i - 15] >> 3);
            let s1 = w[i - 2].rotate_right(17) ^ w[i - 2].rotate_right(19) ^ (w[i - 2] >> 10);
            w[i] = w[i - 16]
                .wrapping_add(s0)
                .wrapping_add(w[i - 7])
                .wrapping_add(s1);
        }

        let [mut a, mut b, mut c, mut d, mut e, mut f, mut g, mut hh] = h;
        for i in 0..64 {
            let s1 = e.rotate_right(6) ^ e.rotate_right(11) ^ e.rotate_right(25);
            let ch = (e & f) ^ ((!e) & g);
            let temp1 = hh
                .wrapping_add(s1)
                .wrapping_add(ch)
                .wrapping_add(K[i])
                .wrapping_add(w[i]);
            let s0 = a.rotate_right(2) ^ a.rotate_right(13) ^ a.rotate_right(22);
            let maj = (a & b) ^ (a & c) ^ (b & c);
            let temp2 = s0.wrapping_add(maj);

            hh = g;
            g = f;
            f = e;
            e = d.wrapping_add(temp1);
            d = c;
            c = b;
            b = a;
            a = temp1.wrapping_add(temp2);
        }

        h[0] = h[0].wrapping_add(a);
        h[1] = h[1].wrapping_add(b);
        h[2] = h[2].wrapping_add(c);
        h[3] = h[3].wrapping_add(d);
        h[4] = h[4].wrapping_add(e);
        h[5] = h[5].wrapping_add(f);
        h[6] = h[6].wrapping_add(g);
        h[7] = h[7].wrapping_add(hh);
    }

    let mut out = String::with_capacity(64);
    for word in h {
        use std::fmt::Write;
        let _ = write!(&mut out, "{word:08x}");
    }
    out
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::executor::CompositeSyscallExecutor;
    use crate::wifi::WifiManager;
    use abi_contract::{
        BleAddrType, BleSensorTelemetry, KernelEvent, LlmConstrainedEngine, LlmInferenceOutcome,
        ModelRuntimeInfo, ReflexController, StateSnapshot, ToolOutput, ToolResult,
    };
    use pkg_manager::{ApkConfig, ApkPackageManager};
    use script_engine::{ScriptEngine, ScriptEngineConfig};
    use std::sync::atomic::{AtomicU64, Ordering};
    use std::sync::Mutex;
    use std::time::Duration;
    use svc_supervisor::{ServiceSupervisor, SupervisorConfig};
    use syscall_tools::KernelSyscallExecutor;

    static TEST_SEQ: AtomicU64 = AtomicU64::new(1);

    fn temp_test_dir(tag: &str) -> PathBuf {
        let id = TEST_SEQ.fetch_add(1, Ordering::Relaxed);
        let dir = std::env::temp_dir().join(format!(
            "svc0-ble-test-{tag}-{}-{id}",
            std::process::id()
        ));
        let _ = fs::remove_dir_all(&dir);
        fs::create_dir_all(&dir).expect("create temp test dir");
        dir
    }

    #[test]
    fn sha256_matches_nist_vectors() {
        assert_eq!(
            sha256_hex(b""),
            "e3b0c44298fc1c149afbf4c8996fb92427ae41e4649b934ca495991b7852b855"
        );
        assert_eq!(
            sha256_hex(b"abc"),
            "ba7816bf8f01cfea414140de5dae2223b00361a396177a9cb410ff61f20015ad"
        );
    }

    #[test]
    fn parses_bthome_telemetry_env_telemetry_sc_only_and_passkey() {
        let raw = r#"
# Headless Raspberry Pi 5 BLE appliance profile
powered = true
name = "svc0-rpi5"
connectable = true
bondable = true
sc_mode = "only"
io_cap = "display_only"
privacy = true
passkey = "123456"
beacon = "bthome_telemetry"
interval_ms = 1000
tx_power_dbm = 4
gatt_profile = "env_telemetry"
gatt_security = "fips"
"#;
        let conf = parse_boot_ble_conf(raw).expect("parse valid ble.conf");
        assert_eq!(conf.powered, Some(true));
        assert_eq!(conf.name.as_deref(), Some("svc0-rpi5"));
        assert_eq!(conf.sc_mode, Some(BleScMode::Only));
        assert_eq!(conf.io_cap, Some(BleIoCapability::DisplayOnly));
        assert_eq!(conf.passkey, Some(123_456));
        assert_eq!(conf.beacon, Some(BleBootBeacon::BthomeTelemetry));
        assert_eq!(conf.interval_ms, Some(1000));
        assert_eq!(conf.tx_power_dbm, Some(4));
        assert_eq!(conf.gatt_profile.as_deref(), Some("env_telemetry"));
        assert_eq!(conf.gatt_security, Some(BleSecurityLevel::Fips));

        let tools = conf.to_tools().expect("convert to tools");
        assert_eq!(tools.len(), 3);
        assert!(matches!(
            &tools[0],
            SysAdminTool::BleConfigureAdapter {
                powered: Some(true),
                name: Some(n),
                sc_mode: Some(BleScMode::Only),
                io_cap: Some(BleIoCapability::DisplayOnly),
                passkey: Some(123_456),
                privacy: Some(true),
                connectable: Some(true),
                bondable: Some(true),
            } if n == "svc0-rpi5"
        ));
        assert!(matches!(
            &tools[1],
            SysAdminTool::BleConfigureGattServer {
                enabled: true,
                profile: Some(p),
                security: Some(BleSecurityLevel::Fips),
                ..
            } if p == "env_telemetry"
        ));
        assert!(matches!(
            &tools[2],
            SysAdminTool::BleConfigureAdvertising {
                enabled: true,
                preset: Some(BleAdvPreset::BthomeTelemetry),
                interval_ms: Some(1000),
                tx_power_dbm: Some(4),
                connectable: Some(true),
                ..
            }
        ));
    }

    #[test]
    fn parses_ibeacon_eddystone_raw_and_io_cap_aliases() {
        let ibeacon_raw = "\
powered = true\n\
io_cap = \"no_io\"\n\
beacon = \"ibeacon:550e8400-e29b-41d4-a716-446655440000:10:42\"\n";
        let ib = parse_boot_ble_conf(ibeacon_raw).expect("ibeacon");
        assert_eq!(ib.io_cap, Some(BleIoCapability::NoInputNoOutput));
        let ib_tools = ib.to_tools().unwrap();
        assert!(matches!(
            &ib_tools[1],
            SysAdminTool::BleConfigureAdvertising {
                preset: Some(BleAdvPreset::Ibeacon),
                beacon_target: Some(t),
                ..
            } if t == "550e8400-e29b-41d4-a716-446655440000:10:42"
        ));

        let eddy_raw = "\
io_cap = \"kb_display\"\n\
beacon = \"eddystone:https://svc0.local\"\n\
gatt_profile = \"nordic_uart\"\n\
gatt_security = \"high\"\n";
        let ed = parse_boot_ble_conf(eddy_raw).expect("eddystone");
        assert_eq!(ed.io_cap, Some(BleIoCapability::KeyboardDisplay));
        let ed_tools = ed.to_tools().unwrap();
        assert!(matches!(
            &ed_tools[2],
            SysAdminTool::BleConfigureAdvertising {
                preset: Some(BleAdvPreset::EddystoneUrl),
                beacon_target: Some(url),
                ..
            } if url == "https://svc0.local"
        ));

        // Raw AD LTV: [02 01 06] (Flags) + [05 09 73 76 63 30] (Complete Local Name "svc0")
        let raw_conf = "\
io_cap = \"yesno\"\n\
beacon = \"raw:020106050973766330\"\n";
        let rc = parse_boot_ble_conf(raw_conf).expect("raw hex");
        assert_eq!(rc.io_cap, Some(BleIoCapability::DisplayYesNo));
        let rc_tools = rc.to_tools().unwrap();
        assert!(matches!(
            &rc_tools[1],
            SysAdminTool::BleConfigureAdvertising {
                preset: Some(BleAdvPreset::Custom),
                raw_adv_hex: Some(h),
                ..
            } if h == "020106050973766330"
        ));

        // Also check peripheral + bthome shorthands + remaining io_cap aliases
        for (alias, expected) in [
            ("display", BleIoCapability::DisplayOnly),
            ("keyboard", BleIoCapability::KeyboardOnly),
        ] {
            let c = parse_boot_ble_conf(&format!("io_cap = {alias}\nbeacon = bthome\n")).unwrap();
            assert_eq!(c.io_cap, Some(expected));
            assert_eq!(c.beacon, Some(BleBootBeacon::BthomeTelemetry));
        }
        let periph = parse_boot_ble_conf("beacon = peripheral\n").unwrap();
        assert_eq!(periph.beacon, Some(BleBootBeacon::GattPeripheral));
    }

    #[test]
    fn strips_unquoted_and_quoted_inline_comments() {
        let raw = "\
powered = true # enable radio
name = svc0-unquoted # inline comment
sc_mode = \"on\" # quoted inline comment
beacon = \"eddystone:https://svc0.local/#home\" # hash inside quotes preserved
";
        let conf = parse_boot_ble_conf(raw).expect("parse inline comments");
        assert_eq!(conf.powered, Some(true));
        assert_eq!(conf.name.as_deref(), Some("svc0-unquoted"));
        assert_eq!(conf.sc_mode, Some(BleScMode::On));
        assert_eq!(
            conf.beacon,
            Some(BleBootBeacon::EddystoneUrl(
                "https://svc0.local/#home".to_string()
            ))
        );
    }

    #[test]
    fn rejects_invalid_ble_configs() {
        let invalid_cases = [
            "powered = maybe",
            "sc_mode = strict",
            "io_cap = voice_only",
            "passkey = 1000000",
            "passkey = 0000001",
            "passkey = \"0000001\"",
            "passkey = abcdef",
            "interval_ms = 10",
            "interval_ms = 20000",
            "tx_power_dbm = 50",
            "tx_power_dbm = -99",
            "gatt_profile = unknown_profile",
            "gatt_security = ultra",
            "gatt_security = high",
            "beacon = unknown_beacon",
            "beacon = eddystone:",
            "beacon = ibeacon:bad-uuid:1:2",
            "beacon = ibeacon:550e8400-e29b-41d4-a716-446655440000:70000:1",
            "beacon = raw:050106",
            "beacon = raw:not_hex",
            "name = \"bad\\\"quote\"",
            "name = \"svc0\" trailing_junk",
            "unknown_key = true",
            "malformed_line_without_equals",
        ];

        for bad in invalid_cases {
            assert!(
                parse_boot_ble_conf(bad).is_err(),
                "expected invalid ble.conf to be rejected: {bad}"
            );
        }

        let oversized = format!("name = \"{}\"\n", "a".repeat(17 * 1024));
        assert!(parse_boot_ble_conf(&oversized).is_err());
    }

    #[test]
    fn provisioner_applies_via_reflex_guarded_and_selects_sha256_marker_path() {
        use std::sync::atomic::AtomicUsize;

        struct RecordingExecutor {
            tools: Mutex<Vec<SysAdminTool>>,
            snapshots: AtomicUsize,
            probes: AtomicUsize,
        }
        impl SyscallExecutor for RecordingExecutor {
            fn execute(&self, tool: &SysAdminTool) -> ToolResult {
                self.tools.lock().unwrap().push(tool.clone());
                ToolResult::success(
                    tool,
                    10,
                    ToolOutput::Mutated {
                        summary: "ok".to_string(),
                    },
                )
            }
            fn snapshot_before(&self, tool: &SysAdminTool) -> Result<Option<StateSnapshot>, String> {
                self.snapshots.fetch_add(1, Ordering::SeqCst);
                match tool {
                    SysAdminTool::BleConfigureAdapter { .. } => {
                        Ok(Some(StateSnapshot::BleAdapterConfig {
                            previous_json: "{}".to_string(),
                        }))
                    }
                    SysAdminTool::BleConfigureAdvertising { .. } => {
                        Ok(Some(StateSnapshot::BleAdvertising {
                            instance: 1,
                            previous_json: None,
                        }))
                    }
                    _ => Ok(None),
                }
            }
            fn restore_snapshot(&self, _snapshot: &StateSnapshot) -> Result<String, String> {
                Ok("ok".to_string())
            }
            fn health_probe(&self, _snapshot: &StateSnapshot) -> Result<(), String> {
                self.probes.fetch_add(1, Ordering::SeqCst);
                Ok(())
            }
            fn describe_pid(&self, _pid: u32) -> Option<abi_contract::ProcessSummary> {
                None
            }
        }

        let dir = temp_test_dir("provision");
        let boot_conf = dir.join("boot/ble.conf");
        let data_sha_marker = dir.join("data/var/lib/svc0/ble/boot_conf.sha256");
        let fallback_sha_marker = dir.join("var/lib/svc0/ble/boot_conf.sha256");
        fs::create_dir_all(boot_conf.parent().unwrap()).unwrap();

        let conf_text = "powered = true\nname = \"svc0-edge\"\nbeacon = \"bthome_telemetry\"\n";
        fs::write(&boot_conf, conf_text).unwrap();

        let reflex = EpollReflexController::with_software_watchdog(30)
            .with_settle_delay(Duration::ZERO);
        let provisioner = BleBootProvisioner::with_paths_for_test(
            boot_conf.clone(),
            data_sha_marker.clone(),
            fallback_sha_marker.clone(),
        );
        let exec = RecordingExecutor {
            tools: Mutex::new(Vec::new()),
            snapshots: AtomicUsize::new(0),
            probes: AtomicUsize::new(0),
        };

        // When `/data/var/lib/svc0/ble` does not exist yet, falls back to `/var/lib/svc0/ble/boot_conf.sha256`.
        let first = provisioner
            .apply_now(&exec, &reflex)
            .expect("first boot apply");
        assert_eq!(first, 2);
        assert_eq!(exec.snapshots.load(Ordering::SeqCst), 2);
        assert_eq!(exec.probes.load(Ordering::SeqCst), 2);
        assert_eq!(
            fs::read_to_string(&fallback_sha_marker).unwrap().trim(),
            sha256_hex(conf_text.as_bytes())
        );
        assert!(!data_sha_marker.exists());

        // When `/data/var/lib/svc0/ble` exists, stores `boot_conf.sha256` under `/data/var/lib/svc0/ble/`.
        fs::create_dir_all(data_sha_marker.parent().unwrap()).unwrap();
        let second = provisioner
            .apply_now(&exec, &reflex)
            .expect("reboot re-apply");
        assert_eq!(second, 2);
        assert_eq!(exec.tools.lock().unwrap().len(), 4);
        assert_eq!(exec.snapshots.load(Ordering::SeqCst), 4);
        assert_eq!(exec.probes.load(Ordering::SeqCst), 4);
        assert_eq!(
            fs::read_to_string(&data_sha_marker).unwrap().trim(),
            sha256_hex(conf_text.as_bytes())
        );

        // Oversized `/boot/ble.conf` (> 16 KiB) must be rejected via metadata check before reading.
        fs::write(&boot_conf, vec![b'#'; (16 * 1024) + 1]).unwrap();
        let err = provisioner.apply_now(&exec, &reflex).unwrap_err();
        assert!(err.contains("exceeds 16384 B cap"));

        let _ = fs::remove_dir_all(&dir);
    }

    #[test]
    fn wire_ble_reflex_bridge_forwards_advertisement_into_epoll_reflex() {
        let reflex = Arc::new(EpollReflexController::with_software_watchdog(30));
        let mut rx = reflex.subscribe();
        wire_ble_reflex_bridge(Arc::clone(&reflex));

        let ev = KernelEvent::BleAdvertisement {
            bdaddr: "A4:C1:38:11:22:33".to_string(),
            rssi_dbm: -54,
            name: Some("ATC_112233".to_string()),
            adv_hex: "020106".to_string(),
            sensor: Some(BleSensorTelemetry {
                format: "BTHome v2".to_string(),
                temperature_c: Some(22.5),
                humidity_pct: Some(48.0),
                pressure_hpa: None,
                battery_pct: Some(95),
                voltage_mv: None,
                illuminance_lux: None,
                motion: None,
                contact_open: None,
                button_event: None,
                extra: None,
            }),
        };

        syscall_tools::emit_ble_event(ev.clone());

        assert!(reflex.recent_events(10).contains(&ev));
        let received = rx.try_recv().expect("broadcast channel received BLE event");
        assert_eq!(received, ev);
    }

    #[test]
    fn composite_executor_forwards_all_ble_tools_and_snapshots() {
        struct MockLlm;
        impl LlmConstrainedEngine for MockLlm {
            fn infer_tool(
                &self,
                _user_prompt: &str,
                _recent_events: &[KernelEvent],
            ) -> Result<LlmInferenceOutcome, String> {
                Ok(LlmInferenceOutcome {
                    raw_json: r#"{"tool":"ble_status"}"#.to_string(),
                    tool: SysAdminTool::BleStatus,
                    generated_tokens: 1,
                    elapsed_ms: 0,
                    tokens_per_sec: 0.0,
                })
            }
            fn model_info(&self) -> ModelRuntimeInfo {
                ModelRuntimeInfo {
                    loaded: false,
                    arch: "mock".to_string(),
                    model_path: "mock".to_string(),
                    quantized_format: "none".to_string(),
                    pinned_idle_cpus: vec![],
                    system_kv_tokens: 0,
                }
            }
        }

        let dir = temp_test_dir("composite");
        let pkg = Arc::new(ApkPackageManager::new(ApkConfig {
            root_dir: dir.clone(),
            ..ApkConfig::default()
        }));
        let sup = Arc::new(ServiceSupervisor::new(SupervisorConfig {
            root_dir: dir.clone(),
            services_dir: dir.join("etc/svc0/services"),
            cgroup_root: dir.join("sys/fs/cgroup"),
            command_timeout: Duration::from_secs(1),
            ..SupervisorConfig::default()
        }));
        let wifi = Arc::new(WifiManager::with_paths_for_test(
            dir.join("etc/wpa_supplicant/wpa_supplicant.conf"),
            dir.join("boot/wifi.conf"),
        ));
        let script_engine = Arc::new(ScriptEngine::new(ScriptEngineConfig {
            root_dir: dir.clone(),
            ..ScriptEngineConfig::default()
        }));
        let llm: Arc<dyn LlmConstrainedEngine> = Arc::new(MockLlm);
        let reflex: Arc<dyn ReflexController> =
            Arc::new(EpollReflexController::with_software_watchdog(30));

        let kernel = KernelSyscallExecutor::with_root(dir.clone());
        let composite =
            CompositeSyscallExecutor::new(kernel.clone(), pkg, sup, wifi, script_engine, llm, reflex);

        let ble_tools = [
            SysAdminTool::BleStatus,
            SysAdminTool::BleConfigureAdapter {
                powered: Some(true),
                name: Some("svc0".to_string()),
                connectable: None,
                bondable: None,
                sc_mode: None,
                io_cap: None,
                privacy: None,
                passkey: None,
            },
            SysAdminTool::BleScan {
                duration_ms: Some(500),
                filter: None,
                decode_iot: Some(true),
            },
            SysAdminTool::BleConfigureAdvertising {
                enabled: true,
                instance: Some(1),
                preset: Some(BleAdvPreset::BthomeTelemetry),
                raw_adv_hex: None,
                raw_scan_rsp_hex: None,
                beacon_target: None,
                interval_ms: None,
                tx_power_dbm: None,
                connectable: None,
                raw_unchecked: None,
            },
            SysAdminTool::BlePairDevice {
                bdaddr: "AA:BB:CC:DD:EE:FF".to_string(),
                addr_type: None,
                security: None,
                passkey: None,
            },
            SysAdminTool::BleUnpairDevice {
                bdaddr: "AA:BB:CC:DD:EE:FF".to_string(),
            },
            SysAdminTool::BleGattInspect {
                bdaddr: "AA:BB:CC:DD:EE:FF".to_string(),
                addr_type: None,
                security: None,
            },
            SysAdminTool::BleGattRead {
                bdaddr: "AA:BB:CC:DD:EE:FF".to_string(),
                target: "180f".to_string(),
                addr_type: None,
                security: None,
            },
            SysAdminTool::BleGattWrite {
                bdaddr: "AA:BB:CC:DD:EE:FF".to_string(),
                target: "2a19".to_string(),
                value_hex: "64".to_string(),
                with_response: None,
                addr_type: None,
                security: None,
            },
            SysAdminTool::BleConfigureGattServer {
                enabled: true,
                profile: Some("env_telemetry".to_string()),
                service_uuid: None,
                char_uuid: None,
                value_hex: None,
                permissions: None,
                security: None,
            },
        ];

        // CompositeSyscallExecutor must route every BLE variant cleanly to self.kernel
        // (matching KernelSyscallExecutor's exact behavior, never swallowed by v0.2 routing).
        for tool in &ble_tools {
            let k_res = kernel.execute(tool);
            let c_res = composite.execute(tool);
            assert_eq!(c_res.tool_name, tool.name());
            assert_eq!(c_res.ok, k_res.ok);
            assert_eq!(c_res.error, k_res.error);
            assert_eq!(
                composite.snapshot_before(tool),
                kernel.snapshot_before(tool)
            );
        }

        // Validation errors are still enforced at the CompositeSyscallExecutor gate.
        let invalid = composite.execute(&SysAdminTool::BlePairDevice {
            bdaddr: "not-a-mac".to_string(),
            addr_type: None,
            security: None,
            passkey: None,
        });
        assert!(!invalid.ok);

        // All 5 StateSnapshot::Ble* variants delegate identically through CompositeSyscallExecutor.
        let ble_snapshots = [
            StateSnapshot::BleAdapterConfig {
                previous_json: "{}".to_string(),
            },
            StateSnapshot::BleAdvertising {
                instance: 1,
                previous_json: None,
            },
            StateSnapshot::BleBond {
                bdaddr: "AA:BB:CC:DD:EE:FF".to_string(),
                previous_bonds_json: None,
                had_bond: false,
            },
            StateSnapshot::BleGattCharacteristic {
                bdaddr: "AA:BB:CC:DD:EE:FF".to_string(),
                addr_type: BleAddrType::Public,
                security: BleSecurityLevel::Medium,
                target: "2a19".to_string(),
                previous_value_hex: None,
            },
            StateSnapshot::BleLocalGattTable {
                previous_json: "{}".to_string(),
            },
        ];

        for snap in &ble_snapshots {
            assert_eq!(
                composite.restore_snapshot(snap),
                kernel.restore_snapshot(snap)
            );
            assert_eq!(composite.health_probe(snap), kernel.health_probe(snap));
        }

        let _ = fs::remove_dir_all(&dir);
    }
}

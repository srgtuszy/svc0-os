//! Stateless Tier-0 `!` command parser shared across `.svc0` script steps.

use std::collections::BTreeMap;

use abi_contract::{
    builtin_core_bind_safety, decode_valid_hex, is_valid_ble_uuid, BenchOptions, BenchScope,
    BleAddrType, BleAdvPreset, BleGattPermission, BleIoCapability, BleScMode, BleSecurityLevel,
    ChaosKind, CpuGovernor, FilterOp, ForEachAction, ForEachSpec, PluginCall, PluginSpec,
    PluginValue, RebootMode, ServiceAction, SignalKind, SysAdminTool, ToolSafetyClass,
    MAX_BINARY_ARGS, MAX_BLE_GATT_HEX_CHARS, MAX_PROCESS_ROWS,
};

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum ScriptModelAction {
    Status,
    Unload,
    Load,
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub enum ScriptTier0Action {
    Ping,
    ProveNoShell,
    Chaos(ChaosKind),
    Auto(Option<bool>),
    Events { limit: usize },
    Model(ScriptModelAction),
    Bench { opts: BenchOptions, json: bool },
    Shutdown(RebootMode),
    Tool(SysAdminTool),
    PluginCall(PluginCall),
}

pub fn parse_u8_dec_or_hex(raw: &str, label: &str) -> Result<u8, String> {
    let t = raw.trim();
    if let Some(hex) = t.strip_prefix("0x").or_else(|| t.strip_prefix("0X")) {
        u8::from_str_radix(hex, 16).map_err(|_| format!("invalid hex {label} '{raw}'"))
    } else {
        t.parse::<u8>().map_err(|_| format!("invalid {label} '{raw}'"))
    }
}

pub fn parse_gpio_cli(rest: &str) -> Result<SysAdminTool, String> {
    let trimmed = rest.trim();
    if trimmed.is_empty() || trimmed.eq_ignore_ascii_case("info") || trimmed.eq_ignore_ascii_case("list") {
        return Ok(SysAdminTool::GpioInfo);
    }
    let parts: Vec<&str> = trimmed.split_whitespace().collect();
    match parts[0].to_ascii_lowercase().as_str() {
        "read" | "get" => {
            if parts.len() != 2 {
                return Err("usage: !gpio read [<chip>:]<pin>".to_string());
            }
            let (chip, pin) = parse_chip_pin(parts[1])?;
            Ok(SysAdminTool::GpioRead { chip, pin })
        }
        "write" | "set" => {
            if parts.len() != 3 {
                return Err("usage: !gpio set [<chip>:]<pin> <high|low|1|0>".to_string());
            }
            let (chip, pin) = parse_chip_pin(parts[1])?;
            let high = match parts[2].to_ascii_lowercase().as_str() {
                "1" | "high" | "on" | "true" => true,
                "0" | "low" | "off" | "false" => false,
                other => {
                    return Err(format!(
                        "invalid GPIO level '{other}' (expected high/1 or low/0)"
                    ));
                }
            };
            Ok(SysAdminTool::GpioWrite { chip, pin, high })
        }
        other => Err(format!(
            "unknown !gpio subcommand '{other}' (expected info, read, or set)"
        )),
    }
}

fn parse_chip_pin(spec: &str) -> Result<(Option<u8>, u8), String> {
    if let Some((c_str, p_str)) = spec.split_once(':') {
        let chip = c_str
            .parse::<u8>()
            .map_err(|_| format!("invalid GPIO chip '{c_str}'"))?;
        let pin = p_str
            .parse::<u8>()
            .map_err(|_| format!("invalid GPIO pin '{p_str}'"))?;
        Ok((Some(chip), pin))
    } else {
        let pin = spec
            .parse::<u8>()
            .map_err(|_| format!("invalid GPIO pin '{spec}'"))?;
        Ok((None, pin))
    }
}

pub fn parse_i2c_cli(rest: &str) -> Result<SysAdminTool, String> {
    let parts: Vec<&str> = rest.split_whitespace().collect();
    let Some(&sub) = parts.first() else {
        return Err(
            "usage: !i2c <scan <bus> | read <bus> <addr> <reg> [len] | write <bus> <addr> <reg> <val>>"
                .to_string(),
        );
    };
    match sub.to_ascii_lowercase().as_str() {
        "scan" => {
            if parts.len() != 2 {
                return Err("usage: !i2c scan <bus>".to_string());
            }
            let bus = parse_u8_dec_or_hex(parts[1], "I2C bus")?;
            Ok(SysAdminTool::I2cScan { bus })
        }
        "read" | "get" => {
            if parts.len() < 4 || parts.len() > 5 {
                return Err("usage: !i2c read <bus> <addr> <reg> [len]".to_string());
            }
            let bus = parse_u8_dec_or_hex(parts[1], "I2C bus")?;
            let addr = parse_u8_dec_or_hex(parts[2], "I2C address")?;
            let reg = parse_u8_dec_or_hex(parts[3], "I2C register")?;
            let len = if let Some(l_str) = parts.get(4) {
                Some(parse_u8_dec_or_hex(l_str, "read length")?)
            } else {
                None
            };
            Ok(SysAdminTool::I2cReadReg {
                bus,
                addr,
                reg,
                len,
            })
        }
        "write" | "set" => {
            if parts.len() != 5 {
                return Err("usage: !i2c write <bus> <addr> <reg> <val>".to_string());
            }
            let bus = parse_u8_dec_or_hex(parts[1], "I2C bus")?;
            let addr = parse_u8_dec_or_hex(parts[2], "I2C address")?;
            let reg = parse_u8_dec_or_hex(parts[3], "I2C register")?;
            let value = parse_u8_dec_or_hex(parts[4], "I2C value")?;
            Ok(SysAdminTool::I2cWriteReg {
                bus,
                addr,
                reg,
                value,
            })
        }
        other => Err(format!(
            "unknown !i2c subcommand '{other}' (expected scan, read, or write)"
        )),
    }
}

fn split_ble_args(rest: &str) -> Result<Vec<String>, String> {
    let mut tokens = Vec::new();
    let mut cur = String::new();
    let mut in_token = false;
    let mut quote: Option<char> = None;

    for ch in rest.chars() {
        match quote {
            Some(q) => {
                if ch == q {
                    quote = None;
                } else {
                    cur.push(ch);
                }
            }
            None => {
                if ch.is_whitespace() {
                    if in_token {
                        tokens.push(std::mem::take(&mut cur));
                        in_token = false;
                    }
                } else if ch == '"' || ch == '\'' {
                    quote = Some(ch);
                    in_token = true;
                } else {
                    cur.push(ch);
                    in_token = true;
                }
            }
        }
    }
    if quote.is_some() {
        return Err("unclosed quote in !ble command".to_string());
    }
    if in_token {
        tokens.push(cur);
    }
    Ok(tokens)
}

fn next_flag_val<'a>(
    tok: &'a str,
    args: &'a [String],
    idx: &mut usize,
    flag_name: &str,
) -> Result<&'a str, String> {
    if let Some((_k, v)) = tok.split_once('=') {
        if v.is_empty() {
            return Err(format!("missing value for {flag_name}="));
        }
        *idx += 1;
        Ok(v)
    } else {
        let Some(v) = args.get(*idx + 1) else {
            return Err(format!("missing value after {flag_name}"));
        };
        *idx += 2;
        Ok(v.as_str())
    }
}

fn flag_key(tok: &str) -> &str {
    tok.split_once('=').map(|(k, _)| k).unwrap_or(tok)
}

fn parse_on_off(raw: &str, flag: &str) -> Result<bool, String> {
    match raw.to_ascii_lowercase().as_str() {
        "on" | "true" | "1" => Ok(true),
        "off" | "false" | "0" => Ok(false),
        other => Err(format!("invalid {flag} value '{other}' (expected on or off)")),
    }
}

fn parse_sc_mode(raw: &str) -> Result<BleScMode, String> {
    match raw.to_ascii_lowercase().as_str() {
        "off" => Ok(BleScMode::Off),
        "on" => Ok(BleScMode::On),
        "only" => Ok(BleScMode::Only),
        other => Err(format!("invalid --sc value '{other}' (expected off, on, or only)")),
    }
}

fn parse_io_cap(raw: &str) -> Result<BleIoCapability, String> {
    match raw.to_ascii_lowercase().as_str() {
        "no-io" | "no_io" | "noio" | "no_input_no_output" => Ok(BleIoCapability::NoInputNoOutput),
        "display" | "display-only" | "display_only" => Ok(BleIoCapability::DisplayOnly),
        "yesno" | "yes-no" | "display-yes-no" | "display_yes_no" => Ok(BleIoCapability::DisplayYesNo),
        "keyboard" | "keyboard-only" | "keyboard_only" => Ok(BleIoCapability::KeyboardOnly),
        "kb-display" | "kb_display" | "keyboard-display" | "keyboard_display" => {
            Ok(BleIoCapability::KeyboardDisplay)
        }
        other => Err(format!(
            "invalid --io capability '{other}' (expected no-io, display, yesno, keyboard, or kb-display)"
        )),
    }
}

fn parse_sec_level(raw: &str) -> Result<BleSecurityLevel, String> {
    match raw.to_ascii_lowercase().as_str() {
        "low" => Ok(BleSecurityLevel::Low),
        "medium" | "med" => Ok(BleSecurityLevel::Medium),
        "high" => Ok(BleSecurityLevel::High),
        "fips" => Ok(BleSecurityLevel::Fips),
        other => Err(format!(
            "invalid --sec level '{other}' (expected low, medium, high, or fips)"
        )),
    }
}

fn parse_addr_type(raw: &str) -> Option<BleAddrType> {
    match raw.to_ascii_lowercase().as_str() {
        "public" => Some(BleAddrType::Public),
        "random" => Some(BleAddrType::Random),
        _ => None,
    }
}

fn parse_gatt_perm(raw: &str) -> Result<BleGattPermission, String> {
    match raw.to_ascii_lowercase().as_str() {
        "r" | "read" => Ok(BleGattPermission::Read),
        "rw" | "read_write" | "read-write" => Ok(BleGattPermission::ReadWrite),
        "rn" | "read_notify" | "read-notify" => Ok(BleGattPermission::ReadNotify),
        "rwn" | "read_write_notify" | "read-write-notify" => Ok(BleGattPermission::ReadWriteNotify),
        other => Err(format!(
            "invalid --perm '{other}' (expected r, rw, rn, rwn, read, read_write, read_notify, or read_write_notify)"
        )),
    }
}

fn bytes_to_hex(bytes: &[u8]) -> String {
    let mut out = String::with_capacity(bytes.len() * 2);
    for &b in bytes {
        use std::fmt::Write as _;
        let _ = write!(out, "{b:02x}");
    }
    out
}

fn encode_ble_payload(raw: &str) -> Result<String, String> {
    if let Some(txt) = raw.strip_prefix("utf8:") {
        return Ok(bytes_to_hex(txt.as_bytes()));
    }
    if let Some(num) = raw.strip_prefix("u8:") {
        let v = num
            .trim()
            .parse::<u8>()
            .map_err(|_| format!("invalid u8 payload '{raw}' (expected u8:<0..255>)"))?;
        return Ok(format!("{v:02x}"));
    }
    if let Some(num) = raw.strip_prefix("u16le:") {
        let v = num
            .trim()
            .parse::<u16>()
            .map_err(|_| format!("invalid u16le payload '{raw}' (expected u16le:<0..65535>)"))?;
        return Ok(bytes_to_hex(&v.to_le_bytes()));
    }
    if let Some(num) = raw.strip_prefix("i16le:") {
        let v = num
            .trim()
            .parse::<i16>()
            .map_err(|_| format!("invalid i16le payload '{raw}' (expected i16le:<-32768..32767>)"))?;
        return Ok(bytes_to_hex(&v.to_le_bytes()));
    }
    let bytes = decode_valid_hex(raw, MAX_BLE_GATT_HEX_CHARS)?;
    Ok(bytes_to_hex(&bytes))
}

pub fn parse_ble_cli(rest: &str) -> Result<SysAdminTool, String> {
    let args = split_ble_args(rest)?;
    let tool = if args.is_empty() {
        SysAdminTool::BleStatus
    } else {
        let sub = args[0].to_ascii_lowercase();
        let tail = &args[1..];
        match sub.as_str() {
            "status" | "bonds" => {
                if !tail.is_empty() {
                    return Err(format!("usage: !ble {sub} takes no arguments"));
                }
                SysAdminTool::BleStatus
            }
            "config" | "auth" => parse_ble_config_args(&sub, tail)?,
            "scan" => parse_ble_scan_args(tail)?,
            "adv" => parse_ble_adv_args(tail)?,
            "pair" => parse_ble_pair_args(tail)?,
            "unpair" => {
                if tail.len() != 1 {
                    return Err("usage: !ble unpair <mac>".to_string());
                }
                SysAdminTool::BleUnpairDevice {
                    bdaddr: tail[0].clone(),
                }
            }
            "gatt" => parse_ble_gatt_args(tail)?,
            "read" => parse_ble_read_args(tail)?,
            "write" => parse_ble_write_args(tail)?,
            "serve" => parse_ble_serve_args(tail)?,
            other => {
                return Err(format!(
                    "unknown !ble subcommand '{other}' (expected status, bonds, config, auth, scan, adv, pair, unpair, gatt, read, write, or serve)"
                ));
            }
        }
    };

    tool.validate().map_err(|e| e.to_string())?;
    Ok(tool)
}

fn parse_ble_config_args(sub: &str, args: &[String]) -> Result<SysAdminTool, String> {
    let mut powered = None;
    let mut name = None;
    let mut connectable = None;
    let mut bondable = None;
    let mut sc_mode = None;
    let mut io_cap = None;
    let mut privacy = None;
    let mut passkey = None;

    let mut i = 0;
    while i < args.len() {
        let tok = args[i].as_str();
        if sub == "auth" && tok.eq_ignore_ascii_case("sc-only") {
            sc_mode = Some(BleScMode::Only);
            i += 1;
            continue;
        }
        match flag_key(tok) {
            "--power" => {
                let v = next_flag_val(tok, args, &mut i, "--power")?;
                powered = Some(parse_on_off(v, "--power")?);
            }
            "--name" => {
                let v = next_flag_val(tok, args, &mut i, "--name")?;
                name = Some(v.to_string());
            }
            "--connectable" => {
                let v = next_flag_val(tok, args, &mut i, "--connectable")?;
                connectable = Some(parse_on_off(v, "--connectable")?);
            }
            "--bondable" => {
                let v = next_flag_val(tok, args, &mut i, "--bondable")?;
                bondable = Some(parse_on_off(v, "--bondable")?);
            }
            "--sc" => {
                let v = next_flag_val(tok, args, &mut i, "--sc")?;
                sc_mode = Some(parse_sc_mode(v)?);
            }
            "--io" => {
                let v = next_flag_val(tok, args, &mut i, "--io")?;
                io_cap = Some(parse_io_cap(v)?);
            }
            "--privacy" => {
                let v = next_flag_val(tok, args, &mut i, "--privacy")?;
                privacy = Some(parse_on_off(v, "--privacy")?);
            }
            "--passkey" => {
                let v = next_flag_val(tok, args, &mut i, "--passkey")?;
                let pk = v
                    .parse::<u32>()
                    .map_err(|_| format!("invalid --passkey '{v}' (expected 0..=999999)"))?;
                passkey = Some(pk);
            }
            other => {
                return Err(format!("unknown !ble {sub} flag '{other}'"));
            }
        }
    }

    Ok(SysAdminTool::BleConfigureAdapter {
        powered,
        name,
        connectable,
        bondable,
        sc_mode,
        io_cap,
        privacy,
        passkey,
    })
}

fn parse_ble_scan_args(args: &[String]) -> Result<SysAdminTool, String> {
    let mut duration_ms = None;
    let mut filter = None;
    let mut decode_iot = None;

    let mut i = 0;
    while i < args.len() {
        let tok = args[i].as_str();
        match flag_key(tok) {
            "--iot" => {
                if tok.contains('=') {
                    return Err("--iot takes no value".to_string());
                }
                decode_iot = Some(true);
                i += 1;
            }
            "--filter" => {
                let v = next_flag_val(tok, args, &mut i, "--filter")?;
                filter = Some(v.to_string());
            }
            other if other.starts_with('-') => {
                return Err(format!("unknown !ble scan flag '{other}'"));
            }
            pos => {
                if duration_ms.is_some() {
                    return Err(format!("unexpected extra !ble scan argument '{pos}'"));
                }
                let ms = pos
                    .parse::<u32>()
                    .map_err(|_| format!("invalid scan duration_ms '{pos}'"))?;
                duration_ms = Some(ms);
                i += 1;
            }
        }
    }

    Ok(SysAdminTool::BleScan {
        duration_ms,
        filter,
        decode_iot,
    })
}

fn parse_ble_adv_args(args: &[String]) -> Result<SysAdminTool, String> {
    let Some(mode_raw) = args.first() else {
        return Err(
            "usage: !ble adv <off|raw <hex>|bthome|ibeacon [uuid:maj:min]|eddystone <url>|peripheral> [flags...]"
                .to_string(),
        );
    };
    let mode = mode_raw.to_ascii_lowercase();
    let tail = &args[1..];

    let mut instance = None;
    let mut interval_ms = None;
    let mut tx_power_dbm = None;
    let mut connectable = None;
    let mut raw_scan_rsp_hex = None;
    let mut raw_unchecked = None;
    let mut positionals: Vec<String> = Vec::new();

    let mut i = 0;
    while i < tail.len() {
        let tok = tail[i].as_str();
        match flag_key(tok) {
            "--instance" => {
                let v = next_flag_val(tok, tail, &mut i, "--instance")?;
                let inst = v
                    .parse::<u8>()
                    .map_err(|_| format!("invalid --instance '{v}' (expected 1..=5)"))?;
                instance = Some(inst);
            }
            "--interval-ms" => {
                let v = next_flag_val(tok, tail, &mut i, "--interval-ms")?;
                let ms = v
                    .parse::<u32>()
                    .map_err(|_| format!("invalid --interval-ms '{v}'"))?;
                interval_ms = Some(ms);
            }
            "--tx-power" => {
                let v = next_flag_val(tok, tail, &mut i, "--tx-power")?;
                let dbm = v
                    .parse::<i32>()
                    .map_err(|_| format!("invalid --tx-power '{v}'"))?;
                tx_power_dbm = Some(dbm);
            }
            "--connectable" => {
                let v = next_flag_val(tok, tail, &mut i, "--connectable")?;
                connectable = Some(parse_on_off(v, "--connectable")?);
            }
            "--scan-rsp" => {
                let v = next_flag_val(tok, tail, &mut i, "--scan-rsp")?;
                let stripped = v.strip_prefix("0x").or_else(|| v.strip_prefix("0X")).unwrap_or(v);
                raw_scan_rsp_hex = Some(stripped.to_string());
            }
            "--raw-unchecked" => {
                if tok.contains('=') {
                    return Err("--raw-unchecked takes no value".to_string());
                }
                raw_unchecked = Some(true);
                i += 1;
            }
            other if other.starts_with("--") => {
                return Err(format!("unknown !ble adv flag '{other}'"));
            }
            _ => {
                positionals.push(tok.to_string());
                i += 1;
            }
        }
    }

    match mode.as_str() {
        "off" => {
            if !positionals.is_empty()
                || interval_ms.is_some()
                || tx_power_dbm.is_some()
                || connectable.is_some()
                || raw_scan_rsp_hex.is_some()
                || raw_unchecked.is_some()
            {
                return Err("usage: !ble adv off [--instance <1..5>]".to_string());
            }
            Ok(SysAdminTool::BleConfigureAdvertising {
                enabled: false,
                instance,
                preset: None,
                raw_adv_hex: None,
                raw_scan_rsp_hex: None,
                beacon_target: None,
                interval_ms: None,
                tx_power_dbm: None,
                connectable: None,
                raw_unchecked: None,
            })
        }
        "raw" => {
            if positionals.len() != 1 {
                return Err(
                    "usage: !ble adv raw <adv_hex> [--scan-rsp <rsp_hex>] [--interval-ms <ms>] [--tx-power <dbm>] [--connectable <on|off>] [--instance <1..5>] [--raw-unchecked]"
                        .to_string(),
                );
            }
            let adv = positionals[0]
                .strip_prefix("0x")
                .or_else(|| positionals[0].strip_prefix("0X"))
                .unwrap_or(&positionals[0])
                .to_string();
            Ok(SysAdminTool::BleConfigureAdvertising {
                enabled: true,
                instance,
                preset: Some(BleAdvPreset::Custom),
                raw_adv_hex: Some(adv),
                raw_scan_rsp_hex,
                beacon_target: None,
                interval_ms,
                tx_power_dbm,
                connectable,
                raw_unchecked,
            })
        }
        "bthome" => {
            if !positionals.is_empty() {
                return Err(
                    "usage: !ble adv bthome [--interval-ms <ms>] [--tx-power <dbm>] [--instance <1..5>]"
                        .to_string(),
                );
            }
            Ok(SysAdminTool::BleConfigureAdvertising {
                enabled: true,
                instance,
                preset: Some(BleAdvPreset::BthomeTelemetry),
                raw_adv_hex: None,
                raw_scan_rsp_hex,
                beacon_target: None,
                interval_ms,
                tx_power_dbm,
                connectable,
                raw_unchecked,
            })
        }
        "ibeacon" => {
            let beacon_target = match positionals.len() {
                0 => None,
                1 => {
                    let segs: Vec<&str> = positionals[0].split(':').collect();
                    if segs.len() != 3
                        || !is_valid_ble_uuid(segs[0])
                        || segs[1].parse::<u16>().is_err()
                        || segs[2].parse::<u16>().is_err()
                    {
                        return Err(
                            "invalid iBeacon target (expected <uuid:major:minor> with 16-bit/128-bit UUID and u16 major/minor)"
                                .to_string(),
                        );
                    }
                    Some(positionals[0].clone())
                }
                3 => {
                    if !is_valid_ble_uuid(&positionals[0])
                        || positionals[1].parse::<u16>().is_err()
                        || positionals[2].parse::<u16>().is_err()
                    {
                        return Err(
                            "invalid iBeacon arguments (expected <uuid> <major:u16> <minor:u16>)"
                                .to_string(),
                        );
                    }
                    Some(format!(
                        "{}:{}:{}",
                        positionals[0], positionals[1], positionals[2]
                    ))
                }
                _ => {
                    return Err(
                        "usage: !ble adv ibeacon [<uuid:major:minor> | <uuid> <major> <minor>] [--tx-power <dbm>] [--interval-ms <ms>] [--instance <1..5>]"
                            .to_string(),
                    );
                }
            };
            Ok(SysAdminTool::BleConfigureAdvertising {
                enabled: true,
                instance,
                preset: Some(BleAdvPreset::Ibeacon),
                raw_adv_hex: None,
                raw_scan_rsp_hex,
                beacon_target,
                interval_ms,
                tx_power_dbm,
                connectable,
                raw_unchecked,
            })
        }
        "eddystone" => {
            if positionals.len() != 1 {
                return Err(
                    "usage: !ble adv eddystone <url> [--interval-ms <ms>] [--tx-power <dbm>] [--instance <1..5>]"
                        .to_string(),
                );
            }
            Ok(SysAdminTool::BleConfigureAdvertising {
                enabled: true,
                instance,
                preset: Some(BleAdvPreset::EddystoneUrl),
                raw_adv_hex: None,
                raw_scan_rsp_hex,
                beacon_target: Some(positionals.remove(0)),
                interval_ms,
                tx_power_dbm,
                connectable,
                raw_unchecked,
            })
        }
        "peripheral" => {
            if !positionals.is_empty() {
                return Err(
                    "usage: !ble adv peripheral [--interval-ms <ms>] [--tx-power <dbm>] [--instance <1..5>]"
                        .to_string(),
                );
            }
            Ok(SysAdminTool::BleConfigureAdvertising {
                enabled: true,
                instance,
                preset: Some(BleAdvPreset::GattPeripheral),
                raw_adv_hex: None,
                raw_scan_rsp_hex,
                beacon_target: None,
                interval_ms,
                tx_power_dbm,
                connectable: Some(connectable.unwrap_or(true)),
                raw_unchecked,
            })
        }
        other => Err(format!(
            "unknown !ble adv mode '{other}' (expected off, raw, bthome, ibeacon, eddystone, or peripheral)"
        )),
    }
}

fn parse_ble_pair_args(args: &[String]) -> Result<SysAdminTool, String> {
    let mut bdaddr: Option<String> = None;
    let mut addr_type = None;
    let mut security = None;
    let mut passkey = None;

    let mut i = 0;
    while i < args.len() {
        let tok = args[i].as_str();
        match flag_key(tok) {
            "--sec" => {
                let v = next_flag_val(tok, args, &mut i, "--sec")?;
                security = Some(parse_sec_level(v)?);
            }
            "--passkey" => {
                let v = next_flag_val(tok, args, &mut i, "--passkey")?;
                let pk = v
                    .parse::<u32>()
                    .map_err(|_| format!("invalid --passkey '{v}'"))?;
                passkey = Some(pk);
            }
            other if other.starts_with("--") => {
                return Err(format!("unknown !ble pair flag '{other}'"));
            }
            pos => {
                if bdaddr.is_none() {
                    bdaddr = Some(pos.to_string());
                } else if addr_type.is_none() {
                    addr_type = Some(parse_addr_type(pos).ok_or_else(|| {
                        format!("invalid BLE address type '{pos}' (expected public or random)")
                    })?);
                } else {
                    return Err(format!("unexpected extra !ble pair argument '{pos}'"));
                }
                i += 1;
            }
        }
    }

    let Some(mac) = bdaddr else {
        return Err(
            "usage: !ble pair <mac> [public|random] [--sec <low|medium|high|fips>] [--passkey <pin>]"
                .to_string(),
        );
    };

    Ok(SysAdminTool::BlePairDevice {
        bdaddr: mac,
        addr_type,
        security,
        passkey,
    })
}

fn parse_ble_gatt_args(args: &[String]) -> Result<SysAdminTool, String> {
    let mut bdaddr: Option<String> = None;
    let mut addr_type = None;
    let mut security = None;

    let mut i = 0;
    while i < args.len() {
        let tok = args[i].as_str();
        match flag_key(tok) {
            "--sec" => {
                let v = next_flag_val(tok, args, &mut i, "--sec")?;
                security = Some(parse_sec_level(v)?);
            }
            other if other.starts_with("--") => {
                return Err(format!("unknown !ble gatt flag '{other}'"));
            }
            pos => {
                if bdaddr.is_none() {
                    bdaddr = Some(pos.to_string());
                } else if addr_type.is_none() {
                    addr_type = Some(parse_addr_type(pos).ok_or_else(|| {
                        format!("invalid BLE address type '{pos}' (expected public or random)")
                    })?);
                } else {
                    return Err(format!("unexpected extra !ble gatt argument '{pos}'"));
                }
                i += 1;
            }
        }
    }

    let Some(mac) = bdaddr else {
        return Err(
            "usage: !ble gatt <mac> [public|random] [--sec <low|medium|high|fips>]".to_string(),
        );
    };

    Ok(SysAdminTool::BleGattInspect {
        bdaddr: mac,
        addr_type,
        security,
    })
}

fn parse_ble_read_args(args: &[String]) -> Result<SysAdminTool, String> {
    let mut positionals: Vec<String> = Vec::new();
    let mut security = None;

    let mut i = 0;
    while i < args.len() {
        let tok = args[i].as_str();
        match flag_key(tok) {
            "--sec" => {
                let v = next_flag_val(tok, args, &mut i, "--sec")?;
                security = Some(parse_sec_level(v)?);
            }
            other if other.starts_with("--") => {
                return Err(format!("unknown !ble read flag '{other}'"));
            }
            _ => {
                positionals.push(tok.to_string());
                i += 1;
            }
        }
    }

    if positionals.len() < 2 || positionals.len() > 3 {
        return Err(
            "usage: !ble read <mac> <target> [public|random] [--sec <low|medium|high|fips>]"
                .to_string(),
        );
    }

    let addr_type = if let Some(raw_at) = positionals.get(2) {
        Some(parse_addr_type(raw_at).ok_or_else(|| {
            format!("invalid BLE address type '{raw_at}' (expected public or random)")
        })?)
    } else {
        None
    };

    Ok(SysAdminTool::BleGattRead {
        bdaddr: positionals[0].clone(),
        target: positionals[1].clone(),
        addr_type,
        security,
    })
}

fn parse_ble_write_args(args: &[String]) -> Result<SysAdminTool, String> {
    let mut positionals: Vec<String> = Vec::new();
    let mut with_response = None;
    let mut security = None;

    let mut i = 0;
    while i < args.len() {
        let tok = args[i].as_str();
        match flag_key(tok) {
            "--no-rsp" => {
                if tok.contains('=') {
                    return Err("--no-rsp takes no value".to_string());
                }
                with_response = Some(false);
                i += 1;
            }
            "--sec" => {
                let v = next_flag_val(tok, args, &mut i, "--sec")?;
                security = Some(parse_sec_level(v)?);
            }
            other if other.starts_with("--") => {
                return Err(format!("unknown !ble write flag '{other}'"));
            }
            _ => {
                positionals.push(tok.to_string());
                i += 1;
            }
        }
    }

    if positionals.len() < 3 || positionals.len() > 4 {
        return Err(
            "usage: !ble write <mac> <target> <payload> [--no-rsp] [public|random] [--sec <low|medium|high|fips>]"
                .to_string(),
        );
    }

    let value_hex = encode_ble_payload(&positionals[2])?;
    let addr_type = if let Some(raw_at) = positionals.get(3) {
        Some(parse_addr_type(raw_at).ok_or_else(|| {
            format!("invalid BLE address type '{raw_at}' (expected public or random)")
        })?)
    } else {
        None
    };

    Ok(SysAdminTool::BleGattWrite {
        bdaddr: positionals[0].clone(),
        target: positionals[1].clone(),
        value_hex,
        with_response,
        addr_type,
        security,
    })
}

fn parse_ble_serve_args(args: &[String]) -> Result<SysAdminTool, String> {
    let Some(mode_raw) = args.first() else {
        return Err(
            "usage: !ble serve <off | env-telemetry | nordic-uart | custom <svc_uuid> <char_uuid> <payload>> [flags...]"
                .to_string(),
        );
    };
    let mode = mode_raw.to_ascii_lowercase();
    let tail = &args[1..];

    let mut permissions = None;
    let mut security = None;
    let mut positionals: Vec<String> = Vec::new();

    let mut i = 0;
    while i < tail.len() {
        let tok = tail[i].as_str();
        match flag_key(tok) {
            "--perm" => {
                let v = next_flag_val(tok, tail, &mut i, "--perm")?;
                permissions = Some(parse_gatt_perm(v)?);
            }
            "--sec" => {
                let v = next_flag_val(tok, tail, &mut i, "--sec")?;
                security = Some(parse_sec_level(v)?);
            }
            other if other.starts_with("--") => {
                return Err(format!("unknown !ble serve flag '{other}'"));
            }
            _ => {
                positionals.push(tok.to_string());
                i += 1;
            }
        }
    }

    match mode.as_str() {
        "off" => {
            if !positionals.is_empty() || permissions.is_some() || security.is_some() {
                return Err("usage: !ble serve off".to_string());
            }
            Ok(SysAdminTool::BleConfigureGattServer {
                enabled: false,
                profile: None,
                service_uuid: None,
                char_uuid: None,
                value_hex: None,
                permissions: None,
                security: None,
            })
        }
        "env-telemetry" | "env_telemetry" | "nordic-uart" | "nordic_uart" => {
            if !positionals.is_empty() || permissions.is_some() {
                return Err(format!(
                    "usage: !ble serve {mode_raw} [--sec <low|medium|high|fips>]"
                ));
            }
            let norm = if mode.starts_with("env") {
                "env_telemetry"
            } else {
                "nordic_uart"
            };
            Ok(SysAdminTool::BleConfigureGattServer {
                enabled: true,
                profile: Some(norm.to_string()),
                service_uuid: None,
                char_uuid: None,
                value_hex: None,
                permissions: None,
                security,
            })
        }
        "custom" => {
            if positionals.len() != 3 {
                return Err(
                    "usage: !ble serve custom <svc_uuid> <char_uuid> <payload> [--perm <r|rw|rn|rwn>] [--sec <low|medium|high|fips>]"
                        .to_string(),
                );
            }
            let value_hex = encode_ble_payload(&positionals[2])?;
            Ok(SysAdminTool::BleConfigureGattServer {
                enabled: true,
                profile: Some("custom".to_string()),
                service_uuid: Some(positionals[0].clone()),
                char_uuid: Some(positionals[1].clone()),
                value_hex: Some(value_hex),
                permissions,
                security,
            })
        }
        other => Err(format!(
            "unknown !ble serve profile '{other}' (expected off, env-telemetry, nordic-uart, or custom)"
        )),
    }
}

pub fn parse_script_tier0_line(line: &str) -> Result<ScriptTier0Action, String> {
    let trimmed = line.trim_start();
    if !trimmed.starts_with('!') {
        return Err("Tier-0 line must start with '!'".to_string());
    }
    let (cmd, rest_raw) = match trimmed.split_once(char::is_whitespace) {
        Some((c, r)) => (c, r),
        None => (trimmed, ""),
    };
    let rest = rest_raw.trim();

    match cmd {
        "!ping" => {
            if !rest.is_empty() {
                return Err("usage: !ping takes no arguments".to_string());
            }
            Ok(ScriptTier0Action::Ping)
        }
        "!ps" => {
            let limit = if rest.is_empty() {
                MAX_PROCESS_ROWS
            } else {
                rest.parse::<usize>()
                    .map_err(|_| format!("invalid count '{rest}' for !ps"))?
            };
            Ok(ScriptTier0Action::Tool(SysAdminTool::ListProcesses {
                limit: Some(limit),
            }))
        }
        "!mem" => Ok(ScriptTier0Action::Tool(SysAdminTool::GetMemoryStats)),
        "!df" => Ok(ScriptTier0Action::Tool(SysAdminTool::GetDiskUsage {
            path: (!rest.is_empty()).then(|| rest.to_string()),
        })),
        "!net" => Ok(ScriptTier0Action::Tool(SysAdminTool::ListNetInterfaces)),
        "!psi" => Ok(ScriptTier0Action::Tool(SysAdminTool::GetPsiPressure)),
        "!kmsg" => {
            let lines = if rest.is_empty() {
                None
            } else {
                Some(
                    rest.parse::<usize>()
                        .map_err(|_| format!("invalid count '{rest}' for !kmsg"))?,
                )
            };
            Ok(ScriptTier0Action::Tool(SysAdminTool::ReadKernelLogs {
                lines,
                since_sec: None,
            }))
        }
        "!hw" => Ok(ScriptTier0Action::Tool(SysAdminTool::GetHardwareTelemetry)),
        "!gov" => {
            let governor = match rest.to_ascii_lowercase().as_str() {
                "performance" => CpuGovernor::Performance,
                "schedutil" => CpuGovernor::Schedutil,
                "powersave" => CpuGovernor::Powersave,
                _ => return Err("usage: !gov <performance|schedutil|powersave>".to_string()),
            };
            Ok(ScriptTier0Action::Tool(SysAdminTool::SetCpuGovernor {
                governor,
            }))
        }
        "!link" => {
            let parts: Vec<&str> = rest.split_whitespace().collect();
            if parts.len() < 2 || parts.len() > 3 {
                return Err("usage: !link <iface> <up|down> [mtu]".to_string());
            }
            let up = match parts[1].to_ascii_lowercase().as_str() {
                "up" => true,
                "down" => false,
                other => return Err(format!("invalid link state '{other}'")),
            };
            let mtu = match parts.get(2) {
                Some(m) => Some(m.parse::<u32>().map_err(|_| format!("invalid MTU '{m}'"))?),
                None => None,
            };
            Ok(ScriptTier0Action::Tool(SysAdminTool::SetLinkState {
                iface: parts[0].to_string(),
                up,
                mtu,
            }))
        }
        "!sysctl" => {
            let (k, v) = if let Some((k, v)) = rest.split_once('=') {
                (k.trim(), v.trim())
            } else if let Some((k, v)) = rest.split_once(char::is_whitespace) {
                (k.trim(), v.trim())
            } else {
                return Err("usage: !sysctl <key>=<value>".to_string());
            };
            Ok(ScriptTier0Action::Tool(SysAdminTool::WriteSysctl {
                key: k.to_string(),
                value: v.to_string(),
            }))
        }
        "!kill" => {
            let parts: Vec<&str> = rest.split_whitespace().collect();
            if parts.is_empty() || parts.len() > 2 {
                return Err("usage: !kill <pid> [SIGTERM|SIGKILL]".to_string());
            }
            let pid = parts[0]
                .parse::<u32>()
                .map_err(|_| format!("invalid pid '{}'", parts[0]))?;
            let signal = match parts.get(1).map(|s| s.to_ascii_uppercase()) {
                None => SignalKind::SIGTERM,
                Some(s) if matches!(s.as_str(), "SIGTERM" | "TERM" | "15") => SignalKind::SIGTERM,
                Some(s) if matches!(s.as_str(), "SIGKILL" | "KILL" | "9") => SignalKind::SIGKILL,
                Some(other) => return Err(format!("unsupported signal '{other}'")),
            };
            Ok(ScriptTier0Action::Tool(SysAdminTool::KillProcess {
                pid,
                signal,
            }))
        }
        "!pkg" => {
            let parts: Vec<&str> = rest.split_whitespace().collect();
            match parts.first().map(|s| s.to_ascii_lowercase()).as_deref() {
                Some("list") if parts.len() == 1 => {
                    Ok(ScriptTier0Action::Tool(SysAdminTool::ListInstalledPackages))
                }
                Some("search") if parts.len() == 2 => {
                    Ok(ScriptTier0Action::Tool(SysAdminTool::SearchPackages {
                        query: parts[1].to_string(),
                    }))
                }
                Some("install") if parts.len() == 2 => {
                    Ok(ScriptTier0Action::Tool(SysAdminTool::InstallPackage {
                        name: parts[1].to_string(),
                    }))
                }
                Some("remove") if parts.len() == 2 => {
                    Ok(ScriptTier0Action::Tool(SysAdminTool::RemovePackage {
                        name: parts[1].to_string(),
                    }))
                }
                _ => Err("usage: !pkg <search <q>|list|install <p>|remove <p>>".to_string()),
            }
        }
        "!svc" => {
            if rest.is_empty() {
                return Ok(ScriptTier0Action::Tool(SysAdminTool::ListServices));
            }
            let parts: Vec<&str> = rest.split_whitespace().collect();
            match parts[0].to_ascii_lowercase().as_str() {
                "list" if parts.len() == 1 => {
                    Ok(ScriptTier0Action::Tool(SysAdminTool::ListServices))
                }
                "start" | "stop" | "restart" if parts.len() == 2 => {
                    let action = match parts[0].to_ascii_lowercase().as_str() {
                        "start" => ServiceAction::Start,
                        "stop" => ServiceAction::Stop,
                        _ => ServiceAction::Restart,
                    };
                    Ok(ScriptTier0Action::Tool(SysAdminTool::ControlService {
                        service: parts[1].to_string(),
                        action,
                    }))
                }
                "add" if parts.len() >= 3 => {
                    let service = parts[1].to_string();
                    let binary = parts[2].to_string();
                    let mut port = None;
                    let mut args = Vec::new();
                    let mut idx = 3;
                    while idx < parts.len() {
                        let tok = parts[idx];
                        if tok == "--" {
                            args.extend(parts[idx + 1..].iter().map(|s| (*s).to_string()));
                            break;
                        } else if tok == "--port" {
                            let Some(&p_str) = parts.get(idx + 1) else {
                                return Err("missing port after --port".to_string());
                            };
                            port = Some(
                                p_str
                                    .parse::<u16>()
                                    .map_err(|_| format!("invalid port '{p_str}'"))?,
                            );
                            idx += 2;
                        } else if let Some(p_str) = tok.strip_prefix("--port=") {
                            port = Some(
                                p_str
                                    .parse::<u16>()
                                    .map_err(|_| format!("invalid port '{p_str}'"))?,
                            );
                            idx += 1;
                        } else {
                            args.push(tok.to_string());
                            idx += 1;
                        }
                    }
                    Ok(ScriptTier0Action::Tool(SysAdminTool::UpsertService {
                        service,
                        binary,
                        args,
                        port,
                    }))
                }
                _ => Err(
                    "usage: !svc [list|start <s>|stop <s>|restart <s>|add <s> <bin> [--port <p>] [-- <args...>]]"
                        .to_string(),
                ),
            }
        }
        "!logs" => {
            let parts: Vec<&str> = rest.split_whitespace().collect();
            if parts.is_empty() || parts.len() > 2 {
                return Err("usage: !logs <service> [lines]".to_string());
            }
            let lines = match parts.get(1) {
                Some(n) => Some(
                    n.parse::<usize>()
                        .map_err(|_| format!("invalid line count '{n}'"))?,
                ),
                None => None,
            };
            Ok(ScriptTier0Action::Tool(SysAdminTool::ReadServiceLogs {
                service: parts[0].to_string(),
                lines,
                since_sec: None,
            }))
        }
        "!run" => {
            let parts: Vec<&str> = rest.split_whitespace().collect();
            let Some(&binary) = parts.first() else {
                return Err("usage: !run <binary> [args...]".to_string());
            };
            Ok(ScriptTier0Action::Tool(SysAdminTool::RunPackageBinary {
                binary: binary.to_string(),
                args: parts[1..].iter().map(|s| (*s).to_string()).collect(),
            }))
        }
        "!cat" => {
            if rest.is_empty() || rest.split_whitespace().count() != 1 {
                return Err("usage: !cat <file_path>".to_string());
            }
            Ok(ScriptTier0Action::Tool(SysAdminTool::ReadConfigFile {
                file_path: rest.to_string(),
            }))
        }
        "!write" => {
            let trimmed_start = rest_raw.trim_start_matches([' ', '\t']);
            let Some((file_path, raw_content)) = trimmed_start.split_once([' ', '\t', '\n']) else {
                return Err("usage: !write <file_path> <content>".to_string());
            };
            let content = raw_content.strip_prefix(' ').unwrap_or(raw_content);
            if file_path.is_empty() || content.is_empty() {
                return Err("usage: !write <file_path> <content>".to_string());
            }
            Ok(ScriptTier0Action::Tool(SysAdminTool::WriteManagedFile {
                file_path: file_path.to_string(),
                content: content.to_string(),
            }))
        }
        "!wifi" => {
            if rest.is_empty() || rest.eq_ignore_ascii_case("status") {
                return Ok(ScriptTier0Action::Tool(SysAdminTool::GetWifiStatus));
            }
            if rest.eq_ignore_ascii_case("scan") {
                return Ok(ScriptTier0Action::Tool(SysAdminTool::ScanWifiNetworks));
            }
            let Some((sub, tail)) = rest.split_once(char::is_whitespace) else {
                return Err("usage: !wifi [status|scan|connect <ssid> [psk]]".to_string());
            };
            if !sub.eq_ignore_ascii_case("connect") {
                return Err(format!("unknown !wifi subcommand '{sub}'"));
            }
            let tail = tail.trim();
            let (ssid, psk) = match tail.split_once(char::is_whitespace) {
                Some((s, p)) => (s.to_string(), Some(p.trim().to_string())),
                None => (tail.to_string(), None),
            };
            Ok(ScriptTier0Action::Tool(SysAdminTool::ConnectWifi {
                ssid,
                psk,
            }))
        }
        "!gpio" => parse_gpio_cli(rest).map(ScriptTier0Action::Tool),
        "!i2c" => parse_i2c_cli(rest).map(ScriptTier0Action::Tool),
        "!ble" => parse_ble_cli(rest).map(ScriptTier0Action::Tool),
        "!each" => parse_each_cli(rest).map(ScriptTier0Action::Tool),
        "!plugin" => parse_plugin_script_cli(rest).map(ScriptTier0Action::PluginCall),
        "!prove-noshell" => Ok(ScriptTier0Action::ProveNoShell),
        "!chaos" => {
            let parts: Vec<&str> = rest.split_whitespace().collect();
            match parts.first().map(|s| s.to_ascii_lowercase()).as_deref() {
                Some("memhog") => {
                    let mb = match parts.get(1) {
                        Some(s) => s
                            .parse::<usize>()
                            .map_err(|_| format!("invalid megabytes '{s}'"))?,
                        None => 64,
                    };
                    Ok(ScriptTier0Action::Chaos(ChaosKind::MemHog { megabytes: mb }))
                }
                Some("netdrop") => Ok(ScriptTier0Action::Chaos(ChaosKind::NetDrop)),
                Some("stop") => Ok(ScriptTier0Action::Chaos(ChaosKind::StopAll)),
                _ => Err("usage: !chaos <memhog [mb]|netdrop|stop>".to_string()),
            }
        }
        "!auto" => match rest.to_ascii_lowercase().as_str() {
            "" => Ok(ScriptTier0Action::Auto(None)),
            "on" | "true" | "1" => Ok(ScriptTier0Action::Auto(Some(true))),
            "off" | "false" | "0" => Ok(ScriptTier0Action::Auto(Some(false))),
            _ => Err("usage: !auto [on|off]".to_string()),
        },
        "!events" => {
            let limit = if rest.is_empty() {
                10
            } else {
                rest.parse::<usize>()
                    .map_err(|_| format!("invalid count '{rest}' for !events"))?
            };
            Ok(ScriptTier0Action::Events { limit })
        }
        "!model" => match rest.to_ascii_lowercase().as_str() {
            "" | "status" => Ok(ScriptTier0Action::Model(ScriptModelAction::Status)),
            "unload" => Ok(ScriptTier0Action::Model(ScriptModelAction::Unload)),
            "load" | "reload" => Ok(ScriptTier0Action::Model(ScriptModelAction::Load)),
            other => Err(format!(
                "unknown !model subcommand '{other}' (expected status, unload, or load)"
            )),
        },
        "!bench" => {
            let mut opts = BenchOptions::default();
            let mut json = false;
            for tok in rest.split_whitespace() {
                match tok.to_ascii_lowercase().as_str() {
                    "all" => opts.scope = BenchScope::All,
                    "cpu" => opts.scope = BenchScope::Cpu,
                    "mem" | "memory" | "footprint" => opts.scope = BenchScope::Memory,
                    "disk" => opts.scope = BenchScope::Disk,
                    "llm" => opts.scope = BenchScope::Llm,
                    "--json" | "-j" => json = true,
                    "--quick" | "-q" => {
                        opts.iterations = 1;
                        opts.disk_mib = 4;
                    }
                    "--with-unload" | "--unload-delta" => opts.measure_unload_delta = true,
                    other => return Err(format!("unknown !bench argument '{other}'")),
                }
            }
            Ok(ScriptTier0Action::Bench { opts, json })
        }
        "!reboot" => Ok(ScriptTier0Action::Shutdown(RebootMode::Restart)),
        "!poweroff" => Ok(ScriptTier0Action::Shutdown(RebootMode::PowerOff)),
        "!script" => Err(
            "nested '!script' is not permitted inside a script; use '@include <name>' instead"
                .to_string(),
        ),
        other => Err(format!("unknown Tier-0 command '{other}'")),
    }
}

fn parse_plugin_script_cli(rest: &str) -> Result<PluginCall, String> {
    let trimmed = rest.trim();
    let Some((sub, tail)) = trimmed.split_once(char::is_whitespace) else {
        return Err("usage: !plugin call <name> [key=val ...]".to_string());
    };
    if !sub.eq_ignore_ascii_case("call") {
        return Err(format!(
            "unsupported !plugin subcommand '{sub}' in script (expected 'call')"
        ));
    }
    let tail = tail.trim();
    let (name, args_rest) = match tail.split_once(char::is_whitespace) {
        Some((n, r)) => (n, r.trim()),
        None => (tail, ""),
    };
    parse_plugin_call_tokens(name, args_rest)
}

/// Parse `<name>` and whitespace-separated `key=val` tokens into a [`PluginCall`].
pub fn parse_plugin_call_tokens(name: &str, rest: &str) -> Result<PluginCall, String> {
    let trimmed_name = name.trim();
    if trimmed_name.is_empty() {
        return Err("usage: !plugin call <name> [key=val ...]".to_string());
    }
    let args = parse_plugin_kv_args(rest)?;
    Ok(PluginCall {
        name: trimmed_name.to_string(),
        args,
    })
}

/// Parse argument tokens for a dynamic `@tier0` `!alias` invocation.
///
/// Accepts `key=val` tokens, or if `rest` is a single positional value and `spec.params`
/// declares exactly one parameter, binds that value to `spec.params[0].name`.
pub fn parse_plugin_alias_args(spec: &PluginSpec, rest: &str) -> Result<PluginCall, String> {
    let trimmed = rest.trim();
    if trimmed.is_empty() {
        return Ok(PluginCall {
            name: spec.name.clone(),
            args: BTreeMap::new(),
        });
    }

    if spec.params.len() == 1
        && (trimmed.starts_with('"') || trimmed.starts_with('[') || !starts_with_kv_key(trimmed))
    {
        let (val, next) = parse_cli_plugin_value(trimmed, 0)?;
        if !trimmed[next..].trim().is_empty() {
            return Err(format!(
                "expected a single positional value or key=val arguments for '{}'",
                spec.tier0_alias.as_deref().unwrap_or(&spec.name)
            ));
        }
        let mut args = BTreeMap::new();
        args.insert(spec.params[0].name.clone(), val);
        return Ok(PluginCall {
            name: spec.name.clone(),
            args,
        });
    }

    let args = parse_plugin_kv_args(trimmed)?;
    Ok(PluginCall {
        name: spec.name.clone(),
        args,
    })
}

fn starts_with_kv_key(src: &str) -> bool {
    let bytes = src.as_bytes();
    let mut i = 0usize;
    while i < bytes.len() && (bytes[i].is_ascii_alphanumeric() || bytes[i] == b'_') {
        i += 1;
    }
    i > 0 && i < bytes.len() && bytes[i] == b'='
}

/// Parse whitespace-separated `key=val` tokens supporting quoted strings (`key="hello world"`),
/// list literals (`args=["a","b"]`), booleans (`true`/`false`), `u64` integers, and bare strings.
pub fn parse_plugin_kv_args(rest: &str) -> Result<BTreeMap<String, PluginValue>, String> {
    let mut args = BTreeMap::new();
    let bytes = rest.as_bytes();
    let mut pos = 0usize;

    while pos < bytes.len() {
        while pos < bytes.len() && bytes[pos].is_ascii_whitespace() {
            pos += 1;
        }
        if pos >= bytes.len() {
            break;
        }

        let key_start = pos;
        while pos < bytes.len() && (bytes[pos].is_ascii_alphanumeric() || bytes[pos] == b'_') {
            pos += 1;
        }
        if pos == key_start {
            return Err(format!(
                "expected key=val parameter near '{}'",
                &rest[key_start..]
            ));
        }
        let key = &rest[key_start..pos];
        if pos >= bytes.len() || bytes[pos] != b'=' {
            return Err(format!(
                "expected '=' after parameter '{key}' (use key=val syntax)"
            ));
        }
        pos += 1;
        if pos >= bytes.len() || bytes[pos].is_ascii_whitespace() {
            return Err(format!("missing value for parameter '{key}'"));
        }

        let (val, next_pos) = parse_cli_plugin_value(rest, pos)?;
        if args.insert(key.to_string(), val).is_some() {
            return Err(format!("duplicate parameter '{key}'"));
        }
        pos = next_pos;
    }

    Ok(args)
}

fn parse_cli_plugin_value(src: &str, mut pos: usize) -> Result<(PluginValue, usize), String> {
    let bytes = src.as_bytes();
    match bytes[pos] {
        b'"' => {
            let (s, next) = parse_quoted_str(src, pos)?;
            if next < bytes.len() && !bytes[next].is_ascii_whitespace() {
                return Err(format!(
                    "unexpected trailing characters near '{}'",
                    &src[next..]
                ));
            }
            Ok((PluginValue::Str(s), next))
        }
        b'[' => {
            pos += 1;
            let mut items = Vec::new();
            loop {
                while pos < bytes.len() && bytes[pos].is_ascii_whitespace() {
                    pos += 1;
                }
                if pos >= bytes.len() {
                    return Err("unterminated list '['".to_string());
                }
                if bytes[pos] == b']' {
                    pos += 1;
                    break;
                }
                if bytes[pos] != b'"' {
                    return Err(format!(
                        "expected quoted string inside list near '{}'",
                        &src[pos..]
                    ));
                }
                let (item, next) = parse_quoted_str(src, pos)?;
                items.push(item);
                pos = next;
                while pos < bytes.len() && bytes[pos].is_ascii_whitespace() {
                    pos += 1;
                }
                if pos < bytes.len() && bytes[pos] == b',' {
                    pos += 1;
                } else if pos < bytes.len() && bytes[pos] == b']' {
                    pos += 1;
                    break;
                } else {
                    return Err(format!(
                        "expected ',' or ']' inside list near '{}'",
                        &src[pos..]
                    ));
                }
            }
            if items.len() > MAX_BINARY_ARGS {
                return Err(format!(
                    "list length {} exceeds maximum {MAX_BINARY_ARGS}",
                    items.len()
                ));
            }
            if pos < bytes.len() && !bytes[pos].is_ascii_whitespace() {
                return Err(format!(
                    "unexpected trailing characters after list near '{}'",
                    &src[pos..]
                ));
            }
            Ok((PluginValue::StrList(items), pos))
        }
        _ => {
            let start = pos;
            while pos < bytes.len() && !bytes[pos].is_ascii_whitespace() {
                pos += 1;
            }
            let tok = &src[start..pos];
            if tok == "true" {
                Ok((PluginValue::Bool(true), pos))
            } else if tok == "false" {
                Ok((PluginValue::Bool(false), pos))
            } else if tok.bytes().all(|b| b.is_ascii_digit())
                && !(tok.len() > 1 && tok.starts_with('0'))
            {
                let n = tok
                    .parse::<u64>()
                    .map_err(|_| format!("integer '{tok}' overflows u64"))?;
                Ok((PluginValue::Uint(n), pos))
            } else if let Some(digits) = tok.strip_prefix('-') {
                if !digits.is_empty()
                    && !digits.starts_with('0')
                    && digits.bytes().all(|b| b.is_ascii_digit())
                {
                    let n = tok
                        .parse::<i64>()
                        .map_err(|_| format!("signed integer '{tok}' overflows i64"))?;
                    Ok((PluginValue::Int(n), pos))
                } else {
                    Ok((PluginValue::Str(tok.to_string()), pos))
                }
            } else {
                Ok((PluginValue::Str(tok.to_string()), pos))
            }
        }
    }
}

fn parse_quoted_str(src: &str, start_quote: usize) -> Result<(String, usize), String> {
    let bytes = src.as_bytes();
    let mut out = String::new();
    let mut i = start_quote + 1;
    while i < bytes.len() {
        let ch = src[i..].chars().next().unwrap();
        i += ch.len_utf8();
        if ch == '"' {
            return Ok((out, i));
        }
        if ch == '\\' {
            if i >= bytes.len() {
                return Err("unterminated escape sequence in string".to_string());
            }
            let esc = src[i..].chars().next().unwrap();
            i += esc.len_utf8();
            match esc {
                '"' => out.push('"'),
                '\\' => out.push('\\'),
                'n' => out.push('\n'),
                'r' => out.push('\r'),
                't' => out.push('\t'),
                other => out.push(other),
            }
        } else {
            out.push(ch);
        }
    }
    Err("unterminated string literal".to_string())
}

fn next_each_token(src: &str, mut pos: usize) -> Result<Option<(String, usize)>, String> {
    let bytes = src.as_bytes();
    while pos < bytes.len() && bytes[pos].is_ascii_whitespace() {
        pos += 1;
    }
    if pos >= bytes.len() {
        return Ok(None);
    }
    if bytes[pos] == b'"' {
        let (s, next) = parse_quoted_str(src, pos)?;
        if next < bytes.len() && !bytes[next].is_ascii_whitespace() {
            return Err(format!(
                "unexpected trailing characters near '{}'",
                &src[next..]
            ));
        }
        return Ok(Some((s, next)));
    }
    if bytes[pos] == b'\'' {
        let mut out = String::new();
        let mut i = pos + 1;
        while i < bytes.len() {
            let ch = src[i..].chars().next().unwrap();
            i += ch.len_utf8();
            if ch == '\'' {
                if i < bytes.len() && !bytes[i].is_ascii_whitespace() {
                    return Err(format!(
                        "unexpected trailing characters near '{}'",
                        &src[i..]
                    ));
                }
                return Ok(Some((out, i)));
            }
            out.push(ch);
        }
        return Err("unterminated single-quoted literal".to_string());
    }
    let start = pos;
    while pos < bytes.len() && !bytes[pos].is_ascii_whitespace() {
        pos += 1;
    }
    Ok(Some((src[start..pos].to_string(), pos)))
}

/// Parse `!each <source> <field> <op> <val> <list|plugin> [key=val ...]` into [`SysAdminTool::ForEach`].
pub fn parse_each_cli(rest: &str) -> Result<SysAdminTool, String> {
    const USAGE: &str = "usage: !each <source> <field> <op> <val> <list|plugin> [key=val ...]";
    let pos = 0usize;
    let Some((source, pos)) = next_each_token(rest, pos)? else {
        return Err(USAGE.to_string());
    };
    let Some((field, pos)) = next_each_token(rest, pos)? else {
        return Err(USAGE.to_string());
    };
    let Some((op_raw, pos)) = next_each_token(rest, pos)? else {
        return Err(USAGE.to_string());
    };
    let op = FilterOp::from_str_name(&op_raw)?;
    let Some((val, pos)) = next_each_token(rest, pos)? else {
        return Err(USAGE.to_string());
    };
    let Some((action_raw, pos)) = next_each_token(rest, pos)? else {
        return Err(USAGE.to_string());
    };
    let tail = rest[pos..].trim();
    let action_clean = action_raw.strip_suffix("()").unwrap_or(&action_raw);

    let spec = if action_clean.eq_ignore_ascii_case("list") {
        if !tail.is_empty() {
            return Err("usage: !each <source> <field> <op> <val> list".to_string());
        }
        ForEachSpec {
            source,
            field,
            op,
            val,
            action: ForEachAction::List,
            safety: ToolSafetyClass::ReadOnly,
        }
    } else {
        let args = parse_plugin_kv_args(tail)?;
        let safety = builtin_core_bind_safety(action_clean).unwrap_or(ToolSafetyClass::ReadOnly);
        ForEachSpec {
            source,
            field,
            op,
            val,
            action: ForEachAction::Call {
                plugin: action_clean.to_string(),
                args,
            },
            safety,
        }
    };

    spec.validate().map_err(|e| e.to_string())?;
    Ok(SysAdminTool::ForEach(spec))
}

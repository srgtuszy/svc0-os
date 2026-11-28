//! Stateless Tier-0 `!` command parser shared across `.svc0` script steps.

use abi_contract::{
    BenchOptions, BenchScope, ChaosKind, CpuGovernor, RebootMode, ServiceAction, SignalKind,
    SysAdminTool, MAX_PROCESS_ROWS,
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

pub fn parse_ble_cli(rest: &str) -> Result<SysAdminTool, String> {
    if rest.trim().is_empty() || rest.trim().eq_ignore_ascii_case("status") {
        return Ok(SysAdminTool::BleStatus);
    }
    Err(format!("!ble subcommand parser pending for '{rest}'"))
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

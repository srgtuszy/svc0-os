//! Tier-0 fast-path `!` command parser (`< 0.1 ms`, zero LLM involvement).

use abi_contract::{
    BenchOptions, BenchScope, ChaosKind, CpuGovernor, PluginCall, PluginFilter, RebootMode,
    ServiceAction, SignalKind, SysAdminTool, MAX_PROCESS_ROWS,
};
use script_engine::{
    parse_ble_cli, parse_each_cli, parse_gpio_cli, parse_i2c_cli, parse_plugin_call_tokens,
};

/// Action requested by `!auto [on|off]`.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum AutoModeAction {
    Toggle,
    Set(bool),
}

/// Action requested by `!model <status|unload|load>`.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum ModelControlAction {
    Status,
    Unload,
    Load,
}

/// Subcommands for `!script` managing `.svc0` IoT runbooks and reactive triggers.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum ScriptCliCommand {
    List,
    Show {
        target: String,
    },
    Check {
        target: String,
    },
    Run {
        target: String,
        args: Vec<String>,
        dry_run: bool,
        atomic: bool,
        yes: bool,
        verbose: bool,
    },
    Compile {
        target: String,
        args: Vec<String>,
    },
    SaveHistory {
        name: String,
        count: Option<usize>,
    },
    Enable {
        target: String,
    },
    Disable {
        target: String,
    },
    Logs {
        target: String,
        lines: usize,
    },
}

/// Subcommands for `!plugin` managing core and Alpine-packaged tool plugins.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum PluginCliCommand {
    List { filter: PluginFilter },
    Info { name: String },
    Enable { name: String },
    Disable { name: String },
    Reload,
    Call { call: PluginCall },
}

/// Parsed Tier-0 command dispatched directly in-process without LLM inference.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum Tier0Command {
    Help,
    Ping,
    Tool(SysAdminTool),
    Script(ScriptCliCommand),
    Plugin(PluginCliCommand),
    DynamicAlias { alias: String, rest: String },
    ProveNoShell,
    Chaos(ChaosKind),
    Auto(AutoModeAction),
    Events { limit: usize },
    Model,
    ModelControl(ModelControlAction),
    Bench { opts: BenchOptions, json: bool },
    History,
    Clear,
    Shutdown(RebootMode),
}

/// Minimal Tier-0 tool parser hook preserved for Phase-0 backwards compatibility.
pub fn parse_tier0_shortcut(line: &str) -> Option<SysAdminTool> {
    match parse_tier0_command(line) {
        Some(Ok(Tier0Command::Tool(tool))) => Some(tool),
        _ => None,
    }
}

/// Parse a line into a [`Tier0Command`] if it starts with `'!'`.
///
/// Returns `None` if the trimmed input does not begin with `'!'` (i.e. plain-English
/// Tier-1 input intended for the constrained Gemma engine).
pub fn parse_tier0_command(line: &str) -> Option<Result<Tier0Command, String>> {
    let trimmed = line.trim();
    if !trimmed.starts_with('!') {
        return None;
    }

    let (cmd, rest) = match trimmed.split_once(char::is_whitespace) {
        Some((c, r)) => (c, r.trim()),
        None => (trimmed, ""),
    };

    let res = match cmd {
        "!help" | "!?" => expect_no_args(cmd, rest, Tier0Command::Help),
        "!ping" => expect_no_args(cmd, rest, Tier0Command::Ping),
        "!ps" => parse_optional_usize(cmd, rest)
            .map(|limit| Tier0Command::Tool(SysAdminTool::ListProcesses {
                limit: Some(limit.unwrap_or(MAX_PROCESS_ROWS)),
            })),
        "!mem" => expect_no_args(cmd, rest, Tier0Command::Tool(SysAdminTool::GetMemoryStats)),
        "!df" => parse_df(rest).map(Tier0Command::Tool),
        "!net" => expect_no_args(
            cmd,
            rest,
            Tier0Command::Tool(SysAdminTool::ListNetInterfaces),
        ),
        "!psi" => expect_no_args(cmd, rest, Tier0Command::Tool(SysAdminTool::GetPsiPressure)),
        "!kmsg" => parse_optional_usize(cmd, rest).map(|lines| {
            Tier0Command::Tool(SysAdminTool::ReadKernelLogs {
                lines,
                since_sec: None,
            })
        }),
        "!hw" => expect_no_args(
            cmd,
            rest,
            Tier0Command::Tool(SysAdminTool::GetHardwareTelemetry),
        ),
        "!gov" => parse_gov(rest).map(Tier0Command::Tool),
        "!link" => parse_link(rest).map(Tier0Command::Tool),
        "!sysctl" => parse_sysctl(rest).map(Tier0Command::Tool),
        "!kill" => parse_kill(rest).map(Tier0Command::Tool),
        "!pkg" => parse_pkg(rest).map(Tier0Command::Tool),
        "!svc" => parse_svc(rest).map(Tier0Command::Tool),
        "!logs" => parse_logs(rest).map(Tier0Command::Tool),
        "!run" => parse_run(rest).map(Tier0Command::Tool),
        "!cat" => parse_cat(rest).map(Tier0Command::Tool),
        "!write" => parse_write(rest).map(Tier0Command::Tool),
        "!wifi" => parse_wifi(rest).map(Tier0Command::Tool),
        "!gpio" => parse_gpio_cli(rest).map(Tier0Command::Tool),
        "!i2c" => parse_i2c_cli(rest).map(Tier0Command::Tool),
        "!ble" => parse_ble_cli(rest).map(Tier0Command::Tool),
        "!each" => parse_each_cli(rest).map(Tier0Command::Tool),
        "!script" => parse_script_cli(rest).map(Tier0Command::Script),
        "!plugin" => parse_plugin_cli(rest).map(Tier0Command::Plugin),
        "!prove-noshell" => expect_no_args(cmd, rest, Tier0Command::ProveNoShell),
        "!chaos" => parse_chaos(rest).map(Tier0Command::Chaos),
        "!auto" => parse_auto(rest).map(Tier0Command::Auto),
        "!events" => parse_optional_usize(cmd, rest)
            .map(|limit| Tier0Command::Events { limit: limit.unwrap_or(10) }),
        "!model" => parse_model(rest),
        "!bench" => parse_bench(rest),
        "!history" => expect_no_args(cmd, rest, Tier0Command::History),
        "!clear" => expect_no_args(cmd, rest, Tier0Command::Clear),
        "!reboot" => expect_no_args(cmd, rest, Tier0Command::Shutdown(RebootMode::Restart)),
        "!poweroff" => expect_no_args(cmd, rest, Tier0Command::Shutdown(RebootMode::PowerOff)),
        other => {
            if is_valid_dynamic_alias(other) {
                Ok(Tier0Command::DynamicAlias {
                    alias: other.to_string(),
                    rest: rest.to_string(),
                })
            } else {
                Err(format!("unknown Tier-0 command '{other}' (try !help)"))
            }
        }
    };

    Some(res)
}

/// Concise help text for Tier-0 `!` commands and Tier-1 plain-English usage.
pub fn help_text() -> &'static str {
    concat!(
        "Tier-0 fast-path commands (< 0.1 ms, zero LLM):\n",
        "  !help                               Show this command reference\n",
        "  !ping                               Check PID 1 liveness and uptime\n",
        "  !ps [limit]                         Top processes sorted by RSS (max 15)\n",
        "  !mem                                Memory stats (/proc/meminfo)\n",
        "  !df [path]                          Filesystem usage (statvfs)\n",
        "  !net                                Network interfaces and counters\n",
        "  !psi                                cgroup v2 PSI CPU/mem/io stalls\n",
        "  !kmsg [lines]                       Recent kernel ring-buffer logs\n",
        "  !hw                                 CPU governor, cores, thermals/rails\n",
        "  !gov <performance|schedutil|powersave>\n",
        "                                      Set CPU frequency governor (reversible)\n",
        "  !link <iface> <up|down> [mtu]       Configure link via rtnetlink (reversible)\n",
        "  !sysctl <key>=<value>               Write allowlisted /proc/sys (reversible)\n",
        "  !kill <pid> [SIGTERM|SIGKILL]       Signal process (destructive, [y/N])\n",
        "  !pkg <search <q>|list|install <p>|remove <p>>\n",
        "                                      Manage verified Alpine musl packages\n",
        "  !svc [list|start <s>|stop <s>|restart <s>|add <s> <bin> [--port <p>] [-- <args...>]]\n",
        "                                      Inspect or control cgroup v2 services\n",
        "  !logs <service> [lines]             Read ring-buffered service logs\n",
        "  !run <binary> [args...]             Execute verified package binary via argv\n",
        "  !cat <file_path>                    Read managed file (/etc, /var/www, /data)\n",
        "  !write <file_path> <content>        Atomically write managed file (reversible)\n",
        "  !wifi [status|scan|connect <ssid> [psk]]\n",
        "                                      Inspect, scan, or join Wi-Fi (reversible)\n",
        "  !gpio [info|read <pin>|set <pin> <high|low>]\n",
        "                                      Raspberry Pi 5 RP1 / gpio_v2 line I/O\n",
        "  !i2c <scan <bus>|read <bus> <addr> <reg> [len]|write <bus> <addr> <reg> <val>>\n",
        "                                      Raspberry Pi 5 I2C sensor scan & register I/O\n",
        "  !ble [status|config|scan|adv|pair|unpair|gatt|read|write|serve] ...\n",
        "                                      BLE 5.0 IoT sensors, GATT, auth & raw AD packets\n",
        "  !each <src> <field> <op> <val> <list|plugin> [k=v ...]\n",
        "                                      Filter or apply bound plugin across OS resources\n",
        "  !script <list|show|check|run|compile|save-history|enable|disable|logs> ...\n",
        "                                      Run, compile, or schedule .svc0 IoT scripts\n",
        "  !plugin <list [--core|--pkg]|info <n>|enable <n>|disable <n>|reload|call <n> [k=v ...]>\n",
        "                                      Inspect, toggle, reload, or invoke tool plugins\n",
        "  !history | !clear                   Inspect or clear session conversation turns\n",
        "  !prove-noshell                      Prove seccomp execve(sh) -> EPERM\n",
        "  !chaos <memhog [mb]|netdrop|stop>   Inject/stop synthetic kernel faults\n",
        "  !auto [on|off]                      Toggle auto-approval for destructive tools\n",
        "  !events [limit]                     Show recent kernel reflex events\n",
        "  !model [status|unload|load]         Inspect, unload, or reload Gemma worker\n",
        "  !bench [all|cpu|mem|disk|llm] [--json] [--quick] [--with-unload]\n",
        "                                      Run CPU/RAM/Disk/LLM benchmark suite\n",
        "  !reboot | !poweroff                 Sync and reboot/power off\n",
        "Tier-1 conversational ReAct path:\n",
        "  Enter plain English (e.g. 'what is eating RAM?') to invoke multi-step Gemma.\n",
    )
}

fn expect_no_args(cmd: &str, rest: &str, out: Tier0Command) -> Result<Tier0Command, String> {
    if rest.is_empty() {
        Ok(out)
    } else {
        Err(format!("usage: {cmd} takes no arguments"))
    }
}

fn parse_optional_usize(cmd: &str, rest: &str) -> Result<Option<usize>, String> {
    if rest.is_empty() {
        return Ok(None);
    }
    let mut parts = rest.split_whitespace();
    let first = parts.next().unwrap_or_default();
    if parts.next().is_some() {
        return Err(format!("usage: {cmd} [count]"));
    }
    let n = first
        .parse::<usize>()
        .map_err(|_| format!("invalid count '{first}' for {cmd}"))?;
    if n == 0 {
        return Err(format!("invalid count for {cmd}: must be >= 1"));
    }
    Ok(Some(n))
}

fn parse_df(rest: &str) -> Result<SysAdminTool, String> {
    if rest.is_empty() {
        return Ok(SysAdminTool::GetDiskUsage { path: None });
    }
    let mut parts = rest.split_whitespace();
    let path = parts.next().unwrap_or_default();
    if parts.next().is_some() {
        return Err("usage: !df [path]".to_string());
    }
    Ok(SysAdminTool::GetDiskUsage {
        path: Some(path.to_string()),
    })
}

fn parse_gov(rest: &str) -> Result<SysAdminTool, String> {
    let mut parts = rest.split_whitespace();
    let Some(val) = parts.next() else {
        return Err("usage: !gov <performance|schedutil|powersave>".to_string());
    };
    if parts.next().is_some() {
        return Err("usage: !gov <performance|schedutil|powersave>".to_string());
    }
    let governor = match val.to_ascii_lowercase().as_str() {
        "performance" => CpuGovernor::Performance,
        "schedutil" => CpuGovernor::Schedutil,
        "powersave" => CpuGovernor::Powersave,
        _ => {
            return Err(format!(
                "unknown governor '{val}' (expected performance, schedutil, or powersave)"
            ));
        }
    };
    Ok(SysAdminTool::SetCpuGovernor { governor })
}

fn parse_link(rest: &str) -> Result<SysAdminTool, String> {
    let parts: Vec<&str> = rest.split_whitespace().collect();
    if parts.len() < 2 || parts.len() > 3 {
        return Err("usage: !link <iface> <up|down> [mtu]".to_string());
    }
    let iface = parts[0].to_string();
    let up = match parts[1].to_ascii_lowercase().as_str() {
        "up" => true,
        "down" => false,
        other => {
            return Err(format!(
                "invalid link state '{other}' (expected 'up' or 'down')"
            ));
        }
    };
    let mtu = if let Some(mtu_str) = parts.get(2) {
        let parsed = mtu_str
            .parse::<u32>()
            .map_err(|_| format!("invalid MTU '{mtu_str}'"))?;
        Some(parsed)
    } else {
        None
    };
    Ok(SysAdminTool::SetLinkState { iface, up, mtu })
}

fn parse_sysctl(rest: &str) -> Result<SysAdminTool, String> {
    if rest.is_empty() {
        return Err("usage: !sysctl <key>=<value>".to_string());
    }
    let (key, value) = if let Some((k, v)) = rest.split_once('=') {
        (k.trim(), v.trim())
    } else {
        let mut parts = rest.split_whitespace();
        let k = parts.next().unwrap_or_default();
        let v = parts.next().unwrap_or_default();
        if v.is_empty() || parts.next().is_some() {
            return Err("usage: !sysctl <key>=<value>".to_string());
        }
        (k, v)
    };
    if key.is_empty() || value.is_empty() {
        return Err("usage: !sysctl <key>=<value>".to_string());
    }
    Ok(SysAdminTool::WriteSysctl {
        key: key.to_string(),
        value: value.to_string(),
    })
}

fn parse_kill(rest: &str) -> Result<SysAdminTool, String> {
    let parts: Vec<&str> = rest.split_whitespace().collect();
    if parts.is_empty() || parts.len() > 2 {
        return Err("usage: !kill <pid> [SIGTERM|SIGKILL]".to_string());
    }
    let pid = parts[0]
        .parse::<u32>()
        .map_err(|_| format!("invalid pid '{}'", parts[0]))?;
    let signal = if let Some(sig) = parts.get(1) {
        match sig.to_ascii_uppercase().as_str() {
            "SIGTERM" | "TERM" | "15" => SignalKind::SIGTERM,
            "SIGKILL" | "KILL" | "9" => SignalKind::SIGKILL,
            _ => {
                return Err(format!(
                    "unsupported signal '{sig}' (expected SIGTERM or SIGKILL)"
                ));
            }
        }
    } else {
        SignalKind::SIGTERM
    };
    Ok(SysAdminTool::KillProcess { pid, signal })
}

fn parse_pkg(rest: &str) -> Result<SysAdminTool, String> {
    let parts: Vec<&str> = rest.split_whitespace().collect();
    let Some(&sub) = parts.first() else {
        return Err("usage: !pkg <search <query>|list|install <name>|remove <name>>".to_string());
    };
    match sub.to_ascii_lowercase().as_str() {
        "list" => {
            if parts.len() != 1 {
                return Err("usage: !pkg list".to_string());
            }
            Ok(SysAdminTool::ListInstalledPackages)
        }
        "search" => {
            if parts.len() != 2 {
                return Err("usage: !pkg search <query>".to_string());
            }
            Ok(SysAdminTool::SearchPackages {
                query: parts[1].to_string(),
            })
        }
        "install" => {
            if parts.len() != 2 {
                return Err("usage: !pkg install <name>".to_string());
            }
            Ok(SysAdminTool::InstallPackage {
                name: parts[1].to_string(),
            })
        }
        "remove" => {
            if parts.len() != 2 {
                return Err("usage: !pkg remove <name>".to_string());
            }
            Ok(SysAdminTool::RemovePackage {
                name: parts[1].to_string(),
            })
        }
        other => Err(format!(
            "unknown !pkg subcommand '{other}' (expected search, list, install, or remove)"
        )),
    }
}

fn parse_svc(rest: &str) -> Result<SysAdminTool, String> {
    if rest.is_empty() {
        return Ok(SysAdminTool::ListServices);
    }
    let parts: Vec<&str> = rest.split_whitespace().collect();
    let sub = parts[0].to_ascii_lowercase();
    match sub.as_str() {
        "list" => {
            if parts.len() != 1 {
                return Err("usage: !svc [list]".to_string());
            }
            Ok(SysAdminTool::ListServices)
        }
        "start" | "stop" | "restart" => {
            if parts.len() != 2 {
                return Err(format!("usage: !svc {sub} <service>"));
            }
            let action = match sub.as_str() {
                "start" => ServiceAction::Start,
                "stop" => ServiceAction::Stop,
                _ => ServiceAction::Restart,
            };
            Ok(SysAdminTool::ControlService {
                service: parts[1].to_string(),
                action,
            })
        }
        "add" => {
            if parts.len() < 3 {
                return Err(
                    "usage: !svc add <service> <binary> [--port <p>] [-- <args...>]".to_string(),
                );
            }
            let service = parts[1].to_string();
            let binary = parts[2].to_string();
            let mut port: Option<u16> = None;
            let mut args: Vec<String> = Vec::new();
            let mut idx = 3;
            while idx < parts.len() {
                let tok = parts[idx];
                if tok == "--" {
                    args.extend(parts[idx + 1..].iter().map(|s| (*s).to_string()));
                    break;
                } else if tok == "--port" {
                    let Some(&p_str) = parts.get(idx + 1) else {
                        return Err(
                            "usage: !svc add <service> <binary> [--port <p>] [-- <args...>]"
                                .to_string(),
                        );
                    };
                    let p = p_str
                        .parse::<u16>()
                        .map_err(|_| format!("invalid port '{p_str}' for !svc add"))?;
                    port = Some(p);
                    idx += 2;
                } else if let Some(p_str) = tok.strip_prefix("--port=") {
                    let p = p_str
                        .parse::<u16>()
                        .map_err(|_| format!("invalid port '{p_str}' for !svc add"))?;
                    port = Some(p);
                    idx += 1;
                } else {
                    args.push(tok.to_string());
                    idx += 1;
                }
            }
            Ok(SysAdminTool::UpsertService {
                service,
                binary,
                args,
                port,
            })
        }
        other => Err(format!(
            "unknown !svc subcommand '{other}' (expected list, start, stop, restart, or add)"
        )),
    }
}

fn parse_logs(rest: &str) -> Result<SysAdminTool, String> {
    let parts: Vec<&str> = rest.split_whitespace().collect();
    if parts.is_empty() || parts.len() > 2 {
        return Err("usage: !logs <service> [lines]".to_string());
    }
    let service = parts[0].to_string();
    let lines = if let Some(lines_str) = parts.get(1) {
        let n = lines_str
            .parse::<usize>()
            .map_err(|_| format!("invalid line count '{lines_str}' for !logs"))?;
        if n == 0 {
            return Err("invalid line count for !logs: must be >= 1".to_string());
        }
        Some(n)
    } else {
        None
    };
    Ok(SysAdminTool::ReadServiceLogs {
        service,
        lines,
        since_sec: None,
    })
}

fn parse_run(rest: &str) -> Result<SysAdminTool, String> {
    let parts: Vec<&str> = rest.split_whitespace().collect();
    let Some(&binary) = parts.first() else {
        return Err("usage: !run <binary> [args...]".to_string());
    };
    let args = parts[1..].iter().map(|s| (*s).to_string()).collect();
    Ok(SysAdminTool::RunPackageBinary {
        binary: binary.to_string(),
        args,
    })
}

fn parse_cat(rest: &str) -> Result<SysAdminTool, String> {
    let parts: Vec<&str> = rest.split_whitespace().collect();
    if parts.len() != 1 {
        return Err("usage: !cat <file_path>".to_string());
    }
    Ok(SysAdminTool::ReadConfigFile {
        file_path: parts[0].to_string(),
    })
}

fn parse_write(rest: &str) -> Result<SysAdminTool, String> {
    let Some((file_path, raw_content)) = rest.split_once(char::is_whitespace) else {
        return Err("usage: !write <file_path> <content>".to_string());
    };
    let content = raw_content.trim_start();
    if file_path.is_empty() || content.is_empty() {
        return Err("usage: !write <file_path> <content>".to_string());
    }
    Ok(SysAdminTool::WriteManagedFile {
        file_path: file_path.to_string(),
        content: content.to_string(),
    })
}

fn parse_wifi(rest: &str) -> Result<SysAdminTool, String> {
    let trimmed = rest.trim();
    if trimmed.is_empty() || trimmed.eq_ignore_ascii_case("status") {
        return Ok(SysAdminTool::GetWifiStatus);
    }
    if trimmed.eq_ignore_ascii_case("scan") {
        return Ok(SysAdminTool::ScanWifiNetworks);
    }
    let Some((sub, tail)) = trimmed.split_once(char::is_whitespace) else {
        return Err("usage: !wifi [status|scan|connect <ssid> [psk]]".to_string());
    };
    if !sub.eq_ignore_ascii_case("connect") {
        return Err(format!(
            "unknown !wifi subcommand '{sub}' (expected status, scan, or connect)"
        ));
    }
    let tail = tail.trim();
    if tail.is_empty() {
        return Err("usage: !wifi connect <ssid> [psk]".to_string());
    }
    let (ssid, psk) = match tail.split_once(char::is_whitespace) {
        Some((s, p)) => {
            let p_trim = p.trim();
            (
                s.to_string(),
                if p_trim.is_empty() {
                    None
                } else {
                    Some(p_trim.to_string())
                },
            )
        }
        None => (tail.to_string(), None),
    };
    Ok(SysAdminTool::ConnectWifi { ssid, psk })
}

fn parse_chaos(rest: &str) -> Result<ChaosKind, String> {
    let parts: Vec<&str> = rest.split_whitespace().collect();
    let Some(&kind) = parts.first() else {
        return Err("usage: !chaos <memhog [mb]|netdrop|stop>".to_string());
    };
    match kind.to_ascii_lowercase().as_str() {
        "memhog" => {
            if parts.len() > 2 {
                return Err("usage: !chaos memhog [mb]".to_string());
            }
            let megabytes = if let Some(mb_str) = parts.get(1) {
                let mb = mb_str
                    .parse::<usize>()
                    .map_err(|_| format!("invalid megabytes '{mb_str}'"))?;
                if mb == 0 || mb > 2048 {
                    return Err("invalid !chaos memhog megabytes: must be in 1..=2048".to_string());
                }
                mb
            } else {
                64
            };
            Ok(ChaosKind::MemHog { megabytes })
        }
        "netdrop" => {
            if parts.len() != 1 {
                return Err("usage: !chaos netdrop".to_string());
            }
            Ok(ChaosKind::NetDrop)
        }
        "stop" => {
            if parts.len() != 1 {
                return Err("usage: !chaos stop".to_string());
            }
            Ok(ChaosKind::StopAll)
        }
        other => Err(format!(
            "unknown chaos mode '{other}' (expected memhog, netdrop, or stop)"
        )),
    }
}

fn parse_auto(rest: &str) -> Result<AutoModeAction, String> {
    if rest.is_empty() {
        return Ok(AutoModeAction::Toggle);
    }
    let mut parts = rest.split_whitespace();
    let val = parts.next().unwrap_or_default();
    if parts.next().is_some() {
        return Err("usage: !auto [on|off]".to_string());
    }
    match val.to_ascii_lowercase().as_str() {
        "on" | "true" | "1" => Ok(AutoModeAction::Set(true)),
        "off" | "false" | "0" => Ok(AutoModeAction::Set(false)),
        _ => Err(format!("usage: !auto [on|off] (got '{val}')")),
    }
}

fn parse_model(rest: &str) -> Result<Tier0Command, String> {
    if rest.is_empty() {
        return Ok(Tier0Command::Model);
    }
    let mut parts = rest.split_whitespace();
    let sub = parts.next().unwrap_or_default();
    if parts.next().is_some() {
        return Err("usage: !model [status|unload|load]".to_string());
    }
    match sub.to_ascii_lowercase().as_str() {
        "status" => Ok(Tier0Command::ModelControl(ModelControlAction::Status)),
        "unload" => Ok(Tier0Command::ModelControl(ModelControlAction::Unload)),
        "load" | "reload" => Ok(Tier0Command::ModelControl(ModelControlAction::Load)),
        other => Err(format!(
            "unknown !model subcommand '{other}' (expected status, unload, or load)"
        )),
    }
}

fn parse_script_cli(rest: &str) -> Result<ScriptCliCommand, String> {
    let trimmed = rest.trim();
    if trimmed.is_empty() || trimmed.eq_ignore_ascii_case("list") {
        return Ok(ScriptCliCommand::List);
    }
    let parts: Vec<&str> = trimmed.split_whitespace().collect();
    let sub = parts[0].to_ascii_lowercase();
    match sub.as_str() {
        "list" => {
            if parts.len() != 1 {
                return Err("usage: !script list".to_string());
            }
            Ok(ScriptCliCommand::List)
        }
        "show" | "cat" => {
            if parts.len() != 2 {
                return Err("usage: !script show <name|path>".to_string());
            }
            Ok(ScriptCliCommand::Show {
                target: parts[1].to_string(),
            })
        }
        "check" | "lint" => {
            if parts.len() != 2 {
                return Err("usage: !script check <name|path>".to_string());
            }
            Ok(ScriptCliCommand::Check {
                target: parts[1].to_string(),
            })
        }
        "enable" => {
            if parts.len() != 2 {
                return Err("usage: !script enable <name|path>".to_string());
            }
            Ok(ScriptCliCommand::Enable {
                target: parts[1].to_string(),
            })
        }
        "disable" => {
            if parts.len() != 2 {
                return Err("usage: !script disable <name|path>".to_string());
            }
            Ok(ScriptCliCommand::Disable {
                target: parts[1].to_string(),
            })
        }
        "logs" => {
            if parts.len() < 2 || parts.len() > 3 {
                return Err("usage: !script logs <name> [lines]".to_string());
            }
            let lines = if let Some(n_str) = parts.get(2) {
                let n = n_str
                    .parse::<usize>()
                    .map_err(|_| format!("invalid line count '{n_str}' for !script logs"))?;
                if n == 0 {
                    return Err("line count must be >= 1".to_string());
                }
                n
            } else {
                25
            };
            Ok(ScriptCliCommand::Logs {
                target: parts[1].to_string(),
                lines,
            })
        }
        "save-history" | "export-history" => {
            if parts.len() < 2 || parts.len() > 3 {
                return Err("usage: !script save-history <name> [count]".to_string());
            }
            let count = if let Some(c_str) = parts.get(2) {
                let n = c_str
                    .parse::<usize>()
                    .map_err(|_| format!("invalid count '{c_str}' for !script save-history"))?;
                if n == 0 {
                    return Err("count must be >= 1".to_string());
                }
                Some(n)
            } else {
                None
            };
            Ok(ScriptCliCommand::SaveHistory {
                name: parts[1].to_string(),
                count,
            })
        }
        "compile" | "lock" => {
            if parts.len() < 2 {
                return Err("usage: !script compile <name|path> [key=val ...]".to_string());
            }
            Ok(ScriptCliCommand::Compile {
                target: parts[1].to_string(),
                args: parts[2..].iter().map(|s| (*s).to_string()).collect(),
            })
        }
        "run" => {
            let mut dry_run = false;
            let mut atomic = false;
            let mut yes = false;
            let mut verbose = false;
            let mut target: Option<String> = None;
            let mut args: Vec<String> = Vec::new();

            for &tok in &parts[1..] {
                if target.is_none() && tok.starts_with("--") {
                    match tok {
                        "--dry-run" => dry_run = true,
                        "--atomic" | "--rollback" => atomic = true,
                        "--yes" | "-y" => yes = true,
                        "--verbose" | "-v" => verbose = true,
                        other => {
                            return Err(format!(
                                "unknown !script run flag '{other}' (expected --dry-run, --atomic, --yes, --verbose)"
                            ));
                        }
                    }
                } else if target.is_none() {
                    target = Some(tok.to_string());
                } else {
                    args.push(tok.to_string());
                }
            }

            let Some(target) = target else {
                return Err(
                    "usage: !script run [--dry-run] [--atomic] [--yes] [--verbose] <name|path> [key=val ...]"
                        .to_string(),
                );
            };
            Ok(ScriptCliCommand::Run {
                target,
                args,
                dry_run,
                atomic,
                yes,
                verbose,
            })
        }
        other => Err(format!(
            "unknown !script subcommand '{other}' (expected list, show, check, run, compile, save-history, enable, disable, or logs)"
        )),
    }
}

fn parse_bench(rest: &str) -> Result<Tier0Command, String> {
    let mut opts = BenchOptions::default();
    let mut json = false;
    let mut saw_scope = false;
    let mut explicit_iters = false;
    let mut explicit_disk = false;

    let parts: Vec<&str> = rest.split_whitespace().collect();
    let mut idx = 0usize;
    while idx < parts.len() {
        let tok = parts[idx];
        match tok.to_ascii_lowercase().as_str() {
            "all" | " cpu" | "cpu" | "mem" | "memory" | "footprint" | "disk" | "llm" => {
                if saw_scope {
                    return Err(
                        "usage: !bench [all|cpu|mem|disk|llm] [--json] [--quick] [--with-unload] [--iters <N>] [--disk-mib <M>]"
                            .to_string(),
                    );
                }
                saw_scope = true;
                opts.scope = match tok.to_ascii_lowercase().as_str() {
                    "all" => BenchScope::All,
                    "cpu" => BenchScope::Cpu,
                    "mem" | "memory" | "footprint" => BenchScope::Memory,
                    "disk" => BenchScope::Disk,
                    "llm" => BenchScope::Llm,
                    _ => unreachable!(),
                };
                idx += 1;
            }
            "--json" | "-j" => {
                json = true;
                idx += 1;
            }
            "--quick" | "-q" => {
                if !explicit_iters {
                    opts.iterations = 1;
                }
                if !explicit_disk {
                    opts.disk_mib = 4;
                }
                idx += 1;
            }
            "--with-unload" | "--unload-delta" => {
                opts.measure_unload_delta = true;
                idx += 1;
            }
            "--iters" => {
                let Some(&val) = parts.get(idx + 1) else {
                    return Err("usage: !bench --iters <1..=10>".to_string());
                };
                let n = val
                    .parse::<usize>()
                    .map_err(|_| format!("invalid --iters value '{val}'"))?;
                if !(1..=10).contains(&n) {
                    return Err("invalid --iters value: must be in 1..=10".to_string());
                }
                opts.iterations = n;
                explicit_iters = true;
                idx += 2;
            }
            "--disk-mib" => {
                let Some(&val) = parts.get(idx + 1) else {
                    return Err("usage: !bench --disk-mib <1..=64>".to_string());
                };
                let m = val
                    .parse::<usize>()
                    .map_err(|_| format!("invalid --disk-mib value '{val}'"))?;
                if !(1..=64).contains(&m) {
                    return Err("invalid --disk-mib value: must be in 1..=64".to_string());
                }
                opts.disk_mib = m;
                explicit_disk = true;
                idx += 2;
            }
            other => {
                return Err(format!(
                    "unknown !bench argument '{other}' (usage: !bench [all|cpu|mem|disk|llm] [--json] [--quick] [--with-unload])"
                ));
            }
        }
    }

    Ok(Tier0Command::Bench { opts, json })
}

fn is_valid_dynamic_alias(cmd: &str) -> bool {
    let Some(suffix) = cmd.strip_prefix('!') else {
        return false;
    };
    !suffix.is_empty()
        && suffix
            .bytes()
            .all(|b| b.is_ascii_lowercase() || b.is_ascii_digit() || b == b'_' || b == b'-')
}

fn parse_plugin_cli(rest: &str) -> Result<PluginCliCommand, String> {
    let trimmed = rest.trim();
    if trimmed.is_empty() {
        return Ok(PluginCliCommand::List {
            filter: PluginFilter::All,
        });
    }
    let (sub, tail) = match trimmed.split_once(char::is_whitespace) {
        Some((s, t)) => (s, t.trim()),
        None => (trimmed, ""),
    };
    match sub.to_ascii_lowercase().as_str() {
        "list" => match tail {
            "" => Ok(PluginCliCommand::List {
                filter: PluginFilter::All,
            }),
            "--core" => Ok(PluginCliCommand::List {
                filter: PluginFilter::Core,
            }),
            "--pkg" | "--package" => Ok(PluginCliCommand::List {
                filter: PluginFilter::Package,
            }),
            _ => Err("usage: !plugin list [--core|--pkg]".to_string()),
        },
        "info" => {
            let parts: Vec<&str> = tail.split_whitespace().collect();
            if parts.len() != 1 {
                return Err("usage: !plugin info <name>".to_string());
            }
            Ok(PluginCliCommand::Info {
                name: parts[0].to_string(),
            })
        }
        "enable" => {
            let parts: Vec<&str> = tail.split_whitespace().collect();
            if parts.len() != 1 {
                return Err("usage: !plugin enable <name>".to_string());
            }
            Ok(PluginCliCommand::Enable {
                name: parts[0].to_string(),
            })
        }
        "disable" => {
            let parts: Vec<&str> = tail.split_whitespace().collect();
            if parts.len() != 1 {
                return Err("usage: !plugin disable <name>".to_string());
            }
            Ok(PluginCliCommand::Disable {
                name: parts[0].to_string(),
            })
        }
        "reload" => {
            if !tail.is_empty() {
                return Err("usage: !plugin reload".to_string());
            }
            Ok(PluginCliCommand::Reload)
        }
        "call" => {
            let (name, args_rest) = match tail.split_once(char::is_whitespace) {
                Some((n, r)) => (n, r.trim()),
                None => (tail, ""),
            };
            let call = parse_plugin_call_tokens(name, args_rest)?;
            Ok(PluginCliCommand::Call { call })
        }
        other => Err(format!(
            "unknown !plugin subcommand '{other}' (expected list, info, enable, disable, reload, or call)"
        )),
    }
}
#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn plain_english_returns_none() {
        assert!(parse_tier0_command("what is eating RAM?").is_none());
        assert!(parse_tier0_command("  check disk usage ").is_none());
        assert!(parse_tier0_shortcut("hello").is_none());
    }

    #[test]
    fn backwards_compat_shortcuts() {
        assert_eq!(
            parse_tier0_shortcut("!ps"),
            Some(SysAdminTool::ListProcesses { limit: Some(15) })
        );
        assert_eq!(
            parse_tier0_shortcut("!mem"),
            Some(SysAdminTool::GetMemoryStats)
        );
        assert_eq!(
            parse_tier0_shortcut("!df"),
            Some(SysAdminTool::GetDiskUsage { path: None })
        );
        assert_eq!(
            parse_tier0_shortcut("!net"),
            Some(SysAdminTool::ListNetInterfaces)
        );
        assert_eq!(
            parse_tier0_shortcut("!psi"),
            Some(SysAdminTool::GetPsiPressure)
        );
        assert_eq!(
            parse_tier0_shortcut("!ble"),
            Some(SysAdminTool::BleStatus)
        );
    }

    #[test]
    fn parses_ble_tier0_commands_and_help() {
        assert_eq!(
            parse_tier0_command("!ble"),
            Some(Ok(Tier0Command::Tool(SysAdminTool::BleStatus)))
        );
        assert_eq!(
            parse_tier0_command("  !ble   status "),
            Some(Ok(Tier0Command::Tool(SysAdminTool::BleStatus)))
        );
        let help = help_text();
        assert!(help.contains("!ble [status|config|scan|adv|pair|unpair|gatt|read|write|serve]"));
        assert!(help.contains("BLE 5.0 IoT sensors, GATT, auth & raw AD packets"));
    }

    #[test]
    fn parses_all_tier0_commands() {
        assert_eq!(
            parse_tier0_command("!help"),
            Some(Ok(Tier0Command::Help))
        );
        assert_eq!(
            parse_tier0_command("  !ping "),
            Some(Ok(Tier0Command::Ping))
        );
        assert_eq!(
            parse_tier0_command("!ps 7"),
            Some(Ok(Tier0Command::Tool(SysAdminTool::ListProcesses {
                limit: Some(7)
            })))
        );
        assert_eq!(
            parse_tier0_command("!df /models"),
            Some(Ok(Tier0Command::Tool(SysAdminTool::GetDiskUsage {
                path: Some("/models".into())
            })))
        );
        assert_eq!(
            parse_tier0_command("!kmsg"),
            Some(Ok(Tier0Command::Tool(SysAdminTool::ReadKernelLogs {
                lines: None,
                since_sec: None,
            })))
        );
        assert_eq!(
            parse_tier0_command("!kmsg 12"),
            Some(Ok(Tier0Command::Tool(SysAdminTool::ReadKernelLogs {
                lines: Some(12),
                since_sec: None,
            })))
        );
        assert_eq!(
            parse_tier0_command("!hw"),
            Some(Ok(Tier0Command::Tool(SysAdminTool::GetHardwareTelemetry)))
        );
        assert_eq!(
            parse_tier0_command("!gov performance"),
            Some(Ok(Tier0Command::Tool(SysAdminTool::SetCpuGovernor {
                governor: CpuGovernor::Performance
            })))
        );
        assert_eq!(
            parse_tier0_command("!gov schedutil"),
            Some(Ok(Tier0Command::Tool(SysAdminTool::SetCpuGovernor {
                governor: CpuGovernor::Schedutil
            })))
        );
        assert_eq!(
            parse_tier0_command("!gov powersave"),
            Some(Ok(Tier0Command::Tool(SysAdminTool::SetCpuGovernor {
                governor: CpuGovernor::Powersave
            })))
        );
        assert_eq!(
            parse_tier0_command("!link eth0 down"),
            Some(Ok(Tier0Command::Tool(SysAdminTool::SetLinkState {
                iface: "eth0".into(),
                up: false,
                mtu: None
            })))
        );
        assert_eq!(
            parse_tier0_command("!link eth0 up 9000"),
            Some(Ok(Tier0Command::Tool(SysAdminTool::SetLinkState {
                iface: "eth0".into(),
                up: true,
                mtu: Some(9000)
            })))
        );
        assert_eq!(
            parse_tier0_command("!sysctl vm.swappiness=10"),
            Some(Ok(Tier0Command::Tool(SysAdminTool::WriteSysctl {
                key: "vm.swappiness".into(),
                value: "10".into()
            })))
        );
        assert_eq!(
            parse_tier0_command("!sysctl net.ipv4.ip_forward 1"),
            Some(Ok(Tier0Command::Tool(SysAdminTool::WriteSysctl {
                key: "net.ipv4.ip_forward".into(),
                value: "1".into()
            })))
        );
        assert_eq!(
            parse_tier0_command("!kill 42"),
            Some(Ok(Tier0Command::Tool(SysAdminTool::KillProcess {
                pid: 42,
                signal: SignalKind::SIGTERM
            })))
        );
        assert_eq!(
            parse_tier0_command("!kill 42 SIGKILL"),
            Some(Ok(Tier0Command::Tool(SysAdminTool::KillProcess {
                pid: 42,
                signal: SignalKind::SIGKILL
            })))
        );
        assert_eq!(
            parse_tier0_command("!prove-noshell"),
            Some(Ok(Tier0Command::ProveNoShell))
        );
        assert_eq!(
            parse_tier0_command("!chaos memhog"),
            Some(Ok(Tier0Command::Chaos(ChaosKind::MemHog { megabytes: 64 })))
        );
        assert_eq!(
            parse_tier0_command("!chaos memhog 128"),
            Some(Ok(Tier0Command::Chaos(ChaosKind::MemHog { megabytes: 128 })))
        );
        assert_eq!(
            parse_tier0_command("!chaos netdrop"),
            Some(Ok(Tier0Command::Chaos(ChaosKind::NetDrop)))
        );
        assert_eq!(
            parse_tier0_command("!chaos stop"),
            Some(Ok(Tier0Command::Chaos(ChaosKind::StopAll)))
        );
        assert_eq!(
            parse_tier0_command("!auto"),
            Some(Ok(Tier0Command::Auto(AutoModeAction::Toggle)))
        );
        assert_eq!(
            parse_tier0_command("!auto on"),
            Some(Ok(Tier0Command::Auto(AutoModeAction::Set(true))))
        );
        assert_eq!(
            parse_tier0_command("!auto off"),
            Some(Ok(Tier0Command::Auto(AutoModeAction::Set(false))))
        );
        assert_eq!(
            parse_tier0_command("!events"),
            Some(Ok(Tier0Command::Events { limit: 10 }))
        );
        assert_eq!(
            parse_tier0_command("!events 3"),
            Some(Ok(Tier0Command::Events { limit: 3 }))
        );
        assert_eq!(
            parse_tier0_command("!model"),
            Some(Ok(Tier0Command::Model))
        );
        assert_eq!(
            parse_tier0_command("!model status"),
            Some(Ok(Tier0Command::ModelControl(ModelControlAction::Status)))
        );
        assert_eq!(
            parse_tier0_command("!model unload"),
            Some(Ok(Tier0Command::ModelControl(ModelControlAction::Unload)))
        );
        assert_eq!(
            parse_tier0_command("!model load"),
            Some(Ok(Tier0Command::ModelControl(ModelControlAction::Load)))
        );
        assert_eq!(
            parse_tier0_command("!bench"),
            Some(Ok(Tier0Command::Bench {
                opts: BenchOptions::default(),
                json: false,
            }))
        );
        assert_eq!(
            parse_tier0_command("!bench llm --json --quick --with-unload"),
            Some(Ok(Tier0Command::Bench {
                opts: BenchOptions {
                    scope: BenchScope::Llm,
                    iterations: 1,
                    disk_mib: 4,
                    measure_unload_delta: true,
                },
                json: true,
            }))
        );
        assert_eq!(
            parse_tier0_command("!reboot"),
            Some(Ok(Tier0Command::Shutdown(RebootMode::Restart)))
        );
        assert_eq!(
            parse_tier0_command("!poweroff"),
            Some(Ok(Tier0Command::Shutdown(RebootMode::PowerOff)))
        );
        assert_eq!(
            parse_tier0_command("!gpio set 17 high"),
            Some(Ok(Tier0Command::Tool(SysAdminTool::GpioWrite {
                chip: None,
                pin: 17,
                high: true,
            })))
        );
        assert_eq!(
            parse_tier0_command("!i2c read 1 0x76 0xD0 1"),
            Some(Ok(Tier0Command::Tool(SysAdminTool::I2cReadReg {
                bus: 1,
                addr: 0x76,
                reg: 0xD0,
                len: Some(1),
            })))
        );
        assert_eq!(
            parse_tier0_command("!script run --atomic fan-guard relay_pin=17"),
            Some(Ok(Tier0Command::Script(ScriptCliCommand::Run {
                target: "fan-guard".into(),
                args: vec!["relay_pin=17".into()],
                dry_run: false,
                atomic: true,
                yes: false,
                verbose: false,
            })))
        );
    }

    #[test]
    fn parses_pkg_svc_logs_run_cat_write_history_and_clear() {
        assert!(help_text().contains("Tier-0"));

        assert_eq!(
            parse_tier0_command("!pkg search darkhttpd"),
            Some(Ok(Tier0Command::Tool(SysAdminTool::SearchPackages {
                query: "darkhttpd".into()
            })))
        );
        assert_eq!(
            parse_tier0_command("!pkg list"),
            Some(Ok(Tier0Command::Tool(SysAdminTool::ListInstalledPackages)))
        );
        assert_eq!(
            parse_tier0_command("!pkg install caddy"),
            Some(Ok(Tier0Command::Tool(SysAdminTool::InstallPackage {
                name: "caddy".into()
            })))
        );
        assert_eq!(
            parse_tier0_command("!pkg remove caddy"),
            Some(Ok(Tier0Command::Tool(SysAdminTool::RemovePackage {
                name: "caddy".into()
            })))
        );

        assert_eq!(
            parse_tier0_command("!svc"),
            Some(Ok(Tier0Command::Tool(SysAdminTool::ListServices)))
        );
        assert_eq!(
            parse_tier0_command("!svc list"),
            Some(Ok(Tier0Command::Tool(SysAdminTool::ListServices)))
        );
        assert_eq!(
            parse_tier0_command("!svc start web"),
            Some(Ok(Tier0Command::Tool(SysAdminTool::ControlService {
                service: "web".into(),
                action: ServiceAction::Start
            })))
        );
        assert_eq!(
            parse_tier0_command("!svc stop web"),
            Some(Ok(Tier0Command::Tool(SysAdminTool::ControlService {
                service: "web".into(),
                action: ServiceAction::Stop
            })))
        );
        assert_eq!(
            parse_tier0_command("!svc restart web"),
            Some(Ok(Tier0Command::Tool(SysAdminTool::ControlService {
                service: "web".into(),
                action: ServiceAction::Restart
            })))
        );
        assert_eq!(
            parse_tier0_command("!svc add web darkhttpd --port 8080 -- /var/www --port 8080"),
            Some(Ok(Tier0Command::Tool(SysAdminTool::UpsertService {
                service: "web".into(),
                binary: "darkhttpd".into(),
                args: vec!["/var/www".into(), "--port".into(), "8080".into()],
                port: Some(8080),
            })))
        );
        assert_eq!(
            parse_tier0_command("!svc add redis redis-server"),
            Some(Ok(Tier0Command::Tool(SysAdminTool::UpsertService {
                service: "redis".into(),
                binary: "redis-server".into(),
                args: vec![],
                port: None,
            })))
        );

        assert_eq!(
            parse_tier0_command("!logs web"),
            Some(Ok(Tier0Command::Tool(SysAdminTool::ReadServiceLogs {
                service: "web".into(),
                lines: None,
                since_sec: None,
            })))
        );
        assert_eq!(
            parse_tier0_command("!logs web 25"),
            Some(Ok(Tier0Command::Tool(SysAdminTool::ReadServiceLogs {
                service: "web".into(),
                lines: Some(25),
                since_sec: None,
            })))
        );

        assert_eq!(
            parse_tier0_command("!run curl -I http://127.0.0.1:8080"),
            Some(Ok(Tier0Command::Tool(SysAdminTool::RunPackageBinary {
                binary: "curl".into(),
                args: vec!["-I".into(), "http://127.0.0.1:8080".into()],
            })))
        );

        assert_eq!(
            parse_tier0_command("!cat /var/www/index.html"),
            Some(Ok(Tier0Command::Tool(SysAdminTool::ReadConfigFile {
                file_path: "/var/www/index.html".into(),
            })))
        );
        assert_eq!(
            parse_tier0_command("!write /var/www/index.html <h1>Hello svc0-os</h1>"),
            Some(Ok(Tier0Command::Tool(SysAdminTool::WriteManagedFile {
                file_path: "/var/www/index.html".into(),
                content: "<h1>Hello svc0-os</h1>".into(),
            })))
        );

        assert_eq!(
            parse_tier0_command("!history"),
            Some(Ok(Tier0Command::History))
        );
        assert_eq!(
            parse_tier0_command("!clear"),
            Some(Ok(Tier0Command::Clear))
        );
    }

    #[test]
    fn rejects_malformed_tier0_commands() {
        assert_eq!(
            parse_tier0_command("!unknown"),
            Some(Ok(Tier0Command::DynamicAlias {
                alias: "!unknown".into(),
                rest: String::new(),
            }))
        );
        assert!(matches!(parse_tier0_command("!"), Some(Err(_))));
        assert!(matches!(parse_tier0_command("!UNKNOWN"), Some(Err(_))));
        assert!(matches!(parse_tier0_command("!ps 0"), Some(Err(_))));
        assert!(matches!(parse_tier0_command("!ps abc"), Some(Err(_))));
        assert!(matches!(parse_tier0_command("!gov turbo"), Some(Err(_))));
        assert!(matches!(parse_tier0_command("!link eth0"), Some(Err(_))));
        assert!(matches!(parse_tier0_command("!link eth0 sideways"), Some(Err(_))));
        assert!(matches!(parse_tier0_command("!link eth0 up badmtu"), Some(Err(_))));
        assert!(matches!(parse_tier0_command("!sysctl"), Some(Err(_))));
        assert!(matches!(parse_tier0_command("!sysctl keyonly="), Some(Err(_))));
        assert!(matches!(parse_tier0_command("!kill"), Some(Err(_))));
        assert!(matches!(parse_tier0_command("!kill abc"), Some(Err(_))));
        assert!(matches!(parse_tier0_command("!kill 42 SIGUSR1"), Some(Err(_))));
        assert!(matches!(parse_tier0_command("!chaos"), Some(Err(_))));
        assert!(matches!(parse_tier0_command("!chaos memhog 0"), Some(Err(_))));
        assert!(matches!(parse_tier0_command("!auto maybe"), Some(Err(_))));
        assert!(matches!(parse_tier0_command("!ping extra"), Some(Err(_))));
        assert!(matches!(parse_tier0_command("!pkg"), Some(Err(_))));
        assert!(matches!(parse_tier0_command("!pkg search"), Some(Err(_))));
        assert!(matches!(parse_tier0_command("!pkg install"), Some(Err(_))));
        assert!(matches!(parse_tier0_command("!pkg remove"), Some(Err(_))));
        assert!(matches!(parse_tier0_command("!pkg upgrade foo"), Some(Err(_))));
        assert!(matches!(parse_tier0_command("!svc start"), Some(Err(_))));
        assert!(matches!(parse_tier0_command("!svc add onlyone"), Some(Err(_))));
        assert!(matches!(
            parse_tier0_command("!svc add web darkhttpd --port notanum"),
            Some(Err(_))
        ));
        assert!(matches!(parse_tier0_command("!logs"), Some(Err(_))));
        assert!(matches!(parse_tier0_command("!logs web 0"), Some(Err(_))));
        assert!(matches!(parse_tier0_command("!run"), Some(Err(_))));
        assert!(matches!(parse_tier0_command("!cat"), Some(Err(_))));
        assert!(matches!(parse_tier0_command("!cat a b"), Some(Err(_))));
        assert!(matches!(parse_tier0_command("!write /etc/app.conf"), Some(Err(_))));
        assert!(matches!(parse_tier0_command("!history extra"), Some(Err(_))));
        assert!(matches!(parse_tier0_command("!clear extra"), Some(Err(_))));
        assert!(matches!(parse_tier0_command("!plugin bogus"), Some(Err(_))));
        assert!(matches!(parse_tier0_command("!plugin list --bogus"), Some(Err(_))));
        assert!(matches!(parse_tier0_command("!plugin info"), Some(Err(_))));
        assert!(matches!(parse_tier0_command("!plugin call"), Some(Err(_))));
    }

    #[test]
    fn parses_plugin_cli_and_dynamic_tier0_aliases() {
        use abi_contract::PluginValue;

        assert!(help_text().contains("!plugin"));
        assert_eq!(
            parse_tier0_command("!plugin"),
            Some(Ok(Tier0Command::Plugin(PluginCliCommand::List {
                filter: PluginFilter::All
            })))
        );
        assert_eq!(
            parse_tier0_command("!plugin list --core"),
            Some(Ok(Tier0Command::Plugin(PluginCliCommand::List {
                filter: PluginFilter::Core
            })))
        );
        assert_eq!(
            parse_tier0_command("!plugin list --pkg"),
            Some(Ok(Tier0Command::Plugin(PluginCliCommand::List {
                filter: PluginFilter::Package
            })))
        );
        assert_eq!(
            parse_tier0_command("!plugin info get_memory_stats"),
            Some(Ok(Tier0Command::Plugin(PluginCliCommand::Info {
                name: "get_memory_stats".into()
            })))
        );
        assert_eq!(
            parse_tier0_command("!plugin enable ntp_sync"),
            Some(Ok(Tier0Command::Plugin(PluginCliCommand::Enable {
                name: "ntp_sync".into()
            })))
        );
        assert_eq!(
            parse_tier0_command("!plugin disable ntp_sync"),
            Some(Ok(Tier0Command::Plugin(PluginCliCommand::Disable {
                name: "ntp_sync".into()
            })))
        );
        assert_eq!(
            parse_tier0_command("!plugin reload"),
            Some(Ok(Tier0Command::Plugin(PluginCliCommand::Reload)))
        );

        let parsed_call = parse_tier0_command(
            r#"!plugin call ntp_sync msg="hello world" args=["a","b"] burst=true retries=42 iface=eth0"#,
        );
        match parsed_call {
            Some(Ok(Tier0Command::Plugin(PluginCliCommand::Call { call }))) => {
                assert_eq!(call.name, "ntp_sync");
                assert_eq!(
                    call.args.get("msg"),
                    Some(&PluginValue::Str("hello world".into()))
                );
                assert_eq!(
                    call.args.get("args"),
                    Some(&PluginValue::StrList(vec!["a".into(), "b".into()]))
                );
                assert_eq!(call.args.get("burst"), Some(&PluginValue::Bool(true)));
                assert_eq!(call.args.get("retries"), Some(&PluginValue::Uint(42)));
                assert_eq!(call.args.get("iface"), Some(&PluginValue::Str("eth0".into())));
            }
            other => panic!("unexpected parse result: {other:?}"),
        }

        assert_eq!(
            parse_tier0_command("!ntp pool.ntp.org"),
            Some(Ok(Tier0Command::DynamicAlias {
                alias: "!ntp".into(),
                rest: "pool.ntp.org".into(),
            }))
        );
    }

    #[test]
    fn parses_each_iterator_tier0_commands() {
        use abi_contract::{FilterOp, ForEachAction, ToolSafetyClass};

        assert!(help_text().contains("!each"));
        let list_cmd = parse_tier0_command("!each processes name prefix svc list");
        match list_cmd {
            Some(Ok(Tier0Command::Tool(SysAdminTool::ForEach(spec)))) => {
                assert_eq!(spec.source, "processes");
                assert_eq!(spec.field, "name");
                assert_eq!(spec.op, FilterOp::Prefix);
                assert_eq!(spec.val, "svc");
                assert_eq!(spec.action, ForEachAction::List);
                assert_eq!(spec.safety, ToolSafetyClass::ReadOnly);
            }
            other => panic!("unexpected list !each result: {other:?}"),
        }

        let kill_cmd =
            parse_tier0_command(r#"!each processes name suffix "-worker" kill_process signal=SIGTERM"#);
        match kill_cmd {
            Some(Ok(Tier0Command::Tool(SysAdminTool::ForEach(spec)))) => {
                assert_eq!(spec.source, "processes");
                assert_eq!(spec.op, FilterOp::Suffix);
                assert_eq!(spec.val, "-worker");
                assert_eq!(spec.action_name(), "kill_process");
                assert_eq!(spec.safety, ToolSafetyClass::Destructive);
            }
            other => panic!("unexpected kill !each result: {other:?}"),
        }

        let svc_cmd = parse_tier0_command("!each services state eq crashed control_service action=restart");
        match svc_cmd {
            Some(Ok(Tier0Command::Tool(SysAdminTool::ForEach(spec)))) => {
                assert_eq!(spec.source, "services");
                assert_eq!(spec.safety, ToolSafetyClass::Reversible);
            }
            other => panic!("unexpected svc !each result: {other:?}"),
        }

        // Reject invalid field, recursive for_each, or bound parameter override
        assert!(matches!(
            parse_tier0_command("!each processes bogus eq foo list"),
            Some(Err(_))
        ));
        assert!(matches!(
            parse_tier0_command("!each processes name eq foo kill_process pid=42 signal=SIGTERM"),
            Some(Err(_))
        ));
    }
}

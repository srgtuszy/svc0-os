//! Tier-0 fast-path `!` command parser (`< 0.1 ms`, zero LLM involvement).

use abi_contract::{
    ChaosKind, CpuGovernor, MAX_PROCESS_ROWS, RebootMode, SignalKind, SysAdminTool,
};

/// Action requested by `!auto [on|off]`.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum AutoModeAction {
    Toggle,
    Set(bool),
}

/// Parsed Tier-0 command dispatched directly in-process without LLM inference.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum Tier0Command {
    Help,
    Ping,
    Tool(SysAdminTool),
    ProveNoShell,
    Chaos(ChaosKind),
    Auto(AutoModeAction),
    Events { limit: usize },
    Model,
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
        "!kmsg" => parse_optional_usize(cmd, rest)
            .map(|lines| Tier0Command::Tool(SysAdminTool::ReadKernelLogs { lines })),
        "!hw" => expect_no_args(
            cmd,
            rest,
            Tier0Command::Tool(SysAdminTool::GetHardwareTelemetry),
        ),
        "!gov" => parse_gov(rest).map(Tier0Command::Tool),
        "!link" => parse_link(rest).map(Tier0Command::Tool),
        "!sysctl" => parse_sysctl(rest).map(Tier0Command::Tool),
        "!kill" => parse_kill(rest).map(Tier0Command::Tool),
        "!prove-noshell" => expect_no_args(cmd, rest, Tier0Command::ProveNoShell),
        "!chaos" => parse_chaos(rest).map(Tier0Command::Chaos),
        "!auto" => parse_auto(rest).map(Tier0Command::Auto),
        "!events" => parse_optional_usize(cmd, rest)
            .map(|limit| Tier0Command::Events { limit: limit.unwrap_or(10) }),
        "!model" => expect_no_args(cmd, rest, Tier0Command::Model),
        "!reboot" => expect_no_args(cmd, rest, Tier0Command::Shutdown(RebootMode::Restart)),
        "!poweroff" => expect_no_args(cmd, rest, Tier0Command::Shutdown(RebootMode::PowerOff)),
        other => Err(format!("unknown Tier-0 command '{other}' (try !help)")),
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
        "  !prove-noshell                      Prove execve('/bin/sh') -> EPERM\n",
        "  !chaos <memhog [mb]|netdrop|stop>   Inject/stop synthetic kernel faults\n",
        "  !auto [on|off]                      Toggle auto-approval for destructive tools\n",
        "  !events [limit]                     Show recent kernel reflex events\n",
        "  !model                              Show loaded Gemma runtime info\n",
        "  !reboot | !poweroff                 Sync and reboot/power off\n",
        "Tier-1 agent path:\n",
        "  Enter plain English (e.g. 'what is eating RAM?') to invoke constrained Gemma.\n",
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
        return Err(format!("count for {cmd} must be >= 1"));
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
                    return Err("!chaos memhog megabytes must be in 1..=2048".to_string());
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
                lines: None
            })))
        );
        assert_eq!(
            parse_tier0_command("!kmsg 12"),
            Some(Ok(Tier0Command::Tool(SysAdminTool::ReadKernelLogs {
                lines: Some(12)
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
            parse_tier0_command("!reboot"),
            Some(Ok(Tier0Command::Shutdown(RebootMode::Restart)))
        );
        assert_eq!(
            parse_tier0_command("!poweroff"),
            Some(Ok(Tier0Command::Shutdown(RebootMode::PowerOff)))
        );
    }

    #[test]
    fn rejects_malformed_tier0_commands() {
        assert!(matches!(parse_tier0_command("!unknown"), Some(Err(_))));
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
    }
}

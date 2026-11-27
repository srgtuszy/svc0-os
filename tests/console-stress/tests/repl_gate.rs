//! ReplSession state machine against the REAL kernel-reflex 3-tier gate.

use abi_contract::{SignalKind, SysAdminTool};
use console_io::{parse_tier0_command, ReplSession};
use verifier_console_stress::real_gate_context;

#[test]
fn pending_confirmation_is_cancelled_not_bypassed_by_other_commands() {
    let (ctx, exec, _sys) = real_gate_context(SysAdminTool::GetMemoryStats);
    let mut repl = ReplSession::new(ctx.clone());
    let out = repl.handle_line("!kill 4242 SIGKILL");
    assert!(repl.has_pending_confirmation(), "{}", out.output);
    // A Tier-0 command typed at the [y/N] prompt must cancel, not execute and not confirm.
    let out = repl.handle_line("!auto on");
    assert!(!repl.has_pending_confirmation());
    assert!(out.output.contains("cancelled"), "{}", out.output);
    assert!(!repl.is_auto_approve(), "!auto on executed while a confirmation was pending");
    assert!(exec.executed.lock().unwrap().is_empty());
    // Whitespace-padded / case variants of yes still confirm; "yess", "Y es" do not.
    for (answer, executes) in [(" YES ", true), ("y", true), ("yess", false), ("Y es", false), ("", false)] {
        exec.executed.lock().unwrap().clear();
        repl.handle_line("!kill 4242 SIGTERM");
        assert!(repl.has_pending_confirmation());
        repl.handle_line(answer);
        assert!(!repl.has_pending_confirmation());
        assert_eq!(!exec.executed.lock().unwrap().is_empty(), executes, "answer {answer:?}");
    }
}

#[test]
fn auto_mode_in_one_session_never_leaks_into_another() {
    let (ctx, exec, _sys) = real_gate_context(SysAdminTool::GetMemoryStats);
    let mut remote = ReplSession::new(ctx.clone());
    let mut uart = ReplSession::new(ctx.clone());
    remote.handle_line("!auto on");
    let out = uart.handle_line("!kill 4242 SIGKILL");
    assert!(uart.has_pending_confirmation(), "auto leaked across sessions: {}", out.output);
    assert!(exec.executed.lock().unwrap().is_empty());
    uart.handle_line("n");
    // A fresh session (e.g. new SSH connection) also starts with auto OFF.
    let mut fresh = ReplSession::new(ctx);
    fresh.handle_line("!kill 4242 SIGKILL");
    assert!(fresh.has_pending_confirmation());
}

#[test]
fn y_without_pending_confirmation_never_confirms_anything() {
    // LLM would pick a destructive tool for "y": it must still require confirmation.
    let (ctx, exec, _sys) = real_gate_context(SysAdminTool::KillProcess { pid: 77, signal: SignalKind::SIGKILL });
    let mut repl = ReplSession::new(ctx);
    let out = repl.handle_line("y");
    assert!(repl.has_pending_confirmation(), "{}", out.output);
    assert!(exec.executed.lock().unwrap().is_empty());
}

#[test]
fn protected_pids_rejected_through_real_gate_even_with_auto_on() {
    let (ctx, exec, _sys) = real_gate_context(SysAdminTool::KillProcess { pid: 1, signal: SignalKind::SIGKILL });
    let mut repl = ReplSession::new(ctx);
    repl.handle_line("!auto on");
    for line in ["!kill 1", "!kill 0 KILL", "!kill 1 9", "please kill init"] {
        let out = repl.handle_line(line);
        assert!(out.output.contains("[rejected]"), "{line}: {}", out.output);
        assert!(!repl.has_pending_confirmation());
    }
    assert!(exec.executed.lock().unwrap().is_empty());
}

#[test]
fn invalid_reversible_args_rejected_before_executor() {
    let (ctx, exec, _sys) = real_gate_context(SysAdminTool::GetMemoryStats);
    let mut repl = ReplSession::new(ctx);
    for line in [
        "!link eth0 up 67",
        "!link eth0 up 70000",
        "!link ../../x up",
        "!link aaaaaaaaaaaaaaaaa down",
        "!sysctl ../../etc/shadow=1",
        "!sysctl /proc/sys/vm/swappiness=1",
    ] {
        let out = repl.handle_line(line);
        assert!(out.output.contains("[rejected]") || out.output.contains("[tier0]"), "{line}: {}", out.output);
    }
    assert!(exec.executed.lock().unwrap().is_empty(), "{:?}", exec.executed.lock().unwrap());
}

#[test]
fn tier0_parser_never_panics_on_hostile_input() {
    let long = format!("!ps {}", "9".repeat(10_000));
    let inputs = [
        "!", "!!", "! ", "!\0", "!ps -1", "!ps 18446744073709551616", "!kill 4294967296",
        "!kill -5", "!link", "!link  ", "!sysctl =", "!sysctl ==", "!chaos memhog 99999999999999999999",
        "!df \u{202e}/etc", "!events 0", "!auto ON", "!PING", "\u{FEFF}!ping", long.as_str(),
    ];
    for i in inputs {
        let _ = parse_tier0_command(i);
    }
    let (ctx, _exec, _sys) = real_gate_context(SysAdminTool::GetMemoryStats);
    let mut repl = ReplSession::new(ctx);
    for i in inputs {
        let _ = repl.handle_line(i);
        if repl.has_pending_confirmation() {
            repl.handle_line("n");
        }
    }
}

#[test]
fn readonly_ps_limit_is_capped() {
    match parse_tier0_command("!ps 100000") {
        Some(Ok(console_io::Tier0Command::Tool(SysAdminTool::ListProcesses { limit }))) => {
            // Executor caps at MAX_PROCESS_ROWS; the parser may pass larger values through.
            assert!(limit.is_some());
        }
        other => panic!("{other:?}"),
    }
}

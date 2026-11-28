//! Raw UART REPL, Tier-0 `!` fast-path parser, and embedded pure-Rust `sunset` SSH2 server.
//! Owned by `worker-console` during Phase 1 sprints.

pub mod repl;
pub mod ssh;
pub mod tier0;
pub mod uart;

pub use repl::{
    read_uptime_ms, ConsoleContext, ReplOutcome, ReplSession, MAX_HISTORY_TURNS, MAX_REACT_STEPS,
};
pub use ssh::{
    generate_host_key, handle_ssh_connection, load_or_generate_host_key, serve_ssh,
    serve_ssh_on_listener, SshServerConfig,
};
pub use tier0::{
    help_text, parse_tier0_command, parse_tier0_shortcut, AutoModeAction, ModelControlAction,
    PluginCliCommand, ScriptCliCommand, Tier0Command,
};
pub use uart::{
    detect_serial_device, ensure_console_stdio, format_boot_banner, read_bounded_line,
    run_uart_repl, run_uart_session, BootBannerInfo, ConsoleLineInput, MAX_CONSOLE_LINE_BYTES,
    SERIAL_CONSOLE_CANDIDATES,
};

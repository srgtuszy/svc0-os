use abi_contract::{
    ParamType, PluginSpec, StringConstraint, ToolSafetyClass, MAX_BINARY_ARGS, MAX_LOG_SINCE_SEC,
    MAX_SERVICE_LOG_LINES,
};

use super::{core_spec, param};

pub fn specs() -> Vec<PluginSpec> {
    vec![
        core_spec(
            "services",
            "list_services",
            "List supervised cgroup v2 services, PIDs, ports, and states",
            &[
                "svc", "svcs", "units", "service", "services", "daemon", "daemons", "supervisor",
                "cgroup", "status", "running", "server", "port",
            ],
            ToolSafetyClass::ReadOnly,
            Vec::new(),
            None,
            2_000,
        ),
        core_spec(
            "services",
            "read_service_logs",
            "Read ring-buffered stdout and stderr lines for a supervised service",
            &[
                "logs", "log", "svc", "service", "stdout", "stderr", "output", "tail",
                "journal", "debug", "error", "since", "ago", "minute", "minutes", "recent",
                "seconds",
            ],
            ToolSafetyClass::ReadOnly,
            vec![
                param(
                    "service",
                    ParamType::Str {
                        constraint: StringConstraint::Identifier {
                            max_len: 32,
                            allow_dot_plus: false,
                            exclude_shells: false,
                            require_alpha_start: true,
                        },
                    },
                    true,
                    "Supervised service name",
                ),
                param(
                    "lines",
                    ParamType::Uint {
                        min: 1,
                        max: MAX_SERVICE_LOG_LINES as u64,
                    },
                    false,
                    "Max log lines to return (1..=40)",
                ),
                param(
                    "since_sec",
                    ParamType::Uint {
                        min: 1,
                        max: u64::from(MAX_LOG_SINCE_SEC),
                    },
                    false,
                    "Optional lookback window in seconds (1..=86400)",
                ),
            ],
            Some("!logs"),
            2_000,
        ),
        core_spec(
            "services",
            "upsert_service",
            "Create or update a supervised service in a cgroup v2 slice and start it",
            &[
                "svc", "service", "daemon", "upsert", "create", "add", "register", "serve",
                "server", "web", "http", "port", "cgroup",
            ],
            ToolSafetyClass::Reversible,
            vec![
                param(
                    "service",
                    ParamType::Str {
                        constraint: StringConstraint::Identifier {
                            max_len: 32,
                            allow_dot_plus: false,
                            exclude_shells: false,
                            require_alpha_start: true,
                        },
                    },
                    true,
                    "Service identifier",
                ),
                param(
                    "binary",
                    ParamType::Str {
                        constraint: StringConstraint::Identifier {
                            max_len: 32,
                            allow_dot_plus: true,
                            exclude_shells: true,
                            require_alpha_start: false,
                        },
                    },
                    true,
                    "Installed non-shell executable name",
                ),
                param(
                    "args",
                    ParamType::StrList {
                        max_items: MAX_BINARY_ARGS as u8,
                        item: StringConstraint::SafeToken { max_len: 512 },
                    },
                    false,
                    "CLI arguments (max 8)",
                ),
                param(
                    "port",
                    ParamType::Uint {
                        min: 1,
                        max: 65_535,
                    },
                    false,
                    "Optional TCP health-probe port (1..=65535)",
                ),
            ],
            None,
            8_000,
        ),
        core_spec(
            "services",
            "control_service",
            "Start, stop, or restart a supervised background service",
            &[
                "svc", "service", "start", "stop", "restart", "reload", "daemon", "control",
                "bounce",
            ],
            ToolSafetyClass::Reversible,
            vec![
                param(
                    "service",
                    ParamType::Str {
                        constraint: StringConstraint::Identifier {
                            max_len: 32,
                            allow_dot_plus: false,
                            exclude_shells: false,
                            require_alpha_start: true,
                        },
                    },
                    true,
                    "Supervised service name",
                ),
                param(
                    "action",
                    ParamType::Enum {
                        values: vec!["start".into(), "stop".into(), "restart".into()],
                    },
                    true,
                    "Service lifecycle action",
                ),
            ],
            None,
            8_000,
        ),
        core_spec(
            "services",
            "run_package_binary",
            "Execute a verified installed package binary directly via execve argv",
            &[
                "run", "exec", "binary", "cli", "command", "tool", "invoke", "git", "curl",
                "python3", "package",
            ],
            ToolSafetyClass::Destructive,
            vec![
                param(
                    "binary",
                    ParamType::Str {
                        constraint: StringConstraint::Identifier {
                            max_len: 32,
                            allow_dot_plus: true,
                            exclude_shells: true,
                            require_alpha_start: false,
                        },
                    },
                    true,
                    "Non-shell executable name",
                ),
                param(
                    "args",
                    ParamType::StrList {
                        max_items: MAX_BINARY_ARGS as u8,
                        item: StringConstraint::SafeToken { max_len: 512 },
                    },
                    false,
                    "CLI arguments (max 8)",
                ),
            ],
            Some("!run"),
            10_000,
        ),
    ]
}

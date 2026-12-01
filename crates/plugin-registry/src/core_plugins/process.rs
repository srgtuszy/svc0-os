use abi_contract::{ParamType, PluginSpec, ToolSafetyClass, MAX_PROCESS_ROWS};

use super::{core_spec, param};

pub fn specs() -> Vec<PluginSpec> {
    vec![
        core_spec(
            "process",
            "list_processes",
            "List top processes sorted descending by RSS memory",
            &[
                "ps", "top", "htop", "proc", "procs", "process", "processes", "running", "list",
                "jobs", "pid", "rss", "oom", "hog", "task", "tasks", "cpu", "memory", "age",
                "spawned", "recent", "young", "minute", "minutes", "ago",
            ],
            ToolSafetyClass::ReadOnly,
            vec![param(
                "limit",
                ParamType::Uint {
                    min: 1,
                    max: MAX_PROCESS_ROWS as u64,
                },
                false,
                "Max process rows to return (1..=15)",
            )],
            Some("!ps"),
            2_000,
        ),
        core_spec(
            "process",
            "kill_process",
            "Send SIGTERM or SIGKILL to a process (PID <= 1 blocked)",
            &[
                "kill", "pkill", "signal", "sigterm", "sigkill", "terminate", "stop", "pid",
                "process", "oom", "hog", "hang", "age", "spawned", "recent", "young", "minute",
                "minutes", "ago",
            ],
            ToolSafetyClass::Destructive,
            vec![
                param(
                    "pid",
                    ParamType::Uint {
                        min: 2,
                        max: 999_999_999,
                    },
                    true,
                    "Target PID (>= 2)",
                ),
                param(
                    "signal",
                    ParamType::Enum {
                        values: vec!["SIGTERM".into(), "SIGKILL".into()],
                    },
                    true,
                    "POSIX signal to deliver",
                ),
            ],
            Some("!kill"),
            2_000,
        ),
        core_spec(
            "process",
            "system_reboot",
            "Sync filesystems and cleanly power off or restart",
            &[
                "reboot", "poweroff", "shutdown", "halt", "restart", "reset", "boot", "system",
            ],
            ToolSafetyClass::Destructive,
            vec![param(
                "mode",
                ParamType::Enum {
                    values: vec!["power_off".into(), "restart".into()],
                },
                true,
                "Shutdown action",
            )],
            Some("!reboot"),
            5_000,
        ),
    ]
}

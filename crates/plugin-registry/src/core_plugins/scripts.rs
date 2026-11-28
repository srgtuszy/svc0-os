use abi_contract::{ParamType, PluginSpec, StringConstraint, ToolSafetyClass, MAX_BINARY_ARGS};

use super::{core_spec, param};

pub fn specs() -> Vec<PluginSpec> {
    vec![
        core_spec(
            "scripts",
            "list_scripts",
            "List .svc0 automation scripts in /data/scripts, /etc/svc0/scripts, /boot",
            &[
                "script", "scripts", "svc0", "automation", "cron", "trigger", "macro", "list",
                "workflow", "fan",
            ],
            ToolSafetyClass::ReadOnly,
            Vec::new(),
            None,
            2_000,
        ),
        core_spec(
            "scripts",
            "run_script",
            "Execute a .svc0 automation script with optional key=value arguments",
            &[
                "script", "scripts", "svc0", "run", "execute", "automation", "cron", "workflow",
                "fan", "macro",
            ],
            ToolSafetyClass::ReadOnly,
            vec![
                param(
                    "script",
                    ParamType::Str {
                        constraint: StringConstraint::ScriptTarget,
                    },
                    true,
                    "Script name or .svc0 path",
                ),
                param(
                    "args",
                    ParamType::StrList {
                        max_items: MAX_BINARY_ARGS as u8,
                        item: StringConstraint::SafeToken { max_len: 256 },
                    },
                    false,
                    "Optional key=value parameters (max 8)",
                ),
            ],
            None,
            15_000,
        ),
    ]
}

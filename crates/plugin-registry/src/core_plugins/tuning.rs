use abi_contract::{ParamType, PluginSpec, StringConstraint, ToolSafetyClass};

use super::{core_spec, param};

pub fn specs() -> Vec<PluginSpec> {
    vec![
        core_spec(
            "tuning",
            "set_cpu_governor",
            "Set Linux cpufreq scaling governor across online CPU cores",
            &[
                "gov", "governor", "cpufreq", "cpu", "performance", "schedutil", "powersave",
                "frequency", "clock", "power", "turbo", "scaling",
            ],
            ToolSafetyClass::Reversible,
            vec![param(
                "governor",
                ParamType::Enum {
                    values: vec![
                        "performance".into(),
                        "schedutil".into(),
                        "powersave".into(),
                    ],
                },
                true,
                "Target cpufreq scaling governor",
            )],
            Some("!gov"),
            3_000,
        ),
        core_spec(
            "tuning",
            "write_sysctl",
            "Write an allowlisted /proc/sys kernel parameter with rollback",
            &[
                "sysctl", "proc", "kernel", "tune", "tuning", "vm", "swappiness", "net",
                "ip_forward", "parameter", "knob",
            ],
            ToolSafetyClass::Reversible,
            vec![
                param(
                    "key",
                    ParamType::Str {
                        constraint: StringConstraint::SysctlKey,
                    },
                    true,
                    "Dotted sysctl key (e.g. vm.swappiness)",
                ),
                param(
                    "value",
                    ParamType::Str {
                        constraint: StringConstraint::SafeToken { max_len: 128 },
                    },
                    true,
                    "New sysctl value",
                ),
            ],
            Some("!sysctl"),
            3_000,
        ),
    ]
}

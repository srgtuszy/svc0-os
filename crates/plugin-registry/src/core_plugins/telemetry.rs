use abi_contract::{
    ParamType, PluginSpec, StringConstraint, ToolSafetyClass, MAX_KMSG_LINES, MAX_LOG_SINCE_SEC,
};

use super::{core_spec, param};

pub fn specs() -> Vec<PluginSpec> {
    vec![
        core_spec(
            "telemetry",
            "get_memory_stats",
            "Read free, available, cached, and anon RAM from /proc/meminfo",
            &[
                "mem", "ram", "memory", "free", "avail", "used", "stats", "meminfo", "oom", "swap",
                "cache", "slab", "anon", "available", "usage",
            ],
            ToolSafetyClass::ReadOnly,
            Vec::new(),
            Some("!mem"),
            1_000,
        ),
        core_spec(
            "telemetry",
            "get_disk_usage",
            "Query filesystem capacity and free space via statvfs",
            &[
                "df", "disk", "storage", "space", "filesystem", "mount", "statvfs", "capacity",
                "full", "ext4", "tmpfs", "data",
            ],
            ToolSafetyClass::ReadOnly,
            vec![param(
                "path",
                ParamType::Str {
                    constraint: StringConstraint::MountPath,
                },
                false,
                "Optional mount path such as /data",
            )],
            Some("!df"),
            2_000,
        ),
        core_spec(
            "telemetry",
            "get_psi_pressure",
            "Read cgroup v2 CPU, memory, and I/O PSI stall pressure",
            &[
                "psi", "pressure", "stall", "thrash", "contention", "cpu", "memory", "io",
                "bottleneck", "slow", "oom", "latency",
            ],
            ToolSafetyClass::ReadOnly,
            Vec::new(),
            Some("!psi"),
            1_000,
        ),
        core_spec(
            "telemetry",
            "read_kernel_logs",
            "Read recent Linux kernel ring-buffer messages from /dev/kmsg",
            &[
                "dmesg", "kmsg", "kernel", "log", "logs", "ring", "oom", "panic", "warn",
                "driver", "error", "boot", "since", "ago", "minute", "minutes", "recent",
                "seconds",
            ],
            ToolSafetyClass::ReadOnly,
            vec![
                param(
                    "lines",
                    ParamType::Uint {
                        min: 1,
                        max: MAX_KMSG_LINES as u64,
                    },
                    false,
                    "Max kmsg entries to return (1..=25)",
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
            Some("!kmsg"),
            2_000,
        ),
        core_spec(
            "telemetry",
            "get_hardware_telemetry",
            "Read CPU governor, online cores, thermals, and power rails",
            &[
                "hw", "hardware", "thermal", "temperature", "temp", "cpu", "cores", "arch",
                "rail", "voltage", "sensor", "ina3221", "fan", "throttle",
            ],
            ToolSafetyClass::ReadOnly,
            Vec::new(),
            Some("!hw"),
            2_000,
        ),
    ]
}

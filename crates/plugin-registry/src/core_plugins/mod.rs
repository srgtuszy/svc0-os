//! Modular specifications for all 44 built-in core `svc0-os` syscall tools.

pub mod ble;
pub mod files;
pub mod iot;
pub mod network;
pub mod packages;
pub mod process;
pub mod scripts;
pub mod services;
pub mod telemetry;
pub mod tuning;

use abi_contract::{
    builtin_core_bind, builtin_iterable_source, IterableSourceSpec, ParamType, PluginExecSpec,
    PluginParamSpec, PluginSource, PluginSpec, ToolSafetyClass,
};

fn core_iterable_source(plugin_name: &str) -> Option<IterableSourceSpec> {
    let source_id = match plugin_name {
        "list_processes" => "processes",
        "list_services" => "services",
        "list_installed_packages" => "packages",
        "list_net_interfaces" => "net_interfaces",
        "ble_status" => "ble_bonds",
        "list_scripts" => "scripts",
        _ => return None,
    };
    builtin_iterable_source(source_id)
}

/// Return all 44 built-in core `svc0-os` tool plugins as [`PluginSpec`]s.
pub fn core_plugin_specs() -> Vec<PluginSpec> {
    let mut specs = Vec::with_capacity(44);
    specs.extend(process::specs());
    specs.extend(telemetry::specs());
    specs.extend(network::specs());
    specs.extend(tuning::specs());
    specs.extend(packages::specs());
    specs.extend(services::specs());
    specs.extend(files::specs());
    specs.extend(iot::specs());
    specs.extend(ble::specs());
    specs.extend(scripts::specs());
    specs
}

/// Returns `true` if `name` is one of the 44 compiled-in core plugin names.
pub fn is_core_plugin_name(name: &str) -> bool {
    CORE_PLUGIN_NAMES.contains(&name)
}

pub(crate) const CORE_PLUGIN_NAMES: &[&str] = &[
    "list_processes",
    "kill_process",
    "system_reboot",
    "get_memory_stats",
    "get_disk_usage",
    "get_psi_pressure",
    "read_kernel_logs",
    "get_hardware_telemetry",
    "list_net_interfaces",
    "set_link_state",
    "get_wifi_status",
    "scan_wifi_networks",
    "connect_wifi",
    "set_cpu_governor",
    "write_sysctl",
    "search_packages",
    "list_installed_packages",
    "install_package",
    "remove_package",
    "list_services",
    "read_service_logs",
    "upsert_service",
    "control_service",
    "run_package_binary",
    "read_config_file",
    "write_managed_file",
    "gpio_info",
    "gpio_read",
    "gpio_write",
    "i2c_scan",
    "i2c_read_reg",
    "i2c_write_reg",
    "ble_status",
    "ble_configure_adapter",
    "ble_scan",
    "ble_configure_advertising",
    "ble_pair_device",
    "ble_unpair_device",
    "ble_gatt_inspect",
    "ble_gatt_read",
    "ble_gatt_write",
    "ble_configure_gatt_server",
    "list_scripts",
    "run_script",
];

pub(crate) fn core_spec(
    category: &str,
    name: &str,
    summary: &str,
    keywords: &[&str],
    safety: ToolSafetyClass,
    params: Vec<PluginParamSpec>,
    tier0_alias: Option<&str>,
    timeout_ms: u64,
) -> PluginSpec {
    PluginSpec {
        name: name.to_string(),
        summary: summary.to_string(),
        keywords: keywords.iter().map(|k| (*k).to_string()).collect(),
        safety,
        params,
        tier0_alias: tier0_alias.map(str::to_string),
        timeout_ms,
        enabled: true,
        source: PluginSource::Core {
            category: category.to_string(),
        },
        exec: PluginExecSpec::CoreInProcess,
        iterable_source: core_iterable_source(name),
        iterable_bind: builtin_core_bind(name),
    }
}

pub(crate) fn param(name: &str, ty: ParamType, required: bool, description: &str) -> PluginParamSpec {
    PluginParamSpec {
        name: name.to_string(),
        ty,
        required,
        description: description.to_string(),
    }
}

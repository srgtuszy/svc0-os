use abi_contract::{ParamType, PluginSpec, StringConstraint, ToolSafetyClass};

use super::{core_spec, param};

pub fn specs() -> Vec<PluginSpec> {
    vec![
        core_spec(
            "network",
            "list_net_interfaces",
            "List network interfaces, link states, MTU, and IPv4 addresses",
            &[
                "net", "network", "ip", "ips", "ifconfig", "addr", "interface", "interfaces",
                "nics", "links", "eth", "eth0", "wlan", "wg", "lo", "mtu", "link", "rx", "tx",
                "nic",
            ],
            ToolSafetyClass::ReadOnly,
            Vec::new(),
            Some("!net"),
            2_000,
        ),
        core_spec(
            "network",
            "set_link_state",
            "Bring a network interface up/down or update MTU via rtnetlink",
            &[
                "link", "iface", "interface", "eth0", "up", "down", "mtu", "rtnetlink",
                "network", "bring", "enable", "disable", "ip",
            ],
            ToolSafetyClass::Reversible,
            vec![
                param(
                    "iface",
                    ParamType::Str {
                        constraint: StringConstraint::InterfaceName,
                    },
                    true,
                    "Network interface name (e.g. eth0)",
                ),
                param("up", ParamType::Bool, true, "Bring interface up (true) or down"),
                param(
                    "mtu",
                    ParamType::Uint {
                        min: 68,
                        max: 65_535,
                    },
                    false,
                    "Optional MTU (68..=65535)",
                ),
            ],
            Some("!link"),
            5_000,
        ),
        core_spec(
            "network",
            "get_wifi_status",
            "Read wlan0 wireless association, SSID, signal dBm, and IP",
            &[
                "wifi", "wlan", "wlan0", "wireless", "ssid", "signal", "wpa", "dbm", "status",
                "connected",
            ],
            ToolSafetyClass::ReadOnly,
            Vec::new(),
            None,
            2_000,
        ),
        core_spec(
            "network",
            "scan_wifi_networks",
            "Scan nearby 2.4/5 GHz Wi-Fi SSIDs sorted by signal strength",
            &[
                "wifi", "wlan", "wlan0", "scan", "ssid", "wireless", "aps", "networks", "iw",
                "signal",
            ],
            ToolSafetyClass::ReadOnly,
            Vec::new(),
            None,
            8_000,
        ),
        core_spec(
            "network",
            "connect_wifi",
            "Connect wlan0 to a WPA2/WPA3-PSK or open Wi-Fi network",
            &[
                "wifi", "wlan", "wlan0", "connect", "join", "ap", "ssid", "psk", "pass", "key",
                "open", "network", "password", "wpa", "wpa_supplicant", "wireless",
            ],
            ToolSafetyClass::Reversible,
            vec![
                param(
                    "ssid",
                    ParamType::Str {
                        constraint: StringConstraint::PrintableAscii {
                            min_len: 1,
                            max_len: 32,
                        },
                    },
                    true,
                    "Target Wi-Fi SSID (1..=32 ASCII chars)",
                ),
                param(
                    "psk",
                    ParamType::Str {
                        constraint: StringConstraint::PrintableAscii {
                            min_len: 8,
                            max_len: 63,
                        },
                    },
                    false,
                    "Optional WPA2/WPA3 passphrase (8..=63 ASCII chars)",
                ),
            ],
            None,
            12_000,
        ),
    ]
}

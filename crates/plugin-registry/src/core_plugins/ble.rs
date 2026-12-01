use abi_contract::{ParamType, PluginSpec, StringConstraint, ToolSafetyClass};

use super::{core_spec, param};

fn addr_type_enum() -> ParamType {
    ParamType::Enum {
        values: vec!["public".into(), "random".into()],
    }
}

fn security_enum() -> ParamType {
    ParamType::Enum {
        values: vec!["low".into(), "medium".into(), "high".into(), "fips".into()],
    }
}

pub fn specs() -> Vec<PluginSpec> {
    vec![
        core_spec(
            "ble",
            "ble_status",
            "Inspect BLE controller status, security settings, advertisements, and bonds",
            &[
                "ble", "bluetooth", "hci", "hci0", "status", "adapter", "controller", "radio",
                "bonds", "le", "iot",
            ],
            ToolSafetyClass::ReadOnly,
            Vec::new(),
            None,
            3_000,
        ),
        core_spec(
            "ble",
            "ble_configure_adapter",
            "Configure BLE radio, Secure Connections, IO capability, privacy, and passkey",
            &[
                "ble", "bluetooth", "hci", "hci0", "adapter", "configure", "power", "powered",
                "on", "off", "enable", "disable", "radio", "name", "privacy", "rpa", "passkey",
                "sc", "bondable", "connectable",
            ],
            ToolSafetyClass::Reversible,
            vec![
                param("powered", ParamType::Bool, false, "Power BLE controller on or off"),
                param(
                    "name",
                    ParamType::Str {
                        constraint: StringConstraint::PrintableAscii {
                            min_len: 1,
                            max_len: 32,
                        },
                    },
                    false,
                    "Local BLE controller name (1..=32 printable ASCII)",
                ),
                param("connectable", ParamType::Bool, false, "Enable LE connectable mode"),
                param("bondable", ParamType::Bool, false, "Allow SMP bonding"),
                param(
                    "sc_mode",
                    ParamType::Enum {
                        values: vec!["off".into(), "on".into(), "only".into()],
                    },
                    false,
                    "LE Secure Connections mode (off|on|only)",
                ),
                param(
                    "io_cap",
                    ParamType::Enum {
                        values: vec![
                            "no_input_no_output".into(),
                            "display_only".into(),
                            "display_yes_no".into(),
                            "keyboard_only".into(),
                            "keyboard_display".into(),
                        ],
                    },
                    false,
                    "SMP pairing IO capability",
                ),
                param("privacy", ParamType::Bool, false, "Enable Resolvable Private Addresses"),
                param(
                    "passkey",
                    ParamType::Uint {
                        min: 0,
                        max: 999_999,
                    },
                    false,
                    "Fixed 6-digit SMP passkey (0..=999999)",
                ),
            ],
            None,
            5_000,
        ),
        core_spec(
            "ble",
            "ble_scan",
            "Scan nearby BLE devices and decode BTHome, RuuviTag, iBeacon, Eddystone",
            &[
                "ble", "bluetooth", "scan", "discover", "beacon", "bthome", "ruuvi", "ruuvitag",
                "ibeacon", "eddystone", "sensor", "thermometer", "rssi", "iot",
            ],
            ToolSafetyClass::ReadOnly,
            vec![
                param(
                    "duration_ms",
                    ParamType::Uint {
                        min: 100,
                        max: 30_000,
                    },
                    false,
                    "Scan duration in milliseconds (100..=30000)",
                ),
                param(
                    "filter",
                    ParamType::Str {
                        constraint: StringConstraint::PrintableAscii {
                            min_len: 1,
                            max_len: 48,
                        },
                    },
                    false,
                    "Optional name, MAC, or format substring filter",
                ),
                param(
                    "decode_iot",
                    ParamType::Bool,
                    false,
                    "Decode BTHome v2, MiThermometer, RuuviTag, iBeacon, Eddystone",
                ),
            ],
            None,
            15_000,
        ),
        core_spec(
            "ble",
            "ble_configure_advertising",
            "Configure or stop BLE advertising (IoT presets or custom AD LTV hex)",
            &[
                "ble", "bluetooth", "advertise", "advertising", "adv", "beacon", "bthome",
                "ibeacon", "eddystone", "broadcast", "tx", "ltv",
            ],
            ToolSafetyClass::Reversible,
            vec![
                param("enabled", ParamType::Bool, true, "Enable or stop advertising"),
                param(
                    "instance",
                    ParamType::Uint { min: 1, max: 5 },
                    false,
                    "Advertising instance slot (1..=5)",
                ),
                param(
                    "preset",
                    ParamType::Enum {
                        values: vec![
                            "custom".into(),
                            "bthome_telemetry".into(),
                            "ibeacon".into(),
                            "eddystone_url".into(),
                            "gatt_peripheral".into(),
                        ],
                    },
                    false,
                    "Advertising payload preset",
                ),
                param(
                    "raw_adv_hex",
                    ParamType::Str {
                        constraint: StringConstraint::BleAdLtvHex { allow_empty: false },
                    },
                    false,
                    "Custom Bluetooth Core Spec LTV advertising hex",
                ),
                param(
                    "raw_scan_rsp_hex",
                    ParamType::Str {
                        constraint: StringConstraint::BleAdLtvHex { allow_empty: true },
                    },
                    false,
                    "Optional LTV scan-response hex",
                ),
                param(
                    "beacon_target",
                    ParamType::Str {
                        constraint: StringConstraint::PrintableAscii {
                            min_len: 1,
                            max_len: 96,
                        },
                    },
                    false,
                    "URL or UUID:major:minor target for beacon presets",
                ),
                param(
                    "interval_ms",
                    ParamType::Uint {
                        min: 20,
                        max: 10_240,
                    },
                    false,
                    "Advertising interval in ms (20..=10240)",
                ),
                param(
                    "tx_power_dbm",
                    ParamType::Int { min: -40, max: 20 },
                    false,
                    "Transmit power in dBm (-40..=20)",
                ),
                param("connectable", ParamType::Bool, false, "Advertise as connectable"),
                param(
                    "raw_unchecked",
                    ParamType::Bool,
                    false,
                    "Bypass LTV framing validation for raw testing",
                ),
            ],
            None,
            5_000,
        ),
        core_spec(
            "ble",
            "ble_pair_device",
            "Initiate BLE SMP pairing and persistent LTK/IRK bonding with a peer",
            &[
                "ble", "bluetooth", "pair", "pairing", "bond", "bonding", "smp", "ltk", "irk",
                "passkey", "fips", "authenticate",
            ],
            ToolSafetyClass::Reversible,
            vec![
                param(
                    "bdaddr",
                    ParamType::Str {
                        constraint: StringConstraint::BleAddress,
                    },
                    true,
                    "Peer BLE MAC address (AA:BB:CC:DD:EE:FF)",
                ),
                param("addr_type", addr_type_enum(), false, "Peer LE address type (public|random)"),
                param(
                    "security",
                    security_enum(),
                    false,
                    "BT_SECURITY level (low|medium|high|fips)",
                ),
                param(
                    "passkey",
                    ParamType::Uint {
                        min: 0,
                        max: 999_999,
                    },
                    false,
                    "Optional 6-digit SMP passkey",
                ),
            ],
            None,
            10_000,
        ),
        core_spec(
            "ble",
            "ble_unpair_device",
            "Remove a BLE peer's SMP bond keys from controller and bond vault",
            &[
                "ble", "bluetooth", "unpair", "unbond", "forget", "remove", "bond", "keys", "smp",
            ],
            ToolSafetyClass::Destructive,
            vec![param(
                "bdaddr",
                ParamType::Str {
                    constraint: StringConstraint::BleAddress,
                },
                true,
                "Peer BLE MAC address (AA:BB:CC:DD:EE:FF)",
            )],
            None,
            5_000,
        ),
        core_spec(
            "ble",
            "ble_gatt_inspect",
            "Connect as BLE GATT Central and inspect remote services and characteristics",
            &[
                "ble", "bluetooth", "gatt", "att", "inspect", "discover", "services",
                "characteristics", "profile", "uuid", "handles",
            ],
            ToolSafetyClass::ReadOnly,
            vec![
                param(
                    "bdaddr",
                    ParamType::Str {
                        constraint: StringConstraint::BleAddress,
                    },
                    true,
                    "Peer BLE MAC address (AA:BB:CC:DD:EE:FF)",
                ),
                param("addr_type", addr_type_enum(), false, "Peer LE address type"),
                param("security", security_enum(), false, "BT_SECURITY level"),
            ],
            None,
            10_000,
        ),
        core_spec(
            "ble",
            "ble_gatt_read",
            "Read a remote BLE GATT characteristic by UUID, IoT alias, or ATT handle",
            &[
                "ble", "bluetooth", "gatt", "att", "read", "characteristic", "uuid", "handle",
                "battery", "temperature", "humidity", "sensor",
            ],
            ToolSafetyClass::ReadOnly,
            vec![
                param(
                    "bdaddr",
                    ParamType::Str {
                        constraint: StringConstraint::BleAddress,
                    },
                    true,
                    "Peer BLE MAC address (AA:BB:CC:DD:EE:FF)",
                ),
                param(
                    "target",
                    ParamType::Str {
                        constraint: StringConstraint::BleGattTarget,
                    },
                    true,
                    "Characteristic UUID, IoT alias (e.g. battery_level), or handle:0xNNNN",
                ),
                param("addr_type", addr_type_enum(), false, "Peer LE address type"),
                param("security", security_enum(), false, "BT_SECURITY level"),
            ],
            None,
            10_000,
        ),
        core_spec(
            "ble",
            "ble_gatt_write",
            "Write hex bytes to a remote BLE GATT characteristic with rollback snapshot",
            &[
                "ble", "bluetooth", "gatt", "att", "write", "characteristic", "command", "uuid",
                "handle", "hex", "actuator", "relay",
            ],
            ToolSafetyClass::Reversible,
            vec![
                param(
                    "bdaddr",
                    ParamType::Str {
                        constraint: StringConstraint::BleAddress,
                    },
                    true,
                    "Peer BLE MAC address (AA:BB:CC:DD:EE:FF)",
                ),
                param(
                    "target",
                    ParamType::Str {
                        constraint: StringConstraint::BleGattTarget,
                    },
                    true,
                    "Characteristic UUID, IoT alias, or handle:0xNNNN",
                ),
                param(
                    "value_hex",
                    ParamType::Str {
                        constraint: StringConstraint::HexBytes {
                            min_bytes: 1,
                            max_bytes: 512,
                        },
                    },
                    true,
                    "Hex payload bytes (e.g. 01ff)",
                ),
                param(
                    "with_response",
                    ParamType::Bool,
                    false,
                    "Use ATT WRITE_REQ (true) or WRITE_CMD (false)",
                ),
                param("addr_type", addr_type_enum(), false, "Peer LE address type"),
                param("security", security_enum(), false, "BT_SECURITY level"),
            ],
            None,
            10_000,
        ),
        core_spec(
            "ble",
            "ble_configure_gatt_server",
            "Configure local BLE GATT Peripheral server profile, UUIDs, and permissions",
            &[
                "ble", "bluetooth", "gatt", "peripheral", "server", "profile", "characteristic",
                "notify", "nordic_uart", "env_telemetry", "uuid",
            ],
            ToolSafetyClass::Reversible,
            vec![
                param("enabled", ParamType::Bool, true, "Enable or stop local GATT server"),
                param(
                    "profile",
                    ParamType::Str {
                        constraint: StringConstraint::Identifier {
                            max_len: 32,
                            allow_dot_plus: false,
                            exclude_shells: false,
                            require_alpha_start: false,
                        },
                    },
                    false,
                    "Built-in GATT profile (env_telemetry, nordic_uart, device_health)",
                ),
                param(
                    "service_uuid",
                    ParamType::Str {
                        constraint: StringConstraint::BleUuid,
                    },
                    false,
                    "Custom 16-bit or 128-bit service UUID",
                ),
                param(
                    "char_uuid",
                    ParamType::Str {
                        constraint: StringConstraint::BleUuid,
                    },
                    false,
                    "Custom 16-bit or 128-bit characteristic UUID",
                ),
                param(
                    "value_hex",
                    ParamType::Str {
                        constraint: StringConstraint::HexBytes {
                            min_bytes: 0,
                            max_bytes: 512,
                        },
                    },
                    false,
                    "Initial characteristic value in hex",
                ),
                param(
                    "permissions",
                    ParamType::Enum {
                        values: vec![
                            "read".into(),
                            "read_write".into(),
                            "read_notify".into(),
                            "read_write_notify".into(),
                        ],
                    },
                    false,
                    "Characteristic access and notification permissions",
                ),
                param("security", security_enum(), false, "Minimum BT_SECURITY level"),
            ],
            None,
            5_000,
        ),
    ]
}

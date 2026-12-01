use abi_contract::{ParamType, PluginSpec, ToolSafetyClass};

use super::{core_spec, param};

pub fn specs() -> Vec<PluginSpec> {
    vec![
        core_spec(
            "iot",
            "gpio_info",
            "List GPIO character-device controllers, labels, and line counts",
            &[
                "gpio", "gpiochip", "rp1", "rpi", "header", "pins", "controller", "hardware",
                "iot",
            ],
            ToolSafetyClass::ReadOnly,
            Vec::new(),
            None,
            2_000,
        ),
        core_spec(
            "iot",
            "gpio_read",
            "Read digital logic level (high/low) from a GPIO pin",
            &[
                "gpio", "pin", "line", "read", "get", "input", "level", "state", "status", "high",
                "low", "0", "1", "on", "off", "rp1", "sensor", "button", "switch",
            ],
            ToolSafetyClass::ReadOnly,
            vec![
                param(
                    "chip",
                    ParamType::Uint { min: 0, max: 15 },
                    false,
                    "GPIO chip index (0..=15, defaults to RPi5 RP1 header)",
                ),
                param(
                    "pin",
                    ParamType::Uint { min: 0, max: 63 },
                    true,
                    "GPIO line offset (0..=63)",
                ),
            ],
            None,
            2_000,
        ),
        core_spec(
            "iot",
            "gpio_write",
            "Drive a GPIO output pin high or low with rollback snapshot",
            &[
                "gpio", "pin", "line", "write", "set", "drive", "pull", "turn", "output", "high",
                "low", "0", "1", "on", "off", "led", "relay", "fan", "rp1", "toggle",
            ],
            ToolSafetyClass::Reversible,
            vec![
                param(
                    "chip",
                    ParamType::Uint { min: 0, max: 15 },
                    false,
                    "GPIO chip index (0..=15, defaults to RPi5 RP1 header)",
                ),
                param(
                    "pin",
                    ParamType::Uint { min: 0, max: 63 },
                    true,
                    "GPIO line offset (0..=63)",
                ),
                param("high", ParamType::Bool, true, "true for HIGH (1), false for LOW (0)"),
            ],
            None,
            3_000,
        ),
        core_spec(
            "iot",
            "i2c_scan",
            "Scan 7-bit I2C peripheral addresses (0x08..=0x77) on a bus",
            &[
                "i2c", "scan", "detect", "probe", "bus", "smbus", "sensor", "bme280", "ina3221",
                "address", "addr",
            ],
            ToolSafetyClass::ReadOnly,
            vec![param(
                "bus",
                ParamType::Uint { min: 0, max: 15 },
                true,
                "I2C bus index (/dev/i2c-<bus>, 0..=15)",
            )],
            None,
            4_000,
        ),
        core_spec(
            "iot",
            "i2c_read_reg",
            "Read 1..=32 bytes from an I2C peripheral register",
            &[
                "i2c", "read", "register", "reg", "byte", "sensor", "eeprom", "bme280",
                "ina3221", "smbus",
            ],
            ToolSafetyClass::ReadOnly,
            vec![
                param(
                    "bus",
                    ParamType::Uint { min: 0, max: 15 },
                    true,
                    "I2C bus index (0..=15)",
                ),
                param(
                    "addr",
                    ParamType::Uint { min: 8, max: 119 },
                    true,
                    "7-bit peripheral address (0x08..=0x77)",
                ),
                param(
                    "reg",
                    ParamType::Uint { min: 0, max: 255 },
                    true,
                    "Register byte address (0..=255)",
                ),
                param(
                    "len",
                    ParamType::Uint { min: 1, max: 32 },
                    false,
                    "Number of bytes to read (1..=32)",
                ),
            ],
            None,
            3_000,
        ),
        core_spec(
            "iot",
            "i2c_write_reg",
            "Write a byte value to an I2C peripheral register with rollback",
            &[
                "i2c", "write", "register", "reg", "byte", "configure", "sensor", "smbus",
                "actuator",
            ],
            ToolSafetyClass::Reversible,
            vec![
                param(
                    "bus",
                    ParamType::Uint { min: 0, max: 15 },
                    true,
                    "I2C bus index (0..=15)",
                ),
                param(
                    "addr",
                    ParamType::Uint { min: 8, max: 119 },
                    true,
                    "7-bit peripheral address (0x08..=0x77)",
                ),
                param(
                    "reg",
                    ParamType::Uint { min: 0, max: 255 },
                    true,
                    "Register byte address (0..=255)",
                ),
                param(
                    "value",
                    ParamType::Uint { min: 0, max: 255 },
                    true,
                    "Byte value to write (0..=255)",
                ),
            ],
            None,
            3_000,
        ),
    ]
}

//! Pure-Rust Raspberry Pi 5 / Linux IoT peripheral syscalls (`GPIO` v2 character devices
//! `/dev/gpiochip*` and `I2C` `/dev/i2c-*` `i2c-dev`) with zero C/C++ library dependencies.
//!
//! When `KernelSyscallExecutor` operates against a non-`/` test sysroot (`with_root(tmp)`),
//! operations execute deterministically against `<root>/run/svc0-iot-sim/` so unit and
//! adversarial rollback suites run 100% rootlessly without requiring physical RP1 silicon.

use std::collections::BTreeMap;
use std::fs::{self, File, OpenOptions};
use std::os::fd::{AsRawFd, FromRawFd, OwnedFd};
use std::path::{Path, PathBuf};
use std::sync::{Mutex, OnceLock};

use abi_contract::{GpioChipSummary, GpioLineValue, I2cRegData, I2cScanReport, StateSnapshot};

// ---------------------------------------------------------------------------
// Linux `<linux/gpio.h>` v2 Character-Device ABI Constants & Structs
// ---------------------------------------------------------------------------

const GPIO_GET_CHIPINFO_IOCTL: libc::Ioctl = 0x8044_B401u32 as libc::Ioctl;
const GPIO_V2_GET_LINE_IOCTL: libc::Ioctl = 0xC250_B407u32 as libc::Ioctl;
const GPIO_V2_LINE_GET_VALUES_IOCTL: libc::Ioctl = 0xC010_B40Eu32 as libc::Ioctl;
const GPIO_V2_LINE_SET_VALUES_IOCTL: libc::Ioctl = 0xC010_B40Fu32 as libc::Ioctl;

const GPIO_V2_LINE_FLAG_INPUT: u64 = 1 << 2;
const GPIO_V2_LINE_FLAG_OUTPUT: u64 = 1 << 3;
const GPIO_V2_LINE_ATTR_ID_OUTPUT_VALUES: u32 = 2;

#[repr(C)]
struct GpioChipInfoRaw {
    name: [u8; 32],
    label: [u8; 32],
    lines: u32,
}

#[repr(C)]
#[derive(Clone, Copy)]
struct GpioV2LineValues {
    bits: u64,
    mask: u64,
}

#[repr(C)]
#[derive(Clone, Copy)]
struct GpioV2LineAttribute {
    id: u32,
    padding: u32,
    values_or_flags: u64,
}

#[repr(C)]
#[derive(Clone, Copy)]
struct GpioV2LineConfigAttribute {
    attr: GpioV2LineAttribute,
    mask: u64,
}

#[repr(C)]
#[derive(Clone, Copy)]
struct GpioV2LineConfig {
    flags: u64,
    num_attrs: u32,
    padding: [u32; 5],
    attrs: [GpioV2LineConfigAttribute; 10],
}

#[repr(C)]
struct GpioV2LineRequest {
    offsets: [u32; 64],
    consumer: [u8; 32],
    config: GpioV2LineConfig,
    num_lines: u32,
    event_buffer_size: u32,
    padding: [u32; 5],
    fd: i32,
}

const _: () = assert!(core::mem::size_of::<GpioChipInfoRaw>() == 68);
const _: () = assert!(core::mem::size_of::<GpioV2LineValues>() == 16);
const _: () = assert!(core::mem::size_of::<GpioV2LineConfig>() == 272);
const _: () = assert!(core::mem::size_of::<GpioV2LineRequest>() == 592);

// ---------------------------------------------------------------------------
// Linux `<linux/i2c-dev.h>` / `<linux/i2c.h>` Constants & Structs
// ---------------------------------------------------------------------------

const I2C_SLAVE: libc::Ioctl = 0x0703 as libc::Ioctl;
const I2C_SMBUS: libc::Ioctl = 0x0720 as libc::Ioctl;
const I2C_SMBUS_READ: u8 = 1;
const I2C_SMBUS_BYTE: u32 = 1;

#[repr(C)]
union I2cSmbusData {
    byte: u8,
    word: u16,
    block: [u8; 34],
}

#[repr(C)]
struct I2cSmbusIoctlData {
    read_write: u8,
    command: u8,
    size: u32,
    data: *mut I2cSmbusData,
}

// ---------------------------------------------------------------------------
// Held GPIO Output Line Registry (prevents release-to-high-Z on FD close)
// ---------------------------------------------------------------------------

struct HeldGpioOutput {
    fd: OwnedFd,
    high: bool,
}

fn held_gpio_map() -> &'static Mutex<BTreeMap<(u8, u8), HeldGpioOutput>> {
    static HELD: OnceLock<Mutex<BTreeMap<(u8, u8), HeldGpioOutput>>> = OnceLock::new();
    HELD.get_or_init(|| Mutex::new(BTreeMap::new()))
}

fn c_bytes_to_string(buf: &[u8]) -> String {
    let end = buf.iter().position(|&b| b == 0).unwrap_or(buf.len());
    String::from_utf8_lossy(&buf[..end]).trim().to_string()
}

fn is_rpi_header_label(label: &str) -> bool {
    let lower = label.to_ascii_lowercase();
    lower.contains("pinctrl-rp1")
        || lower.contains("pinctrl-bcm2711")
        || lower.contains("pinctrl-bcm2835")
        || lower.contains("raspberrypi-exp-gpio")
}

fn is_sim_root(root: &Path) -> bool {
    root != Path::new("/")
}

fn sim_dir(root: &Path) -> PathBuf {
    root.join("run/svc0-iot-sim")
}

// ---------------------------------------------------------------------------
// GPIO Operations
// ---------------------------------------------------------------------------

pub fn list_gpio_chips(root: &Path) -> Result<Vec<GpioChipSummary>, String> {
    if is_sim_root(root) {
        let sim = sim_dir(root);
        fs::create_dir_all(&sim)
            .map_err(|e| format!("failed creating mock IoT dir '{}': {e}", sim.display()))?;
        return Ok(vec![GpioChipSummary {
            chip: 4,
            name: "gpiochip4".to_string(),
            label: "pinctrl-rp1-sim".to_string(),
            lines: 54,
            is_rpi_header: true,
        }]);
    }

    let mut chips = Vec::new();
    for idx in 0u8..=15 {
        let dev_path = format!("/dev/gpiochip{idx}");
        let Ok(file) = File::open(&dev_path) else {
            continue;
        };
        let mut raw = GpioChipInfoRaw {
            name: [0u8; 32],
            label: [0u8; 32],
            lines: 0,
        };
        // SAFETY: `file` is a valid open `/dev/gpiochip*` descriptor and `raw` is a properly
        // aligned stack `GpioChipInfoRaw` matching `GPIO_GET_CHIPINFO_IOCTL`.
        let rc = unsafe { libc::ioctl(file.as_raw_fd(), GPIO_GET_CHIPINFO_IOCTL, &mut raw) };
        if rc == 0 {
            let name = c_bytes_to_string(&raw.name);
            let label = c_bytes_to_string(&raw.label);
            let is_rpi_header = is_rpi_header_label(&label);
            chips.push(GpioChipSummary {
                chip: idx,
                name: if name.is_empty() {
                    format!("gpiochip{idx}")
                } else {
                    name
                },
                label,
                lines: raw.lines,
                is_rpi_header,
            });
        }
    }
    Ok(chips)
}

pub fn resolve_gpio_chip(root: &Path, requested: Option<u8>) -> Result<u8, String> {
    if let Some(c) = requested {
        if c > 15 {
            return Err(format!("GPIO chip index {c} out of bounds (0..=15)"));
        }
        return Ok(c);
    }
    let chips = list_gpio_chips(root)?;
    if let Some(rpi) = chips.iter().find(|c| c.is_rpi_header) {
        return Ok(rpi.chip);
    }
    if let Some(first) = chips.first() {
        return Ok(first.chip);
    }
    Err("no /dev/gpiochip* controllers present on this system".to_string())
}

pub fn gpio_read(root: &Path, chip: Option<u8>, pin: u8) -> Result<GpioLineValue, String> {
    if pin > 63 {
        return Err(format!("GPIO pin {pin} out of bounds (0..=63)"));
    }
    let chip_idx = resolve_gpio_chip(root, chip)?;

    if is_sim_root(root) {
        let p = sim_dir(root).join(format!("gpio{chip_idx}_{pin}"));
        let high = fs::read_to_string(&p)
            .ok()
            .map(|s| matches!(s.trim(), "1" | "high" | "true"))
            .unwrap_or(false);
        return Ok(GpioLineValue {
            chip: chip_idx,
            pin,
            high,
            backend: "iot-sim".to_string(),
        });
    }

    // If this pin is currently held as an active output in PID 1, query its live value via its FD.
    if let Ok(guard) = held_gpio_map().lock() {
        if let Some(held) = guard.get(&(chip_idx, pin)) {
            let mut vals = GpioV2LineValues { bits: 0, mask: 1 };
            // SAFETY: `held.fd` is a valid open `gpio_v2` line FD and `vals` is stack-allocated.
            let rc =
                unsafe { libc::ioctl(held.fd.as_raw_fd(), GPIO_V2_LINE_GET_VALUES_IOCTL, &mut vals) };
            let high = if rc == 0 {
                (vals.bits & 1) != 0
            } else {
                held.high
            };
            return Ok(GpioLineValue {
                chip: chip_idx,
                pin,
                high,
                backend: "gpio-cdev-v2(held)".to_string(),
            });
        }
    }

    let dev_path = format!("/dev/gpiochip{chip_idx}");
    let chip_file = File::open(&dev_path)
        .map_err(|e| format!("failed to open '{dev_path}': {e}"))?;

    let mut req = zeroed_line_request(pin, GPIO_V2_LINE_FLAG_INPUT, None);
    // SAFETY: `chip_file` is an open `/dev/gpiochip*` FD and `req` is a valid 592-byte `GpioV2LineRequest`.
    let rc = unsafe { libc::ioctl(chip_file.as_raw_fd(), GPIO_V2_GET_LINE_IOCTL, &mut req) };
    if rc < 0 || req.fd < 0 {
        return Err(format!(
            "GPIO_V2_GET_LINE_IOCTL failed on {dev_path} line {pin}: {}",
            std::io::Error::last_os_error()
        ));
    }
    // SAFETY: `req.fd` is a brand-new file descriptor returned by `GPIO_V2_GET_LINE_IOCTL`.
    let line_fd = unsafe { OwnedFd::from_raw_fd(req.fd) };

    let mut vals = GpioV2LineValues { bits: 0, mask: 1 };
    // SAFETY: `line_fd` is a valid `gpio_v2` line handle and `vals` is stack-allocated.
    let vrc = unsafe { libc::ioctl(line_fd.as_raw_fd(), GPIO_V2_LINE_GET_VALUES_IOCTL, &mut vals) };
    if vrc < 0 {
        return Err(format!(
            "GPIO_V2_LINE_GET_VALUES_IOCTL failed on {dev_path} line {pin}: {}",
            std::io::Error::last_os_error()
        ));
    }

    Ok(GpioLineValue {
        chip: chip_idx,
        pin,
        high: (vals.bits & 1) != 0,
        backend: "gpio-cdev-v2".to_string(),
    })
}

pub fn snapshot_gpio_line(
    root: &Path,
    chip: Option<u8>,
    pin: u8,
) -> Result<StateSnapshot, String> {
    let chip_idx = resolve_gpio_chip(root, chip)?;
    let previous_high = gpio_read(root, Some(chip_idx), pin).ok().map(|v| v.high);
    Ok(StateSnapshot::GpioLine {
        chip: chip_idx,
        pin,
        previous_high,
    })
}

pub fn gpio_write(root: &Path, chip: Option<u8>, pin: u8, high: bool) -> Result<String, String> {
    if pin > 63 {
        return Err(format!("GPIO pin {pin} out of bounds (0..=63)"));
    }
    let chip_idx = resolve_gpio_chip(root, chip)?;

    if is_sim_root(root) {
        let sim = sim_dir(root);
        fs::create_dir_all(&sim)
            .map_err(|e| format!("failed creating mock IoT dir '{}': {e}", sim.display()))?;
        let p = sim.join(format!("gpio{chip_idx}_{pin}"));
        fs::write(&p, if high { "1\n" } else { "0\n" })
            .map_err(|e| format!("failed writing mock GPIO '{}': {e}", p.display()))?;
        return Ok(format!(
            "set gpiochip{chip_idx} line {pin} -> {} (iot-sim)",
            if high { "HIGH (1)" } else { "LOW (0)" }
        ));
    }

    let mut guard = held_gpio_map()
        .lock()
        .map_err(|_| "held GPIO mutex poisoned".to_string())?;

    if let Some(held) = guard.get_mut(&(chip_idx, pin)) {
        let mut vals = GpioV2LineValues {
            bits: u64::from(high),
            mask: 1,
        };
        // SAFETY: `held.fd` is an open output `gpio_v2` line FD and `vals` is stack-allocated.
        let rc =
            unsafe { libc::ioctl(held.fd.as_raw_fd(), GPIO_V2_LINE_SET_VALUES_IOCTL, &mut vals) };
        if rc == 0 {
            held.high = high;
            return Ok(format!(
                "set gpiochip{chip_idx} line {pin} -> {}",
                if high { "HIGH (1)" } else { "LOW (0)" }
            ));
        }
        guard.remove(&(chip_idx, pin));
    }

    let dev_path = format!("/dev/gpiochip{chip_idx}");
    let chip_file = File::open(&dev_path)
        .map_err(|e| format!("failed to open '{dev_path}': {e}"))?;

    let mut req = zeroed_line_request(pin, GPIO_V2_LINE_FLAG_OUTPUT, Some(high));
    // SAFETY: `chip_file` is an open `/dev/gpiochip*` FD and `req` is a valid `GpioV2LineRequest`.
    let rc = unsafe { libc::ioctl(chip_file.as_raw_fd(), GPIO_V2_GET_LINE_IOCTL, &mut req) };
    if rc < 0 || req.fd < 0 {
        return Err(format!(
            "GPIO_V2_GET_LINE_IOCTL (output) failed on {dev_path} line {pin}: {}",
            std::io::Error::last_os_error()
        ));
    }
    // SAFETY: `req.fd` is a newly created line descriptor owned exclusively here.
    let line_fd = unsafe { OwnedFd::from_raw_fd(req.fd) };
    guard.insert(
        (chip_idx, pin),
        HeldGpioOutput {
            fd: line_fd,
            high,
        },
    );

    Ok(format!(
        "set gpiochip{chip_idx} line {pin} -> {}",
        if high { "HIGH (1)" } else { "LOW (0)" }
    ))
}

pub fn restore_gpio_line(root: &Path, snap: &StateSnapshot) -> Result<String, String> {
    let StateSnapshot::GpioLine {
        chip,
        pin,
        previous_high,
    } = snap
    else {
        return Err("restore_gpio_line requires StateSnapshot::GpioLine".to_string());
    };

    if let Some(prev) = previous_high {
        gpio_write(root, Some(*chip), *pin, *prev)
    } else if is_sim_root(root) {
        let _ = fs::remove_file(sim_dir(root).join(format!("gpio{chip}_{pin}")));
        Ok(format!("released simulated gpiochip{chip} line {pin}"))
    } else {
        if let Ok(mut guard) = held_gpio_map().lock() {
            guard.remove(&(*chip, *pin));
        }
        Ok(format!("released gpiochip{chip} line {pin}"))
    }
}

pub fn probe_gpio_line(root: &Path, snap: &StateSnapshot) -> Result<(), String> {
    let StateSnapshot::GpioLine { chip, pin, .. } = snap else {
        return Err("probe_gpio_line requires StateSnapshot::GpioLine".to_string());
    };
    gpio_read(root, Some(*chip), *pin).map(|_| ())
}

fn zeroed_line_request(pin: u8, flags: u64, initial_high: Option<bool>) -> GpioV2LineRequest {
    let empty_attr = GpioV2LineConfigAttribute {
        attr: GpioV2LineAttribute {
            id: 0,
            padding: 0,
            values_or_flags: 0,
        },
        mask: 0,
    };
    let mut config = GpioV2LineConfig {
        flags,
        num_attrs: 0,
        padding: [0; 5],
        attrs: [empty_attr; 10],
    };
    if let Some(high) = initial_high {
        config.num_attrs = 1;
        config.attrs[0] = GpioV2LineConfigAttribute {
            attr: GpioV2LineAttribute {
                id: GPIO_V2_LINE_ATTR_ID_OUTPUT_VALUES,
                padding: 0,
                values_or_flags: u64::from(high),
            },
            mask: 1,
        };
    }

    let mut offsets = [0u32; 64];
    offsets[0] = u32::from(pin);

    let mut consumer = [0u8; 32];
    let tag = b"svc0-os";
    consumer[..tag.len()].copy_from_slice(tag);

    GpioV2LineRequest {
        offsets,
        consumer,
        config,
        num_lines: 1,
        event_buffer_size: 0,
        padding: [0; 5],
        fd: -1,
    }
}

// ---------------------------------------------------------------------------
// I2C Operations (`/dev/i2c-*`)
// ---------------------------------------------------------------------------

fn validate_i2c_bus_addr(bus: u8, addr: u8) -> Result<(), String> {
    if bus > 15 {
        return Err(format!("I2C bus {bus} out of bounds (0..=15)"));
    }
    if !(0x08..=0x77).contains(&addr) {
        return Err(format!(
            "I2C address 0x{addr:02x} out of valid 7-bit peripheral range (0x08..=0x77)"
        ));
    }
    Ok(())
}

fn sim_i2c_device_file(root: &Path, bus: u8, addr: u8) -> PathBuf {
    sim_dir(root).join(format!("i2c{bus}_{addr:02x}.bin"))
}

pub fn i2c_scan(root: &Path, bus: u8) -> Result<I2cScanReport, String> {
    if bus > 15 {
        return Err(format!("I2C bus {bus} out of bounds (0..=15)"));
    }
    if is_sim_root(root) {
        let sim = sim_dir(root);
        let mut addrs = Vec::new();
        if let Ok(entries) = fs::read_dir(&sim) {
            let prefix = format!("i2c{bus}_");
            for entry in entries.flatten() {
                if let Some(name) = entry.file_name().to_str() {
                    if let Some(hex_part) = name
                        .strip_prefix(&prefix)
                        .and_then(|s| s.strip_suffix(".bin"))
                    {
                        if let Ok(addr) = u8::from_str_radix(hex_part, 16) {
                            if (0x08..=0x77).contains(&addr) {
                                addrs.push(addr);
                            }
                        }
                    }
                }
            }
        }
        addrs.sort_unstable();
        addrs.dedup();
        return Ok(I2cScanReport {
            bus,
            detected_addrs: addrs,
        });
    }

    let dev_path = format!("/dev/i2c-{bus}");
    let file = OpenOptions::new()
        .read(true)
        .write(true)
        .open(&dev_path)
        .map_err(|e| format!("failed to open '{dev_path}': {e}"))?;
    let fd = file.as_raw_fd();

    let mut detected = Vec::new();
    for addr in 0x08u8..=0x77u8 {
        // SAFETY: `fd` is an open `/dev/i2c-*` descriptor and `I2C_SLAVE` sets the 7-bit target address.
        let set_rc = unsafe { libc::ioctl(fd, I2C_SLAVE, libc::c_ulong::from(addr)) };
        if set_rc < 0 {
            continue;
        }
        let mut smbus_data = I2cSmbusData { byte: 0 };
        let mut args = I2cSmbusIoctlData {
            read_write: I2C_SMBUS_READ,
            command: 0,
            size: I2C_SMBUS_BYTE,
            data: &mut smbus_data,
        };
        // SAFETY: `fd` is bound to `addr` and `args` points to valid stack `I2cSmbusData` for SMBus byte probe.
        let probe_rc = unsafe { libc::ioctl(fd, I2C_SMBUS, &mut args) };
        if probe_rc >= 0 {
            detected.push(addr);
        }
    }

    Ok(I2cScanReport {
        bus,
        detected_addrs: detected,
    })
}

pub fn i2c_read_reg(
    root: &Path,
    bus: u8,
    addr: u8,
    reg: u8,
    len: Option<u8>,
) -> Result<I2cRegData, String> {
    validate_i2c_bus_addr(bus, addr)?;
    let count = len.unwrap_or(1);
    if !(1..=32).contains(&count) {
        return Err(format!("I2C read length {count} out of bounds (1..=32)"));
    }

    if is_sim_root(root) {
        let p = sim_i2c_device_file(root, bus, addr);
        let mem = fs::read(&p).map_err(|e| {
            format!(
                "simulated I2C peripheral 0x{addr:02x} not present on i2c-{bus}: {e}"
            )
        })?;
        let mut out = Vec::with_capacity(usize::from(count));
        for offset in 0..count {
            let idx = usize::from(reg.wrapping_add(offset));
            out.push(*mem.get(idx).unwrap_or(&0));
        }
        return Ok(I2cRegData {
            bus,
            addr,
            reg,
            bytes: out,
        });
    }

    let dev_path = format!("/dev/i2c-{bus}");
    let file = OpenOptions::new()
        .read(true)
        .write(true)
        .open(&dev_path)
        .map_err(|e| format!("failed to open '{dev_path}': {e}"))?;
    let fd = file.as_raw_fd();

    // SAFETY: `fd` is a valid open `/dev/i2c-*` descriptor and `addr` is in `0x08..=0x77`.
    if unsafe { libc::ioctl(fd, I2C_SLAVE, libc::c_ulong::from(addr)) } < 0 {
        return Err(format!(
            "I2C_SLAVE(0x{addr:02x}) failed on {dev_path}: {}",
            std::io::Error::last_os_error()
        ));
    }

    let reg_buf = [reg];
    // SAFETY: `fd` is valid and `reg_buf` is a 1-byte stack slice.
    let wr = unsafe { libc::write(fd, reg_buf.as_ptr().cast(), 1) };
    if wr != 1 {
        return Err(format!(
            "I2C register select write (0x{reg:02x}) to 0x{addr:02x} on {dev_path} failed: {}",
            std::io::Error::last_os_error()
        ));
    }

    let mut bytes = vec![0u8; usize::from(count)];
    // SAFETY: `fd` is valid and `bytes` has length `count` (`1..=32`).
    let rd = unsafe { libc::read(fd, bytes.as_mut_ptr().cast(), bytes.len()) };
    if rd != bytes.len() as isize {
        return Err(format!(
            "I2C read ({count} B) from 0x{addr:02x} reg 0x{reg:02x} on {dev_path} failed: {}",
            std::io::Error::last_os_error()
        ));
    }

    Ok(I2cRegData {
        bus,
        addr,
        reg,
        bytes,
    })
}

pub fn snapshot_i2c_reg(
    root: &Path,
    bus: u8,
    addr: u8,
    reg: u8,
) -> Result<StateSnapshot, String> {
    validate_i2c_bus_addr(bus, addr)?;
    let previous_value = i2c_read_reg(root, bus, addr, reg, Some(1))
        .ok()
        .and_then(|d| d.bytes.first().copied());
    Ok(StateSnapshot::I2cRegister {
        bus,
        addr,
        reg,
        previous_value,
    })
}

pub fn i2c_write_reg(
    root: &Path,
    bus: u8,
    addr: u8,
    reg: u8,
    value: u8,
) -> Result<String, String> {
    validate_i2c_bus_addr(bus, addr)?;

    if is_sim_root(root) {
        let sim = sim_dir(root);
        fs::create_dir_all(&sim)
            .map_err(|e| format!("failed creating mock IoT dir '{}': {e}", sim.display()))?;
        let p = sim_i2c_device_file(root, bus, addr);
        let mut mem = fs::read(&p).unwrap_or_else(|_| vec![0u8; 256]);
        if mem.len() < 256 {
            mem.resize(256, 0);
        }
        mem[usize::from(reg)] = value;
        fs::write(&p, &mem)
            .map_err(|e| format!("failed writing simulated I2C '{}': {e}", p.display()))?;
        return Ok(format!(
            "wrote 0x{value:02x} to i2c-{bus} @ 0x{addr:02x} reg 0x{reg:02x} (iot-sim)"
        ));
    }

    let dev_path = format!("/dev/i2c-{bus}");
    let file = OpenOptions::new()
        .read(true)
        .write(true)
        .open(&dev_path)
        .map_err(|e| format!("failed to open '{dev_path}': {e}"))?;
    let fd = file.as_raw_fd();

    // SAFETY: `fd` is a valid open `/dev/i2c-*` descriptor and `addr` is in `0x08..=0x77`.
    if unsafe { libc::ioctl(fd, I2C_SLAVE, libc::c_ulong::from(addr)) } < 0 {
        return Err(format!(
            "I2C_SLAVE(0x{addr:02x}) failed on {dev_path}: {}",
            std::io::Error::last_os_error()
        ));
    }

    let payload = [reg, value];
    // SAFETY: `fd` is valid and `payload` is a 2-byte stack buffer `[reg, value]`.
    let wr = unsafe { libc::write(fd, payload.as_ptr().cast(), 2) };
    if wr != 2 {
        return Err(format!(
            "I2C write [0x{reg:02x}, 0x{value:02x}] to 0x{addr:02x} on {dev_path} failed: {}",
            std::io::Error::last_os_error()
        ));
    }

    Ok(format!(
        "wrote 0x{value:02x} to i2c-{bus} @ 0x{addr:02x} reg 0x{reg:02x}"
    ))
}

pub fn restore_i2c_reg(root: &Path, snap: &StateSnapshot) -> Result<String, String> {
    let StateSnapshot::I2cRegister {
        bus,
        addr,
        reg,
        previous_value,
    } = snap
    else {
        return Err("restore_i2c_reg requires StateSnapshot::I2cRegister".to_string());
    };
    if let Some(prev) = previous_value {
        i2c_write_reg(root, *bus, *addr, *reg, *prev)
    } else {
        Ok(format!(
            "no prior I2C register byte recorded for i2c-{bus} 0x{addr:02x} reg 0x{reg:02x}"
        ))
    }
}

pub fn probe_i2c_reg(root: &Path, snap: &StateSnapshot) -> Result<(), String> {
    let StateSnapshot::I2cRegister { bus, addr, reg, .. } = snap else {
        return Err("probe_i2c_reg requires StateSnapshot::I2cRegister".to_string());
    };
    i2c_read_reg(root, *bus, *addr, *reg, Some(1)).map(|_| ())
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::sync::atomic::{AtomicU64, Ordering};

    static IOT_TEST_SEQ: AtomicU64 = AtomicU64::new(1);

    fn temp_sim_root() -> PathBuf {
        let seq = IOT_TEST_SEQ.fetch_add(1, Ordering::Relaxed);
        let dir = std::env::temp_dir().join(format!(
            "svc0-iot-sim-{}-{seq}",
            std::process::id()
        ));
        let _ = fs::remove_dir_all(&dir);
        fs::create_dir_all(&dir).unwrap();
        dir
    }

    #[test]
    fn simulated_gpio_and_i2c_roundtrip_and_rollback() {
        let root = temp_sim_root();

        let chips = list_gpio_chips(&root).expect("list chips");
        assert_eq!(chips.len(), 1);
        assert_eq!(chips[0].chip, 4);
        assert!(chips[0].is_rpi_header);

        let snap0 = snapshot_gpio_line(&root, None, 17).expect("snap gpio 17");
        gpio_write(&root, None, 17, true).expect("set high");
        assert!(gpio_read(&root, None, 17).unwrap().high);
        probe_gpio_line(&root, &snap0).expect("probe ok");

        let snap1 = snapshot_gpio_line(&root, Some(4), 17).expect("snap high");
        gpio_write(&root, Some(4), 17, false).expect("set low");
        assert!(!gpio_read(&root, Some(4), 17).unwrap().high);

        restore_gpio_line(&root, &snap1).expect("restore high");
        assert!(gpio_read(&root, Some(4), 17).unwrap().high);

        // I2C scan, write, read, and snapshot rollback
        i2c_write_reg(&root, 1, 0x76, 0xD0, 0x60).expect("seed bme280 chip_id");
        let scan = i2c_scan(&root, 1).expect("scan bus 1");
        assert_eq!(scan.detected_addrs, vec![0x76]);

        let i2c_snap = snapshot_i2c_reg(&root, 1, 0x76, 0xF4).expect("snap ctrl_meas");
        i2c_write_reg(&root, 1, 0x76, 0xF4, 0x27).expect("write ctrl_meas");
        assert_eq!(
            i2c_read_reg(&root, 1, 0x76, 0xF4, Some(1)).unwrap().bytes,
            vec![0x27]
        );
        probe_i2c_reg(&root, &i2c_snap).expect("probe i2c");
        restore_i2c_reg(&root, &i2c_snap).expect("restore i2c");
        assert_eq!(
            i2c_read_reg(&root, 1, 0x76, 0xF4, Some(1)).unwrap().bytes,
            vec![0x00]
        );

        let _ = fs::remove_dir_all(&root);
    }
}

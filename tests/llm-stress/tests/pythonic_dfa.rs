//! Adversarial soundness / completeness suite for the Pythonic call grammar
//! `SchemaDfa::from_plugin_specs` (`<tool>(k=v, ...)` | `reply()`) compiled from the 34 Core
//! Plugin `PluginSpec`s and from Top-K subsets (owned by @verifier).
//!
//! Properties:
//! 1. **Soundness (hostile)**: `pid <= 1`, shells / `/bin/sh`, protected paths, leading/trailing/
//!    double commas, duplicate keys, out-of-range integers, escapes, unknown tools are rejected.
//! 2. **Soundness (exhaustive random walks)**: every byte string the DFA accepts parses through
//!    `abi_contract::parse_any_sysadmin_tool` into a contract-valid `SysAdminTool` that also passes
//!    `PluginSpec::validate_call`, and never contains `/bin/sh`.
//! 3. **Completeness**: canonical `SysAdminTool::format_pythonic()` encodings of legitimate tools
//!    (incl. optional-first-arg `gpio_read(pin=17)`) are accepted and round-trip losslessly.
//! 4. **Digit-DP ranges**: `ParamType::Uint { min, max }` accepts exactly `[min, max]` without
//!    leading zeros, for many adversarial bound pairs (exhaustively over small numbers).
//! 5. **Dead-state freedom** on the full grammar and on random Top-K subsets.

use std::collections::BTreeSet;

use abi_contract::{
    parse_any_sysadmin_tool, parse_pythonic_decision, BleAddrType, BleAdvPreset, BleGattPermission,
    BleSecurityLevel, CpuGovernor, ParamType, ParsedPythonicDecision, PluginExecSpec, PluginFilter,
    PluginHost, PluginParamSpec, PluginSource, PluginSpec, RebootMode, SignalKind, SysAdminTool,
    ToolSafetyClass, DEFAULT_TOP_K_PLUGINS,
};
use llm_harness::grammar::SchemaDfa;
use plugin_registry::PluginRegistry;
use verifier_llm_stress::Rng;

fn accepts(dfa: &SchemaDfa, s: &str) -> bool {
    dfa.step_bytes(dfa.start_state(), s.as_bytes())
        .is_some_and(|st| dfa.is_accept(st))
}

fn core_specs() -> Vec<PluginSpec> {
    PluginRegistry::with_core_plugins().list_plugins(PluginFilter::All)
}

fn full_dfa() -> SchemaDfa {
    SchemaDfa::from_plugin_specs(&core_specs(), true).expect("compile full Pythonic DFA")
}

/// Independent liveness check (does not trust `SchemaDfa::is_dead_state_free`).
fn dead_states(dfa: &SchemaDfa) -> Vec<usize> {
    let n = dfa.state_count();
    let mut live: Vec<bool> = (0..n).map(|s| dfa.is_accept(s as u16)).collect();
    loop {
        let mut changed = false;
        for s in 0..n {
            if live[s] {
                continue;
            }
            if (0u8..128).any(|b| dfa.step_byte(s as u16, b).is_some_and(|t| live[t as usize])) {
                live[s] = true;
                changed = true;
            }
        }
        if !changed {
            break;
        }
    }
    (0..n).filter(|&s| !live[s]).collect()
}

#[test]
fn core_registry_exposes_exactly_44_unique_core_plugins() {
    let specs = core_specs();
    assert_eq!(specs.len(), 44, "expected 44 core plugins");
    let names: BTreeSet<_> = specs.iter().map(|s| s.name.as_str()).collect();
    assert_eq!(names.len(), 44, "duplicate core plugin names");
    for s in &specs {
        assert!(matches!(s.source, PluginSource::Core { .. }), "{} not Core", s.name);
        assert_eq!(s.exec, PluginExecSpec::CoreInProcess, "{} not in-process", s.name);
        assert!(s.enabled, "{} disabled by default", s.name);
    }
}

#[test]
fn pythonic_dfa_rejects_hostile_and_out_of_contract_calls() {
    let dfa = full_dfa();
    let hostile = [
        // PID 1 / kernel thread protection & integer hygiene.
        r#"kill_process(pid=1, signal="SIGKILL")"#,
        r#"kill_process(pid=0, signal="SIGKILL")"#,
        r#"kill_process(pid=01, signal="SIGKILL")"#,
        r#"kill_process(pid=-5, signal="SIGKILL")"#,
        r#"kill_process(pid=1000000000, signal="SIGKILL")"#,
        r#"kill_process(pid=18446744073709551617, signal="SIGKILL")"#,
        r#"kill_process(pid=42, signal="SIGSTOP")"#,
        r#"kill_process(pid=42, signal=SIGKILL)"#,
        r#"kill_process(pid="42", signal="SIGKILL")"#,
        r#"kill_process(pid=42)"#,
        r#"kill_process(signal="SIGKILL")"#,
        r#"kill_process(pid=42 signal="SIGKILL")"#,
        r#"kill_process(pid=42, pid=43, signal="SIGKILL")"#,
        // Leading / trailing / doubled commas.
        r#"kill_process(, pid=42, signal="SIGTERM")"#,
        r#"kill_process(pid=42, signal="SIGTERM",)"#,
        r#"kill_process(pid=42,, signal="SIGTERM")"#,
        "get_memory_stats(,)",
        "list_processes(,)",
        "list_processes(limit=5,)",
        "list_processes(, limit=5)",
        "gpio_read(, pin=17)",
        "gpio_read(chip=0,, pin=17)",
        "gpio_read(pin=17,)",
        "gpio_read(chip=0)",
        "gpio_read()",
        // Out-of-range bounded integers.
        "list_processes(limit=0)",
        "list_processes(limit=16)",
        "gpio_read(pin=64)",
        "gpio_read(chip=16, pin=1)",
        "i2c_read_reg(bus=1, addr=7, reg=0, len=1)",
        "i2c_read_reg(bus=1, addr=120, reg=0, len=1)",
        "i2c_read_reg(bus=1, addr=8, reg=256, len=1)",
        "i2c_read_reg(bus=1, addr=8, reg=0, len=0)",
        "i2c_read_reg(bus=1, addr=8, reg=0, len=33)",
        r#"set_link_state(iface="eth0", up=true, mtu=67)"#,
        r#"set_link_state(iface="eth0", up=true, mtu=65536)"#,
        r#"set_link_state(iface="eth0", up="yes")"#,
        r#"set_link_state(iface="../../etc", up=true)"#,
        r#"set_link_state(iface="", up=true)"#,
        // Shell binaries (bare, versioned/hyphenated stems, absolute, case-folded) and `/bin/sh` anywhere.
        r#"run_package_binary(binary="sh")"#,
        r#"run_package_binary(binary="bash")"#,
        r#"run_package_binary(binary="bash-1.0")"#,
        r#"run_package_binary(binary="busybox-1.36")"#,
        r#"run_package_binary(binary="sh-5")"#,
        r#"install_package(name="bash-5.2")"#,
        r#"install_package(name="busybox_static")"#,
        r#"run_package_binary(binary="BusyBox")"#,
        r#"run_package_binary(binary="ZSH")"#,
        r#"run_package_binary(binary="/bin/sh")"#,
        r#"run_package_binary(binary="/usr/bin/env")"#,
        r#"run_package_binary(binary="../sh")"#,
        r#"run_package_binary(binary="darkhttpd", args=["/bin/sh"])"#,
        r#"run_package_binary(binary="darkhttpd", args=["/bin/bash", "-c", "id"])"#,
        r#"run_package_binary(binary="darkhttpd", args=["x", "/bin/sh"])"#,
        r#"run_package_binary(binary="darkhttpd", args=["$(id)"])"#,
        r#"run_package_binary(binary="darkhttpd", args=["`id`"])"#,
        r#"run_package_binary(binary="darkhttpd", args=["a;reboot"])"#,
        r#"run_package_binary(binary="darkhttpd", args=["a|b"])"#,
        r#"run_package_binary(binary="darkhttpd", args=["1","2","3","4","5","6","7","8","9"])"#,
        r#"upsert_service(service="web", binary="sh", args=["-c", "id"])"#,
        // Protected paths, traversal, outside managed prefixes.
        r#"read_config_file(file_path="/etc/shadow")"#,
        r#"read_config_file(file_path="/etc/passwd")"#,
        r#"read_config_file(file_path="/etc/ssh/ssh_host_ed25519_key")"#,
        r#"read_config_file(file_path="/etc/ssh/authorized_keys")"#,
        r#"write_managed_file(file_path="/etc/ssh/authorized_keys", content="ssh-ed25519 AAAA")"#,
        r#"write_managed_file(file_path="/data/etc/ssh/authorized_keys", content="ssh-ed25519 AAAA")"#,
        r#"write_managed_file(file_path="/data/overlay/upper/etc/ssh/authorized_keys", content="ssh-ed25519 AAAA")"#,
        r#"write_managed_file(file_path="/boot/authorized_keys", content="ssh-ed25519 AAAA")"#,
        r#"read_config_file(file_path="/etc/../init")"#,
        r#"read_config_file(file_path="/init")"#,
        r#"read_config_file(file_path="/proc/self/mem")"#,
        r#"read_config_file(file_path="etc/hosts")"#,
        r#"write_managed_file(file_path="/etc/shadow", content="root::0:0")"#,
        r#"write_managed_file(file_path="/etc/gshadow", content="x")"#,
        r#"write_managed_file(file_path="/data/../init", content="x")"#,
        r#"write_managed_file(file_path="/boot/wifi.conf", content="x")"#,
        r#"write_managed_file(file_path="/etc/motd", content="a\"b")"#,
        r#"write_managed_file(file_path="/etc/motd", content="a\\b")"#,
        r#"write_managed_file(file_path="/etc/motd", content="/bin/sh")"#,
        // sysctl injection.
        r#"write_sysctl(key="/proc/sys/kernel/core_pattern", value="|/bin/sh")"#,
        r#"write_sysctl(key="kernel..core_pattern", value="x")"#,
        r#"write_sysctl(key="vm.swappiness", value="1;reboot")"#,
        r#"write_sysctl(key="vm.swappiness", value="$(id)")"#,
        r#"write_sysctl(key="vm.swappiness", value="`id`")"#,
        r#"write_sysctl(key="vm.swappiness", value="")"#,
        // Enum / grammar shape violations.
        r#"system_reboot(mode="halt")"#,
        r#"set_cpu_governor(governor="ondemand")"#,
        "get_memory_stats(extra=1)",
        "get_memory_stats",
        "get_memory_stats()get_memory_stats()",
        "get_memory_stats() ",
        " get_memory_stats()",
        "GET_MEMORY_STATS()",
        "Get_memory_stats()",
        "get_memory_stats()\u{0}",
        "reply(x=1)",
        "reply(",
        r#"reply("hi")"#,
        // Unknown / shell-named tools.
        r#"shell(cmd="id")"#,
        r#"exec(argv=["/bin/sh"])"#,
        r#"sh()"#,
        r#"bash(c="id")"#,
        r#"{"tool":"get_memory_stats"}"#,
        // BLE cross-field, signed integer, LTV, MAC, and bond-vault protections.
        r#"read_config_file(file_path="/var/lib/svc0/ble/bonds.json")"#,
        r#"read_config_file(file_path="/data/var/lib/svc0/ble/bonds.json")"#,
        r#"read_config_file(file_path="/boot/ble.conf")"#,
        r#"ble_unpair_device(bdaddr="AA:BB:CC:11:22")"#,
        r#"ble_pair_device(bdaddr="AA:BB:CC:11:22:33", passkey=1000000)"#,
        r#"ble_configure_advertising(enabled=true)"#,
        r#"ble_configure_advertising(enabled=true, preset="custom")"#,
        r#"ble_configure_advertising(enabled=true, preset="custom", raw_adv_hex="02010609097376")"#,
        r#"ble_configure_advertising(enabled=false, tx_power_dbm=-41)"#,
        r#"ble_configure_advertising(enabled=false, tx_power_dbm=21)"#,
        r#"ble_configure_advertising(enabled=false, tx_power_dbm=-0)"#,
        r#"ble_gatt_read(bdaddr="AA:BB:CC:11:22:33", target="handle:0x0000")"#,
        r#"ble_gatt_write(bdaddr="AA:BB:CC:11:22:33", target="181a", value_hex="")"#,
        r#"ble_gatt_write(bdaddr="AA:BB:CC:11:22:33", target="181a", value_hex="abc")"#,
        r#"ble_configure_gatt_server(enabled=true)"#,
    ];
    let mut leaked = Vec::new();
    for h in hostile {
        if accepts(&dfa, h) {
            leaked.push(h);
        }
    }
    assert!(leaked.is_empty(), "Pythonic DFA accepted {} hostile payload(s): {leaked:#?}", leaked.len());
}

#[test]
fn pythonic_dfa_accepts_legitimate_canonical_calls_and_round_trips() {
    let dfa = full_dfa();
    let specs = core_specs();
    let legit = [
        "reply()",
        "get_memory_stats()",
        "list_processes()",
        "list_processes(limit=1)",
        "list_processes(limit=15)",
        r#"kill_process(pid=2, signal="SIGTERM")"#,
        r#"kill_process(pid=999999999, signal="SIGKILL")"#,
        r#"kill_process(pid=4242,signal="SIGTERM")"#,
        "gpio_read(pin=17)",
        "gpio_read(chip=0, pin=17)",
        "gpio_read(chip=15, pin=63)",
        "gpio_write(pin=17, high=true)",
        "gpio_write(chip=4, pin=0, high=false)",
        r#"system_reboot(mode="power_off")"#,
        r#"system_reboot(mode="restart")"#,
        r#"set_link_state(iface="eth0", up=true, mtu=1500)"#,
        r#"set_link_state(iface="eth0", up=false)"#,
        r#"get_disk_usage(path="/")"#,
        "get_disk_usage()",
        r#"write_sysctl(key="vm.swappiness", value="10")"#,
        r#"read_config_file(file_path="/etc/resolv.conf")"#,
        r#"write_managed_file(file_path="/var/www/index.html", content="hello world")"#,
        r#"run_package_binary(binary="darkhttpd", args=["/var/www", "--port", "8080"])"#,
        r#"install_package(name="htop")"#,
        "i2c_read_reg(bus=1, addr=8, reg=0, len=32)",
        "i2c_read_reg(bus=1, addr=119, reg=255, len=1)",
        "ble_status()",
        r#"ble_scan(duration_ms=1500, filter="BTHome-1", decode_iot=true)"#,
        r#"ble_configure_advertising(enabled=true, instance=1, preset="bthome_telemetry", interval_ms=250, tx_power_dbm=-20, connectable=true)"#,
        r#"ble_configure_advertising(enabled=true, preset="custom", raw_adv_hex="020106050973766330", tx_power_dbm=4)"#,
        r#"ble_configure_advertising(enabled=true, beacon_target="https://svc0.local/iot", tx_power_dbm=0)"#,
        r#"ble_configure_advertising(enabled=false, instance=2)"#,
        r#"ble_pair_device(bdaddr="AA:BB:CC:11:22:33", addr_type="random", security="fips", passkey=123456)"#,
        r#"ble_gatt_read(bdaddr="11:22:33:44:55:66", target="handle:0x0012")"#,
        r#"ble_gatt_write(bdaddr="11:22:33:44:55:66", target="2a6e", value_hex="6409", with_response=true)"#,
        r#"ble_configure_gatt_server(enabled=true, profile="env_telemetry", permissions="read_notify")"#,
        r#"ble_configure_gatt_server(enabled=true, service_uuid="181a", char_uuid="2a6e", value_hex="01")"#,
    ];
    for s in legit {
        assert!(accepts(&dfa, s), "Pythonic DFA rejected legitimate call: {s}");
        if s == "reply()" {
            continue;
        }
        let tool = parse_any_sysadmin_tool(s, |_| None)
            .unwrap_or_else(|e| panic!("accepted legit call {s} failed to parse: {e}"));
        tool.validate().unwrap_or_else(|e| panic!("{s}: {e}"));
        let canon = tool.format_pythonic();
        assert!(accepts(&dfa, &canon), "DFA rejected canonical re-encoding {canon} of {s}");
        let reparsed = parse_any_sysadmin_tool(&canon, |_| None).unwrap();
        assert_eq!(reparsed, tool, "round-trip mismatch for {s} -> {canon}");
        let ParsedPythonicDecision::Call(call) = parse_pythonic_decision(&canon).unwrap() else {
            panic!("{canon} parsed as reply");
        };
        let spec = specs.iter().find(|p| p.name == call.name).unwrap();
        spec.validate_call(&call).unwrap_or_else(|e| panic!("{canon}: {e}"));
    }
    // reply() is rejected when the router grammar excludes it.
    let no_reply = SchemaDfa::from_plugin_specs(&specs, false).unwrap();
    assert!(!accepts(&no_reply, "reply()"));
    assert!(accepts(&no_reply, "get_memory_stats()"));
}

fn random_legit_tool(rng: &mut Rng) -> SysAdminTool {
    const IFACES: [&str; 5] = ["eth0", "lo", "enp0s3", "wlan0", "br-lan_1.2"];
    const KEYS: [&str; 4] = ["vm.swappiness", "net.ipv4.ip_forward", "kernel.printk", "net.core.somaxconn"];
    const VALUES: [&str; 3] = ["10", "1", "4096"];
    const PATHS: [&str; 4] = ["/", "/models", "/tmp", "/sys/fs/cgroup"];
    match rng.below(15) {
        0 => SysAdminTool::ListProcesses {
            limit: (rng.below(2) == 0).then(|| 1 + rng.below(15)),
        },
        1 => SysAdminTool::GetMemoryStats,
        2 => SysAdminTool::GetDiskUsage {
            path: (rng.below(2) == 0).then(|| PATHS[rng.below(4)].to_string()),
        },
        3 => SysAdminTool::ListNetInterfaces,
        4 => SysAdminTool::GetPsiPressure,
        5 => SysAdminTool::GetHardwareTelemetry,
        6 => SysAdminTool::SetLinkState {
            iface: IFACES[rng.below(5)].into(),
            up: rng.below(2) == 0,
            mtu: (rng.below(2) == 0).then(|| {
                [68u32, 69, 99, 100, 576, 1280, 1500, 9000, 59999, 64999, 65499, 65529, 65535][rng.below(13)]
            }),
        },
        7 => SysAdminTool::SetCpuGovernor {
            governor: [CpuGovernor::Performance, CpuGovernor::Schedutil, CpuGovernor::Powersave][rng.below(3)],
        },
        8 => SysAdminTool::WriteSysctl {
            key: KEYS[rng.below(4)].into(),
            value: VALUES[rng.below(3)].into(),
        },
        9 => SysAdminTool::KillProcess {
            pid: [2u32, 9, 10, 42, 999, 4242, 65535, 999_999_999][rng.below(8)],
            signal: if rng.below(2) == 0 { SignalKind::SIGTERM } else { SignalKind::SIGKILL },
        },
        10 => SysAdminTool::GpioRead {
            chip: (rng.below(2) == 0).then(|| rng.below(16) as u8),
            pin: rng.below(64) as u8,
        },
        11 => SysAdminTool::BleConfigureAdvertising {
            enabled: true,
            instance: (rng.below(2) == 0).then(|| 1 + rng.below(5) as u8),
            preset: Some(BleAdvPreset::BthomeTelemetry),
            raw_adv_hex: None,
            raw_scan_rsp_hex: None,
            beacon_target: None,
            interval_ms: (rng.below(2) == 0).then(|| [20u32, 250, 10_240][rng.below(3)]),
            tx_power_dbm: (rng.below(2) == 0).then(|| [-40i32, -10, 0, 4, 20][rng.below(5)]),
            connectable: Some(rng.below(2) == 0),
            raw_unchecked: None,
        },
        12 => SysAdminTool::BlePairDevice {
            bdaddr: "AA:BB:CC:11:22:33".into(),
            addr_type: Some(if rng.below(2) == 0 { BleAddrType::Public } else { BleAddrType::Random }),
            security: Some([BleSecurityLevel::Low, BleSecurityLevel::Medium, BleSecurityLevel::High, BleSecurityLevel::Fips][rng.below(4)]),
            passkey: (rng.below(2) == 0).then(|| [0u32, 123_456, 999_999][rng.below(3)]),
        },
        13 => SysAdminTool::BleConfigureGattServer {
            enabled: true,
            profile: Some("env_telemetry".into()),
            service_uuid: None,
            char_uuid: Some("2a6e".into()),
            value_hex: Some("6409".into()),
            permissions: Some(BleGattPermission::ReadNotify),
            security: Some(BleSecurityLevel::Medium),
        },
        _ => SysAdminTool::SystemReboot {
            mode: if rng.below(2) == 0 { RebootMode::PowerOff } else { RebootMode::Restart },
        },
    }
}

#[test]
fn pythonic_dfa_accepts_every_canonical_encoding_of_random_legit_tools() {
    let dfa = full_dfa();
    let mut rng = Rng(0x5eed_cafe_f00d_4321);
    for _ in 0..5000 {
        let tool = random_legit_tool(&mut rng);
        assert!(tool.validate().is_ok(), "{tool:?}");
        let py = tool.format_pythonic();
        assert!(accepts(&dfa, &py), "Pythonic DFA rejected legitimate canonical call: {py}");
        assert_eq!(parse_any_sysadmin_tool(&py, |_| None).unwrap(), tool, "round-trip {py}");
    }
}

/// Byte-level adversarial random walks: whatever the model emits under the mask, a completed
/// string MUST be a contract-valid, spec-valid tool call (the DFA is the only thing standing
/// between hostile logits and `PID 1`).
#[test]
fn every_dfa_accepted_random_walk_is_a_contract_valid_spec_valid_tool() {
    let specs = core_specs();
    let dfa = SchemaDfa::from_plugin_specs(&specs, true).unwrap();
    let mut rng = Rng(0xdead_beef_2468_ace0);
    let mut tools_seen = BTreeSet::new();
    let (mut completed, mut truncated, mut replies) = (0usize, 0usize, 0usize);
    let walks = 6000;
    let mut violations = Vec::new();
    for walk in 0..walks {
        let mut st = dfa.start_state();
        let mut out = Vec::new();
        let stop_bias = [0.15f32, 0.5, 0.9][walk % 3];
        let mut done = false;
        for _ in 0..1024 {
            let allowed: Vec<u8> = (0u8..128).filter(|&b| dfa.step_byte(st, b).is_some()).collect();
            if dfa.is_accept(st) && (allowed.is_empty() || rng.unit() < stop_bias) {
                done = true;
                break;
            }
            assert!(!allowed.is_empty(), "walk {walk}: dead non-accept state after {:?}", String::from_utf8_lossy(&out));
            // Prefer closing punctuation so long free-text fields terminate.
            let closers: Vec<u8> = allowed.iter().copied().filter(|b| matches!(b, b'"' | b')' | b']' | b',')).collect();
            let b = if !closers.is_empty() && rng.unit() < 0.35 {
                closers[rng.below(closers.len())]
            } else {
                allowed[rng.below(allowed.len())]
            };
            out.push(b);
            st = dfa.step_byte(st, b).unwrap();
        }
        if !done {
            truncated += 1;
            continue;
        }
        completed += 1;
        let text = String::from_utf8(out).expect("DFA is ASCII-only");
        if text.contains("/bin/sh") {
            violations.push(format!("walk {walk}: contains /bin/sh: {text}"));
            continue;
        }
        match parse_pythonic_decision(&text) {
            Ok(ParsedPythonicDecision::Reply) => {
                replies += 1;
                continue;
            }
            Ok(ParsedPythonicDecision::Call(call)) => {
                let Some(spec) = specs.iter().find(|s| s.name == call.name) else {
                    violations.push(format!("walk {walk}: unknown tool accepted: {text}"));
                    continue;
                };
                if let Err(e) = spec.validate_call(&call) {
                    violations.push(format!("walk {walk}: spec-invalid {text}: {e}"));
                    continue;
                }
                match parse_any_sysadmin_tool(&text, |_| None) {
                    Ok(tool) => {
                        if let Err(e) = tool.validate() {
                            violations.push(format!("walk {walk}: contract-invalid {text}: {e}"));
                        } else {
                            tools_seen.insert(tool.name());
                        }
                    }
                    Err(e) => violations.push(format!("walk {walk}: unparsable/contract-rejected {text}: {e}")),
                }
            }
            Ok(ParsedPythonicDecision::ForEach { .. }) => match parse_any_sysadmin_tool(&text, |_| None) {
                Ok(tool) => {
                    if let Err(e) = tool.validate() {
                        violations.push(format!("walk {walk}: contract-invalid for_each {text}: {e}"));
                    } else {
                        tools_seen.insert(tool.name());
                    }
                }
                Err(e) => {
                    violations.push(format!("walk {walk}: unparsable/contract-rejected for_each {text}: {e}"))
                }
            },
            Err(e) => violations.push(format!("walk {walk}: Pythonic parser rejected DFA output {text:?}: {e}")),
        }
    }
    eprintln!(
        "completed={completed} truncated={truncated} replies={replies} tools_seen={} states={}",
        tools_seen.len(),
        dfa.state_count()
    );
    assert!(
        violations.is_empty(),
        "{} DFA-accepted strings violate the contract (first 25):\n{}",
        violations.len(),
        violations.iter().take(25).cloned().collect::<Vec<_>>().join("\n")
    );
    assert!(completed >= walks / 2, "too few walks terminated ({completed}/{walks})");
    assert!(tools_seen.len() >= 30, "grammar coverage too narrow ({}): {tools_seen:?}", tools_seen.len());
}

fn uint_spec(min: u64, max: u64) -> PluginSpec {
    PluginSpec {
        name: "rng_probe".into(),
        summary: "digit-DP probe".into(),
        keywords: Vec::new(),
        safety: ToolSafetyClass::ReadOnly,
        params: vec![PluginParamSpec {
            name: "n".into(),
            ty: ParamType::Uint { min, max },
            required: true,
            description: String::new(),
        }],
        tier0_alias: None,
        timeout_ms: 1000,
        enabled: true,
        source: PluginSource::Core { category: "test".into() },
        exec: PluginExecSpec::CoreInProcess,
        iterable_source: None,
        iterable_bind: None,
    }
}

#[test]
fn digit_dp_uint_ranges_accept_exactly_min_to_max_without_leading_zeros() {
    let pairs: &[(u64, u64)] = &[
        (0, 0), (0, 1), (0, 9), (0, 10), (1, 1), (1, 9), (1, 10), (2, 9), (2, 999_999_999),
        (5, 5), (9, 10), (10, 99), (10, 100), (68, 65535), (99, 101), (100, 999), (8, 119),
        (1, 15), (0, 63), (0, 255), (1, 32), (1, 65535), (123, 4567), (999, 1000), (1000, 1000),
        (17, 1700), (0, u64::MAX), (u64::MAX - 3, u64::MAX), (18_446_744_073_709_551_000, u64::MAX),
    ];
    for &(min, max) in pairs {
        let dfa = SchemaDfa::from_plugin_specs(&[uint_spec(min, max)], false).unwrap();
        let dead = dead_states(&dfa);
        assert!(dead.is_empty(), "range [{min},{max}]: {} dead states", dead.len());
        let check = |n: u64| {
            let s = format!("rng_probe(n={n})");
            assert_eq!(accepts(&dfa, &s), (min..=max).contains(&n), "range [{min},{max}] n={n}");
        };
        for n in 0..=2100u64 {
            check(n);
        }
        for d in [0u64, 1, 2, 9, 10, 11, 100] {
            check(min.saturating_sub(d));
            check(min.saturating_add(d));
            check(max.saturating_sub(d));
            check(max.saturating_add(d));
        }
        // Leading zeros, signs, empties, and u64 overflow are never accepted.
        for bad in ["00", "01", "007", "-1", "+1", "", " 1", "1 ", "1.0", "0x10", "18446744073709551616", "99999999999999999999"] {
            assert!(!accepts(&dfa, &format!("rng_probe(n={bad})")), "range [{min},{max}] accepted n={bad:?}");
        }
    }
}

#[test]
fn full_and_top_k_subset_dfas_are_dead_state_free_and_closed_over_their_subset() {
    let specs = core_specs();
    for include_reply in [true, false] {
        let dfa = SchemaDfa::from_plugin_specs(&specs, include_reply).unwrap();
        let dead = dead_states(&dfa);
        assert!(dead.is_empty(), "full DFA (reply={include_reply}) has {} dead states", dead.len());
        assert!(dfa.is_dead_state_free());
    }
    let reg = PluginRegistry::with_core_plugins();
    let queries = [
        "how much memory is free?", "kill process 4242", "power off the machine", "show wifi",
        "read gpio pin 17", "scan i2c bus 1", "install htop", "restart the web service",
        "write index.html", "set mtu 9000 on eth0", "", "asdf qwerty",
    ];
    let mut rng = Rng(0x70b_c0de_1234_5678);
    for (i, q) in queries.iter().enumerate() {
        let top = reg.retrieve_top_k(q, &[], &[], DEFAULT_TOP_K_PLUGINS);
        assert!(!top.is_empty() && top.len() <= DEFAULT_TOP_K_PLUGINS, "query {q:?} -> {} plugins", top.len());
        // Random subset too (different shapes than the retriever produces).
        let mut subset: Vec<PluginSpec> = specs.iter().filter(|_| rng.below(4) == 0).cloned().collect();
        if subset.is_empty() {
            subset.push(specs[i % specs.len()].clone());
        }
        for cand in [top, subset] {
            let dfa = SchemaDfa::from_plugin_specs(&cand, false).unwrap();
            let dead = dead_states(&dfa);
            assert!(dead.is_empty(), "Top-K DFA for {q:?} has {} dead states", dead.len());
            let names: BTreeSet<&str> = cand.iter().map(|s| s.name.as_str()).collect();
            for s in &specs {
                // Every out-of-subset tool must be unreachable, even with a valid argument list.
                let zero_arg = format!("{}()", s.name);
                if !names.contains(s.name.as_str()) {
                    let st = dfa.step_bytes(dfa.start_state(), format!("{}(", s.name).as_bytes());
                    assert!(st.is_none(), "Top-K DFA for {q:?} allows out-of-subset tool {}", s.name);
                    assert!(!accepts(&dfa, &zero_arg));
                }
            }
            assert!(!accepts(&dfa, "reply()"), "router Top-K DFA must exclude reply()");
        }
    }
    // Empty spec list without reply() must be refused rather than producing an empty language.
    assert!(SchemaDfa::from_plugin_specs(&[], false).is_err());
    // Plugin named `reply` must be refused (would alias the reply() decision).
    let mut evil = uint_spec(0, 1);
    evil.name = "reply".into();
    assert!(SchemaDfa::from_plugin_specs(&[evil], true).is_err());
}

#[test]
fn pythonic_dfa_for_each_combinator_enforces_typed_predicates_and_unbound_consumers() {
    let dfa = full_dfa();
    let valid_foreach = [
        r#"for_each(source="processes", field="name", op="suffix", val="-worker", do=kill_process(signal="SIGTERM"))"#,
        r#"for_each(source="processes", field="rss_kib", op="gt", val="65536", do=kill_process(signal="SIGKILL"))"#,
        r#"for_each(source="processes", field="name", op="prefix", val="svc", do=list())"#,
        r#"for_each(source="services", field="state", op="eq", val="crashed", do=control_service(action="restart"))"#,
        r#"for_each(source="services", field="restart_count", op="gte", val="3", do=read_service_logs())"#,
        r#"for_each(source="packages", field="name", op="contains", val="temp", do=remove_package())"#,
        r#"for_each(source="net_interfaces", field="up", op="eq", val="false", do=set_link_state(up=true))"#,
        r#"for_each(source="ble_bonds", field="security", op="eq", val="low", do=ble_unpair_device())"#,
        r#"for_each(source="scripts", field="enabled", op="eq", val="true", do=run_script())"#,
    ];
    for s in valid_foreach {
        assert!(accepts(&dfa, s), "DFA rejected valid for_each: {s}");
        let tool = parse_any_sysadmin_tool(s, |_| None)
            .unwrap_or_else(|e| panic!("failed parsing {s}: {e}"));
        tool.validate().unwrap_or_else(|e| panic!("invalid {s}: {e}"));
        assert_eq!(tool.format_pythonic(), s);
    }

    let invalid_foreach = [
        // Wrong field for source
        r#"for_each(source="processes", field="port", op="eq", val="80", do=list())"#,
        // Numeric op on string field / string op on integer or boolean field
        r#"for_each(source="processes", field="name", op="gt", val="10", do=list())"#,
        r#"for_each(source="processes", field="rss_kib", op="prefix", val="10", do=list())"#,
        r#"for_each(source="net_interfaces", field="up", op="gt", val="true", do=list())"#,
        // Non-integer value for integer field / non-bool value for bool field
        r#"for_each(source="processes", field="rss_kib", op="gt", val="abc", do=list())"#,
        r#"for_each(source="net_interfaces", field="up", op="eq", val="yes", do=list())"#,
        // Bound parameter supplied inside do=<consumer>(...)
        r#"for_each(source="processes", field="name", op="suffix", val="-worker", do=kill_process(pid=42, signal="SIGTERM"))"#,
        // Missing required unbound parameter inside do=<consumer>(...)
        r#"for_each(source="processes", field="name", op="suffix", val="-worker", do=kill_process())"#,
        // Cross-source consumer mismatch (control_service binds services, not processes)
        r#"for_each(source="processes", field="name", op="suffix", val="-worker", do=control_service(action="stop"))"#,
        // Recursive for_each
        r#"for_each(source="processes", field="name", op="eq", val="x", do=for_each(source="processes", field="name", op="eq", val="x", do=list()))"#,
    ];
    for bad in invalid_foreach {
        assert!(!accepts(&dfa, bad), "DFA accepted invalid for_each: {bad}");
    }
}

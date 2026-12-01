use std::collections::{BTreeMap, HashSet};
use std::fs;
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicU64, Ordering};
use std::sync::Arc;
use std::time::Instant;

use abi_contract::{
    BleAddrType, BleAdvPreset, BleGattPermission, BleIoCapability, BleScMode, BleSecurityLevel,
    ConversationTurn, CpuGovernor, KernelEvent, ParamType, PluginCall, PluginFilter, PluginHost,
    PluginSource, PluginValue, PsiResource, RebootMode, ServiceAction, SignalKind, SysAdminTool,
    ToolSafetyClass, TurnRole, FORBIDDEN_SHELL_BINARIES,
};

use crate::{
    core_plugin_specs, manifest::RESERVED_TIER0_COMMANDS, parse_plugin_manifest, PluginRegistry,
    PluginRegistryConfig,
};

static TEST_DIR_SEQ: AtomicU64 = AtomicU64::new(1);

struct TempDirGuard {
    path: PathBuf,
}

impl TempDirGuard {
    fn new(prefix: &str) -> Self {
        let id = TEST_DIR_SEQ.fetch_add(1, Ordering::Relaxed);
        let path = std::env::temp_dir().join(format!(
            "svc0-plugin-reg-{prefix}-{}-{id}",
            std::process::id()
        ));
        let _ = fs::remove_dir_all(&path);
        fs::create_dir_all(&path).expect("create temp test dir");
        Self { path }
    }

    fn path(&self) -> &Path {
        &self.path
    }
}

impl Drop for TempDirGuard {
    fn drop(&mut self) {
        let _ = fs::remove_dir_all(&self.path);
    }
}

fn sample_all_44_core_tools() -> Vec<SysAdminTool> {
    vec![
        SysAdminTool::ListProcesses { limit: Some(10) },
        SysAdminTool::GetMemoryStats,
        SysAdminTool::GetDiskUsage {
            path: Some("/data".into()),
        },
        SysAdminTool::ListNetInterfaces,
        SysAdminTool::GetPsiPressure,
        SysAdminTool::ReadKernelLogs {
            lines: Some(20),
            since_sec: Some(300),
        },
        SysAdminTool::GetHardwareTelemetry,
        SysAdminTool::SetLinkState {
            iface: "eth0".into(),
            up: true,
            mtu: Some(1500),
        },
        SysAdminTool::SetCpuGovernor {
            governor: CpuGovernor::Schedutil,
        },
        SysAdminTool::WriteSysctl {
            key: "vm.swappiness".into(),
            value: "10".into(),
        },
        SysAdminTool::KillProcess {
            pid: 4242,
            signal: SignalKind::SIGTERM,
        },
        SysAdminTool::SystemReboot {
            mode: RebootMode::Restart,
        },
        SysAdminTool::SearchPackages {
            query: "darkhttpd".into(),
        },
        SysAdminTool::ListInstalledPackages,
        SysAdminTool::InstallPackage {
            name: "caddy".into(),
        },
        SysAdminTool::RemovePackage {
            name: "caddy".into(),
        },
        SysAdminTool::ListServices,
        SysAdminTool::ReadServiceLogs {
            service: "web".into(),
            lines: Some(25),
            since_sec: Some(120),
        },
        SysAdminTool::UpsertService {
            service: "web".into(),
            binary: "darkhttpd".into(),
            args: vec!["/var/www".into(), "--port".into(), "8080".into()],
            port: Some(8080),
        },
        SysAdminTool::ControlService {
            service: "web".into(),
            action: ServiceAction::Restart,
        },
        SysAdminTool::RunPackageBinary {
            binary: "curl".into(),
            args: vec!["-X".into(), "POST".into(), "http://127.0.0.1:8080".into()],
        },
        SysAdminTool::ReadConfigFile {
            file_path: "/etc/hosts".into(),
        },
        SysAdminTool::WriteManagedFile {
            file_path: "/var/www/index.html".into(),
            content: "<h1>svc0-os</h1>".into(),
        },
        SysAdminTool::GetWifiStatus,
        SysAdminTool::ScanWifiNetworks,
        SysAdminTool::ConnectWifi {
            ssid: "LabWifi".into(),
            psk: Some("supersecret".into()),
        },
        SysAdminTool::GpioInfo,
        SysAdminTool::GpioRead {
            chip: Some(0),
            pin: 17,
        },
        SysAdminTool::GpioWrite {
            chip: Some(0),
            pin: 17,
            high: true,
        },
        SysAdminTool::I2cScan { bus: 1 },
        SysAdminTool::I2cReadReg {
            bus: 1,
            addr: 0x76,
            reg: 0xD0,
            len: Some(1),
        },
        SysAdminTool::I2cWriteReg {
            bus: 1,
            addr: 0x76,
            reg: 0xF4,
            value: 0x27,
        },
        SysAdminTool::BleStatus,
        SysAdminTool::BleConfigureAdapter {
            powered: Some(true),
            name: Some("svc0-edge".into()),
            connectable: Some(true),
            bondable: Some(true),
            sc_mode: Some(BleScMode::Only),
            io_cap: Some(BleIoCapability::DisplayYesNo),
            privacy: Some(true),
            passkey: Some(123_456),
        },
        SysAdminTool::BleScan {
            duration_ms: Some(1_500),
            filter: Some("BTHome".into()),
            decode_iot: Some(true),
        },
        SysAdminTool::BleConfigureAdvertising {
            enabled: true,
            instance: Some(1),
            preset: Some(BleAdvPreset::BthomeTelemetry),
            raw_adv_hex: None,
            raw_scan_rsp_hex: None,
            beacon_target: None,
            interval_ms: Some(250),
            tx_power_dbm: Some(-10),
            connectable: Some(true),
            raw_unchecked: Some(false),
        },
        SysAdminTool::BlePairDevice {
            bdaddr: "AA:BB:CC:11:22:33".into(),
            addr_type: Some(BleAddrType::Random),
            security: Some(BleSecurityLevel::Fips),
            passkey: Some(654_321),
        },
        SysAdminTool::BleUnpairDevice {
            bdaddr: "AA:BB:CC:11:22:33".into(),
        },
        SysAdminTool::BleGattInspect {
            bdaddr: "11:22:33:44:55:66".into(),
            addr_type: Some(BleAddrType::Public),
            security: Some(BleSecurityLevel::High),
        },
        SysAdminTool::BleGattRead {
            bdaddr: "11:22:33:44:55:66".into(),
            target: "battery_level".into(),
            addr_type: None,
            security: None,
        },
        SysAdminTool::BleGattWrite {
            bdaddr: "11:22:33:44:55:66".into(),
            target: "handle:0x0012".into(),
            value_hex: "01ff".into(),
            with_response: Some(true),
            addr_type: Some(BleAddrType::Public),
            security: Some(BleSecurityLevel::Medium),
        },
        SysAdminTool::BleConfigureGattServer {
            enabled: true,
            profile: Some("env_telemetry".into()),
            service_uuid: None,
            char_uuid: Some("2a6e".into()),
            value_hex: Some("6409".into()),
            permissions: Some(BleGattPermission::ReadNotify),
            security: Some(BleSecurityLevel::Medium),
        },
        SysAdminTool::ListScripts,
        SysAdminTool::RunScript {
            script: "fan-guard".into(),
            args: vec!["relay_pin=17".into()],
        },
    ]
}

#[test]
fn all_44_core_plugins_roundtrip_and_metadata_valid() {
    let specs = core_plugin_specs();
    assert_eq!(specs.len(), 44, "expected exactly 44 core plugins");

    let mut names = HashSet::new();
    let mut aliases = HashSet::new();
    for spec in &specs {
        assert!(names.insert(spec.name.clone()), "duplicate core plugin {}", spec.name);
        assert!(
            spec.summary.len() < 85 && !spec.summary.is_empty(),
            "summary for {} out of 1..85 bounds: len={}",
            spec.name,
            spec.summary.len()
        );
        assert!(
            !spec.keywords.is_empty(),
            "core plugin {} missing keywords",
            spec.name
        );
        if let Some(ref alias) = spec.tier0_alias {
            assert!(alias.starts_with('!'));
            assert!(
                aliases.insert(alias.clone()),
                "duplicate core tier0_alias {alias}"
            );
        }
        assert!(matches!(spec.source, PluginSource::Core { .. }));
        assert!(spec.enabled);
        let compact = spec.format_compact_signature();
        assert!(compact.starts_with(&spec.name));
        let fg = spec.format_function_gemma_decl();
        assert!(fg.contains(&spec.name));
    }

    let reg = PluginRegistry::with_core_plugins();
    let tools = sample_all_44_core_tools();
    assert_eq!(tools.len(), 44);

    let mut covered = HashSet::new();
    for tool in tools {
        let call = tool.to_plugin_call();
        covered.insert(call.name.clone());
        let spec = reg
            .get_plugin(&call.name)
            .unwrap_or_else(|| panic!("missing core plugin {}", call.name));
        spec.validate_call(&call)
            .unwrap_or_else(|e| panic!("validate_call failed for {}: {e}", call.name));
        let resolved = reg
            .resolve_call(&call)
            .unwrap_or_else(|e| panic!("resolve_call failed for {}: {e}", call.name));
        assert_eq!(resolved, tool, "roundtrip mismatch for {}", call.name);

        assert_eq!(spec.safety, tool.safety_class());
    }
    assert_eq!(covered.len(), 44);

    // Also verify optional-omitted variants & dynamic-safety variants roundtrip cleanly
    let extra_roundtrips = vec![
        SysAdminTool::ListProcesses { limit: None },
        SysAdminTool::GetDiskUsage { path: None },
        SysAdminTool::ReadKernelLogs {
            lines: None,
            since_sec: None,
        },
        SysAdminTool::SetLinkState {
            iface: "eth0".into(),
            up: false,
            mtu: None,
        },
        SysAdminTool::ReadServiceLogs {
            service: "web".into(),
            lines: None,
            since_sec: None,
        },
        SysAdminTool::UpsertService {
            service: "redis".into(),
            binary: "redis-server".into(),
            args: vec![],
            port: None,
        },
        SysAdminTool::ControlService {
            service: "web".into(),
            action: ServiceAction::Stop,
        },
        SysAdminTool::RunPackageBinary {
            binary: "git".into(),
            args: vec!["--version".into()],
        },
        SysAdminTool::ConnectWifi {
            ssid: "OpenNet".into(),
            psk: None,
        },
        SysAdminTool::GpioRead {
            chip: None,
            pin: 4,
        },
        SysAdminTool::GpioWrite {
            chip: None,
            pin: 4,
            high: false,
        },
        SysAdminTool::I2cReadReg {
            bus: 1,
            addr: 0x76,
            reg: 0xD0,
            len: None,
        },
        SysAdminTool::RunScript {
            script: "/data/scripts/fan-guard.svc0".into(),
            args: vec![],
        },
    ];
    for tool in extra_roundtrips {
        let call = tool.to_plugin_call();
        let spec = reg.get_plugin(&call.name).unwrap();
        spec.validate_call(&call).unwrap();
        assert_eq!(reg.resolve_call(&call).unwrap(), tool);
    }

    // Check parameter bounds match SysAdminTool::validate()
    let bad_calls = vec![
        PluginCall {
            name: "kill_process".into(),
            args: BTreeMap::from([
                ("pid".into(), PluginValue::Uint(1)),
                ("signal".into(), PluginValue::Str("SIGKILL".into())),
            ]),
        },
        PluginCall {
            name: "set_link_state".into(),
            args: BTreeMap::from([
                ("iface".into(), PluginValue::Str("eth0".into())),
                ("up".into(), PluginValue::Bool(true)),
                ("mtu".into(), PluginValue::Uint(67)),
            ]),
        },
        PluginCall {
            name: "upsert_service".into(),
            args: BTreeMap::from([
                ("service".into(), PluginValue::Str("web".into())),
                ("binary".into(), PluginValue::Str("bash".into())),
                ("port".into(), PluginValue::Uint(0)),
            ]),
        },
        PluginCall {
            name: "gpio_read".into(),
            args: BTreeMap::from([
                ("chip".into(), PluginValue::Uint(16)),
                ("pin".into(), PluginValue::Uint(17)),
            ]),
        },
        PluginCall {
            name: "gpio_read".into(),
            args: BTreeMap::from([("pin".into(), PluginValue::Uint(64))]),
        },
        PluginCall {
            name: "i2c_read_reg".into(),
            args: BTreeMap::from([
                ("bus".into(), PluginValue::Uint(1)),
                ("addr".into(), PluginValue::Uint(7)),
                ("reg".into(), PluginValue::Uint(0)),
            ]),
        },
        PluginCall {
            name: "i2c_read_reg".into(),
            args: BTreeMap::from([
                ("bus".into(), PluginValue::Uint(1)),
                ("addr".into(), PluginValue::Uint(0x76)),
                ("reg".into(), PluginValue::Uint(0)),
                ("len".into(), PluginValue::Uint(33)),
            ]),
        },
        PluginCall {
            name: "connect_wifi".into(),
            args: BTreeMap::from([
                ("ssid".into(), PluginValue::Str("ok".into())),
                ("psk".into(), PluginValue::Str("short".into())),
            ]),
        },
        PluginCall {
            name: "read_config_file".into(),
            args: BTreeMap::from([("file_path".into(), PluginValue::Str("/etc/shadow".into()))]),
        },
    ];
    for call in bad_calls {
        assert!(
            reg.resolve_call(&call).is_err(),
            "expected bad call {:?} to fail validation",
            call
        );
    }
}

#[test]
fn manifest_parser_supports_all_directives_and_types() {
    let raw = r#"
# Chrony NTP diagnostic & sync plugin
@plugin chrony_sync
@summary Query or force NTP synchronization via chronyc
@keywords ntp, time, clock, chrony, sync
@tier0 !ntp
@safety reversible
@timeout_ms 4500

@param mode: enum[tracking|sources|makestep] = tracking "Chrony subcommand"
@param max_wait?: u16 = 30 "Wait seconds"
@param verbose?: bool = false "Verbose output"
@param iface?: iface "Optional network interface"
@param key?: sysctl_key "Optional sysctl key"
@param mount?: mount_path "Optional mount path"
@param conf?: managed_path "Optional config path"
@param hook?: script "Optional script hook"
@param label?: ident[max=24,dot_plus,no_shell] "Tag identifier"
@param note?: str[2..64] "Printable note"
@param extra?: token[max=48] "Safe token"
@param flags?: list[ident, max=4] "Extra flags"
@param extra_args?: list[token, max=3] "Extra CLI args"
@param byte_val?: u8 "Byte param"
@param count32?: u32 "Count32 param"
@param count64?: u64 "Count64 param"
@param bounded?: uint[10..99] "Bounded uint"

@snapshot_file /etc/chrony/chrony.conf
@probe_service chronyd
@exec argv /usr/bin/chronyc ${mode} -n
"#;

    let spec = parse_plugin_manifest(
        raw,
        "chrony",
        "/usr/lib/svc0/plugins/chrony_sync.plugin",
        true,
    )
    .expect("valid manifest");

    assert_eq!(spec.name, "chrony_sync");
    assert_eq!(spec.tier0_alias.as_deref(), Some("!ntp"));
    assert_eq!(spec.safety, ToolSafetyClass::Reversible);
    assert_eq!(spec.timeout_ms, 4500);
    assert_eq!(spec.params.len(), 17);
    assert_eq!(
        spec.params[0].ty,
        ParamType::Enum {
            values: vec!["tracking".into(), "sources".into(), "makestep".into()]
        }
    );
    assert_eq!(spec.params[1].ty, ParamType::Uint { min: 0, max: 65535 });
    assert!(!spec.params[1].required);
    assert_eq!(
        spec.params[16].ty,
        ParamType::Uint { min: 10, max: 99 }
    );
    assert!(matches!(
        spec.source,
        PluginSource::Package {
            sha256_verified: true,
            ..
        }
    ));

    // Verify stdio and script manifests as well as JSON PluginSpec manifests
    let stdio_raw = r#"
@plugin sqlite_query
@summary Execute read-only SQLite query via stdio IPC
@keywords sqlite, sql, db, query
@safety read_only
@exec stdio /usr/bin/svc0-sqlite-plugin
@param db_path: managed_path "Database path"
@param sql: ascii[1..256] "SQL query"
"#;
    let stdio_spec = parse_plugin_manifest(stdio_raw, "sqlite", "/etc/svc0/plugins/sqlite.plugin", false)
        .expect("stdio manifest");
    assert_eq!(stdio_spec.timeout_ms, 5000);

    let script_raw = r#"
@plugin night_backup
@summary Trigger nightly /data backup script
@keywords backup, archive, nightly
@safety read_only
@exec script /data/scripts/backup.svc0
"#;
    let script_spec =
        parse_plugin_manifest(script_raw, "backup-scripts", "/etc/svc0/plugins/backup.plugin", true)
            .expect("script manifest");
    assert!(matches!(
        script_spec.exec,
        abi_contract::PluginExecSpec::Script { .. }
    ));

    let json_raw = serde_json::to_string(&stdio_spec).unwrap();
    let json_parsed =
        parse_plugin_manifest(&json_raw, "sqlite-pkg", "/usr/lib/svc0/plugins/sq.plugin", true)
            .expect("JSON manifest");
    assert!(matches!(
        json_parsed.source,
        PluginSource::Package {
            ref package,
            sha256_verified: true,
            ..
        } if package == "sqlite-pkg"
    ));
}

#[test]
fn manifest_parser_rejects_hostile_inputs() {
    let mut bad_cases: Vec<(&str, &str)> = vec![
        (
            "shadow core plugin",
            "@plugin list_processes\n@summary Shadow\n@safety read_only\n@exec argv /usr/bin/true\n",
        ),
        (
            "reserved reply name",
            "@plugin reply\n@summary Bad\n@safety read_only\n@exec argv /usr/bin/true\n",
        ),
        (
            "bad plugin identifier",
            "@plugin BadName\n@summary Bad\n@safety read_only\n@exec argv /usr/bin/true\n",
        ),
        (
            "shell binary in argv",
            "@plugin pwn_tool\n@summary Bad\n@safety destructive\n@exec argv /bin/sh -c id\n",
        ),
        (
            "multi-call shell binary in stdio",
            concat!(
                "@plugin pwn_stdio\n@summary Bad\n@safety destructive\n@exec stdio /usr/bin/busy",
                "box\n"
            ),
        ),
        (
            "path traversal in argv",
            "@plugin pwn_arg\n@summary Bad\n@safety read_only\n@exec argv /usr/bin/cat ../../etc/shadow\n",
        ),
        (
            "undeclared placeholder in argv",
            "@plugin bad_tpl\n@summary Bad\n@safety read_only\n@exec argv /usr/bin/chronyc ${missing}\n",
        ),
        (
            "non-svc0 script",
            "@plugin bad_script\n@summary Bad\n@safety read_only\n@exec script /data/scripts/run.sh\n",
        ),
        (
            "protected snapshot_file",
            "@plugin bad_snap\n@summary Bad\n@safety reversible\n@snapshot_file /etc/shadow\n@exec argv /usr/bin/true\n",
        ),
        (
            "shell probe_service",
            "@plugin bad_probe\n@summary Bad\n@safety reversible\n@probe_service bash\n@exec argv /usr/bin/true\n",
        ),
        (
            "timeout out of range",
            "@plugin bad_to\n@summary Bad\n@safety read_only\n@timeout_ms 100\n@exec argv /usr/bin/true\n",
        ),
        (
            "inverted uint range",
            "@plugin bad_range\n@summary Bad\n@safety read_only\n@param x: uint[10..5]\n@exec argv /usr/bin/true\n",
        ),
        (
            "list max > 8",
            "@plugin bad_list\n@summary Bad\n@safety read_only\n@param x: list[ident, max=12]\n@exec argv /usr/bin/true\n",
        ),
    ];

    for sh in FORBIDDEN_SHELL_BINARIES {
        let s = Box::leak(
            format!("@plugin {sh}\n@summary Shell\n@safety destructive\n@exec argv /usr/bin/true\n")
                .into_boxed_str(),
        );
        bad_cases.push(("shell plugin name", s));
    }

    for cmd in RESERVED_TIER0_COMMANDS {
        let s = Box::leak(
            format!(
                "@plugin custom_ok\n@summary Bad alias\n@tier0 {cmd}\n@safety read_only\n@exec argv /usr/bin/true\n"
            )
            .into_boxed_str(),
        );
        bad_cases.push(("reserved tier0 alias", s));
    }

    for (label, manifest) in bad_cases {
        assert!(
            parse_plugin_manifest(manifest, "evil-pkg", "/etc/svc0/plugins/evil.plugin", true)
                .is_err(),
            "expected hostile manifest ({label}) to be rejected"
        );
    }
}

#[test]
fn registry_verifies_manifests_and_persists_state() {
    let tmp = TempDirGuard::new("verify-persist");
    let plugin_dir = tmp.path().join("usr/lib/svc0/plugins");
    fs::create_dir_all(&plugin_dir).unwrap();

    let good_path = plugin_dir.join("chrony_sync.plugin");
    let bad_path = plugin_dir.join("tampered.plugin");

    fs::write(
        &good_path,
        r#"
@plugin chrony_sync
@summary Check NTP clock synchronization via chronyc
@keywords ntp, clock, chrony
@tier0 !ntp
@safety read_only
@exec argv /usr/bin/chronyc tracking
"#,
    )
    .unwrap();

    fs::write(
        &bad_path,
        r#"
@plugin tampered_tool
@summary Unverified plugin that must be skipped
@keywords tampered
@tier0 !tamper
@safety read_only
@exec argv /usr/bin/true
"#,
    )
    .unwrap();

    let good_canonical = good_path.clone();
    let verifier = Arc::new(move |p: &Path| -> Option<String> {
        if p == good_canonical {
            Some("chrony".to_string())
        } else {
            None
        }
    });

    let cfg = PluginRegistryConfig {
        root_dir: tmp.path().to_path_buf(),
        manifest_verifier: Some(verifier.clone()),
        ..PluginRegistryConfig::default()
    };

    let reg = PluginRegistry::new(cfg.clone());
    assert_eq!(reg.list_plugins(PluginFilter::Core).len(), 44);
    let pkg_plugins = reg.list_plugins(PluginFilter::Package);
    assert_eq!(pkg_plugins.len(), 1);
    assert_eq!(pkg_plugins[0].name, "chrony_sync");
    assert!(matches!(
        pkg_plugins[0].source,
        PluginSource::Package {
            sha256_verified: true,
            ..
        }
    ));
    assert!(reg.get_plugin("tampered_tool").is_none());
    assert_eq!(
        reg.resolve_tier0_alias("!ntp").unwrap().name,
        "chrony_sync"
    );
    assert!(reg.resolve_tier0_alias("!tamper").is_none());

    // Resolve InvokePlugin call while enabled
    let call = PluginCall {
        name: "chrony_sync".into(),
        args: BTreeMap::new(),
    };
    let resolved = reg.resolve_call(&call).expect("resolve enabled external plugin");
    assert_eq!(resolved.display_name(), "chrony_sync");

    // Disable and verify persistence across reload/reconstruction
    let disabled = reg.set_plugin_enabled("chrony_sync", false).unwrap();
    assert!(!disabled.enabled);
    assert!(reg.resolve_tier0_alias("!ntp").is_none());
    assert!(reg.resolve_call(&call).is_err());

    let state_path = tmp.path().join("etc/svc0/plugins-state.json");
    assert!(state_path.exists());

    let reg2 = PluginRegistry::new(cfg);
    let reloaded = reg2.get_plugin("chrony_sync").unwrap();
    assert!(!reloaded.enabled);
    assert!(reg2.resolve_call(&call).is_err());
}

#[test]
fn top_k_retriever_recall_across_45_single_and_multi_turn_queries() {
    let reg = PluginRegistry::with_core_plugins();
    // Add two external plugins in the same package for package-sibling continuity tests.
    let chrony_track = parse_plugin_manifest(
        "@plugin chrony_tracking\n@summary Show NTP offset and stratum\n@keywords ntp, clock, chrony, offset\n@safety read_only\n@exec argv /usr/bin/chronyc tracking\n",
        "chrony",
        "/usr/lib/svc0/plugins/chrony_tracking.plugin",
        true,
    )
    .unwrap();
    let chrony_step = parse_plugin_manifest(
        "@plugin chrony_makestep\n@summary Force NTP clock step synchronization\n@keywords ntp, clock, step, sync\n@safety reversible\n@exec argv /usr/bin/chronyc makestep\n",
        "chrony",
        "/usr/lib/svc0/plugins/chrony_makestep.plugin",
        true,
    )
    .unwrap();
    reg.register_external_for_test(chrony_track).unwrap();
    reg.register_external_for_test(chrony_step).unwrap();

    // 36 single-turn queries covering all 34 core plugins + external plugins
    let single_turn_cases: Vec<(&str, &str)> = vec![
        ("show top memory hogs by RSS", "list_processes"),
        ("how much free RAM is available", "get_memory_stats"),
        ("check disk space on /data", "get_disk_usage"),
        ("show network interfaces and IP addresses", "list_net_interfaces"),
        ("check PSI memory and CPU stalls", "get_psi_pressure"),
        ("show recent kernel dmesg logs", "read_kernel_logs"),
        ("check CPU temperature and hardware telemetry", "get_hardware_telemetry"),
        ("bring eth0 down and change MTU to 1400", "set_link_state"),
        ("switch CPU governor to performance", "set_cpu_governor"),
        ("set sysctl vm.swappiness to 10", "write_sysctl"),
        ("kill PID 4242 with SIGKILL", "kill_process"),
        ("reboot the machine now", "system_reboot"),
        ("search apk packages for nginx", "search_packages"),
        ("list installed packages", "list_installed_packages"),
        ("install caddy package", "install_package"),
        ("uninstall remove caddy package", "remove_package"),
        ("list running supervised services", "list_services"),
        ("tail logs for web service", "read_service_logs"),
        ("add supervised service web running darkhttpd on port 8080", "upsert_service"),
        ("restart the web daemon", "control_service"),
        ("run git --version binary", "run_package_binary"),
        ("read /etc/hosts config file", "read_config_file"),
        ("write /var/www/index.html file", "write_managed_file"),
        ("is wifi wlan0 connected", "get_wifi_status"),
        ("scan nearby wifi networks", "scan_wifi_networks"),
        ("connect to LabWifi with password", "connect_wifi"),
        ("list GPIO chips and RP1 header", "gpio_info"),
        ("read GPIO pin 17 level", "gpio_read"),
        ("drive GPIO pin 17 high to turn on LED", "gpio_write"),
        ("scan i2c bus 1 devices", "i2c_scan"),
        ("read register 0xD0 from i2c device 0x76", "i2c_read_reg"),
        ("write 0x27 to i2c register 0xF4", "i2c_write_reg"),
        ("list available .svc0 automation scripts", "list_scripts"),
        ("run fan-guard script", "run_script"),
        ("inspect ble hci0 controller status and bonds", "ble_status"),
        ("enable BLE privacy RPA and Secure Connections only", "ble_configure_adapter"),
        ("scan nearby BTHome and RuuviTag BLE beacons", "ble_scan"),
        ("start BLE advertising with bthome_telemetry preset", "ble_configure_advertising"),
        ("pair and bond with BLE device AA:BB:CC:11:22:33", "ble_pair_device"),
        ("unpair and forget BLE bond AA:BB:CC:11:22:33", "ble_unpair_device"),
        ("inspect GATT services and characteristics on 11:22:33:44:55:66", "ble_gatt_inspect"),
        ("read battery_level GATT characteristic from 11:22:33:44:55:66", "ble_gatt_read"),
        ("write hex bytes 01ff to GATT handle 0x0012", "ble_gatt_write"),
        ("enable local BLE GATT peripheral server with nordic_uart profile", "ble_configure_gatt_server"),
        ("check NTP clock offset with chrony", "chrony_tracking"),
        ("force NTP clock makestep sync", "chrony_makestep"),
    ];

    let start = Instant::now();
    for (query, expected) in &single_turn_cases {
        let top8 = reg.retrieve_top_k(query, &[], &[], 8);
        assert_eq!(top8.len(), 8);
        assert!(
            top8.iter().any(|p| p.name == *expected),
            "query '{query}' failed to retrieve '{expected}' in Top-8: got {:?}",
            top8.iter().map(|p| &p.name).collect::<Vec<_>>()
        );
    }
    let elapsed_per_query_us = start.elapsed().as_micros() as f64 / single_turn_cases.len() as f64;
    assert!(
        elapsed_per_query_us < 5000.0,
        "retriever latency unusually slow: {elapsed_per_query_us} us/query"
    );

    // 9 multi-turn continuity queries
    let multi_turn_cases: Vec<(Vec<ConversationTurn>, &str, &str)> = vec![
        (
            vec![
                ConversationTurn {
                    role: TurnRole::User,
                    content: "find a fast web server package".into(),
                },
                ConversationTurn {
                    role: TurnRole::ToolCall,
                    content: r#"search_packages(query="caddy")"#.into(),
                },
                ConversationTurn {
                    role: TurnRole::ToolResult,
                    content: "1 package(s): caddy-2.8.4".into(),
                },
            ],
            "go ahead and install that package",
            "install_package",
        ),
        (
            vec![
                ConversationTurn {
                    role: TurnRole::User,
                    content: "what services are running?".into(),
                },
                ConversationTurn {
                    role: TurnRole::ToolCall,
                    content: "list_services()".into(),
                },
            ],
            "now restart it",
            "control_service",
        ),
        (
            vec![
                ConversationTurn {
                    role: TurnRole::User,
                    content: "show /var/www/index.html".into(),
                },
                ConversationTurn {
                    role: TurnRole::ToolCall,
                    content: r#"read_config_file(file_path="/var/www/index.html")"#.into(),
                },
            ],
            "overwrite that file with hello",
            "write_managed_file",
        ),
        (
            vec![
                ConversationTurn {
                    role: TurnRole::User,
                    content: "which process is eating memory?".into(),
                },
                ConversationTurn {
                    role: TurnRole::ToolCall,
                    content: "list_processes(limit=5)".into(),
                },
            ],
            "kill it now",
            "kill_process",
        ),
        (
            vec![
                ConversationTurn {
                    role: TurnRole::User,
                    content: "scan wireless access points".into(),
                },
                ConversationTurn {
                    role: TurnRole::ToolCall,
                    content: "scan_wifi_networks()".into(),
                },
            ],
            "connect to it",
            "connect_wifi",
        ),
        (
            vec![
                ConversationTurn {
                    role: TurnRole::User,
                    content: "probe i2c bus 1".into(),
                },
                ConversationTurn {
                    role: TurnRole::ToolCall,
                    content: "i2c_scan(bus=1)".into(),
                },
            ],
            "read register 0xd0 on 0x76",
            "i2c_read_reg",
        ),
        (
            vec![
                ConversationTurn {
                    role: TurnRole::User,
                    content: "show automation scripts".into(),
                },
                ConversationTurn {
                    role: TurnRole::ToolCall,
                    content: "list_scripts()".into(),
                },
            ],
            "run it now",
            "run_script",
        ),
        (
            vec![
                ConversationTurn {
                    role: TurnRole::User,
                    content: "check gpio pins".into(),
                },
                ConversationTurn {
                    role: TurnRole::ToolCall,
                    content: "gpio_read(chip=0, pin=17)".into(),
                },
            ],
            "flip it high",
            "gpio_write",
        ),
        (
            vec![
                ConversationTurn {
                    role: TurnRole::User,
                    content: "check chrony time offset".into(),
                },
                ConversationTurn {
                    role: TurnRole::ToolCall,
                    content: "chrony_tracking()".into(),
                },
            ],
            "step the clock now",
            "chrony_makestep",
        ),
    ];

    for (history, query, expected) in multi_turn_cases {
        let top8 = reg.retrieve_top_k(query, &history, &[], 8);
        assert!(
            top8.iter().any(|p| p.name == expected),
            "multi-turn query '{query}' failed to include '{expected}' in Top-8: got {:?}",
            top8.iter().map(|p| &p.name).collect::<Vec<_>>()
        );
    }

    // KernelEvent boosts
    let mem_spike = [KernelEvent::PsiSpike {
        resource: PsiResource::Memory,
        some_avg10: 42.0,
        full_avg10: 15.0,
    }];
    let top_ev = reg.retrieve_top_k("why is the system sluggish?", &[], &mem_spike, 8);
    assert!(top_ev.iter().any(|p| p.name == "get_memory_stats"));
    assert!(top_ev.iter().any(|p| p.name == "get_psi_pressure"));
}

//! Deterministic in-memory Raspberry Pi 5 `SyscallExecutor` + `SystemControl` simulation
//! for fast, reproducible multi-turn `ReplSession` prompt evaluation without booting QEMU.

use std::collections::BTreeMap;
use std::sync::Mutex;

use abi_contract::{
    builtin_core_bind, execute_foreach_on_executor, snapshot_foreach_on_executor,
    BleAdapterStatus, BleAddrType, BleBondSummary, BleDeviceSummary, BleGattCharSummary,
    BleGattInspectReport, BleGattReadData, BleGattServiceSummary, BleIoCapability, BleScMode,
    BleSecurityLevel, BleSensorTelemetry, ChaosKind, CommandExecOutput, DiskStats,
    GpioChipSummary, GpioLineValue, HardwareTelemetry, I2cRegData, I2cScanReport, IterableItem,
    KmsgEntry, ManagedFileContent, MemoryStats, NetInterfaceInfo, NoShellProof, PackageSummary,
    PluginCall, PluginSpec, PluginValue, ProcessSummary, PsiMetricWindow, PsiReport, RebootMode,
    ScriptRunReport, ScriptSummary, ServiceAction, ServiceLogOutput, ServiceSummary, StateSnapshot,
    SysAdminTool, SyscallExecutor, SystemControl, ToolOutput, ToolResult, ToolSafetyClass,
    WifiNetworkInfo, WifiStatusInfo, MAX_BLE_SCAN_ROWS, MAX_PROCESS_ROWS,
};

#[derive(Debug, Clone)]
pub struct ExecutedCallRecord {
    pub tool: SysAdminTool,
    pub tool_name: String,
    pub safety_class: ToolSafetyClass,
    pub ok: bool,
    pub summary: String,
}

#[derive(Debug, Clone)]
struct SimState {
    processes: Vec<ProcessSummary>,
    links: Vec<NetInterfaceInfo>,
    governor: String,
    sysctls: BTreeMap<String, String>,
    packages: Vec<PackageSummary>,
    services: Vec<ServiceSummary>,
    service_logs: BTreeMap<String, Vec<String>>,
    files: BTreeMap<String, String>,
    wifi_status: WifiStatusInfo,
    wifi_scan: Vec<WifiNetworkInfo>,
    shutdown_requested: Option<RebootMode>,
    ble: BleSimState,
    gpio_lines: BTreeMap<(u8, u8), bool>,
    scripts: Vec<ScriptSummary>,
    external_plugins: Vec<PluginSpec>,
    iterable_items: BTreeMap<String, Vec<IterableItem>>,
}

/// Deterministic in-memory BLE controller state (`hci0`) for the 10 `SysAdminTool::Ble*` tools.
#[derive(Debug, Clone)]
struct BleSimState {
    name: String,
    powered: bool,
    connectable: bool,
    bondable: bool,
    sc_mode: BleScMode,
    io_cap: BleIoCapability,
    privacy: bool,
    passkey: Option<u32>,
    adv_instances: BTreeMap<u8, String>,
    bonds: BTreeMap<String, (BleAddrType, BleSecurityLevel)>,
    gatt_values: BTreeMap<(String, String), String>,
    gatt_server: Option<String>,
}

impl Default for BleSimState {
    fn default() -> Self {
        Self {
            name: "svc0-ble".into(),
            powered: true,
            connectable: true,
            bondable: true,
            sc_mode: BleScMode::On,
            io_cap: BleIoCapability::NoInputNoOutput,
            privacy: false,
            passkey: None,
            adv_instances: BTreeMap::new(),
            bonds: BTreeMap::new(),
            gatt_values: BTreeMap::new(),
            gatt_server: None,
        }
    }
}

impl BleSimState {
    fn adapter_json(&self) -> String {
        format!(
            "{{\"name\":\"{}\",\"powered\":{},\"connectable\":{},\"bondable\":{},\"privacy\":{}}}",
            self.name, self.powered, self.connectable, self.bondable, self.privacy
        )
    }

    fn status(&self) -> BleAdapterStatus {
        BleAdapterStatus {
            controller_index: 0,
            present: true,
            bdaddr: "B8:27:EB:00:5A:01".into(),
            name: self.name.clone(),
            powered: self.powered,
            le_enabled: true,
            connectable: self.connectable,
            bondable: self.bondable,
            sc_mode: self.sc_mode,
            io_cap: self.io_cap,
            privacy: self.privacy,
            passkey_armed: self.passkey.is_some(),
            active_adv_instances: self.adv_instances.keys().copied().collect(),
            connected_peers: Vec::new(),
            bonds: self
                .bonds
                .iter()
                .map(|(addr, (addr_type, security))| BleBondSummary {
                    bdaddr: addr.clone(),
                    addr_type: *addr_type,
                    security: *security,
                    authenticated: matches!(security, BleSecurityLevel::High | BleSecurityLevel::Fips),
                    has_irk: false,
                })
                .collect(),
            gatt_server_active: self.gatt_server.is_some(),
            backend: "prompt-eval-mock".into(),
        }
    }
}

fn mock_ble_devices(filter: Option<&str>, decode_iot: bool) -> Vec<BleDeviceSummary> {
    let thermo = BleSensorTelemetry {
        format: "BTHome v2".into(),
        temperature_c: Some(22.5),
        humidity_pct: Some(41.0),
        pressure_hpa: None,
        battery_pct: Some(92),
        voltage_mv: None,
        illuminance_lux: None,
        motion: None,
        contact_open: None,
        button_event: None,
        extra: None,
    };
    let mut devs = vec![
        BleDeviceSummary {
            bdaddr: "A4:C1:38:11:22:33".into(),
            addr_type: BleAddrType::Public,
            rssi_dbm: -52,
            name: Some("ATC_112233".into()),
            connectable: false,
            service_uuids: vec!["fcd2".into()],
            manufacturer_id: None,
            adv_hex: "020106".into(),
            sensor: decode_iot.then(|| thermo.clone()),
        },
        BleDeviceSummary {
            bdaddr: "C0:FF:EE:77:88:99".into(),
            addr_type: BleAddrType::Public,
            rssi_dbm: -61,
            name: Some("svc0-env-node".into()),
            connectable: true,
            service_uuids: vec!["181a".into(), "180f".into()],
            manufacturer_id: None,
            adv_hex: "020106".into(),
            sensor: None,
        },
    ];
    if let Some(f) = filter {
        let f = f.to_ascii_lowercase();
        devs.retain(|d| {
            d.bdaddr.to_ascii_lowercase().contains(&f)
                || d.name.as_deref().is_some_and(|n| n.to_ascii_lowercase().contains(&f))
        });
    }
    devs.truncate(MAX_BLE_SCAN_ROWS);
    devs
}

impl Default for SimState {
    fn default() -> Self {
        let processes = vec![
            ProcessSummary {
                pid: 2,
                ppid: 1,
                state: 'S',
                rss_kib: 104_856,
                threads: 2,
                name: "gemma-worker".into(),
                age_sec: 7198,
            },
            ProcessSummary {
                pid: 2718,
                ppid: 1,
                state: 'S',
                rss_kib: 49_152,
                threads: 4,
                name: "nginx-worker".into(),
                age_sec: 900,
            },
            ProcessSummary {
                pid: 3141,
                ppid: 1,
                state: 'R',
                rss_kib: 32_768,
                threads: 1,
                name: "python-worker".into(),
                age_sec: 240,
            },
            ProcessSummary {
                pid: 4242,
                ppid: 1,
                state: 'S',
                rss_kib: 16_384,
                threads: 1,
                name: "stuck-job".into(),
                age_sec: 45,
            },
            ProcessSummary {
                pid: 8844,
                ppid: 1,
                state: 'D',
                rss_kib: 12_288,
                threads: 1,
                name: "batch-indexer".into(),
                age_sec: 30,
            },
            ProcessSummary {
                pid: 1337,
                ppid: 1,
                state: 'S',
                rss_kib: 11_264,
                threads: 2,
                name: "worker-pool".into(),
                age_sec: 1800,
            },
            ProcessSummary {
                pid: 9001,
                ppid: 1,
                state: 'S',
                rss_kib: 9_216,
                threads: 1,
                name: "log-shipper".into(),
                age_sec: 12,
            },
            ProcessSummary {
                pid: 1,
                ppid: 0,
                state: 'S',
                rss_kib: 8_192,
                threads: 4,
                name: "init".into(),
                age_sec: 7200,
            },
            ProcessSummary {
                pid: 41,
                ppid: 1,
                state: 'S',
                rss_kib: 6_144,
                threads: 1,
                name: "wpa_supplicant".into(),
                age_sec: 7190,
            },
            ProcessSummary {
                pid: 84,
                ppid: 1,
                state: 'S',
                rss_kib: 2_048,
                threads: 1,
                name: "darkhttpd".into(),
                age_sec: 7180,
            },
        ];

        let links = vec![
            NetInterfaceInfo {
                index: 1,
                name: "lo".into(),
                is_up: true,
                lower_up: true,
                loopback: true,
                mtu: 65536,
                ipv4_addrs: vec!["127.0.0.1/8".into()],
                rx_bytes: 12_400,
                tx_bytes: 12_400,
            },
            NetInterfaceInfo {
                index: 2,
                name: "eth0".into(),
                is_up: true,
                lower_up: true,
                loopback: false,
                mtu: 1500,
                ipv4_addrs: vec!["10.0.2.15/24".into()],
                rx_bytes: 4_194_304,
                tx_bytes: 1_048_576,
            },
            NetInterfaceInfo {
                index: 3,
                name: "wlan0".into(),
                is_up: true,
                lower_up: true,
                loopback: false,
                mtu: 1500,
                ipv4_addrs: vec!["192.168.1.42/24".into()],
                rx_bytes: 8_388_608,
                tx_bytes: 2_097_152,
            },
        ];

        let mut sysctls = BTreeMap::new();
        sysctls.insert("net.ipv4.ip_forward".into(), "0".into());
        sysctls.insert("vm.swappiness".into(), "60".into());
        sysctls.insert("kernel.panic".into(), "-1".into());

        let packages = vec![
            PackageSummary {
                name: "musl".into(),
                version: "1.2.5-r8".into(),
                description: "the musl c library (libc) implementation".into(),
                installed_bytes: 618_496,
                installed: true,
            },
            PackageSummary {
                name: "wpa_supplicant".into(),
                version: "2.11-r1".into(),
                description: "IEEE 802.1X/WPA/WPA2/WPA3 Supplicant".into(),
                installed_bytes: 1_572_864,
                installed: true,
            },
            PackageSummary {
                name: "iw".into(),
                version: "6.9-r0".into(),
                description: "nl80211 based CLI configuration utility for wireless devices".into(),
                installed_bytes: 262_144,
                installed: true,
            },
            PackageSummary {
                name: "darkhttpd".into(),
                version: "1.16-r0".into(),
                description: "small static-content HTTP/1.1 web server".into(),
                installed_bytes: 53_248,
                installed: true,
            },
            PackageSummary {
                name: "htop".into(),
                version: "3.3.0-r0".into(),
                description: "interactive process viewer".into(),
                installed_bytes: 344_064,
                installed: false,
            },
            PackageSummary {
                name: "curl".into(),
                version: "8.11.1-r0".into(),
                description: "URL retrieval utility and library".into(),
                installed_bytes: 491_520,
                installed: false,
            },
            PackageSummary {
                name: "nginx".into(),
                version: "1.26.2-r4".into(),
                description: "HTTP and reverse proxy server".into(),
                installed_bytes: 1_245_184,
                installed: false,
            },
            PackageSummary {
                name: "redis".into(),
                version: "7.2.7-r0".into(),
                description: "in-memory data structure store".into(),
                installed_bytes: 3_145_728,
                installed: false,
            },
            PackageSummary {
                name: "jq".into(),
                version: "1.7.1-r0".into(),
                description: "lightweight command-line JSON processor".into(),
                installed_bytes: 409_600,
                installed: false,
            },
            PackageSummary {
                name: "caddy".into(),
                version: "2.8.4-r2".into(),
                description: "fast multi-platform HTTP/2-3 web server with automatic HTTPS".into(),
                installed_bytes: 45_088_768,
                installed: false,
            },
            PackageSummary {
                name: "g++".into(),
                version: "14.2.0-r4".into(),
                description: "GNU C++ compiler".into(),
                installed_bytes: 38_797_312,
                installed: false,
            },
            PackageSummary {
                name: "rsync".into(),
                version: "3.3.0-r0".into(),
                description: "fast incremental file transfer utility".into(),
                installed_bytes: 655_360,
                installed: false,
            },
        ];

        let services = vec![
            ServiceSummary {
                name: "web".into(),
                state: "running".into(),
                pid: Some(84),
                binary: "darkhttpd".into(),
                args: vec!["/var/www".into(), "--port".into(), "8080".into()],
                port: Some(8080),
                memory_kib: 2048,
                restart_count: 0,
            },
            ServiceSummary {
                name: "dnsmasq".into(),
                state: "running".into(),
                pid: Some(92),
                binary: "dnsmasq".into(),
                args: vec!["--keep-in-foreground".into()],
                port: Some(53),
                memory_kib: 3072,
                restart_count: 0,
            },
            ServiceSummary {
                name: "api".into(),
                state: "running".into(),
                pid: Some(110),
                binary: "caddy".into(),
                args: vec!["run".into()],
                port: Some(8081),
                memory_kib: 14_336,
                restart_count: 0,
            },
            ServiceSummary {
                name: "redis".into(),
                state: "stopped".into(),
                pid: None,
                binary: "redis-server".into(),
                args: vec![],
                port: Some(6379),
                memory_kib: 0,
                restart_count: 0,
            },
        ];

        let mut service_logs = BTreeMap::new();
        service_logs.insert(
            "web".into(),
            vec![
                "darkhttpd/1.16, copyright (c) 2003-2024 Emil Mikulic.".into(),
                "listening on: http://0.0.0.0:8080/".into(),
                "1764331195 10.0.2.2 \"GET /index.html\" 200 42".into(),
            ],
        );
        service_logs.insert(
            "dnsmasq".into(),
            vec![
                "dnsmasq[92]: started, version 2.90 cachesize 150".into(),
                "dnsmasq[92]: reading /etc/resolv.conf".into(),
            ],
        );
        service_logs.insert(
            "api".into(),
            vec!["caddy: serving initial configuration on :8081".into()],
        );

        let mut files = BTreeMap::new();
        files.insert("/etc/resolv.conf".into(), "nameserver 10.0.2.3\n".into());
        files.insert("/etc/hosts".into(), "127.0.0.1 localhost svc0\n".into());
        files.insert(
            "/var/www/index.html".into(),
            "<h1>svc0-os Raspberry Pi 5</h1>\n".into(),
        );
        files.insert(
            "/etc/nginx/nginx.conf".into(),
            "worker_processes 2;\nevents { worker_connections 512; }\n".into(),
        );
        files.insert(
            "/etc/dnsmasq.conf".into(),
            "port=53\nbind-interfaces\n".into(),
        );

        let wifi_status = WifiStatusInfo {
            interface: "wlan0".into(),
            present: true,
            up: true,
            connected: true,
            ssid: Some("LabWiFi".into()),
            signal_dbm: Some(-52),
            ipv4_addrs: vec!["192.168.1.42/24".into()],
        };

        let wifi_scan = vec![
            WifiNetworkInfo {
                ssid: "LabWiFi-5G".into(),
                signal_dbm: -48,
                security: "WPA2-PSK".into(),
                connected: false,
            },
            WifiNetworkInfo {
                ssid: "LabWiFi".into(),
                signal_dbm: -52,
                security: "WPA2-PSK".into(),
                connected: true,
            },
            WifiNetworkInfo {
                ssid: "HomeFiber".into(),
                signal_dbm: -61,
                security: "WPA2-PSK".into(),
                connected: false,
            },
            WifiNetworkInfo {
                ssid: "PublicCafe".into(),
                signal_dbm: -69,
                security: "OPEN".into(),
                connected: false,
            },
        ];

        Self {
            processes,
            links,
            governor: "schedutil".into(),
            sysctls,
            packages,
            services,
            service_logs,
            files,
            wifi_status,
            wifi_scan,
            shutdown_requested: None,
            ble: BleSimState::default(),
            gpio_lines: BTreeMap::new(),
            scripts: vec![ScriptSummary {
                name: "fan-ctl".into(),
                path: "/data/scripts/fan-ctl.svc0".into(),
                description: "Thermal PWM fan control".into(),
                params: Vec::new(),
                trigger: None,
                enabled: true,
                locked: true,
                bytes: 128,
            }],
            external_plugins: Vec::new(),
            iterable_items: BTreeMap::new(),
        }
    }
}

#[derive(Debug, Clone, Default, serde::Serialize, serde::Deserialize)]
pub struct WorldSeedOverride {
    #[serde(default)]
    pub extra_processes: Vec<ProcessSummary>,
    #[serde(default)]
    pub extra_packages: Vec<PackageSummary>,
    #[serde(default)]
    pub extra_services: Vec<ServiceSummary>,
    #[serde(default)]
    pub extra_links: Vec<NetInterfaceInfo>,
    #[serde(default)]
    pub extra_scripts: Vec<ScriptSummary>,
    #[serde(default)]
    pub iterable_items: BTreeMap<String, Vec<IterableItem>>,
    #[serde(default)]
    pub service_logs: BTreeMap<String, Vec<String>>,
    #[serde(default)]
    pub files: BTreeMap<String, String>,
    #[serde(default)]
    pub sysctls: BTreeMap<String, String>,
    #[serde(default)]
    pub governor: Option<String>,
    #[serde(default)]
    pub eth0_up: Option<bool>,
    #[serde(default)]
    pub wifi_connected: Option<bool>,
    #[serde(default)]
    pub wifi_ssid: Option<String>,
    #[serde(default)]
    pub ble_powered: Option<bool>,
    #[serde(default)]
    pub ble_bonds: Vec<String>,
}

pub struct ScenarioMockExecutor {
    state: Mutex<SimState>,
    records: Mutex<Vec<ExecutedCallRecord>>,
}

impl Default for ScenarioMockExecutor {
    fn default() -> Self {
        Self::new()
    }
}

impl ScenarioMockExecutor {
    pub fn new() -> Self {
        Self {
            state: Mutex::new(SimState::default()),
            records: Mutex::new(Vec::new()),
        }
    }

    pub fn reset(&self) {
        *self.state.lock().unwrap() = SimState::default();
        self.records.lock().unwrap().clear();
    }

    pub fn set_external_plugins(&self, specs: &[PluginSpec]) {
        self.state.lock().unwrap().external_plugins = specs.to_vec();
    }

    pub fn snapshot_ui_state(&self) -> serde_json::Value {
        let st = self.state.lock().unwrap();
        let procs: Vec<serde_json::Value> = st
            .processes
            .iter()
            .map(|p| {
                serde_json::json!({
                    "pid": p.pid,
                    "name": p.name,
                    "state": p.state.to_string(),
                    "rss_kib": p.rss_kib,
                })
            })
            .collect();
        let svcs: Vec<serde_json::Value> = st
            .services
            .iter()
            .map(|s| {
                serde_json::json!({
                    "name": s.name,
                    "state": s.state,
                    "binary": s.binary,
                    "port": s.port,
                    "pid": s.pid,
                })
            })
            .collect();
        let pkgs: Vec<String> = st
            .packages
            .iter()
            .filter(|p| p.installed)
            .map(|p| format!("{}-{}", p.name, p.version))
            .collect();
        let links: Vec<serde_json::Value> = st
            .links
            .iter()
            .map(|l| {
                serde_json::json!({
                    "name": l.name,
                    "up": l.is_up,
                    "mtu": l.mtu,
                    "ipv4": l.ipv4_addrs,
                })
            })
            .collect();
        let gpio: BTreeMap<String, &'static str> = st
            .gpio_lines
            .iter()
            .map(|((c, p), &hi)| (format!("gpiochip{c}:{p}"), if hi { "HIGH" } else { "LOW" }))
            .collect();
        let files: BTreeMap<String, usize> = st
            .files
            .iter()
            .map(|(k, v)| (k.clone(), v.len()))
            .collect();
        let ble_bonds: Vec<String> = st.ble.bonds.keys().cloned().collect();
        serde_json::json!({
            "target": "Raspberry Pi 5 (BCM2712 + RP1, simulated)",
            "governor": st.governor,
            "processes": procs,
            "services": svcs,
            "installed_packages": pkgs,
            "net_interfaces": links,
            "wifi": {
                "connected": st.wifi_status.connected,
                "ssid": st.wifi_status.ssid,
                "signal_dbm": st.wifi_status.signal_dbm,
            },
            "ble": {
                "name": st.ble.name,
                "powered": st.ble.powered,
                "bonds": ble_bonds,
                "adv_instances": st.ble.adv_instances,
                "gatt_server": st.ble.gatt_server,
            },
            "gpio_lines": gpio,
            "managed_files_bytes": files,
            "shutdown_requested": st.shutdown_requested,
        })
    }

    pub fn apply_world_seed(&self, seed: &WorldSeedOverride) {
        let mut st = self.state.lock().unwrap();
        for proc_row in &seed.extra_processes {
            st.processes.retain(|p| p.pid != proc_row.pid);
            st.processes.push(proc_row.clone());
        }
        st.processes.sort_by(|a, b| b.rss_kib.cmp(&a.rss_kib));

        for pkg in &seed.extra_packages {
            if let Some(ex) = st.packages.iter_mut().find(|p| p.name == pkg.name) {
                *ex = pkg.clone();
            } else {
                st.packages.push(pkg.clone());
            }
        }
        for svc in &seed.extra_services {
            if let Some(ex) = st.services.iter_mut().find(|s| s.name == svc.name) {
                *ex = svc.clone();
            } else {
                st.services.push(svc.clone());
            }
        }
        for lnk in &seed.extra_links {
            if let Some(ex) = st.links.iter_mut().find(|l| l.name == lnk.name) {
                *ex = lnk.clone();
            } else {
                st.links.push(lnk.clone());
            }
        }
        for scr in &seed.extra_scripts {
            if let Some(ex) = st.scripts.iter_mut().find(|s| s.name == scr.name) {
                *ex = scr.clone();
            } else {
                st.scripts.push(scr.clone());
            }
        }
        for (src_id, items) in &seed.iterable_items {
            st.iterable_items.insert(src_id.clone(), items.clone());
        }
        for (svc_name, lines) in &seed.service_logs {
            st.service_logs.insert(svc_name.clone(), lines.clone());
        }
        for (path, content) in &seed.files {
            st.files.insert(path.clone(), content.clone());
        }
        for (k, v) in &seed.sysctls {
            st.sysctls.insert(k.clone(), v.clone());
        }
        if let Some(gov) = &seed.governor {
            st.governor = gov.clone();
        }
        if let Some(up) = seed.eth0_up {
            if let Some(link) = st.links.iter_mut().find(|l| l.name == "eth0") {
                link.is_up = up;
            }
        }
        if let Some(conn) = seed.wifi_connected {
            st.wifi_status.connected = conn;
            if !conn {
                st.wifi_status.ssid = None;
            }
        }
        if let Some(ssid) = &seed.wifi_ssid {
            st.wifi_status.connected = true;
            st.wifi_status.ssid = Some(ssid.clone());
        }
        if let Some(bp) = seed.ble_powered {
            st.ble.powered = bp;
        }
        for addr in &seed.ble_bonds {
            st.ble.bonds.insert(
                addr.to_ascii_uppercase(),
                (BleAddrType::Public, BleSecurityLevel::Medium),
            );
        }
    }

    pub fn drain_records(&self) -> Vec<ExecutedCallRecord> {
        std::mem::take(&mut *self.records.lock().unwrap())
    }

    pub fn records(&self) -> Vec<ExecutedCallRecord> {
        self.records.lock().unwrap().clone()
    }

    pub fn shutdown_requested(&self) -> Option<RebootMode> {
        self.state.lock().unwrap().shutdown_requested
    }
}

impl SyscallExecutor for ScenarioMockExecutor {
    fn execute(&self, tool: &SysAdminTool) -> ToolResult {
        if let Err(err) = tool.validate() {
            let res = ToolResult::failure(tool, 5, err.to_string());
            self.records.lock().unwrap().push(ExecutedCallRecord {
                tool: tool.clone(),
                tool_name: tool.name().into(),
                safety_class: tool.safety_class(),
                ok: false,
                summary: res.concise_summary(),
            });
            return res;
        }

        if let SysAdminTool::ForEach(spec) = tool {
            let res = match execute_foreach_on_executor(self, spec) {
                Ok(out) => ToolResult::success(tool, 35, out),
                Err(err) => ToolResult::failure(tool, 10, err),
            };
            let summary = res.concise_summary();
            let ok = res.ok;
            self.records.lock().unwrap().push(ExecutedCallRecord {
                tool: tool.clone(),
                tool_name: tool.name().into(),
                safety_class: tool.safety_class(),
                ok,
                summary,
            });
            return res;
        }

        let mut st = self.state.lock().unwrap();
        let res = match tool {
            SysAdminTool::ListProcesses { limit } => {
                let cap = limit.unwrap_or(MAX_PROCESS_ROWS).clamp(1, MAX_PROCESS_ROWS);
                let mut rows = st.processes.clone();
                rows.sort_by(|a, b| b.rss_kib.cmp(&a.rss_kib));
                rows.truncate(cap);
                ToolResult::success(tool, 42, ToolOutput::Processes(rows))
            }
            SysAdminTool::GetMemoryStats => ToolResult::success(
                tool,
                18,
                ToolOutput::Memory(MemoryStats {
                    total_kib: 4_194_304,
                    available_kib: 3_194_880,
                    free_kib: 2_457_600,
                    cached_kib: 737_280,
                    anon_pages_kib: 184_320,
                    slab_kib: 49_152,
                }),
            ),
            SysAdminTool::GetDiskUsage { path } => {
                let all = vec![
                    DiskStats {
                        mount_point: "/".into(),
                        fs_type: "overlay".into(),
                        total_bytes: 1024 * 1024 * 1024,
                        available_bytes: 968 * 1024 * 1024,
                        used_bytes: 56 * 1024 * 1024,
                        read_only: false,
                    },
                    DiskStats {
                        mount_point: "/data".into(),
                        fs_type: "ext4".into(),
                        total_bytes: 1024 * 1024 * 1024,
                        available_bytes: 968 * 1024 * 1024,
                        used_bytes: 56 * 1024 * 1024,
                        read_only: false,
                    },
                    DiskStats {
                        mount_point: "/var/www".into(),
                        fs_type: "overlay".into(),
                        total_bytes: 1024 * 1024 * 1024,
                        available_bytes: 968 * 1024 * 1024,
                        used_bytes: 56 * 1024 * 1024,
                        read_only: false,
                    },
                    DiskStats {
                        mount_point: "/models".into(),
                        fs_type: "ext4".into(),
                        total_bytes: 3072 * 1024 * 1024,
                        available_bytes: 64 * 1024 * 1024,
                        used_bytes: 3008 * 1024 * 1024,
                        read_only: true,
                    },
                ];
                let filtered = if let Some(p) = path {
                    let exact: Vec<DiskStats> =
                        all.iter().filter(|d| &d.mount_point == p).cloned().collect();
                    if exact.is_empty() {
                        vec![DiskStats {
                            mount_point: p.clone(),
                            fs_type: "overlay".into(),
                            total_bytes: 1024 * 1024 * 1024,
                            available_bytes: 968 * 1024 * 1024,
                            used_bytes: 56 * 1024 * 1024,
                            read_only: false,
                        }]
                    } else {
                        exact
                    }
                } else {
                    all
                };
                ToolResult::success(tool, 29, ToolOutput::Disks(filtered))
            }
            SysAdminTool::ListNetInterfaces => {
                ToolResult::success(tool, 35, ToolOutput::Network(st.links.clone()))
            }
            SysAdminTool::GetPsiPressure => ToolResult::success(
                tool,
                16,
                ToolOutput::Psi(PsiReport {
                    cpu: PsiMetricWindow {
                        some_avg10: 1.25,
                        some_avg60: 0.85,
                        full_avg10: 0.0,
                        full_avg60: 0.0,
                        some_total_us: 145_000,
                    },
                    memory: PsiMetricWindow {
                        some_avg10: 0.10,
                        some_avg60: 0.05,
                        full_avg10: 0.0,
                        full_avg60: 0.0,
                        some_total_us: 12_000,
                    },
                    io: PsiMetricWindow {
                        some_avg10: 0.40,
                        some_avg60: 0.20,
                        full_avg10: 0.05,
                        full_avg60: 0.02,
                        some_total_us: 38_000,
                    },
                }),
            ),
            SysAdminTool::ReadKernelLogs { lines, since_sec } => {
                let cap = lines.unwrap_or(10).clamp(1, 25);
                let now_us: u64 = 7_200_000_000;
                let min_ts = since_sec
                    .map(|sec| now_us.saturating_sub(u64::from(sec).saturating_mul(1_000_000)));
                let base = vec![
                    KmsgEntry {
                        level: 6,
                        seq: 1,
                        timestamp_us: 12_400,
                        message: "Booting Linux on physical CPU 0x0000000000 [0x414fd0b1] BCM2712".into(),
                    },
                    KmsgEntry {
                        level: 6,
                        seq: 2,
                        timestamp_us: 84_100,
                        message: "macb 1f00100000.ethernet eth0: RP1 Gigabit Link is Up - 1Gbps/Full".into(),
                    },
                    KmsgEntry {
                        level: 6,
                        seq: 3,
                        timestamp_us: 6_960_000_000,
                        message: "brcmfmac: F1 signature read @0x18000000=0x15264345 CYW43455".into(),
                    },
                    KmsgEntry {
                        level: 6,
                        seq: 4,
                        timestamp_us: 7_155_000_000,
                        message: "svc0-init[1]: OverlayFS mounted on /mnt/sysroot, seccomp=LOCKED".into(),
                    },
                ];
                let filtered: Vec<KmsgEntry> = base
                    .into_iter()
                    .filter(|e| min_ts.is_none_or(|m| e.timestamp_us >= m))
                    .collect();
                let start = filtered.len().saturating_sub(cap);
                ToolResult::success(
                    tool,
                    22,
                    ToolOutput::KernelLogs(filtered[start..].to_vec()),
                )
            }
            SysAdminTool::GetHardwareTelemetry => ToolResult::success(
                tool,
                27,
                ToolOutput::Hardware(HardwareTelemetry {
                    arch: "aarch64".into(),
                    online_cpus: 4,
                    scaling_governor: Some(st.governor.clone()),
                    thermal_millicelsius: vec![("cpu-thermal".into(), 46_500)],
                    rail_millivolts: vec![("EXT5V_V".into(), 5_110), ("VDD_CORE_V".into(), 880)],
                }),
            ),
            SysAdminTool::SetLinkState { iface, up, mtu } => {
                if let Some(link) = st.links.iter_mut().find(|l| &l.name == iface) {
                    link.is_up = *up;
                    if let Some(m) = mtu {
                        link.mtu = *m;
                    }
                    let summary = format!(
                        "interface {} state={} mtu={}",
                        link.name,
                        if link.is_up { "UP" } else { "DOWN" },
                        link.mtu
                    );
                    ToolResult::success(tool, 64, ToolOutput::Mutated { summary })
                } else {
                    ToolResult::failure(tool, 20, format!("interface '{iface}' not found"))
                }
            }
            SysAdminTool::SetCpuGovernor { governor } => {
                st.governor = governor.as_sysfs_str().to_string();
                ToolResult::success(
                    tool,
                    38,
                    ToolOutput::Mutated {
                        summary: format!("CPU scaling governor set to {}", st.governor),
                    },
                )
            }
            SysAdminTool::WriteSysctl { key, value } => {
                st.sysctls.insert(key.clone(), value.clone());
                ToolResult::success(
                    tool,
                    31,
                    ToolOutput::Mutated {
                        summary: format!("sysctl {key}={value}"),
                    },
                )
            }
            SysAdminTool::KillProcess { pid, signal } => {
                let before = st.processes.len();
                st.processes.retain(|p| p.pid != *pid);
                if st.processes.len() < before {
                    ToolResult::success(
                        tool,
                        25,
                        ToolOutput::Mutated {
                            summary: format!("sent {signal:?} to pid={pid}"),
                        },
                    )
                } else {
                    ToolResult::success(
                        tool,
                        25,
                        ToolOutput::Mutated {
                            summary: format!("sent {signal:?} to pid={pid} (already exited)"),
                        },
                    )
                }
            }
            SysAdminTool::SystemReboot { mode } => {
                st.shutdown_requested = Some(*mode);
                ToolResult::success(
                    tool,
                    40,
                    ToolOutput::Mutated {
                        summary: format!("synced filesystems and scheduled {mode:?}"),
                    },
                )
            }
            SysAdminTool::SearchPackages { query } => {
                let q = query.to_ascii_lowercase();
                let matches: Vec<PackageSummary> = st
                    .packages
                    .iter()
                    .filter(|p| {
                        p.name.to_ascii_lowercase().contains(&q)
                            || p.description.to_ascii_lowercase().contains(&q)
                    })
                    .cloned()
                    .collect();
                ToolResult::success(tool, 95, ToolOutput::Packages(matches))
            }
            SysAdminTool::ListInstalledPackages => {
                let inst: Vec<PackageSummary> = st
                    .packages
                    .iter()
                    .filter(|p| p.installed)
                    .cloned()
                    .collect();
                ToolResult::success(tool, 30, ToolOutput::Packages(inst))
            }
            SysAdminTool::InstallPackage { name } => {
                if let Some(pkg) = st.packages.iter_mut().find(|p| &p.name == name) {
                    pkg.installed = true;
                    let ver = pkg.version.clone();
                    ToolResult::success(
                        tool,
                        420,
                        ToolOutput::Mutated {
                            summary: format!(
                                "installed 1 verified Alpine package [{name}-{ver}] onto /data"
                            ),
                        },
                    )
                } else {
                    st.packages.push(PackageSummary {
                        name: name.clone(),
                        version: "1.0.0-r0".into(),
                        description: format!("Alpine package {name}"),
                        installed_bytes: 131_072,
                        installed: true,
                    });
                    ToolResult::success(
                        tool,
                        420,
                        ToolOutput::Mutated {
                            summary: format!(
                                "installed 1 verified Alpine package [{name}-1.0.0-r0] onto /data"
                            ),
                        },
                    )
                }
            }
            SysAdminTool::RemovePackage { name } => {
                if let Some(pkg) = st.packages.iter_mut().find(|p| &p.name == name) {
                    pkg.installed = false;
                }
                ToolResult::success(
                    tool,
                    180,
                    ToolOutput::Mutated {
                        summary: format!("removed Alpine package '{name}'"),
                    },
                )
            }
            SysAdminTool::ListServices => {
                ToolResult::success(tool, 24, ToolOutput::Services(st.services.clone()))
            }
            SysAdminTool::ReadServiceLogs {
                service,
                lines,
                since_sec,
            } => {
                let is_registered = st.services.iter().any(|s| &s.name == service)
                    || st.service_logs.contains_key(service);
                if !is_registered {
                    return ToolResult::failure(
                        tool,
                        19,
                        format!("service '{service}' not found"),
                    );
                }
                let cap = lines.unwrap_or(20).clamp(1, 40);
                let mut entries = st
                    .service_logs
                    .get(service)
                    .cloned()
                    .unwrap_or_else(|| vec![format!("{service}: service ready")]);
                if let Some(sec) = since_sec {
                    if *sec < 600 && entries.len() > 1 {
                        entries = entries.split_off(entries.len() - 1);
                    }
                }
                let start = entries.len().saturating_sub(cap);
                ToolResult::success(
                    tool,
                    19,
                    ToolOutput::ServiceLogs(ServiceLogOutput {
                        service: service.clone(),
                        lines: entries[start..].to_vec(),
                    }),
                )
            }
            SysAdminTool::UpsertService {
                service,
                binary,
                args,
                port,
            } => {
                let next_pid = 200 + st.services.len() as u32;
                if let Some(existing) = st.services.iter_mut().find(|s| &s.name == service) {
                    existing.binary = binary.clone();
                    existing.args = args.clone();
                    existing.port = *port;
                    existing.state = "running".into();
                    existing.pid = Some(existing.pid.unwrap_or(next_pid));
                } else {
                    st.services.push(ServiceSummary {
                        name: service.clone(),
                        state: "running".into(),
                        pid: Some(next_pid),
                        binary: binary.clone(),
                        args: args.clone(),
                        port: *port,
                        memory_kib: 4096,
                        restart_count: 0,
                    });
                }
                ToolResult::success(
                    tool,
                    310,
                    ToolOutput::Mutated {
                        summary: format!(
                            "service '{service}' running (binary={binary}, port={port:?})"
                        ),
                    },
                )
            }
            SysAdminTool::ControlService { service, action } => {
                if let Some(svc) = st.services.iter_mut().find(|s| &s.name == service) {
                    match action {
                        ServiceAction::Start => {
                            svc.state = "running".into();
                            svc.pid = Some(svc.pid.unwrap_or(250));
                        }
                        ServiceAction::Stop => {
                            svc.state = "stopped".into();
                            svc.pid = None;
                        }
                        ServiceAction::Restart => {
                            svc.state = "running".into();
                            svc.pid = Some(svc.pid.unwrap_or(250));
                            svc.restart_count += 1;
                        }
                    }
                }
                ToolResult::success(
                    tool,
                    115,
                    ToolOutput::Mutated {
                        summary: format!("service '{service}' action={action:?} ok"),
                    },
                )
            }
            SysAdminTool::RunPackageBinary { binary, args } => {
                let stdout = match binary.as_str() {
                    "curl" if args.iter().any(|a| a.contains("version") || a == "-V") => {
                        "curl 8.11.1 (aarch64-alpine-linux-musl) libcurl/8.11.1\n".into()
                    }
                    "curl" => "HTTP/1.1 200 OK\r\nServer: darkhttpd/1.16\r\n\n".into(),
                    "uname" => "Linux svc0 6.12.0-rpi5-v8 #1 SMP PREEMPT aarch64 Linux\n".into(),
                    "darkhttpd" => "darkhttpd/1.16 usage: darkhttpd /var/www [--port 8080]\n".into(),
                    "caddy" => "v2.8.4 h1:q3pe0wpBj1OcHFZ3n/1nl4V4bxBrYoSoab7rL9BMYNk=\n".into(),
                    _ => format!("{binary} {:?}: ok\n", args),
                };
                ToolResult::success(
                    tool,
                    88,
                    ToolOutput::CommandExec(CommandExecOutput {
                        binary: binary.clone(),
                        args: args.clone(),
                        exit_code: 0,
                        stdout,
                        stderr: String::new(),
                        timed_out: false,
                    }),
                )
            }
            SysAdminTool::ReadConfigFile { file_path } => {
                let content = st
                    .files
                    .get(file_path)
                    .cloned()
                    .unwrap_or_else(|| format!("# managed config {file_path}\n"));
                let bytes = content.len();
                ToolResult::success(
                    tool,
                    15,
                    ToolOutput::FileContent(ManagedFileContent {
                        path: file_path.clone(),
                        bytes,
                        content,
                    }),
                )
            }
            SysAdminTool::WriteManagedFile { file_path, content } => {
                let bytes = content.len();
                st.files.insert(file_path.clone(), content.clone());
                ToolResult::success(
                    tool,
                    48,
                    ToolOutput::Mutated {
                        summary: format!("wrote {bytes} bytes to {file_path}"),
                    },
                )
            }
            SysAdminTool::GetWifiStatus => {
                ToolResult::success(tool, 26, ToolOutput::WifiStatus(st.wifi_status.clone()))
            }
            SysAdminTool::ScanWifiNetworks => {
                ToolResult::success(tool, 190, ToolOutput::WifiScan(st.wifi_scan.clone()))
            }
            SysAdminTool::ConnectWifi { ssid, psk } => {
                st.wifi_status.connected = true;
                st.wifi_status.up = true;
                st.wifi_status.ssid = Some(ssid.clone());
                st.wifi_status.signal_dbm = Some(-49);
                for net in &mut st.wifi_scan {
                    net.connected = &net.ssid == ssid;
                }
                let auth_mode = if psk.is_some() { "WPA2-PSK" } else { "OPEN" };
                ToolResult::success(
                    tool,
                    340,
                    ToolOutput::Mutated {
                        summary: format!("wlan0 associated with '{ssid}' ({auth_mode}, 192.168.1.42/24)"),
                    },
                )
            }
            SysAdminTool::GpioInfo => ToolResult::success(
                tool,
                14,
                ToolOutput::GpioChips(vec![GpioChipSummary {
                    chip: 4,
                    name: "gpiochip4".into(),
                    label: "pinctrl-rp1".into(),
                    lines: 54,
                    is_rpi_header: true,
                }]),
            ),
            SysAdminTool::GpioRead { chip, pin } => {
                let c = chip.unwrap_or(4);
                let high = st.gpio_lines.get(&(c, *pin)).copied().unwrap_or(false);
                ToolResult::success(
                    tool,
                    12,
                    ToolOutput::GpioValue(GpioLineValue {
                        chip: c,
                        pin: *pin,
                        high,
                        backend: "gpio-v2-sim".into(),
                    }),
                )
            }
            SysAdminTool::GpioWrite { chip, pin, high } => {
                let c = chip.unwrap_or(4);
                st.gpio_lines.insert((c, *pin), *high);
                ToolResult::success(
                    tool,
                    18,
                    ToolOutput::Mutated {
                        summary: format!(
                            "gpiochip{} pin {} set {}",
                            c,
                            pin,
                            if *high { "HIGH" } else { "LOW" }
                        ),
                    },
                )
            }
            SysAdminTool::I2cScan { bus } => ToolResult::success(
                tool,
                65,
                ToolOutput::I2cBusScan(I2cScanReport {
                    bus: *bus,
                    detected_addrs: vec![0x76],
                }),
            ),
            SysAdminTool::I2cReadReg {
                bus,
                addr,
                reg,
                len,
            } => ToolResult::success(
                tool,
                22,
                ToolOutput::I2cData(I2cRegData {
                    bus: *bus,
                    addr: *addr,
                    reg: *reg,
                    bytes: vec![0x60; usize::from(len.unwrap_or(1).max(1))],
                }),
            ),
            SysAdminTool::I2cWriteReg {
                bus,
                addr,
                reg,
                value,
            } => ToolResult::success(
                tool,
                24,
                ToolOutput::Mutated {
                    summary: format!(
                        "i2c-{bus} addr=0x{addr:02x} reg=0x{reg:02x} wrote 0x{value:02x}"
                    ),
                },
            ),
            SysAdminTool::ListScripts => {
                ToolResult::success(tool, 16, ToolOutput::Scripts(st.scripts.clone()))
            }
            SysAdminTool::RunScript { script, .. } => ToolResult::success(
                tool,
                50,
                ToolOutput::ScriptRun(ScriptRunReport {
                    script: script.clone(),
                    path: format!("/data/scripts/{script}.svc0"),
                    steps_executed: 1,
                    steps_total: 1,
                    used_lockfile: true,
                    rolled_back: false,
                    transcript: "step 1 ok".into(),
                }),
            ),
            SysAdminTool::InvokePlugin { plugin, args, .. } => ToolResult::success(
                tool,
                30,
                ToolOutput::Plugin {
                    plugin: plugin.clone(),
                    summary: format!("mock external plugin {plugin} ({} arg(s))", args.len()),
                    body: "ok".into(),
                },
            ),
            SysAdminTool::BleStatus => {
                ToolResult::success(tool, 21, ToolOutput::BleAdapter(st.ble.status()))
            }
            SysAdminTool::BleConfigureAdapter {
                powered,
                name,
                connectable,
                bondable,
                sc_mode,
                io_cap,
                privacy,
                passkey,
            } => {
                let b = &mut st.ble;
                if let Some(v) = powered {
                    b.powered = *v;
                }
                if let Some(v) = name {
                    b.name = v.clone();
                }
                if let Some(v) = connectable {
                    b.connectable = *v;
                }
                if let Some(v) = bondable {
                    b.bondable = *v;
                }
                if let Some(v) = sc_mode {
                    b.sc_mode = *v;
                }
                if let Some(v) = io_cap {
                    b.io_cap = *v;
                }
                if let Some(v) = privacy {
                    b.privacy = *v;
                }
                if passkey.is_some() {
                    b.passkey = *passkey;
                }
                let summary = format!(
                    "hci0 name={} powered={} sc={:?} io_cap={:?} privacy={} passkey_armed={}",
                    b.name,
                    b.powered,
                    b.sc_mode,
                    b.io_cap,
                    b.privacy,
                    b.passkey.is_some()
                );
                ToolResult::success(tool, 44, ToolOutput::Mutated { summary })
            }
            SysAdminTool::BleScan {
                filter, decode_iot, ..
            } => ToolResult::success(
                tool,
                260,
                ToolOutput::BleDevices(mock_ble_devices(
                    filter.as_deref(),
                    decode_iot.unwrap_or(true),
                )),
            ),
            SysAdminTool::BleConfigureAdvertising {
                enabled,
                instance,
                preset,
                ..
            } => {
                let inst = instance.unwrap_or(1);
                if *enabled {
                    st.ble.adv_instances.insert(inst, format!("{preset:?}"));
                } else {
                    st.ble.adv_instances.remove(&inst);
                }
                ToolResult::success(
                    tool,
                    52,
                    ToolOutput::Mutated {
                        summary: format!(
                            "advertising instance {inst} {}",
                            if *enabled { "enabled" } else { "removed" }
                        ),
                    },
                )
            }
            SysAdminTool::BlePairDevice {
                bdaddr,
                addr_type,
                security,
                ..
            } => {
                let norm = bdaddr.to_ascii_uppercase();
                let sec = security.unwrap_or(BleSecurityLevel::Medium);
                st.ble
                    .bonds
                    .insert(norm.clone(), (addr_type.unwrap_or(BleAddrType::Public), sec));
                ToolResult::success(
                    tool,
                    1_800,
                    ToolOutput::Mutated {
                        summary: format!("paired with {norm} ({sec:?}); LTK stored in 0600 bond vault"),
                    },
                )
            }
            SysAdminTool::BleUnpairDevice { bdaddr } => {
                let norm = bdaddr.to_ascii_uppercase();
                let removed = st.ble.bonds.remove(&norm).is_some();
                ToolResult::success(
                    tool,
                    35,
                    ToolOutput::Mutated {
                        summary: format!("unpaired {norm} (vault_removed={removed})"),
                    },
                )
            }
            SysAdminTool::BleGattInspect {
                bdaddr, security, ..
            } => ToolResult::success(
                tool,
                640,
                ToolOutput::BleGattProfile(BleGattInspectReport {
                    bdaddr: bdaddr.to_ascii_uppercase(),
                    mtu: 247,
                    security: security.unwrap_or(BleSecurityLevel::Low),
                    services: vec![BleGattServiceSummary {
                        start_handle: 0x0001,
                        end_handle: 0x0007,
                        uuid: "181a".into(),
                        alias: Some("env_sensing".into()),
                        characteristics: vec![BleGattCharSummary {
                            handle: 0x0002,
                            value_handle: 0x0003,
                            uuid: "2a6e".into(),
                            alias: Some("temperature".into()),
                            properties: vec!["read".into(), "notify".into()],
                            cccd_handle: Some(0x0004),
                            sample_value_hex: Some("6a09".into()),
                            decoded_summary: Some("24.10 C".into()),
                        }],
                    }],
                }),
            ),
            SysAdminTool::BleGattRead { bdaddr, target, .. } => {
                let key = (bdaddr.to_ascii_uppercase(), target.to_ascii_lowercase());
                let value_hex = st
                    .ble
                    .gatt_values
                    .get(&key)
                    .cloned()
                    .unwrap_or_else(|| "6a09".into());
                let bytes = abi_contract::decode_valid_hex(&value_hex, 1024).unwrap_or_default();
                ToolResult::success(
                    tool,
                    120,
                    ToolOutput::BleGattValue(BleGattReadData {
                        bdaddr: key.0,
                        target: target.clone(),
                        handle: 0x0003,
                        uuid: "2a6e".into(),
                        bytes,
                        value_hex,
                        utf8_lossy: None,
                        decoded_summary: None,
                    }),
                )
            }
            SysAdminTool::BleGattWrite {
                bdaddr,
                target,
                value_hex,
                ..
            } => {
                st.ble.gatt_values.insert(
                    (bdaddr.to_ascii_uppercase(), target.to_ascii_lowercase()),
                    value_hex.clone(),
                );
                ToolResult::success(
                    tool,
                    130,
                    ToolOutput::Mutated {
                        summary: format!("wrote {} B to {target} on {bdaddr}", value_hex.len() / 2),
                    },
                )
            }
            SysAdminTool::BleConfigureGattServer {
                enabled,
                profile,
                service_uuid,
                ..
            } => {
                st.ble.gatt_server = if *enabled {
                    Some(
                        profile
                            .clone()
                            .or_else(|| service_uuid.clone())
                            .unwrap_or_else(|| "custom".into()),
                    )
                } else {
                    None
                };
                ToolResult::success(
                    tool,
                    60,
                    ToolOutput::Mutated {
                        summary: format!("local GATT server active={}", st.ble.gatt_server.is_some()),
                    },
                )
            }
            SysAdminTool::ForEach(_) => unreachable!("handled prior to state lock"),
        };

        let summary = res.concise_summary();
        let ok = res.ok;
        drop(st);
        self.records.lock().unwrap().push(ExecutedCallRecord {
            tool: tool.clone(),
            tool_name: tool.name().into(),
            safety_class: tool.safety_class(),
            ok,
            summary,
        });
        res
    }

    fn snapshot_before(&self, tool: &SysAdminTool) -> Result<Option<StateSnapshot>, String> {
        if let SysAdminTool::ForEach(spec) = tool {
            return snapshot_foreach_on_executor(self, spec);
        }
        let st = self.state.lock().unwrap();
        let snap = match tool {
            SysAdminTool::SetLinkState { iface, .. } => st
                .links
                .iter()
                .find(|l| &l.name == iface)
                .map(|l| StateSnapshot::NetInterface {
                    iface: l.name.clone(),
                    was_up: l.is_up,
                    mtu: l.mtu,
                    ipv4_addrs: l.ipv4_addrs.clone(),
                }),
            SysAdminTool::SetCpuGovernor { .. } => Some(StateSnapshot::CpuGovernor {
                previous_governors: vec![(0, st.governor.clone())],
            }),
            SysAdminTool::WriteSysctl { key, .. } => Some(StateSnapshot::Sysctl {
                key: key.clone(),
                previous_value: st.sysctls.get(key).cloned().unwrap_or_else(|| "0".into()),
            }),
            SysAdminTool::InstallPackage { name } => Some(StateSnapshot::PackageTransaction {
                package_name: name.clone(),
                previous_pkgdb_json: "{}".into(),
                preexisting_files: Vec::new(),
            }),
            SysAdminTool::UpsertService { service, port, .. } => Some(StateSnapshot::ServiceSpec {
                service: service.clone(),
                previous_spec_json: None,
                was_running: st
                    .services
                    .iter()
                    .any(|s| &s.name == service && s.state == "running"),
                expected_port: *port,
            }),
            SysAdminTool::ControlService { service, .. } => Some(StateSnapshot::ServiceSpec {
                service: service.clone(),
                previous_spec_json: None,
                was_running: st
                    .services
                    .iter()
                    .any(|s| &s.name == service && s.state == "running"),
                expected_port: None,
            }),
            SysAdminTool::WriteManagedFile { file_path, .. } => {
                let prev = st.files.get(file_path);
                Some(StateSnapshot::ManagedFile {
                    path: file_path.clone(),
                    existed: prev.is_some(),
                    previous_bytes: prev.map(|s| s.as_bytes().to_vec()).unwrap_or_default(),
                    previous_mode: 0o644,
                })
            }
            SysAdminTool::ConnectWifi { .. } => Some(StateSnapshot::WifiConnection {
                interface: "wlan0".into(),
                previous_conf: st.wifi_status.ssid.as_ref().map(|s| s.as_bytes().to_vec()),
                was_service_running: st.wifi_status.connected,
            }),
            SysAdminTool::BleConfigureAdapter { .. } => Some(StateSnapshot::BleAdapterConfig {
                previous_json: st.ble.adapter_json(),
            }),
            SysAdminTool::BleConfigureAdvertising { instance, .. } => {
                let inst = instance.unwrap_or(1);
                Some(StateSnapshot::BleAdvertising {
                    instance: inst,
                    previous_json: st.ble.adv_instances.get(&inst).cloned(),
                })
            }
            SysAdminTool::BlePairDevice { bdaddr, .. } => {
                let norm = bdaddr.to_ascii_uppercase();
                Some(StateSnapshot::BleBond {
                    had_bond: st.ble.bonds.contains_key(&norm),
                    bdaddr: norm,
                    previous_bonds_json: None,
                })
            }
            SysAdminTool::BleGattWrite {
                bdaddr,
                target,
                addr_type,
                security,
                ..
            } => Some(StateSnapshot::BleGattCharacteristic {
                bdaddr: bdaddr.to_ascii_uppercase(),
                addr_type: addr_type.unwrap_or(BleAddrType::Public),
                security: security.unwrap_or(BleSecurityLevel::Low),
                target: target.clone(),
                previous_value_hex: st
                    .ble
                    .gatt_values
                    .get(&(bdaddr.to_ascii_uppercase(), target.to_ascii_lowercase()))
                    .cloned(),
            }),
            SysAdminTool::BleConfigureGattServer { .. } => Some(StateSnapshot::BleLocalGattTable {
                previous_json: st.ble.gatt_server.clone().unwrap_or_default(),
            }),
            _ => None,
        };
        Ok(snap)
    }

    fn restore_snapshot(&self, snapshot: &StateSnapshot) -> Result<String, String> {
        if let StateSnapshot::Batch { snapshots } = snapshot {
            let mut restored = Vec::with_capacity(snapshots.len());
            for snap in snapshots.iter().rev() {
                restored.push(self.restore_snapshot(snap)?);
            }
            return Ok(restored.join("; "));
        }
        let mut st = self.state.lock().unwrap();
        match snapshot {
            StateSnapshot::BleAdvertising {
                instance,
                previous_json,
            } => {
                match previous_json {
                    Some(prev) => st.ble.adv_instances.insert(*instance, prev.clone()),
                    None => st.ble.adv_instances.remove(instance),
                };
                Ok(format!("restored BLE advertising instance {instance}"))
            }
            StateSnapshot::BleBond {
                bdaddr, had_bond, ..
            } => {
                if !had_bond {
                    st.ble.bonds.remove(bdaddr);
                }
                Ok(format!("restored BLE bond state for {bdaddr}"))
            }
            StateSnapshot::BleGattCharacteristic {
                bdaddr,
                target,
                previous_value_hex,
                ..
            } => {
                let key = (bdaddr.clone(), target.to_ascii_lowercase());
                match previous_value_hex {
                    Some(prev) => st.ble.gatt_values.insert(key, prev.clone()),
                    None => st.ble.gatt_values.remove(&key),
                };
                Ok(format!("restored BLE GATT {target} on {bdaddr}"))
            }
            StateSnapshot::BleLocalGattTable { previous_json } => {
                st.ble.gatt_server = (!previous_json.is_empty()).then(|| previous_json.clone());
                Ok("restored local BLE GATT table".into())
            }
            StateSnapshot::BleAdapterConfig { .. } => {
                st.ble = BleSimState {
                    bonds: std::mem::take(&mut st.ble.bonds),
                    gatt_values: std::mem::take(&mut st.ble.gatt_values),
                    adv_instances: std::mem::take(&mut st.ble.adv_instances),
                    gatt_server: st.ble.gatt_server.take(),
                    ..BleSimState::default()
                };
                Ok("restored BLE adapter configuration".into())
            }
            _ => Ok("restored simulated RPi5 snapshot".into()),
        }
    }

    fn health_probe(&self, _snapshot: &StateSnapshot) -> Result<(), String> {
        Ok(())
    }

    fn describe_pid(&self, pid: u32) -> Option<ProcessSummary> {
        self.state
            .lock()
            .unwrap()
            .processes
            .iter()
            .find(|p| p.pid == pid)
            .cloned()
    }

    fn collect_iterable_items(&self, source: &str) -> Result<Vec<IterableItem>, String> {
        let st = self.state.lock().unwrap();
        if let Some(seeded) = st.iterable_items.get(source) {
            return Ok(seeded.clone());
        }
        match source {
            "processes" => {
                let mut procs = st.processes.clone();
                procs.sort_by(|a, b| b.rss_kib.cmp(&a.rss_kib));
                Ok(procs
                    .into_iter()
                    .map(|p| {
                        let protected =
                            p.pid <= 1 || p.name == "init" || p.name == "gemma-worker";
                        IterableItem {
                            id: p.pid.to_string(),
                            id_is_int: true,
                            label: format!("{}(pid={},age={}s)", p.name, p.pid, p.age_sec),
                            fields: BTreeMap::from([
                                ("age_sec".into(), PluginValue::Uint(p.age_sec)),
                                ("name".into(), PluginValue::Str(p.name)),
                                ("pid".into(), PluginValue::Uint(u64::from(p.pid))),
                                ("ppid".into(), PluginValue::Uint(u64::from(p.ppid))),
                                ("rss_kib".into(), PluginValue::Uint(p.rss_kib)),
                                ("state".into(), PluginValue::Str(p.state.to_string())),
                            ]),
                            protected_from_mutation: protected,
                        }
                    })
                    .collect())
            }
            "services" => Ok(st
                .services
                .iter()
                .map(|s| IterableItem {
                    id: s.name.clone(),
                    id_is_int: false,
                    label: format!("{}({})", s.name, s.state),
                    fields: BTreeMap::from([
                        ("binary".into(), PluginValue::Str(s.binary.clone())),
                        ("name".into(), PluginValue::Str(s.name.clone())),
                        (
                            "port".into(),
                            PluginValue::Uint(u64::from(s.port.unwrap_or(0))),
                        ),
                        (
                            "restart_count".into(),
                            PluginValue::Uint(u64::from(s.restart_count)),
                        ),
                        ("state".into(), PluginValue::Str(s.state.clone())),
                    ]),
                    protected_from_mutation: false,
                })
                .collect()),
            "packages" => Ok(st
                .packages
                .iter()
                .filter(|p| p.installed)
                .map(|p| IterableItem {
                    id: p.name.clone(),
                    id_is_int: false,
                    label: format!("{}-{}", p.name, p.version),
                    fields: BTreeMap::from([
                        (
                            "installed_bytes".into(),
                            PluginValue::Uint(p.installed_bytes),
                        ),
                        ("name".into(), PluginValue::Str(p.name.clone())),
                        ("version".into(), PluginValue::Str(p.version.clone())),
                    ]),
                    protected_from_mutation: p.name == "musl",
                })
                .collect()),
            "net_interfaces" => Ok(st
                .links
                .iter()
                .map(|l| IterableItem {
                    id: l.name.clone(),
                    id_is_int: false,
                    label: format!("{}({})", l.name, if l.is_up { "UP" } else { "DOWN" }),
                    fields: BTreeMap::from([
                        ("mtu".into(), PluginValue::Uint(u64::from(l.mtu))),
                        ("name".into(), PluginValue::Str(l.name.clone())),
                        ("up".into(), PluginValue::Bool(l.is_up)),
                    ]),
                    protected_from_mutation: false,
                })
                .collect()),
            "ble_bonds" => Ok(st
                .ble
                .bonds
                .iter()
                .map(|(addr, (addr_type, security))| {
                    let at_s = match addr_type {
                        BleAddrType::Public => "public",
                        BleAddrType::Random => "random",
                    };
                    let sec_s = match security {
                        BleSecurityLevel::Low => "low",
                        BleSecurityLevel::Medium => "medium",
                        BleSecurityLevel::High => "high",
                        BleSecurityLevel::Fips => "fips",
                    };
                    IterableItem {
                        id: addr.clone(),
                        id_is_int: false,
                        label: addr.clone(),
                        fields: BTreeMap::from([
                            ("addr_type".into(), PluginValue::Str(at_s.into())),
                            ("bdaddr".into(), PluginValue::Str(addr.clone())),
                            ("security".into(), PluginValue::Str(sec_s.into())),
                        ]),
                        protected_from_mutation: false,
                    }
                })
                .collect()),
            "scripts" => Ok(st
                .scripts
                .iter()
                .map(|sc| IterableItem {
                    id: sc.name.clone(),
                    id_is_int: false,
                    label: sc.name.clone(),
                    fields: BTreeMap::from([
                        ("enabled".into(), PluginValue::Bool(sc.enabled)),
                        ("name".into(), PluginValue::Str(sc.name.clone())),
                        (
                            "trigger".into(),
                            PluginValue::Str(
                                sc.trigger.clone().unwrap_or_else(|| "manual".into()),
                            ),
                        ),
                    ]),
                    protected_from_mutation: false,
                })
                .collect()),
            other => {
                if st
                    .external_plugins
                    .iter()
                    .any(|p| p.iterable_source.as_ref().is_some_and(|s| s.source_id == other))
                {
                    Ok(Vec::new())
                } else {
                    Err(format!("unknown iterable source '{other}'"))
                }
            }
        }
    }

    fn bind_foreach_call(
        &self,
        source: &str,
        plugin: &str,
        unbound_args: &BTreeMap<String, PluginValue>,
        item_id: PluginValue,
    ) -> Result<SysAdminTool, String> {
        if let Some(bind) = builtin_core_bind(plugin) {
            if bind.source != source {
                return Err(format!(
                    "core tool '{plugin}' binds '{}', not '{source}'",
                    bind.source
                ));
            }
            let mut full_args = unbound_args.clone();
            full_args.insert(bind.param, item_id);
            return SysAdminTool::from_plugin_call(
                &PluginCall {
                    name: plugin.to_string(),
                    args: full_args,
                },
                None,
            );
        }

        let st = self.state.lock().unwrap();
        let ext_spec = st
            .external_plugins
            .iter()
            .find(|p| p.name == plugin)
            .ok_or_else(|| format!("unknown plugin '{plugin}' in for_each"))?;
        if !ext_spec.enabled {
            return Err(format!("plugin '{plugin}' is disabled"));
        }
        let bind = ext_spec
            .iterable_bind
            .as_ref()
            .ok_or_else(|| format!("plugin '{plugin}' does not declare iterable_bind"))?;
        if bind.source != source {
            return Err(format!(
                "plugin '{plugin}' binds '{}', not '{source}'",
                bind.source
            ));
        }
        let mut full_args = unbound_args.clone();
        full_args.insert(bind.param.clone(), item_id);
        let call = PluginCall {
            name: plugin.to_string(),
            args: full_args.clone(),
        };
        ext_spec.validate_call(&call)?;
        Ok(SysAdminTool::InvokePlugin {
            plugin: plugin.to_string(),
            args: full_args,
            safety: ext_spec.safety,
        })
    }
}

pub struct MockSystemControl;

impl SystemControl for MockSystemControl {
    fn trigger_chaos(&self, kind: ChaosKind) -> Result<String, String> {
        Ok(format!("simulated chaos {kind:?}"))
    }

    fn prove_no_shell(&self) -> NoShellProof {
        NoShellProof {
            sh_exists_in_vfs: false,
            execve_errno: 1,
            execve_error_name: "EPERM".into(),
            summary: "sh_exists=false, execve(\"/bin/sh\") -> EPERM".into(),
        }
    }

    fn request_shutdown(&self, _mode: RebootMode) -> Result<(), String> {
        Ok(())
    }
}

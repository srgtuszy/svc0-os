//! Pure-Rust Wi-Fi controller (`wlan0` / `brcmfmac` + supervised Alpine `wpa_supplicant` & `iw`),
//! headless `/boot/wifi.conf` first-boot provisioning, and `/dev/watchdog` auto-rollback.

use abi_contract::{ServiceAction, StateSnapshot, WifiNetworkInfo, WifiStatusInfo};
use std::collections::BTreeMap;
use std::fs;
use std::os::unix::fs::PermissionsExt;
use std::path::{Path, PathBuf};
use std::sync::Arc;
use std::time::{Duration, Instant};
use svc_supervisor::ServiceSupervisor;

const WIFI_SERVICE_NAME: &str = "wifi";
const DEFAULT_WPA_CONF_PATH: &str = "/etc/wpa_supplicant/wpa_supplicant.conf";
const DEFAULT_BOOT_WIFI_CONF: &str = "/boot/wifi.conf";
const DEFAULT_ASSOC_WAIT_MS: u64 = 4000;
const DHCP_WIFI_TIMEOUT: Duration = Duration::from_millis(2500);

pub struct WifiManager {
    wpa_conf_path: PathBuf,
    boot_conf_path: PathBuf,
}

impl Default for WifiManager {
    fn default() -> Self {
        Self::new()
    }
}

impl WifiManager {
    pub fn new() -> Self {
        Self {
            wpa_conf_path: PathBuf::from(DEFAULT_WPA_CONF_PATH),
            boot_conf_path: PathBuf::from(DEFAULT_BOOT_WIFI_CONF),
        }
    }

    #[cfg(test)]
    pub(crate) fn with_paths_for_test(wpa_conf_path: PathBuf, boot_conf_path: PathBuf) -> Self {
        Self {
            wpa_conf_path,
            boot_conf_path,
        }
    }

    /// Detect the wireless interface (`SVC0_WIFI_IFACE` override, sysfs `wireless`/`phy80211`, or `"wlan0"`).
    pub fn detect_wireless_interface(&self) -> String {
        if let Ok(ovr) = std::env::var("SVC0_WIFI_IFACE") {
            let t = ovr.trim();
            if !t.is_empty() {
                return t.to_string();
            }
        }
        if let Ok(entries) = fs::read_dir("/sys/class/net") {
            let mut names: Vec<String> = Vec::new();
            for entry in entries.flatten() {
                let p = entry.path();
                if p.join("wireless").exists() || p.join("phy80211").exists() {
                    names.push(entry.file_name().to_string_lossy().into_owned());
                }
            }
            names.sort();
            if let Some(first) = names.into_iter().next() {
                return first;
            }
        }
        "wlan0".to_string()
    }

    fn assoc_wait_budget() -> Duration {
        let ms = std::env::var("SVC0_WIFI_ASSOC_WAIT_MS")
            .ok()
            .and_then(|s| s.parse::<u64>().ok())
            .unwrap_or(DEFAULT_ASSOC_WAIT_MS);
        Duration::from_millis(ms)
    }

    fn iface_carrier_up(iface: &str) -> bool {
        fs::read_to_string(format!("/sys/class/net/{iface}/carrier"))
            .ok()
            .is_some_and(|s| s.trim() == "1")
    }

    fn write_wpa_conf(&self, raw_bytes: &[u8]) -> Result<(), String> {
        if let Some(parent) = self.wpa_conf_path.parent() {
            fs::create_dir_all(parent)
                .map_err(|e| format!("failed to create '{}': {e}", parent.display()))?;
            let _ = fs::set_permissions(parent, fs::Permissions::from_mode(0o700));
        }
        let _ = fs::create_dir_all("/run/wpa_supplicant");
        let _ = fs::set_permissions("/run/wpa_supplicant", fs::Permissions::from_mode(0o700));

        let tmp = self.wpa_conf_path.with_extension("conf.tmp");
        fs::write(&tmp, raw_bytes)
            .map_err(|e| format!("failed writing '{}': {e}", tmp.display()))?;
        fs::set_permissions(&tmp, fs::Permissions::from_mode(0o600))
            .map_err(|e| format!("chmod 0600 '{}' failed: {e}", tmp.display()))?;
        fs::rename(&tmp, &self.wpa_conf_path)
            .map_err(|e| format!("rename -> '{}' failed: {e}", self.wpa_conf_path.display()))
    }

    pub fn status(&self, sup: &ServiceSupervisor) -> Result<WifiStatusInfo, String> {
        let iface = self.detect_wireless_interface();
        let net_info = syscall_tools::get_net_interface(&iface).ok();
        let present = net_info.is_some();
        let up = net_info.as_ref().is_some_and(|i| i.is_up);
        let carrier = Self::iface_carrier_up(&iface);
        let ipv4_addrs = net_info.map(|i| i.ipv4_addrs).unwrap_or_default();

        let mut ssid = None;
        let mut signal_dbm = None;
        let mut iw_connected = false;

        if present {
            let args = vec!["dev".to_string(), iface.clone(), "link".to_string()];
            if let Ok(exec) = sup.run_binary("iw", &args) {
                if exec.exit_code == 0 {
                    let parsed = parse_iw_link_output(&exec.stdout);
                    iw_connected = parsed.0;
                    ssid = parsed.1;
                    signal_dbm = parsed.2;
                }
            }
        }

        // Fall back to configured SSID in wpa_supplicant.conf when carrier is up without `iw`
        if ssid.is_none() && carrier {
            if let Ok(conf) = fs::read_to_string(&self.wpa_conf_path) {
                ssid = parse_ssid_from_wpa_conf(&conf);
            }
        }

        Ok(WifiStatusInfo {
            interface: iface,
            present,
            up,
            connected: iw_connected || (present && up && carrier),
            ssid,
            signal_dbm,
            ipv4_addrs,
        })
    }

    pub fn scan(&self, sup: &ServiceSupervisor) -> Result<Vec<WifiNetworkInfo>, String> {
        let iface = self.detect_wireless_interface();
        if syscall_tools::get_net_interface(&iface).is_err() {
            return Err(format!(
                "wireless interface '{iface}' not found (check brcmfmac firmware / hardware)"
            ));
        }
        let _ = syscall_tools::set_link_state(&iface, true, None);

        let cur_ssid = self.status(sup).ok().and_then(|s| s.ssid);
        let args = vec!["dev".to_string(), iface, "scan".to_string()];
        let out = sup.run_binary("iw", &args)?;
        if out.exit_code != 0 {
            return Err(format!(
                "iw scan failed (exit={}): {}",
                out.exit_code,
                out.stderr.trim()
            ));
        }
        Ok(parse_iw_scan_output(&out.stdout, cur_ssid.as_deref()))
    }

    pub fn snapshot_before_connect(
        &self,
        sup: &ServiceSupervisor,
    ) -> Result<StateSnapshot, String> {
        let iface = self.detect_wireless_interface();
        let previous_conf = fs::read(&self.wpa_conf_path).ok();
        let was_service_running = sup
            .list_services()
            .ok()
            .and_then(|list| list.into_iter().find(|s| s.name == WIFI_SERVICE_NAME))
            .is_some_and(|s| s.state == "running");

        Ok(StateSnapshot::WifiConnection {
            interface: iface,
            previous_conf,
            was_service_running,
        })
    }

    pub fn connect(
        &self,
        sup: &ServiceSupervisor,
        ssid: &str,
        psk: Option<&str>,
    ) -> Result<String, String> {
        let iface = self.detect_wireless_interface();
        if syscall_tools::get_net_interface(&iface).is_err() {
            return Err(format!(
                "wireless interface '{iface}' not present on this machine"
            ));
        }
        let _ = syscall_tools::set_link_state(&iface, true, None);

        let conf = format_wpa_supplicant_conf(ssid, psk);
        self.write_wpa_conf(conf.as_bytes())?;

        let args = vec![
            "-i".to_string(),
            iface.clone(),
            "-c".to_string(),
            self.wpa_conf_path.to_string_lossy().into_owned(),
            "-D".to_string(),
            "nl80211".to_string(),
        ];
        sup.upsert_service(WIFI_SERVICE_NAME, "wpa_supplicant", &args, None)?;

        // Poll up to `assoc_wait_budget` for WPA2/WPA3 4-way handshake (`carrier == 1` or `iw link`),
        // breaking early if `wpa_supplicant` exits prematurely.
        let deadline = Instant::now() + Self::assoc_wait_budget();
        let mut associated = false;
        while Instant::now() < deadline {
            let svc_alive = sup
                .list_services()
                .ok()
                .and_then(|l| l.into_iter().find(|s| s.name == WIFI_SERVICE_NAME))
                .is_some_and(|s| s.state == "running");
            if !svc_alive {
                break;
            }
            if Self::iface_carrier_up(&iface) {
                associated = true;
                break;
            }
            std::thread::sleep(Duration::from_millis(50));
        }

        if associated {
            match syscall_tools::acquire_dhcp_on_interface(&iface, DHCP_WIFI_TIMEOUT) {
                Ok(dhcp_msg) => Ok(format!("connected {iface} to SSID '{ssid}'; {dhcp_msg}")),
                Err(_) => Ok(format!(
                    "associated {iface} to SSID '{ssid}' (DHCPv4 pending)"
                )),
            }
        } else {
            // Return Ok so `EpollReflexController::execute_guarded` runs `probe_wifi`, which
            // surfaces the failure logs AND triggers `restore_wifi` rollback automatically!
            Ok(format!(
                "configured wpa_supplicant on {iface} for SSID '{ssid}'; verifying link..."
            ))
        }
    }

    pub fn probe_wifi(
        &self,
        sup: &ServiceSupervisor,
        snapshot: &StateSnapshot,
    ) -> Result<(), String> {
        let StateSnapshot::WifiConnection { interface, .. } = snapshot else {
            return Ok(());
        };

        let svc_running = sup
            .list_services()
            .ok()
            .and_then(|l| l.into_iter().find(|s| s.name == WIFI_SERVICE_NAME))
            .is_some_and(|s| s.state == "running");

        if !svc_running {
            let tail = sup
                .read_logs(WIFI_SERVICE_NAME, Some(3), None)
                .map(|l| l.lines.join(" | "))
                .unwrap_or_default();
            return Err(format!(
                "wpa_supplicant exited on {interface}; logs: {tail}"
            ));
        }

        let status = self.status(sup)?;
        if !status.connected {
            let tail = sup
                .read_logs(WIFI_SERVICE_NAME, Some(3), None)
                .map(|l| l.lines.join(" | "))
                .unwrap_or_default();
            return Err(format!(
                "{interface} failed to associate with target Wi-Fi AP; logs: {tail}"
            ));
        }

        Ok(())
    }

    pub fn restore_wifi(
        &self,
        sup: &ServiceSupervisor,
        snapshot: &StateSnapshot,
    ) -> Result<String, String> {
        let StateSnapshot::WifiConnection {
            interface,
            previous_conf,
            was_service_running,
        } = snapshot
        else {
            return Err("invalid StateSnapshot passed to restore_wifi".to_string());
        };

        let _ = sup.control_service(WIFI_SERVICE_NAME, ServiceAction::Stop);

        match previous_conf {
            Some(bytes) => {
                self.write_wpa_conf(bytes)?;
            }
            None => {
                let _ = fs::remove_file(&self.wpa_conf_path);
            }
        }

        if *was_service_running && self.wpa_conf_path.is_file() {
            let args = vec![
                "-i".to_string(),
                interface.clone(),
                "-c".to_string(),
                self.wpa_conf_path.to_string_lossy().into_owned(),
                "-D".to_string(),
                "nl80211".to_string(),
            ];
            sup.upsert_service(WIFI_SERVICE_NAME, "wpa_supplicant", &args, None)?;
            let _ = syscall_tools::acquire_dhcp_on_interface(interface, Duration::from_millis(800));
            Ok(format!(
                "restored previous Wi-Fi configuration and restarted wpa_supplicant on {interface}"
            ))
        } else {
            Ok(format!(
                "stopped failed wpa_supplicant and restored clean Wi-Fi state on {interface}"
            ))
        }
    }

    /// Non-blocking first-boot Wi-Fi bootstrap from `/boot/wifi.conf` (`ssid=...`, optional `psk=...`)
    /// when `/etc/wpa_supplicant/wpa_supplicant.conf` has not been configured yet.
    pub fn bootstrap_from_bootfs(self: &Arc<Self>, sup: Arc<ServiceSupervisor>) {
        if self.wpa_conf_path.is_file() || !self.boot_conf_path.is_file() {
            return;
        }
        let Ok(raw) = fs::read_to_string(&self.boot_conf_path) else {
            return;
        };
        let Some((ssid, psk)) = parse_boot_wifi_conf(&raw) else {
            return;
        };
        let mgr = Arc::clone(self);
        let _ = std::thread::Builder::new()
            .name("svc0-wifi-boot".to_string())
            .spawn(move || {
                match mgr.connect(&sup, &ssid, psk.as_deref()) {
                    Ok(msg) => eprintln!("[wifi] bootfs auto-connect: {msg}"),
                    Err(err) => eprintln!("[wifi] WARN: bootfs auto-connect failed: {err}"),
                }
            });
    }
}

pub(crate) fn format_wpa_supplicant_conf(ssid: &str, psk: Option<&str>) -> String {
    match psk {
        Some(pass) => format!(
            "ctrl_interface=/run/wpa_supplicant\nupdate_config=0\nnetwork={{\n    ssid=\"{ssid}\"\n    psk=\"{pass}\"\n    key_mgmt=WPA-PSK WPA-PSK-SHA256 SAE\n    ieee80211w=1\n}}\n"
        ),
        None => format!(
            "ctrl_interface=/run/wpa_supplicant\nupdate_config=0\nnetwork={{\n    ssid=\"{ssid}\"\n    key_mgmt=NONE\n}}\n"
        ),
    }
}

pub(crate) fn parse_ssid_from_wpa_conf(conf: &str) -> Option<String> {
    for line in conf.lines() {
        let t = line.trim();
        if let Some(rest) = t.strip_prefix("ssid=\"") {
            if let Some(val) = rest.strip_suffix('"') {
                return Some(val.to_string());
            }
        }
    }
    None
}

pub(crate) fn parse_boot_wifi_conf(raw: &str) -> Option<(String, Option<String>)> {
    let mut ssid: Option<String> = None;
    let mut psk: Option<String> = None;
    for line in raw.lines() {
        let t = line.trim();
        if t.is_empty() || t.starts_with('#') {
            continue;
        }
        if let Some((k, v)) = t.split_once('=') {
            let key = k.trim().to_ascii_lowercase();
            let val = v.trim().trim_matches('"').to_string();
            match key.as_str() {
                "ssid" if !val.is_empty() => ssid = Some(val),
                "psk" | "password" if !val.is_empty() => psk = Some(val),
                _ => {}
            }
        }
    }
    ssid.map(|s| (s, psk))
}

pub(crate) fn parse_iw_link_output(stdout: &str) -> (bool, Option<String>, Option<i32>) {
    let trimmed = stdout.trim();
    if trimmed.starts_with("Not connected") || trimmed.is_empty() {
        return (false, None, None);
    }
    let connected = trimmed.starts_with("Connected to ");
    let mut ssid = None;
    let mut signal = None;
    for line in trimmed.lines() {
        let l = line.trim();
        if let Some(s) = l.strip_prefix("SSID:") {
            let v = s.trim();
            if !v.is_empty() {
                ssid = Some(v.to_string());
            }
        } else if let Some(sig) = l.strip_prefix("signal:") {
            if let Some(num) = sig.split_whitespace().next() {
                signal = num.parse::<f32>().ok().map(|f| f.round() as i32);
            }
        }
    }
    (connected, ssid, signal)
}

pub(crate) fn parse_iw_scan_output(
    stdout: &str,
    active_ssid: Option<&str>,
) -> Vec<WifiNetworkInfo> {
    let mut best_by_ssid: BTreeMap<String, WifiNetworkInfo> = BTreeMap::new();
    let mut cur_signal: i32 = -100;
    let mut cur_ssid: Option<String> = None;
    let mut has_rsn = false;
    let mut has_wpa = false;
    let mut has_sae = false;
    let mut in_bss = false;

    let flush = |best: &mut BTreeMap<String, WifiNetworkInfo>,
                 ssid: Option<String>,
                 sig: i32,
                 rsn: bool,
                 wpa: bool,
                 sae: bool| {
        let Some(name) = ssid.filter(|s| !s.is_empty()) else {
            return;
        };
        let sec = if sae && rsn {
            "WPA2/WPA3"
        } else if sae {
            "WPA3"
        } else if rsn {
            "WPA2"
        } else if wpa {
            "WPA"
        } else {
            "OPEN"
        };
        let connected = active_ssid.is_some_and(|a| a == name);
        match best.get_mut(&name) {
            Some(existing) => {
                if sig > existing.signal_dbm {
                    existing.signal_dbm = sig;
                    existing.security = sec.to_string();
                }
                existing.connected |= connected;
            }
            None => {
                best.insert(
                    name.clone(),
                    WifiNetworkInfo {
                        ssid: name,
                        signal_dbm: sig,
                        security: sec.to_string(),
                        connected,
                    },
                );
            }
        }
    };

    for line in stdout.lines() {
        if line.starts_with("BSS ") && !line.starts_with(' ') && !line.starts_with('\t') {
            if in_bss {
                flush(
                    &mut best_by_ssid,
                    cur_ssid.take(),
                    cur_signal,
                    has_rsn,
                    has_wpa,
                    has_sae,
                );
            }
            in_bss = true;
            cur_signal = -100;
            cur_ssid = None;
            has_rsn = false;
            has_wpa = false;
            has_sae = false;
            continue;
        }
        let t = line.trim();
        if let Some(sig) = t.strip_prefix("signal:") {
            if let Some(num) = sig.split_whitespace().next() {
                if let Ok(f) = num.parse::<f32>() {
                    cur_signal = f.round() as i32;
                }
            }
        } else if let Some(s) = t.strip_prefix("SSID:") {
            cur_ssid = Some(s.trim().to_string());
        } else if t.starts_with("RSN:") {
            has_rsn = true;
        } else if t.starts_with("WPA:") {
            has_wpa = true;
        } else if t.contains("Authentication suites:") && t.contains("SAE") {
            has_sae = true;
        }
    }
    if in_bss {
        flush(
            &mut best_by_ssid,
            cur_ssid,
            cur_signal,
            has_rsn,
            has_wpa,
            has_sae,
        );
    }

    let mut out: Vec<WifiNetworkInfo> = best_by_ssid.into_values().collect();
    out.sort_by(|a, b| b.signal_dbm.cmp(&a.signal_dbm).then_with(|| a.ssid.cmp(&b.ssid)));
    out.truncate(15);
    out
}

#[allow(dead_code)]
fn _assert_path_used(_p: &Path) {}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn parses_iw_link_and_scan_outputs_sorted_by_signal() {
        let link = "Connected to aa:bb:cc:dd:ee:ff (on wlan0)\n\tSSID: HomePi5G\n\tfreq: 5180\n\tsignal: -47 dBm\n";
        assert_eq!(
            parse_iw_link_output(link),
            (true, Some("HomePi5G".to_string()), Some(-47))
        );
        assert_eq!(parse_iw_link_output("Not connected.\n"), (false, None, None));

        let scan = "\
BSS 11:22:33:44:55:66(on wlan0)
\tsignal: -72.00 dBm
\tSSID: CafeGuest
BSS aa:bb:cc:dd:ee:ff(on wlan0)
\tsignal: -46.50 dBm
\tSSID: HomePi5G
\tRSN:\t * Version: 1
\t\t * Authentication suites: PSK SAE
";
        let nets = parse_iw_scan_output(scan, Some("HomePi5G"));
        assert_eq!(nets.len(), 2);
        assert_eq!(nets[0].ssid, "HomePi5G");
        assert_eq!(nets[0].signal_dbm, -47);
        assert_eq!(nets[0].security, "WPA2/WPA3");
        assert!(nets[0].connected);
        assert_eq!(nets[1].ssid, "CafeGuest");
        assert_eq!(nets[1].security, "OPEN");
        assert!(!nets[1].connected);
    }

    #[test]
    fn parses_boot_wifi_conf_and_formats_wpa_conf() {
        let raw = "# Headless RPi 5 Wi-Fi\nssid = \"MyHomeWiFi\"\npsk = \"supersecret123\"\n";
        let (ssid, psk) = parse_boot_wifi_conf(raw).unwrap();
        assert_eq!(ssid, "MyHomeWiFi");
        assert_eq!(psk.as_deref(), Some("supersecret123"));

        let wpa = format_wpa_supplicant_conf(&ssid, psk.as_deref());
        assert!(wpa.contains("ssid=\"MyHomeWiFi\""));
        assert!(wpa.contains("key_mgmt=WPA-PSK WPA-PSK-SHA256 SAE"));
        assert_eq!(parse_ssid_from_wpa_conf(&wpa), Some("MyHomeWiFi".to_string()));
    }

    #[test]
    fn wifi_snapshot_probe_failure_and_restore_rolls_back_wpa_conf() {
        let dir = std::env::temp_dir().join(format!("svc0-wifi-rb-{}", std::process::id()));
        let _ = fs::remove_dir_all(&dir);
        let bin_dir = dir.join("usr/sbin");
        let svc_dir = dir.join("etc/svc0/services");
        let cg_dir = dir.join("cgroup");
        fs::create_dir_all(&bin_dir).unwrap();
        fs::create_dir_all(&svc_dir).unwrap();
        fs::create_dir_all(&cg_dir).unwrap();

        // Copy `/bin/false` (or `/usr/bin/false`) as `wpa_supplicant` so it exits immediately
        // simulating an authentication/driver failure during `probe_wifi`.
        let false_src = if Path::new("/usr/bin/false").exists() {
            "/usr/bin/false"
        } else {
            "/bin/false"
        };
        let wpa_bin = bin_dir.join("wpa_supplicant");
        fs::copy(false_src, &wpa_bin).unwrap();
        fs::set_permissions(&wpa_bin, fs::Permissions::from_mode(0o755)).unwrap();

        let sup = ServiceSupervisor::new(svc_supervisor::SupervisorConfig {
            root_dir: dir.clone(),
            services_dir: svc_dir,
            cgroup_root: cg_dir,
            search_dirs: vec![bin_dir],
            verifier: None,
            default_memory_max_bytes: 64 * 1024 * 1024,
            default_pids_max: 32,
            command_timeout: Duration::from_secs(2),
        });

        let wpa_conf = dir.join("etc/wpa_supplicant/wpa_supplicant.conf");
        let boot_conf = dir.join("boot/wifi.conf");
        let mgr = WifiManager::with_paths_for_test(wpa_conf.clone(), boot_conf);

        let prev_conf = format_wpa_supplicant_conf("WorkingHomeNet", Some("goodpassword123"));
        mgr.write_wpa_conf(prev_conf.as_bytes()).unwrap();
        assert_eq!(wpa_conf.metadata().unwrap().permissions().mode() & 0o777, 0o600);

        let snap = StateSnapshot::WifiConnection {
            interface: "lo".to_string(),
            previous_conf: Some(prev_conf.as_bytes().to_vec()),
            was_service_running: false,
        };

        // Simulate overwriting config with a broken network and starting failing wpa_supplicant
        let bad_conf = format_wpa_supplicant_conf("BrokenSSID", Some("wrongpassword999"));
        mgr.write_wpa_conf(bad_conf.as_bytes()).unwrap();
        let _ = sup
            .upsert_service(
                WIFI_SERVICE_NAME,
                "wpa_supplicant",
                &["-i".into(), "lo".into()],
                None,
            )
            .unwrap();
        std::thread::sleep(Duration::from_millis(80));

        // Probe must detect that `wpa_supplicant` exited and return Err -> triggering rollback!
        assert!(mgr.probe_wifi(&sup, &snap).is_err());

        // Rollback must restore `WorkingHomeNet` config with 0600 permissions!
        let msg = mgr.restore_wifi(&sup, &snap).unwrap();
        assert!(msg.contains("restored"));
        let restored = fs::read_to_string(&wpa_conf).unwrap();
        assert!(restored.contains("WorkingHomeNet"));
        assert!(!restored.contains("BrokenSSID"));

        let _ = fs::remove_dir_all(&dir);
    }
}

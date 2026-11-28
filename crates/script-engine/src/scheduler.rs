//! Reactive IoT automation scheduler (`@trigger boot`, `@trigger every`, `@trigger on`)
//! and headless Raspberry Pi 5 `/boot/firstboot.svc0` SD-card provisioner.

use std::collections::{BTreeMap, BTreeSet};
use std::fs;
use std::path::{Path, PathBuf};
use std::sync::Arc;
use std::time::{Duration, Instant};

use abi_contract::{
    KernelEvent, LlmConstrainedEngine, ReflexController, SysAdminTool, SyscallExecutor,
    SystemControl, ToolOutput,
};
use tokio::sync::{broadcast, watch};

use crate::ast::{BleSensorMetric, GpioEdge, TriggerSpec};
use crate::interp::{RunOptions, ScriptEngine, ScriptRunOutcome};
use crate::parser::{parse_script, sha256_hex};

/// Handle stopping background reactive IoT script tasks cleanly on PID 1 shutdown.
pub struct ScriptSchedulerHandle {
    stop_tx: watch::Sender<bool>,
}

impl ScriptSchedulerHandle {
    pub fn stop(&self) {
        let _ = self.stop_tx.send(true);
    }
}

impl Drop for ScriptSchedulerHandle {
    fn drop(&mut self) {
        self.stop();
    }
}

/// Import and execute `/boot/firstboot.svc0` once if present on the FAT32 `BOOTFS` partition
/// and its SHA-256 differs from `/var/lib/svc0/firstboot.sha256`.
pub fn run_firstboot_if_needed(
    engine: &Arc<ScriptEngine>,
    executor: &dyn SyscallExecutor,
    llm_engine: &dyn LlmConstrainedEngine,
    reflex: &dyn ReflexController,
    system_control: Option<&dyn SystemControl>,
) -> Option<Result<String, String>> {
    let root = engine.root_dir();
    let boot_script = if root == Path::new("/") {
        PathBuf::from("/boot/firstboot.svc0")
    } else {
        root.join("boot/firstboot.svc0")
    };
    if !boot_script.is_file() {
        return None;
    }

    let src = match fs::read_to_string(&boot_script) {
        Ok(s) => s,
        Err(e) => return Some(Err(format!("failed reading /boot/firstboot.svc0: {e}"))),
    };
    let sha = sha256_hex(src.as_bytes());

    let marker_path = if root == Path::new("/") {
        PathBuf::from("/var/lib/svc0/firstboot.sha256")
    } else {
        root.join("var/lib/svc0/firstboot.sha256")
    };
    if let Ok(done_sha) = fs::read_to_string(&marker_path) {
        if done_sha.trim() == sha {
            return None;
        }
    }

    let etc_copy = if root == Path::new("/") {
        PathBuf::from("/etc/svc0/scripts/firstboot.svc0")
    } else {
        root.join("etc/svc0/scripts/firstboot.svc0")
    };
    if let Some(parent) = etc_copy.parent() {
        let _ = fs::create_dir_all(parent);
    }
    let _ = fs::write(&etc_copy, src.as_bytes());

    let opts = RunOptions {
        args: Vec::new(),
        dry_run: false,
        force_rollback_policy: false,
        caller_auto_approve: false,
        interactive_session: false,
        verbose: false,
        auto_cache_lockfile: true,
    };

    match engine.run_script_streaming(
        "/etc/svc0/scripts/firstboot.svc0",
        &opts,
        executor,
        llm_engine,
        reflex,
        system_control,
        |_| {},
    ) {
        ScriptRunOutcome::Completed(rep) => {
            if let Some(parent) = marker_path.parent() {
                let _ = fs::create_dir_all(parent);
            }
            let _ = fs::write(&marker_path, format!("{sha}\n"));
            Some(Ok(format!(
                "completed /boot/firstboot.svc0 ({} step(s), sha256={}..)",
                rep.steps_executed,
                sha.get(..12).unwrap_or(&sha)
            )))
        }
        ScriptRunOutcome::Failed { error, .. } => Some(Err(format!(
            "/boot/firstboot.svc0 failed: {error}"
        ))),
    }
}

/// Spawn the non-overlapping async IoT trigger scheduler onto `rt`.
pub fn spawn_script_scheduler(
    rt: &tokio::runtime::Handle,
    engine: Arc<ScriptEngine>,
    executor: Arc<dyn SyscallExecutor>,
    llm_engine: Arc<dyn LlmConstrainedEngine>,
    reflex: Arc<dyn ReflexController>,
    system_control: Arc<dyn SystemControl>,
    mut event_rx: broadcast::Receiver<KernelEvent>,
) -> ScriptSchedulerHandle {
    let (stop_tx, mut stop_rx) = watch::channel(false);

    rt.spawn(async move {
        // 1. Run `/boot/firstboot.svc0` + `@trigger boot` scripts on a blocking worker thread.
        {
            let eng = Arc::clone(&engine);
            let ex = Arc::clone(&executor);
            let llm = Arc::clone(&llm_engine);
            let rf = Arc::clone(&reflex);
            let sc = Arc::clone(&system_control);
            let _ = tokio::task::spawn_blocking(move || {
                if let Some(res) =
                    run_firstboot_if_needed(&eng, ex.as_ref(), llm.as_ref(), rf.as_ref(), Some(sc.as_ref()))
                {
                    match res {
                        Ok(msg) => eprintln!("[firstboot] {msg}"),
                        Err(err) => eprintln!("[firstboot] WARN: {err}"),
                    }
                }
                run_matching_boot_scripts(&eng, ex.as_ref(), llm.as_ref(), rf.as_ref(), sc.as_ref());
            })
            .await;
        }

        let active_runs: Arc<std::sync::Mutex<BTreeSet<String>>> =
            Arc::new(std::sync::Mutex::new(BTreeSet::new()));
        let mut next_every_due: BTreeMap<String, Instant> = BTreeMap::new();
        let mut last_reactive_fire: BTreeMap<String, Instant> = BTreeMap::new();
        let mut prev_gpio_levels: BTreeMap<(u8, u8), bool> = BTreeMap::new();

        let mut cached_candidates = collect_enabled_triggered_scripts(&engine);
        let mut tick = tokio::time::interval(Duration::from_secs(1));
        tick.set_missed_tick_behavior(tokio::time::MissedTickBehavior::Skip);

        loop {
            tokio::select! {
                changed = stop_rx.changed() => {
                    if changed.is_err() || *stop_rx.borrow() {
                        break;
                    }
                }
                ev_res = event_rx.recv() => {
                    match ev_res {
                        Ok(ev) => {
                            let now = Instant::now();
                            let event_args = extract_event_script_args(&ev);
                            for (name, vpath, trig, cooldown_ms) in &cached_candidates {
                                if kernel_event_matches(trig, &ev)
                                    && cooldown_ready(&last_reactive_fire, name, *cooldown_ms, now)
                                {
                                    last_reactive_fire.insert(name.clone(), now);
                                    dispatch_background_run(
                                        name,
                                        vpath,
                                        event_args.clone(),
                                        false,
                                        &active_runs,
                                        &engine,
                                        &executor,
                                        &llm_engine,
                                        &reflex,
                                        &system_control,
                                    );
                                }
                            }
                        }
                        Err(broadcast::error::RecvError::Lagged(_)) => continue,
                        Err(broadcast::error::RecvError::Closed) => break,
                    }
                }
                _ = tick.tick() => {
                    cached_candidates = collect_enabled_triggered_scripts(&engine);
                    let now = Instant::now();

                    for (name, vpath, trig, cooldown_ms) in &cached_candidates {
                        match *trig {
                            TriggerSpec::Every { interval_ms } => {
                                let interval = Duration::from_millis(interval_ms);
                                let due = *next_every_due
                                    .entry(name.clone())
                                    .or_insert_with(|| now + interval);
                                if now >= due {
                                    next_every_due.insert(name.clone(), now + interval);
                                    dispatch_background_run(
                                        name,
                                        vpath,
                                        Vec::new(),
                                        true,
                                        &active_runs,
                                        &engine,
                                        &executor,
                                        &llm_engine,
                                        &reflex,
                                        &system_control,
                                    );
                                }
                            }
                            TriggerSpec::OnThermal { min_millicelsius } => {
                                if !cooldown_ready(&last_reactive_fire, name, *cooldown_ms, now) {
                                    continue;
                                }
                                let res = executor.execute(&SysAdminTool::GetHardwareTelemetry);
                                if let Some(ToolOutput::Hardware(hw)) = res.output {
                                    if hw.thermal_millicelsius.iter().any(|(_, mc)| *mc >= min_millicelsius) {
                                        last_reactive_fire.insert(name.clone(), now);
                                        dispatch_background_run(
                                            name,
                                            vpath,
                                            Vec::new(),
                                            false,
                                            &active_runs,
                                            &engine,
                                            &executor,
                                            &llm_engine,
                                            &reflex,
                                            &system_control,
                                        );
                                    }
                                }
                            }
                            TriggerSpec::OnGpio { chip, pin, edge } => {
                                let res = executor.execute(&SysAdminTool::GpioRead { chip, pin });
                                let Some(ToolOutput::GpioValue(gv)) = res.output else {
                                    continue;
                                };
                                let key = (gv.chip, gv.pin);
                                let prev = prev_gpio_levels.insert(key, gv.high);
                                let matched = match edge {
                                    GpioEdge::High => gv.high,
                                    GpioEdge::Low => !gv.high,
                                    GpioEdge::Rising => prev == Some(false) && gv.high,
                                    GpioEdge::Falling => prev == Some(true) && !gv.high,
                                };
                                if matched && cooldown_ready(&last_reactive_fire, name, *cooldown_ms, now) {
                                    last_reactive_fire.insert(name.clone(), now);
                                    dispatch_background_run(
                                        name,
                                        vpath,
                                        Vec::new(),
                                        false,
                                        &active_runs,
                                        &engine,
                                        &executor,
                                        &llm_engine,
                                        &reflex,
                                        &system_control,
                                    );
                                }
                            }
                            _ => {}
                        }
                    }
                }
            }
        }
    });

    ScriptSchedulerHandle { stop_tx }
}

fn run_matching_boot_scripts(
    engine: &Arc<ScriptEngine>,
    executor: &dyn SyscallExecutor,
    llm_engine: &dyn LlmConstrainedEngine,
    reflex: &dyn ReflexController,
    system_control: &dyn SystemControl,
) {
    for (name, vpath, trig, _) in collect_enabled_triggered_scripts(engine) {
        if matches!(trig, TriggerSpec::Boot) {
            let opts = RunOptions {
                args: Vec::new(),
                dry_run: false,
                force_rollback_policy: false,
                caller_auto_approve: false,
                interactive_session: false,
                verbose: false,
                auto_cache_lockfile: true,
            };
            let _ = engine.run_script_streaming(
                &vpath,
                &opts,
                executor,
                llm_engine,
                reflex,
                Some(system_control),
                |_| {},
            );
            engine.append_log(&name, "executed @trigger boot");
        }
    }
}

fn collect_enabled_triggered_scripts(
    engine: &ScriptEngine,
) -> Vec<(String, String, TriggerSpec, u64)> {
    let Ok(summaries) = engine.list_scripts() else {
        return Vec::new();
    };
    let mut out = Vec::new();
    for s in summaries {
        if !s.enabled || s.trigger.is_none() || s.path.starts_with("/boot/") {
            continue;
        }
        if let Ok((vpath, src)) = engine.read_script_source(&s.path) {
            if let Ok(parsed) = parse_script(&src) {
                if let Some(trig) = parsed.trigger {
                    out.push((s.name, vpath, trig, parsed.cooldown_ms));
                }
            }
        }
    }
    out
}

fn ble_device_matches_filter(filter: Option<&str>, bdaddr: &str, name: Option<&str>) -> bool {
    let Some(f) = filter else {
        return true;
    };
    let f_low = f.to_ascii_lowercase();
    bdaddr.to_ascii_lowercase().contains(&f_low)
        || name.is_some_and(|n| n.to_ascii_lowercase().contains(&f_low))
}

fn expand_16bit_ble_uuid(raw: &str) -> String {
    let clean = raw
        .trim()
        .strip_prefix("0x")
        .or_else(|| raw.trim().strip_prefix("0X"))
        .unwrap_or(raw.trim())
        .to_ascii_lowercase();
    if clean.len() == 4 && clean.bytes().all(|b| b.is_ascii_hexdigit()) {
        format!("0000{clean}-0000-1000-8000-00805f9b34fb")
    } else {
        clean
    }
}

fn ble_uuid_matches(want: &str, got: &str) -> bool {
    if want.eq_ignore_ascii_case(got) {
        return true;
    }
    expand_16bit_ble_uuid(want) == expand_16bit_ble_uuid(got)
}

pub fn kernel_event_matches(trig: &TriggerSpec, ev: &KernelEvent) -> bool {
    match (trig, ev) {
        (
            TriggerSpec::OnPsi {
                resource: r_want,
                min_avg10,
            },
            KernelEvent::PsiSpike {
                resource: r_got,
                some_avg10,
                ..
            },
        ) => r_want == r_got && *some_avg10 >= *min_avg10,
        (
            TriggerSpec::OnUevent { action, subsystem },
            KernelEvent::Uevent {
                action: ev_act,
                subsystem: ev_sub,
                ..
            },
        ) => {
            let act_ok = action
                .as_ref()
                .map_or(true, |a| a.eq_ignore_ascii_case(ev_act));
            let sub_ok = subsystem
                .as_ref()
                .map_or(true, |s| s.eq_ignore_ascii_case(ev_sub));
            act_ok && sub_ok
        }
        (TriggerSpec::OnKmsg { contains }, KernelEvent::KernelLogAlert { message, .. }) => {
            message
                .to_ascii_lowercase()
                .contains(&contains.to_ascii_lowercase())
        }
        (
            TriggerSpec::OnBleAdv { filter, min_rssi },
            KernelEvent::BleAdvertisement {
                bdaddr,
                rssi_dbm,
                name,
                ..
            },
        ) => {
            min_rssi.map_or(true, |min| *rssi_dbm >= min)
                && ble_device_matches_filter(filter.as_deref(), bdaddr, name.as_deref())
        }
        (
            TriggerSpec::OnBleSensor {
                filter,
                metric,
                op,
                threshold,
            },
            KernelEvent::BleAdvertisement {
                bdaddr,
                name,
                sensor: Some(s),
                ..
            },
        ) => {
            if !ble_device_matches_filter(filter.as_deref(), bdaddr, name.as_deref()) {
                return false;
            }
            let val = match metric {
                BleSensorMetric::Temperature => s.temperature_c,
                BleSensorMetric::Humidity => s.humidity_pct,
                BleSensorMetric::Pressure => s.pressure_hpa,
                BleSensorMetric::Battery => s.battery_pct.map(f32::from),
                BleSensorMetric::Voltage => s.voltage_mv.map(f32::from),
                BleSensorMetric::Illuminance => s.illuminance_lux,
                BleSensorMetric::Motion => s.motion.map(|b| if b { 1.0 } else { 0.0 }),
                BleSensorMetric::Contact => s.contact_open.map(|b| if b { 1.0 } else { 0.0 }),
            };
            val.is_some_and(|v| op.matches(v, *threshold))
        }
        (
            TriggerSpec::OnBleNotify { bdaddr, uuid },
            KernelEvent::BleGattNotification {
                bdaddr: ev_addr,
                uuid: ev_uuid,
                ..
            },
        ) => {
            bdaddr
                .as_ref()
                .map_or(true, |a| a.eq_ignore_ascii_case(ev_addr))
                && ble_uuid_matches(uuid, ev_uuid)
        }
        (
            TriggerSpec::OnBleWrite { uuid },
            KernelEvent::BleGattWrite { uuid: ev_uuid, .. },
        ) => uuid
            .as_ref()
            .map_or(true, |want| ble_uuid_matches(want, ev_uuid)),
        _ => false,
    }
}

fn sanitize_event_arg(raw: &str) -> String {
    let mut cleaned = String::with_capacity(raw.len().min(64));
    for c in raw.chars() {
        if c.is_control() {
            continue;
        }
        if c.is_ascii_alphanumeric() || matches!(c, '_' | '.' | ':' | '+') {
            cleaned.push(c);
        } else if c == '-' {
            if cleaned.bytes().all(|b| b == b'_') {
                cleaned.push('_');
            } else {
                cleaned.push('-');
            }
        } else {
            cleaned.push('_');
        }
        if cleaned.len() >= 64 {
            break;
        }
    }
    while cleaned.contains("..") {
        cleaned = cleaned.replace("..", ".");
    }
    cleaned.truncate(64);
    cleaned
}

fn push_sanitized_arg(args: &mut Vec<String>, key: &str, val: &str) {
    args.push(format!("{key}={}", sanitize_event_arg(val)));
}

/// Extract sanitized `key=value` script arguments from reactive [`KernelEvent`] payloads
/// (primarily BLE advertisements, GATT notifications, and local GATT writes).
pub fn extract_event_script_args(ev: &KernelEvent) -> Vec<String> {
    let mut args = Vec::new();
    match ev {
        KernelEvent::BleAdvertisement {
            bdaddr,
            rssi_dbm,
            name,
            adv_hex,
            sensor,
        } => {
            push_sanitized_arg(&mut args, "ble_addr", bdaddr);
            args.push(format!("ble_rssi={rssi_dbm}"));
            push_sanitized_arg(&mut args, "ble_name", name.as_deref().unwrap_or(""));
            push_sanitized_arg(&mut args, "ble_adv_hex", adv_hex);
            if let Some(s) = sensor {
                if let Some(t) = s.temperature_c {
                    args.push(format!("ble_temp_c={t}"));
                }
                if let Some(h) = s.humidity_pct {
                    args.push(format!("ble_humidity_pct={h}"));
                }
                if let Some(p) = s.pressure_hpa {
                    args.push(format!("ble_pressure_hpa={p}"));
                }
                if let Some(b) = s.battery_pct {
                    args.push(format!("ble_battery_pct={b}"));
                }
                if let Some(v) = s.voltage_mv {
                    args.push(format!("ble_voltage_mv={v}"));
                }
                if let Some(lux) = s.illuminance_lux {
                    args.push(format!("ble_lux={lux}"));
                }
                if let Some(m) = s.motion {
                    args.push(format!("ble_motion={m}"));
                }
                if let Some(c) = s.contact_open {
                    args.push(format!("ble_contact={c}"));
                }
            }
        }
        KernelEvent::BleGattNotification {
            bdaddr,
            uuid,
            handle,
            value_hex,
        } => {
            push_sanitized_arg(&mut args, "ble_addr", bdaddr);
            push_sanitized_arg(&mut args, "ble_uuid", uuid);
            args.push(format!("ble_handle=0x{handle:04x}"));
            push_sanitized_arg(&mut args, "ble_value_hex", value_hex);
        }
        KernelEvent::BleGattWrite {
            peer_bdaddr,
            uuid,
            value_hex,
        } => {
            push_sanitized_arg(&mut args, "ble_addr", peer_bdaddr);
            push_sanitized_arg(&mut args, "ble_uuid", uuid);
            push_sanitized_arg(&mut args, "ble_value_hex", value_hex);
        }
        KernelEvent::BlePairingEvent {
            bdaddr,
            authenticated,
            status,
        } => {
            push_sanitized_arg(&mut args, "ble_addr", bdaddr);
            args.push(format!("ble_auth={authenticated}"));
            push_sanitized_arg(&mut args, "ble_status", status);
        }
        _ => {}
    }
    args
}

fn cooldown_ready(
    last_map: &BTreeMap<String, Instant>,
    name: &str,
    cooldown_ms: u64,
    now: Instant,
) -> bool {
    match last_map.get(name) {
        Some(&prev) => now.saturating_duration_since(prev) >= Duration::from_millis(cooldown_ms),
        None => true,
    }
}

#[allow(clippy::too_many_arguments)]
fn dispatch_background_run(
    name: &str,
    vpath: &str,
    args: Vec<String>,
    auto_cache_lockfile: bool,
    active_runs: &Arc<std::sync::Mutex<BTreeSet<String>>>,
    engine: &Arc<ScriptEngine>,
    executor: &Arc<dyn SyscallExecutor>,
    llm_engine: &Arc<dyn LlmConstrainedEngine>,
    reflex: &Arc<dyn ReflexController>,
    system_control: &Arc<dyn SystemControl>,
) {
    {
        let Ok(mut guard) = active_runs.lock() else {
            return;
        };
        if !guard.insert(name.to_string()) {
            return;
        }
    }

    let name_owned = name.to_string();
    let vpath_owned = vpath.to_string();
    let active = Arc::clone(active_runs);
    let eng = Arc::clone(engine);
    let ex = Arc::clone(executor);
    let llm = Arc::clone(llm_engine);
    let rf = Arc::clone(reflex);
    let sc = Arc::clone(system_control);

    tokio::task::spawn_blocking(move || {
        let opts = RunOptions {
            args,
            dry_run: false,
            force_rollback_policy: false,
            caller_auto_approve: false,
            interactive_session: false,
            verbose: false,
            auto_cache_lockfile,
        };
        let _ = eng.run_script_streaming(
            &vpath_owned,
            &opts,
            ex.as_ref(),
            llm.as_ref(),
            rf.as_ref(),
            Some(sc.as_ref()),
            |_| {},
        );
        if let Ok(mut guard) = active.lock() {
            guard.remove(&name_owned);
        }
    });
}
